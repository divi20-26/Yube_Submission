import json
from datetime import date
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml
from dateutil.relativedelta import relativedelta

from .bonds.pricing import price_from_spread
from .data.generator import generate_data
from .evaluate.metrics import coverage, mean_width, pinball_loss, spread_metrics, winkler_score
from .explain.ood import OutOfDistributionDetector
from .explain.shap_utils import write_shap_artifacts
from .features.build import build_features
from .market.regime import MarketRegimeDetector
from .market.stress import run_stress_scenarios
from .models.baseline import MatrixPricingBaseline
from .models.gbm import GBMSpreadModel
from .uncertainty.conformal import MondrianConformal


INTERVAL_QUANTILES = {
    "80": (0.10, 0.90),
    "90": (0.05, 0.95),
    "95": (0.025, 0.975),
}


def time_split(
    frame: pd.DataFrame,
    calibration_fraction: float,
    train_fraction: float = 0.60,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be between 0 and 1")
    if train_fraction + calibration_fraction >= 1.0:
        raise ValueError("train_fraction plus calibration_fraction must be less than 1")

    frame = frame.copy()
    frame["_timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    liquid = frame.dropna(subset=["spread_bps"])
    timestamps = liquid["_timestamp"].drop_duplicates().sort_values().tolist()
    if len(timestamps) < 3:
        raise ValueError("at least three distinct labeled timestamps are required for time splitting")

    train_end = max(1, int(len(timestamps) * train_fraction))
    calibration_end = max(train_end + 1, int(len(timestamps) * (train_fraction + calibration_fraction)))
    calibration_end = min(calibration_end, len(timestamps) - 1)
    if train_end >= calibration_end:
        raise ValueError("time split fractions leave no calibration period")

    train_cut = timestamps[train_end - 1]
    calibration_cut = timestamps[calibration_end - 1]
    train = liquid[liquid["_timestamp"] <= train_cut].drop(columns="_timestamp")
    calibration = liquid[
        (liquid["_timestamp"] > train_cut) & (liquid["_timestamp"] <= calibration_cut)
    ].drop(columns="_timestamp")
    test = frame[frame["_timestamp"] > calibration_cut].drop(columns="_timestamp")
    if train.empty or calibration.empty or test.empty:
        raise ValueError("time split fractions must produce non-empty train, calibration, and test sets")
    return train, calibration, test


def _training_validation_split(
    train: pd.DataFrame,
    validation_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    timestamps = pd.to_datetime(train["timestamp"], errors="raise")
    unique_timestamps = timestamps.drop_duplicates().sort_values().tolist()
    if len(unique_timestamps) < 2:
        raise ValueError("at least two distinct training timestamps are required for ensemble tuning")

    training_end = max(1, int(len(unique_timestamps) * (1.0 - validation_fraction)))
    training_end = min(training_end, len(unique_timestamps) - 1)
    validation_cut = unique_timestamps[training_end]
    tuning_train = train[timestamps < validation_cut].copy()
    validation = train[timestamps >= validation_cut].copy()
    if tuning_train.empty or validation.empty:
        raise ValueError("validation_fraction must produce non-empty tuning and validation sets")
    return tuning_train, validation


def _best_ensemble_weight(
    actual: np.ndarray,
    matrix_prediction: np.ndarray,
    lightgbm_prediction: np.ndarray,
) -> tuple[float, float]:
    actual = np.asarray(actual, dtype=float)
    matrix_prediction = np.asarray(matrix_prediction, dtype=float)
    lightgbm_prediction = np.asarray(lightgbm_prediction, dtype=float)
    if not (actual.shape == matrix_prediction.shape == lightgbm_prediction.shape):
        raise ValueError("ensemble tuning arrays must have matching shapes")
    finite = np.isfinite(actual) & np.isfinite(matrix_prediction) & np.isfinite(lightgbm_prediction)
    if not finite.any():
        raise ValueError("ensemble tuning requires at least one finite validation row")

    actual = actual[finite]
    matrix_prediction = matrix_prediction[finite]
    lightgbm_prediction = lightgbm_prediction[finite]
    candidates = np.linspace(0.0, 1.0, 101)
    scores = [
        np.mean(np.abs(actual - (weight * lightgbm_prediction + (1.0 - weight) * matrix_prediction)))
        for weight in candidates
    ]
    best_index = min(range(len(candidates)), key=lambda index: (scores[index], -candidates[index]))
    return float(candidates[best_index]), float(scores[best_index])


def _interval_group_metrics(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    groups: pd.Series,
    alpha: float,
) -> dict:
    summary = {}
    group_values = groups.reset_index(drop=True)
    for group in sorted(group_values.dropna().unique(), key=str):
        mask = group_values.to_numpy() == group
        summary[str(group)] = {
            "sample_count": int(mask.sum()),
            "coverage": coverage(actual[mask], lower[mask], upper[mask]),
            "mean_width_bps": mean_width(lower[mask], upper[mask]),
            "winkler_score": winkler_score(actual[mask], lower[mask], upper[mask], alpha),
        }
    return summary


def _enforce_nested_intervals(
    intervals: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    nested = {}
    previous_lower = None
    previous_upper = None
    for level in sorted(intervals, key=int):
        lower, upper = intervals[level]
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        if lower.shape != upper.shape:
            raise ValueError(f"{level}% interval bounds must have matching shapes")
        if previous_lower is not None and previous_upper is not None:
            lower = np.minimum(lower, previous_lower)
            upper = np.maximum(upper, previous_upper)
        nested[level] = (lower, upper)
        previous_lower, previous_upper = lower, upper
    return nested


def _cashflow_prices(frame: pd.DataFrame, spreads_bps: np.ndarray) -> np.ndarray:
    spreads_bps = np.asarray(spreads_bps, dtype=float)
    if len(frame) != len(spreads_bps):
        raise ValueError("one spread prediction is required for each bond row")
    prices = []
    for row, spread_bps in zip(frame.itertuples(index=False), spreads_bps):
        valuation_date = date.fromisoformat(str(row.timestamp))
        maturity_months = max(1, int(round(float(row.maturity_years) * 12.0)))
        maturity_date = valuation_date + relativedelta(months=maturity_months)
        prices.append(
            price_from_spread(
                valuation_date,
                maturity_date,
                float(row.coupon),
                int(row.frequency),
                valuation_date,
                float(row.benchmark_yield),
                float(spread_bps) / 10000.0,
                str(row.day_count),
            )
        )
    return np.asarray(prices, dtype=float)


def run_pipeline(config_path: str, seed: int = 42, output_dir: str = "outputs"):
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    started = time.perf_counter()
    frame = generate_data(seed=seed, n_bonds=config["n_bonds"], n_days=config["n_days"])
    train, calibration, test = time_split(
        frame,
        config["calibration_fraction"],
        config.get("train_fraction", 0.60),
    )
    tuning_train, validation = _training_validation_split(
        train,
        config.get("validation_fraction", 0.20),
    )

    model_params = dict(config["lightgbm"])
    model_params.setdefault("verbosity", -1)

    tuning_features = build_features(tuning_train)
    validation_features = build_features(validation, tuning_train)
    tuning_baseline = MatrixPricingBaseline().fit(tuning_train)
    validation_matrix = tuning_baseline.predict(validation)
    tuning_model = GBMSpreadModel(model_params).fit(
        tuning_features,
        tuning_train["spread_bps"].to_numpy(),
        quantiles=(),
    )
    validation_lightgbm = tuning_model.predict(validation_features)
    ensemble_weight, validation_mae = _best_ensemble_weight(
        validation["spread_bps"].to_numpy(),
        validation_matrix,
        validation_lightgbm,
    )

    baseline = MatrixPricingBaseline().fit(train)
    train_features = build_features(train)
    calibration_features = build_features(calibration, train)
    test_features = build_features(test, train)

    fitted_quantiles = tuple(sorted({
        quantile
        for lower_quantile, upper_quantile in INTERVAL_QUANTILES.values()
        for quantile in (lower_quantile, upper_quantile)
    }))
    model = GBMSpreadModel(model_params).fit(
        train_features,
        train["spread_bps"].to_numpy(),
        quantiles=fitted_quantiles,
    )

    test_point_started = time.perf_counter()
    lightgbm_point = model.predict(test_features)
    test_inference_seconds = time.perf_counter() - test_point_started
    baseline_point = baseline.predict(test)
    ensemble_point = ensemble_weight * lightgbm_point + (1.0 - ensemble_weight) * baseline_point

    calibrated_intervals = {}
    raw_test_quantiles = {}
    calibration_status = {}
    calibrators = {}
    calibration_actual = calibration["spread_bps"].to_numpy(dtype=float)
    calibration_buckets = calibration["liquidity_bucket"].to_numpy()
    test_buckets = test["liquidity_bucket"].to_numpy()
    for level, (lower_quantile, upper_quantile) in INTERVAL_QUANTILES.items():
        calibration_lower, calibration_upper = model.predict_quantiles(
            calibration_features,
            lower_quantile,
            upper_quantile,
        )
        test_lower, test_upper = model.predict_quantiles(
            test_features,
            lower_quantile,
            upper_quantile,
        )
        conformal = MondrianConformal().fit(
            calibration_actual,
            calibration_lower,
            calibration_upper,
            calibration_buckets,
            alpha=1.0 - int(level) / 100.0,
        )
        calibrated_lower, calibrated_upper = conformal.calibrate(
            test_lower,
            test_upper,
            test_buckets,
        )
        calibrated_lower = np.minimum(calibrated_lower, ensemble_point)
        calibrated_upper = np.maximum(calibrated_upper, ensemble_point)
        calibrators[level] = conformal
        calibrated_intervals[level] = (calibrated_lower, calibrated_upper)
        raw_test_quantiles[level] = (test_lower, test_upper)
        calibration_status[level] = {
            "alpha": conformal.alpha,
            "global_calibration_count": conformal.global_calibration_count,
            "global_sample_sufficient": conformal.global_sample_sufficient,
            "minimum_group_samples": conformal.required_group_samples,
            "group_sample_counts": conformal.calibration_counts,
            "groups_using_pooled_fallback": conformal.fallback_buckets,
        }
    calibrated_intervals = _enforce_nested_intervals(calibrated_intervals)

    actual = test["spread_bps"].to_numpy(dtype=float)
    observed_mask = np.isfinite(actual)
    if not observed_mask.any():
        raise ValueError("the out-of-time test period contains no observed spreads")
    observed_actual = actual[observed_mask]
    model_comparison = {
        "matrix_pricing": spread_metrics(observed_actual, baseline_point[observed_mask]),
        "lightgbm": spread_metrics(observed_actual, lightgbm_point[observed_mask]),
        "optimized_ensemble": spread_metrics(observed_actual, ensemble_point[observed_mask]),
    }

    interval_metrics = {}
    for level, (lower, upper) in calibrated_intervals.items():
        lower_quantile, upper_quantile = INTERVAL_QUANTILES[level]
        raw_lower, raw_upper = raw_test_quantiles[level]
        alpha = 1.0 - int(level) / 100.0
        interval_metrics[level] = {
            "target_coverage": int(level) / 100.0,
            "sample_count": int(observed_mask.sum()),
            "coverage": coverage(observed_actual, lower[observed_mask], upper[observed_mask]),
            "mean_width_bps": mean_width(lower[observed_mask], upper[observed_mask]),
            "winkler_score": winkler_score(
                observed_actual,
                lower[observed_mask],
                upper[observed_mask],
                alpha,
            ),
            "lower_pinball_loss": pinball_loss(
                observed_actual,
                raw_lower[observed_mask],
                lower_quantile,
            ),
            "upper_pinball_loss": pinball_loss(
                observed_actual,
                raw_upper[observed_mask],
                upper_quantile,
            ),
            "calibration": calibration_status[level],
            "coverage_by_liquidity": _interval_group_metrics(
                observed_actual,
                lower[observed_mask],
                upper[observed_mask],
                test.loc[observed_mask, "liquidity_bucket"],
                alpha,
            ),
            "coverage_by_rating": _interval_group_metrics(
                observed_actual,
                lower[observed_mask],
                upper[observed_mask],
                test.loc[observed_mask, "rating"],
                alpha,
            ),
            "coverage_by_sector": _interval_group_metrics(
                observed_actual,
                lower[observed_mask],
                upper[observed_mask],
                test.loc[observed_mask, "sector"],
                alpha,
            ),
        }

    lower_90, upper_90 = calibrated_intervals["90"]
    widths = upper_90 - lower_90
    wide = config["confidence_width_bps"]["wide"]
    refer = config["confidence_width_bps"]["refer"]
    flags = np.where(widths >= refer, "REFER_TO_HUMAN", np.where(widths >= wide, "WIDE", "OK"))

    price_point = _cashflow_prices(test, ensemble_point)
    regime_detector = MarketRegimeDetector().fit(train)
    regimes = regime_detector.predict(
        test,
        pd.concat([train, calibration], ignore_index=True),
    )
    ood_detector = OutOfDistributionDetector().fit(train)
    ood_scores = ood_detector.score(test)

    results = test[["bond_id", "timestamp", "rating", "sector", "liquidity_bucket"]].copy()
    results["matrix_spread_bps"] = baseline_point
    results["lightgbm_spread_bps"] = lightgbm_point
    results["point_spread_bps"] = ensemble_point
    for level, (lower, upper) in calibrated_intervals.items():
        results[f"lower_spread_bps_{level}"] = lower
        results[f"upper_spread_bps_{level}"] = upper
    results["lower_spread_bps"] = lower_90
    results["upper_spread_bps"] = upper_90
    results["point_price"] = price_point
    results["lower_price"] = _cashflow_prices(test, upper_90)
    results["upper_price"] = _cashflow_prices(test, lower_90)
    results["market_regime"] = regimes["market_regime"].to_numpy()
    results["regime_spread_z"] = regimes["regime_spread_z"].to_numpy(dtype=float)
    results["prior_spread_volatility_bps"] = regimes["prior_spread_volatility_bps"].to_numpy(dtype=float)
    results["ood_score"] = ood_scores["ood_score"].to_numpy(dtype=float)
    results["is_ood"] = ood_scores["is_ood"].to_numpy(dtype=bool)
    results["ood_reasons"] = ood_scores["ood_reasons"].to_numpy()

    review_reasons = []
    review_priorities = []
    disagreement_limit = float(config.get("review_model_disagreement_bps", 125.0))
    pooled_fallbacks = set(calibration_status["90"]["groups_using_pooled_fallback"])
    for row_index, row in enumerate(test.itertuples(index=False)):
        reasons = []
        if widths[row_index] >= refer:
            reasons.append(f"90% spread interval width is {widths[row_index]:.1f} bps (review threshold {refer:.1f} bps)")
        elif widths[row_index] >= wide:
            reasons.append(f"90% spread interval width is {widths[row_index]:.1f} bps (wide threshold {wide:.1f} bps)")
        if bool(ood_scores.iloc[row_index]["is_ood"]):
            reasons.extend(ood_scores.iloc[row_index]["ood_reasons"].split("; "))
        disagreement = abs(lightgbm_point[row_index] - baseline_point[row_index])
        if disagreement >= disagreement_limit:
            reasons.append(
                f"LightGBM and matrix-pricing estimates disagree by {disagreement:.1f} bps"
            )
        regime = str(regimes.iloc[row_index]["market_regime"])
        if regime in {"stressed", "crisis-like"}:
            reasons.append(f"Recent market inputs indicate a {regime} regime")
        elif regime == "volatile":
            reasons.append("Recent market inputs indicate a volatile regime")
        if str(row.liquidity_bucket) in pooled_fallbacks:
            reasons.append("Liquidity group has too few calibration samples; pooled correction used")
        if pd.isna(row.rating):
            reasons.append("Credit rating is missing")

        severe_reason = (
            bool(ood_scores.iloc[row_index]["is_ood"])
            or widths[row_index] >= refer
            or disagreement >= disagreement_limit
            or regime == "crisis-like"
        )
        if severe_reason:
            review_priorities.append("high")
            flags[row_index] = "REFER_TO_HUMAN"
        elif reasons:
            review_priorities.append("medium")
            if flags[row_index] == "OK":
                flags[row_index] = "WIDE"
        else:
            review_priorities.append("none")
            reasons.append("No configured review trigger")
        review_reasons.append("; ".join(reasons))

    results["confidence_flag"] = flags
    results["review_priority"] = review_priorities
    results["review_reasons"] = review_reasons

    test_with_regime = results.copy()
    test_with_regime["spread_bps"] = test["spread_bps"].to_numpy(dtype=float)
    regime_metrics = {}
    for regime, group in test_with_regime.loc[observed_mask].groupby("market_regime"):
        group_actual = group["spread_bps"].to_numpy(dtype=float)
        group_prediction = group["point_spread_bps"].to_numpy(dtype=float)
        group_lower = group["lower_spread_bps_90"].to_numpy(dtype=float)
        group_upper = group["upper_spread_bps_90"].to_numpy(dtype=float)
        regime_metrics[str(regime)] = {
            "sample_count": len(group),
            "point_metrics": spread_metrics(group_actual, group_prediction),
            "coverage_90": coverage(group_actual, group_lower, group_upper),
            "mean_width_90_bps": mean_width(group_lower, group_upper),
        }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    high_priority = np.flatnonzero(np.asarray(review_priorities) == "high")
    waterfall_index = int(high_priority[0]) if len(high_priority) else int(np.argmax(widths))
    shap_summary = write_shap_artifacts(
        model.point,
        test_features,
        test["bond_id"].reset_index(drop=True),
        output_path,
        ensemble_weight,
        waterfall_index,
    )
    stress_summary, _ = run_stress_scenarios(
        test.assign(market_regime=regimes["market_regime"].to_numpy()),
        ensemble_point,
        price_point,
        lower_90,
        upper_90,
        model,
        baseline,
        train,
        ensemble_weight,
        calibrators["90"],
        output_path,
        float(refer),
    )
    results["confidence_flag"] = flags

    elapsed = time.perf_counter() - started
    metrics = {
        "runtime_seconds": elapsed,
        "valuations": len(results),
        "observed_test_rows": int(observed_mask.sum()),
        "test_inference_seconds": test_inference_seconds,
        "test_inference_rows_per_second": (
            float(len(test) / test_inference_seconds) if test_inference_seconds > 0 else None
        ),
        "ensemble": {
            "lightgbm_weight": ensemble_weight,
            "matrix_pricing_weight": 1.0 - ensemble_weight,
            "validation_mae_bps": validation_mae,
            "validation_rows": int(len(validation)),
            "validation_period_start": str(pd.to_datetime(validation["timestamp"]).min().date()),
            "validation_period_end": str(pd.to_datetime(validation["timestamp"]).max().date()),
        },
        "data_windows": {
            "train_start": str(pd.to_datetime(train["timestamp"]).min().date()),
            "train_end": str(pd.to_datetime(train["timestamp"]).max().date()),
            "validation_start": str(pd.to_datetime(validation["timestamp"]).min().date()),
            "validation_end": str(pd.to_datetime(validation["timestamp"]).max().date()),
            "validation_scope": "Held-out tail of the train period; used only to select the ensemble weight.",
            "calibration_start": str(pd.to_datetime(calibration["timestamp"]).min().date()),
            "calibration_end": str(pd.to_datetime(calibration["timestamp"]).max().date()),
            "test_start": str(pd.to_datetime(test["timestamp"]).min().date()),
            "test_end": str(pd.to_datetime(test["timestamp"]).max().date()),
        },
        "model_comparison": model_comparison,
        "intervals": interval_metrics,
        "regimes": {
            "method": "causal rule-based signals from prior matrix-pricing residuals and current observable quote/liquidity features",
            "training_days": regime_detector.training_days,
            "test_regime_counts": results["market_regime"].value_counts().to_dict(),
            "test_metrics_by_regime": regime_metrics,
        },
        "ood": {
            "test_count": int(len(results)),
            "flagged_count": int(results["is_ood"].sum()),
            "flagged_fraction": float(results["is_ood"].mean()),
            "threshold": ood_detector.robust_z_threshold,
            "reference_quantiles": [ood_detector.lower_quantile, ood_detector.upper_quantile],
        },
        "human_review": {
            "review_thresholds": {
                "wide_interval_bps": wide,
                "refer_interval_bps": refer,
                "model_disagreement_bps": disagreement_limit,
            },
            "priority_counts": results["review_priority"].value_counts().to_dict(),
            "flag_counts": results["confidence_flag"].value_counts().to_dict(),
        },
        "explainability": {
            "method": "TreeSHAP for LightGBM component only; attribution is multiplied by its ensemble weight",
            "global_features": shap_summary["global_features"],
            "waterfall_bond_id": shap_summary["waterfall_bond_id"],
            "dependence_feature": shap_summary["dependence_feature"],
        },
        "stress_scenarios": stress_summary,
    }

    predictions = test[["bond_id", "spread_bps", "liquidity_bucket"]].copy()
    predictions["baseline"] = baseline_point
    predictions["matrix_pricing"] = baseline_point
    predictions["gbm"] = lightgbm_point
    predictions["lightgbm"] = lightgbm_point
    predictions["ensemble"] = ensemble_point
    for level, (lower, upper) in calibrated_intervals.items():
        predictions[f"lower_{level}"] = lower
        predictions[f"upper_{level}"] = upper
    predictions["lower"] = lower_90
    predictions["upper"] = upper_90

    results.to_csv(output_path / "valuations.csv", index=False)
    review_queue = results.loc[results["review_priority"] != "none"].copy()
    review_queue.to_csv(output_path / "review_queue.csv", index=False)
    predictions.to_csv(output_path / "predictions.csv", index=False)
    with (output_path / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=False)

    return frame, test, results, elapsed
