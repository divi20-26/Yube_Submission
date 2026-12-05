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
from .features.build import build_features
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
        "model_comparison": model_comparison,
        "intervals": interval_metrics,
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

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path / "valuations.csv", index=False)
    predictions.to_csv(output_path / "predictions.csv", index=False)
    with (output_path / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, allow_nan=False)

    return frame, test, results, elapsed
