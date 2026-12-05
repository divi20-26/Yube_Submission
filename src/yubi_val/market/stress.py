from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from ..bonds.pricing import price_from_spread
from ..data.generator import liquidity_bucket
from ..features.build import build_features


RATING_ORDER = ("AAA", "AA", "A", "BBB", "BB", "B")
SCENARIOS = (
    {
        "scenario": "Rate hike +100 bps",
        "rate_shift_bps": 100.0,
        "rating_downgrade_steps": 0,
        "days_since_trade_multiplier": 1.0,
        "bid_ask_shift_bps": 0.0,
        "volume_multiplier": 1.0,
    },
    {
        "scenario": "Credit deterioration -1 notch",
        "rate_shift_bps": 0.0,
        "rating_downgrade_steps": 1,
        "days_since_trade_multiplier": 1.0,
        "bid_ask_shift_bps": 0.0,
        "volume_multiplier": 1.0,
    },
    {
        "scenario": "Liquidity crisis",
        "rate_shift_bps": 0.0,
        "rating_downgrade_steps": 0,
        "days_since_trade_multiplier": 2.0,
        "bid_ask_shift_bps": 25.0,
        "volume_multiplier": 0.25,
    },
    {
        "scenario": "Combined crisis",
        "rate_shift_bps": 200.0,
        "rating_downgrade_steps": 2,
        "days_since_trade_multiplier": 2.0,
        "bid_ask_shift_bps": 25.0,
        "volume_multiplier": 0.25,
    },
)


def _apply_scenario(frame: pd.DataFrame, scenario: dict) -> pd.DataFrame:
    stressed = frame.copy()
    stressed["benchmark_yield"] += scenario["rate_shift_bps"] / 10000.0
    rating_rank = {rating: index for index, rating in enumerate(RATING_ORDER)}
    stressed["rating"] = stressed["rating"].map(
        lambda value: RATING_ORDER[
            min(
                len(RATING_ORDER) - 1,
                rating_rank.get(value, len(RATING_ORDER) - 1)
                + scenario["rating_downgrade_steps"],
            )
        ]
        if pd.notna(value)
        else value
    )
    stressed["days_since_trade"] = (
        stressed["days_since_trade"] * scenario["days_since_trade_multiplier"]
    ).clip(0, 365)
    stressed["bid_ask_bps"] = (
        stressed["bid_ask_bps"] + scenario["bid_ask_shift_bps"]
    ).clip(0, 1000)
    stressed["avg_volume"] = (
        stressed["avg_volume"] * scenario["volume_multiplier"]
    ).clip(lower=0.01)
    stressed["liquidity_bucket"] = liquidity_bucket(
        stressed["days_since_trade"].to_numpy(dtype=float)
    )
    return stressed


def _scenario_prices(frame: pd.DataFrame, spreads_bps: np.ndarray) -> np.ndarray:
    prices = []
    for row, spread_bps in zip(frame.itertuples(index=False), spreads_bps):
        valuation_date = date.fromisoformat(str(row.timestamp))
        maturity_date = valuation_date + relativedelta(
            months=max(1, int(round(float(row.maturity_years) * 12.0)))
        )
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


def run_stress_scenarios(
    frame: pd.DataFrame,
    baseline_spread: np.ndarray,
    baseline_price: np.ndarray,
    baseline_lower: np.ndarray,
    baseline_upper: np.ndarray,
    model,
    baseline_model,
    feature_reference: pd.DataFrame,
    ensemble_weight: float,
    calibrator,
    output_dir: Path,
    refer_threshold_bps: float = 300.0,
) -> tuple[dict, pd.DataFrame]:
    records = []
    summaries = []
    baseline_width = np.asarray(baseline_upper) - np.asarray(baseline_lower)

    for scenario in SCENARIOS:
        stressed = _apply_scenario(frame, scenario)
        features = build_features(stressed, feature_reference)
        lightgbm_spread = model.predict(features)
        matrix_spread = baseline_model.predict(stressed)
        spread = ensemble_weight * lightgbm_spread + (1.0 - ensemble_weight) * matrix_spread

        raw_lower, raw_upper = model.predict_quantiles(features, 0.05, 0.95)
        correction = np.asarray([
            calibrator.quantiles.get(str(bucket), calibrator.fallback)
            for bucket in stressed["liquidity_bucket"].to_numpy()
        ])
        lower = np.minimum(raw_lower - correction, spread)
        upper = np.maximum(raw_upper + correction, spread)
        price = _scenario_prices(stressed, spread)
        price_lower = _scenario_prices(stressed, upper)
        price_upper = _scenario_prices(stressed, lower)

        scenario_frame = pd.DataFrame({
            "bond_id": frame["bond_id"].to_numpy(),
            "scenario": scenario["scenario"],
            "market_regime": frame["market_regime"].to_numpy(),
            "liquidity_bucket": stressed["liquidity_bucket"].to_numpy(),
            "spread_bps": spread,
            "spread_change_bps": spread - baseline_spread,
            "price": price,
            "price_change": price - baseline_price,
            "price_change_pct": 100.0 * (price - baseline_price) / baseline_price,
            "lower_price": price_lower,
            "upper_price": price_upper,
            "lower_spread_bps_90": lower,
            "upper_spread_bps_90": upper,
            "interval_width_bps_90": upper - lower,
            "uncertainty_width_change_bps": upper - lower - baseline_width,
        })
        records.append(scenario_frame)

        summaries.append({
            "scenario": scenario["scenario"],
            "rate_shift_bps": scenario["rate_shift_bps"],
            "rating_downgrade_steps": scenario["rating_downgrade_steps"],
            "days_since_trade_multiplier": scenario["days_since_trade_multiplier"],
            "bid_ask_shift_bps": scenario["bid_ask_shift_bps"],
            "volume_multiplier": scenario["volume_multiplier"],
            "bond_count": len(frame),
            "mean_spread_change_bps": float(np.mean(spread - baseline_spread)),
            "mean_price_change": float(np.mean(price - baseline_price)),
            "mean_price_change_pct": float(np.mean(100.0 * (price - baseline_price) / baseline_price)),
            "mean_90_interval_width_bps": float(np.mean(upper - lower)),
            "mean_90_interval_width_change_bps": float(np.mean(upper - lower - baseline_width)),
            "refer_to_human_count": int(np.sum((upper - lower) >= refer_threshold_bps)),
            "refer_threshold_bps": refer_threshold_bps,
            "coverage_guarantee_under_stress": False,
        })

    detail = pd.concat(records, ignore_index=True)
    detail.to_csv(output_dir / "stress_scenarios.csv", index=False)
    summary = {
        "interpretation": (
            "Counterfactual model scenarios. Reuses historical conformal corrections; "
            "coverage is not guaranteed after a stress transformation."
        ),
        "scenarios": summaries,
    }
    return summary, detail
