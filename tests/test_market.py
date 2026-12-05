import pandas as pd

from yubi_val.market.regime import MarketRegimeDetector
from yubi_val.market.stress import _apply_scenario, SCENARIOS


def _market_rows(start, days, spread, day_offset=0):
    rows = []
    for day in range(days):
        timestamp = (pd.Timestamp(start) + pd.Timedelta(days=day)).strftime("%Y-%m-%d")
        for bond in range(4):
            rows.append({
                "timestamp": timestamp,
                "spread_bps": spread + (bond * 0.1),
                "benchmark_yield": 0.03 + bond * 0.0001,
                "bid_ask_bps": 5.0,
                "avg_volume": 100.0,
                "bond_id": f"B{day_offset + day:04d}-{bond}",
                "rating": "A",
                "sector": "Utility",
                "maturity_years": 5.0 + bond,
                "days_since_trade": 2.0,
                "liquidity_bucket": "high",
            })
    return pd.DataFrame(rows)


def test_regime_for_current_date_does_not_use_same_day_spread_outcomes():
    training = _market_rows("2024-01-01", 10, 100.0)
    test_date = _market_rows("2024-01-11", 1, 150.0, day_offset=10)
    detector = MarketRegimeDetector().fit(training)

    original = detector.predict(test_date, training)
    altered_test_date = test_date.copy()
    altered_test_date["spread_bps"] = 5000.0
    altered = detector.predict(altered_test_date, training)

    assert original.iloc[0]["market_regime"] == altered.iloc[0]["market_regime"]
    assert original.iloc[0]["regime_spread_z"] == altered.iloc[0]["regime_spread_z"]


def test_regime_detector_detects_later_spread_level_shift_from_prior_days():
    training = _market_rows("2024-01-01", 10, 100.0)
    stress_history = _market_rows("2024-01-11", 6, 160.0, day_offset=10)
    current = _market_rows("2024-01-17", 1, 160.0, day_offset=16)
    detector = MarketRegimeDetector().fit(training)

    regime = detector.predict(current, pd.concat([training, stress_history], ignore_index=True))

    assert regime.iloc[0]["market_regime"] in {"stressed", "crisis-like"}


def test_liquidity_stress_worsens_quote_features():
    frame = pd.DataFrame({
        "rating": ["A"],
        "days_since_trade": [10.0],
        "bid_ask_bps": [5.0],
        "avg_volume": [100.0],
        "benchmark_yield": [0.04],
    })
    liquidity_scenario = next(item for item in SCENARIOS if item["scenario"] == "Liquidity crisis")

    stressed = _apply_scenario(frame, liquidity_scenario)

    assert stressed.loc[0, "days_since_trade"] == 20.0
    assert stressed.loc[0, "bid_ask_bps"] == 30.0
    assert stressed.loc[0, "avg_volume"] == 25.0
    assert stressed.loc[0, "liquidity_bucket"] == "medium"
