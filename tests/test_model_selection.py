import numpy as np
import pandas as pd

from yubi_val.features.build import build_features
from yubi_val.pipeline import _best_ensemble_weight, _enforce_nested_intervals, _training_validation_split


def test_ensemble_weight_is_selected_from_validation_errors():
    weight, validation_mae = _best_ensemble_weight(
        np.array([100.0, 200.0]),
        np.array([200.0, 100.0]),
        np.array([100.0, 200.0]),
    )
    assert weight == 1.0
    assert validation_mae == 0.0


def test_training_validation_split_is_chronological():
    frame = pd.DataFrame({
        "timestamp": [f"2024-01-{day:02d}" for day in range(1, 11)],
        "spread_bps": np.arange(10, dtype=float),
    })
    tuning_train, validation = _training_validation_split(frame, 0.2)
    assert pd.Timestamp(tuning_train["timestamp"].max()) < pd.Timestamp(validation["timestamp"].min())
    assert len(validation) == 2


def test_interval_levels_are_nested():
    intervals = {
        "80": (np.array([5.0, 3.0]), np.array([15.0, 17.0])),
        "90": (np.array([7.0, 1.0]), np.array([13.0, 19.0])),
        "95": (np.array([4.0, 2.0]), np.array([16.0, 18.0])),
    }

    nested = _enforce_nested_intervals(intervals)

    for index in range(2):
        assert nested["80"][0][index] >= nested["90"][0][index]
        assert nested["90"][0][index] >= nested["95"][0][index]
        assert nested["80"][1][index] <= nested["90"][1][index]
        assert nested["90"][1][index] <= nested["95"][1][index]


def test_feature_imputation_uses_training_reference_medians():
    columns = {
        "maturity_years": [2.0, 8.0],
        "coupon": [3.0, 7.0],
        "frequency": [2, 2],
        "issue_size": [100.0, 300.0],
        "callable": [0, 1],
        "days_since_trade": [2.0, 20.0],
        "avg_volume": [10.0, 30.0],
        "bid_ask_bps": [5.0, 15.0],
        "benchmark_yield": [0.03, 0.05],
        "rating": ["A", "B"],
        "sector": ["Govt", "Utility"],
        "day_count": ["ACT/365", "30/360"],
        "seniority": ["Senior", "Subordinate"],
        "liquidity_bucket": ["high", "low"],
    }
    training = pd.DataFrame(columns)
    validation = pd.DataFrame({key: [value[0]] for key, value in columns.items()})
    validation.loc[0, "maturity_years"] = np.nan

    features = build_features(validation, training)

    assert features.loc[0, "maturity_years"] == 5.0
