import pandas as pd
from yubi_val.pipeline import time_split


def test_time_split_is_chronological():
    frame = pd.DataFrame({
        "timestamp": [f"2024-{month:02d}-01" for month in range(1, 13) for _ in range(2)] + ["2024-12-01"],
        "spread_bps": [100.0] * 25,
    })
    train, calibration, test = time_split(frame, 0.20)
    assert pd.Timestamp(train["timestamp"].max()) < pd.Timestamp(calibration["timestamp"].min())
    assert pd.Timestamp(calibration["timestamp"].max()) < pd.Timestamp(test["timestamp"].min())
