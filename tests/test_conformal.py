import numpy as np
import pytest
from yubi_val.uncertainty.conformal import MondrianConformal


def test_mondrian_intervals_are_ordered_and_separate_buckets():
    actual = np.array([100.0, 102.0, 98.0, 101.0])
    low = np.array([99.0, 101.0, 97.0, 100.0])
    high = np.array([101.0, 103.0, 99.0, 102.0])
    buckets = np.array(["high", "high", "low", "low"])
    conformal = MondrianConformal().fit(actual, low, high, buckets, alpha=0.5)
    calibrated_low, calibrated_high = conformal.calibrate(low, high, buckets)
    assert np.all(calibrated_low <= calibrated_high)
    assert set(conformal.quantiles) == {"high", "low"}


def test_small_liquidity_groups_use_pooled_calibration():
    actual = np.array([100.0, 100.0, 100.0, 100.0])
    low = np.array([90.0, 90.0, 99.0, 99.0])
    high = np.array([110.0, 110.0, 101.0, 101.0])
    buckets = np.array(["low", "low", "high", "high"])

    conformal = MondrianConformal().fit(actual, low, high, buckets, alpha=0.1)

    assert conformal.global_calibration_count == 4
    assert conformal.required_group_samples == 9
    assert conformal.global_sample_sufficient is False
    assert conformal.fallback_buckets == ["low", "high"]
    calibrated_low, calibrated_high = conformal.calibrate(
        np.array([95.0]), np.array([105.0]), np.array(["unseen"])
    )
    assert calibrated_low[0] == 96.0
    assert calibrated_high[0] == 104.0


def test_conformal_rejects_empty_or_misaligned_calibration_data():
    conformal = MondrianConformal()
    with pytest.raises(ValueError, match="finite calibration score"):
        conformal.fit(
            np.array([np.nan]),
            np.array([0.0]),
            np.array([1.0]),
            np.array(["low"]),
        )
    with pytest.raises(ValueError, match="equal lengths"):
        conformal.fit(
            np.array([100.0]),
            np.array([99.0, 98.0]),
            np.array([101.0]),
            np.array(["low"]),
        )
