import numpy as np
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
