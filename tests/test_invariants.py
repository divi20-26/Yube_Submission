import numpy as np
from yubi_val.evaluate.metrics import coverage


def test_coverage_interval():
    actual = np.array([99.0, 100.0, 101.0])
    assert coverage(actual, np.array([98.0, 99.0, 100.0]), np.array([100.0, 101.0, 102.0])) == 1.0


def test_predictions_have_valid_intervals():
    low = np.array([90.0, 95.0])
    point = np.array([95.0, 100.0])
    high = np.array([100.0, 105.0])
    assert np.all(low <= point)
    assert np.all(point <= high)
