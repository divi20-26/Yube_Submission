import numpy as np
from yubi_val.evaluate.metrics import coverage, pinball_loss, spread_metrics


def test_coverage_interval():
    actual = np.array([99.0, 100.0, 101.0])
    assert coverage(actual, np.array([98.0, 99.0, 100.0]), np.array([100.0, 101.0, 102.0])) == 1.0


def test_predictions_have_valid_intervals():
    low = np.array([90.0, 95.0])
    point = np.array([95.0, 100.0])
    high = np.array([100.0, 105.0])
    assert np.all(low <= point)
    assert np.all(point <= high)


def test_spread_metrics_include_fit_scores_and_safe_mape():
    metrics = spread_metrics(np.array([0.0, 10.0, 20.0]), np.array([2.0, 12.0, 18.0]))
    assert metrics["sample_count"] == 3
    assert metrics["mae_bps"] == 2.0
    assert metrics["rmse_bps"] == 2.0
    assert metrics["r2"] == 0.94
    assert metrics["mape_sample_count"] == 2
    assert np.isclose(metrics["mape_pct"], 15.0)


def test_pinball_loss_and_empty_inputs():
    assert pinball_loss(np.array([0.0, 2.0]), np.array([1.0, 1.0]), 0.5) == 0.5
    assert pinball_loss(np.array([np.nan]), np.array([0.0]), 0.5) is None
