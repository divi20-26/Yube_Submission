import numpy as np


def spread_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("actual and predicted values must have the same shape")
    finite = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[finite], predicted[finite]
    if not len(actual):
        return {"sample_count": 0, "mae_bps": None, "rmse_bps": None, "r2": None,
                "mape_pct": None, "mape_sample_count": 0}
    errors = predicted - actual
    total_sum_squares = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = 1.0 - float(np.sum(errors ** 2)) / total_sum_squares if total_sum_squares > 0 else None
    mape_mask = np.abs(actual) >= 1.0
    mape = float(np.mean(np.abs(errors[mape_mask] / actual[mape_mask])) * 100) if mape_mask.any() else None
    return {
        "sample_count": len(actual),
        "mae_bps": float(np.mean(np.abs(errors))),
        "rmse_bps": float(np.sqrt(np.mean(errors ** 2))),
        "r2": r2,
        "mape_pct": mape,
        "mape_sample_count": int(mape_mask.sum()),
    }


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, quantile: float) -> float | None:
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be between 0 and 1")
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("actual and predicted values must have the same shape")
    finite = np.isfinite(actual) & np.isfinite(predicted)
    if not finite.any():
        return None
    errors = actual[finite] - predicted[finite]
    return float(np.mean(np.maximum(quantile * errors, (quantile - 1.0) * errors)))


def coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((np.asarray(actual) >= np.asarray(lower)) & (np.asarray(actual) <= np.asarray(upper))))


def mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def winkler_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    actual, lower, upper = np.asarray(actual), np.asarray(lower), np.asarray(upper)
    penalty = (2 / alpha) * (np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0))
    return float(np.mean((upper - lower) + penalty))
