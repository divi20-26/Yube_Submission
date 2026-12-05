import numpy as np


def spread_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    errors = np.asarray(predicted) - np.asarray(actual)
    return {"mae_bps": float(np.mean(np.abs(errors))), "rmse_bps": float(np.sqrt(np.mean(errors ** 2)))}


def coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((np.asarray(actual) >= np.asarray(lower)) & (np.asarray(actual) <= np.asarray(upper))))


def mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def winkler_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    actual, lower, upper = np.asarray(actual), np.asarray(lower), np.asarray(upper)
    penalty = (2 / alpha) * (np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0))
    return float(np.mean((upper - lower) + penalty))
