import numpy as np
import pandas as pd


def finite_sample_quantile(values: np.ndarray, alpha: float) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError("at least one finite calibration score is required")
    rank = min(len(values), int(np.ceil((len(values) + 1) * (1 - alpha))))
    return float(np.partition(values, rank - 1)[rank - 1])


def minimum_calibration_samples(alpha: float) -> int:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    return int(np.ceil((1.0 - alpha) / alpha))


class MondrianConformal:
    def fit(self, y_calibration: np.ndarray, lower: np.ndarray, upper: np.ndarray,
            buckets: np.ndarray, alpha: float = 0.10) -> "MondrianConformal":
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        y_calibration = np.asarray(y_calibration, dtype=float)
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        buckets = np.asarray(buckets)
        if not (y_calibration.ndim == lower.ndim == upper.ndim == buckets.ndim == 1):
            raise ValueError("calibration values and buckets must be one-dimensional")
        if not (len(y_calibration) == len(lower) == len(upper) == len(buckets)):
            raise ValueError("calibration values and buckets must have equal lengths")

        self.alpha = alpha
        self.required_group_samples = minimum_calibration_samples(alpha)
        self.quantiles: dict[str, float] = {}
        self.calibration_counts: dict[str, int] = {}
        self.fallback_buckets: list[str] = []
        scores = np.maximum(lower - y_calibration, y_calibration - upper)
        finite_scores = np.isfinite(scores)
        if not finite_scores.any():
            raise ValueError("at least one finite calibration score is required")
        scores = scores[finite_scores]
        buckets = buckets[finite_scores]
        self.global_calibration_count = len(scores)
        self.global_sample_sufficient = len(scores) >= self.required_group_samples
        self.fallback = finite_sample_quantile(scores, alpha)

        for bucket in pd.unique(buckets):
            mask = buckets == bucket
            bucket_scores = scores[mask]
            key = str(bucket)
            self.calibration_counts[key] = len(bucket_scores)
            if len(bucket_scores) >= self.required_group_samples:
                self.quantiles[key] = finite_sample_quantile(bucket_scores, alpha)
            else:
                self.fallback_buckets.append(key)
        return self

    def calibrate(self, lower: np.ndarray, upper: np.ndarray, buckets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        buckets = np.asarray(buckets)
        if not (lower.ndim == upper.ndim == buckets.ndim == 1):
            raise ValueError("interval bounds and buckets must be one-dimensional")
        if not (len(lower) == len(upper) == len(buckets)):
            raise ValueError("interval bounds and buckets must have equal lengths")
        if np.any(lower > upper):
            raise ValueError("lower interval bounds must not exceed upper bounds")
        widths = np.asarray([self.quantiles.get(str(bucket), self.fallback) for bucket in buckets])
        return lower - widths, upper + widths


class ACI:
    def __init__(self, alpha: float, gamma: float = 0.01):
        self.alpha = alpha
        self.gamma = gamma
        self.current_alpha = alpha

    def update(self, covered: bool) -> float:
        self.current_alpha = min(0.5, max(0.001, self.current_alpha + self.gamma * (self.alpha - (1 - float(covered)))))
        return self.current_alpha
