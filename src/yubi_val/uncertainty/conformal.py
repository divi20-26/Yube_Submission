import numpy as np
import pandas as pd


def finite_sample_quantile(values: np.ndarray, alpha: float) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 300.0
    level = min(1.0, (np.ceil((len(values) + 1) * (1 - alpha)) / len(values)))
    return float(np.quantile(values, level, method="higher"))


class MondrianConformal:
    def fit(self, y_calibration: np.ndarray, lower: np.ndarray, upper: np.ndarray,
            buckets: np.ndarray, alpha: float = 0.10) -> "MondrianConformal":
        self.alpha = alpha
        self.quantiles = {}
        scores = np.maximum(lower - y_calibration, y_calibration - upper)
        for bucket in pd.unique(buckets):
            mask = buckets == bucket
            bucket_scores = scores[mask]
            self.quantiles[str(bucket)] = finite_sample_quantile(bucket_scores, alpha)
        self.fallback = finite_sample_quantile(scores, alpha)
        return self

    def calibrate(self, lower: np.ndarray, upper: np.ndarray, buckets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
