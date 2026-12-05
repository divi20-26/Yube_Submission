import numpy as np
from lightgbm import LGBMRegressor


class GBMSpreadModel:
    def __init__(self, params: dict | None = None):
        self.params = params or {}

    def fit(self, features, target, quantiles: tuple[float, ...] = (0.05, 0.95)):
        target = np.asarray(target, dtype=float)
        if target.ndim != 1 or len(target) == 0 or not np.isfinite(target).all():
            raise ValueError("target must contain at least one finite one-dimensional value")

        point_params = dict(self.params)
        point_params.setdefault("objective", "regression")
        point_params.setdefault("random_state", 42)
        self.point = LGBMRegressor(**point_params).fit(features, target)

        self.quantile_models = {}
        for index, quantile in enumerate(sorted(set(quantiles))):
            if not 0.0 < quantile < 1.0:
                raise ValueError("quantiles must be between 0 and 1")
            quantile_params = dict(self.params)
            quantile_params.pop("objective", None)
            quantile_params.setdefault("n_estimators", 300)
            quantile_params["objective"] = "quantile"
            quantile_params["alpha"] = quantile
            quantile_params["random_state"] = self.params.get("random_state", 42) + index
            self.quantile_models[quantile] = LGBMRegressor(**quantile_params).fit(features, target)
        return self

    def predict(self, features):
        return np.asarray(self.point.predict(features))

    def predict_quantile(self, features, quantile: float) -> np.ndarray:
        if quantile not in self.quantile_models:
            raise ValueError(f"quantile {quantile} was not fitted")
        return np.asarray(self.quantile_models[quantile].predict(features))

    def predict_quantiles(self, features, lower_quantile: float = 0.05,
                          upper_quantile: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        lower = self.predict_quantile(features, lower_quantile)
        upper = self.predict_quantile(features, upper_quantile)
        return np.minimum(lower, upper), np.maximum(lower, upper)
