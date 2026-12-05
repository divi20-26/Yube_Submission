import numpy as np
from lightgbm import LGBMRegressor


class GBMSpreadModel:
    def __init__(self, params: dict | None = None):
        self.params = params or {}

    def fit(self, features, target):
        point_params = dict(self.params)
        point_params.setdefault("objective", "regression")
        point_params.setdefault("random_state", 42)
        self.point = LGBMRegressor(**point_params).fit(features, target)

        quantile_params = dict(self.params)
        quantile_params.setdefault("random_state", 42)
        quantile_params.setdefault("n_estimators", 300)
        self.low = LGBMRegressor(objective="quantile", alpha=0.05, **quantile_params).fit(features, target)
        quantile_params["random_state"] = self.params.get("random_state", 42) + 1
        self.high = LGBMRegressor(objective="quantile", alpha=0.95, **quantile_params).fit(features, target)
        return self

    def predict(self, features):
        return self.point.predict(features)

    def predict_quantiles(self, features):
        return np.asarray(self.low.predict(features)), np.asarray(self.high.predict(features))
