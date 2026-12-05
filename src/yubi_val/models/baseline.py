import numpy as np
import pandas as pd


class MatrixPricingBaseline:
    def fit(self, frame: pd.DataFrame) -> "MatrixPricingBaseline":
        self.lookup = frame.dropna(subset=["spread_bps"]).copy()
        self.lookup["maturity_bucket"] = (self.lookup["maturity_years"] // 2).astype(int)
        self.global_median = float(self.lookup["spread_bps"].median())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        predictions = []
        for _, bond in frame.iterrows():
            bucket = int(bond["maturity_years"] // 2)
            candidates = self.lookup[
                (self.lookup["rating"] == bond["rating"])
                & (self.lookup["sector"] == bond["sector"])
                & (self.lookup["maturity_bucket"] == bucket)
            ]
            if len(candidates) == 0:
                candidates = self.lookup[
                    (self.lookup["rating"] == bond["rating"])
                    & (self.lookup["sector"] == bond["sector"])
                ]
            if len(candidates) == 0:
                candidates = self.lookup[self.lookup["rating"] == bond["rating"]]
            predictions.append(float(candidates["spread_bps"].median()) if len(candidates) else self.global_median)
        return np.asarray(predictions)
