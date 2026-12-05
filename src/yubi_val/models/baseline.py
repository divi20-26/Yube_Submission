import numpy as np
import pandas as pd


class MatrixPricingBaseline:
    def fit(self, frame: pd.DataFrame) -> "MatrixPricingBaseline":
        self.lookup = frame.dropna(subset=["spread_bps"]).copy()
        self.lookup["maturity_bucket"] = (self.lookup["maturity_years"] // 2).astype(int)
        self.global_median = float(self.lookup["spread_bps"].median())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        candidates = frame[["rating", "sector", "maturity_years"]].copy()
        candidates["maturity_bucket"] = (candidates["maturity_years"] // 2).astype(int)
        predictions = np.full(len(frame), np.nan, dtype=float)

        for keys in (
            ["rating", "sector", "maturity_bucket"],
            ["rating", "sector"],
            ["rating"],
        ):
            missing = np.isnan(predictions)
            if not missing.any():
                break
            lookup = (
                self.lookup.groupby(keys, dropna=True)["spread_bps"]
                .median()
                .rename("_prediction")
                .reset_index()
            )
            matched = candidates.loc[missing, keys].merge(
                lookup,
                on=keys,
                how="left",
                sort=False,
                validate="many_to_one",
            )
            predictions[missing] = matched["_prediction"].to_numpy()

        return np.nan_to_num(predictions, nan=self.global_median)
