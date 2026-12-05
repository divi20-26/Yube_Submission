import numpy as np
import pandas as pd

from ..features.build import CATEGORICAL, NUMERIC


class OutOfDistributionDetector:
    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99,
                 robust_z_threshold: float = 4.0):
        if not 0.0 <= lower_quantile < upper_quantile <= 1.0:
            raise ValueError("quantile bounds must satisfy 0 <= lower < upper <= 1")
        if robust_z_threshold <= 0.0:
            raise ValueError("robust_z_threshold must be positive")
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.robust_z_threshold = robust_z_threshold

    def fit(self, reference: pd.DataFrame) -> "OutOfDistributionDetector":
        if reference.empty:
            raise ValueError("reference data must not be empty")
        numeric = reference[NUMERIC].apply(pd.to_numeric, errors="coerce")
        self.numeric_columns = [column for column in NUMERIC if numeric[column].notna().any()]
        self.lower_bounds = numeric[self.numeric_columns].quantile(self.lower_quantile)
        self.upper_bounds = numeric[self.numeric_columns].quantile(self.upper_quantile)
        self.centers = numeric[self.numeric_columns].median()
        deviations = (numeric[self.numeric_columns] - self.centers).abs()
        self.scales = deviations.median() * 1.4826
        standard_deviation = numeric[self.numeric_columns].std().replace(0.0, np.nan)
        self.scales = self.scales.where(self.scales > 0.0, standard_deviation).fillna(1.0)
        self.categories = {
            column: set(reference[column].dropna().astype(str).unique())
            for column in CATEGORICAL
        }
        return self

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        numeric = frame[NUMERIC].apply(pd.to_numeric, errors="coerce")
        values = pd.DataFrame(index=frame.index)
        for column in self.numeric_columns:
            values[column] = ((numeric[column] - self.centers[column]).abs() / self.scales[column])
        distance = values.max(axis=1).fillna(0.0)
        reasons = []
        is_ood = []
        for index, row in frame.iterrows():
            row_reasons = []
            for column in self.numeric_columns:
                value = numeric.at[index, column]
                if pd.isna(value):
                    continue
                if value < self.lower_bounds[column] or value > self.upper_bounds[column]:
                    row_reasons.append(f"{column} outside training 1st-99th percentile range")
                elif abs(value - self.centers[column]) / self.scales[column] >= self.robust_z_threshold:
                    row_reasons.append(f"{column} far from training median")
            for column, categories in self.categories.items():
                value = row[column]
                if pd.notna(value) and str(value) not in categories:
                    row_reasons.append(f"unseen {column} category")
            reasons.append(row_reasons)
            is_ood.append(bool(row_reasons))
        return pd.DataFrame({
            "ood_score": distance,
            "is_ood": is_ood,
            "ood_reasons": ["; ".join(row_reasons) for row_reasons in reasons],
        }, index=frame.index)
