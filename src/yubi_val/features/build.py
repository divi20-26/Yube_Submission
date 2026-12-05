import pandas as pd


NUMERIC = ["maturity_years", "coupon", "frequency", "issue_size", "callable",
           "days_since_trade", "avg_volume", "bid_ask_bps", "benchmark_yield"]
CATEGORICAL = ["rating", "sector", "day_count", "seniority", "liquidity_bucket"]


def build_features(frame: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    base = frame.copy()
    base[NUMERIC] = base[NUMERIC].apply(pd.to_numeric, errors="coerce")
    if reference is None:
        medians = base[NUMERIC].median().fillna(0.0)
    else:
        reference_numeric = reference[NUMERIC].apply(pd.to_numeric, errors="coerce")
        medians = reference_numeric.median().fillna(0.0)
    for column in NUMERIC:
        base[column] = base[column].fillna(medians[column])
    for column in CATEGORICAL:
        base[column] = base[column].fillna("Unknown").astype(str)

    encoded = pd.get_dummies(base[NUMERIC + CATEGORICAL], columns=CATEGORICAL, dtype=float)
    if reference is not None:
        reference_encoded = pd.get_dummies(reference[NUMERIC + CATEGORICAL], columns=CATEGORICAL, dtype=float)
        encoded = encoded.reindex(columns=reference_encoded.columns, fill_value=0.0)
    return encoded
