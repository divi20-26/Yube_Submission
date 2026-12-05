from pathlib import Path
import time
import numpy as np
import pandas as pd
import yaml

from .data.generator import generate_data
from .features.build import build_features
from .models.baseline import MatrixPricingBaseline
from .models.gbm import GBMSpreadModel
from .uncertainty.conformal import MondrianConformal


def time_split(frame: pd.DataFrame, calibration_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = frame.sort_values("timestamp").copy()
    liquid = frame.dropna(subset=["spread_bps"])
    timestamps = liquid["timestamp"].drop_duplicates().tolist()
    train_end = int(len(timestamps) * 0.60)
    calibration_end = int(len(timestamps) * (0.60 + calibration_fraction))
    train_cut = timestamps[train_end - 1]
    calibration_cut = timestamps[calibration_end - 1]
    train = liquid[liquid["timestamp"] <= train_cut]
    calibration = liquid[(liquid["timestamp"] > train_cut) & (liquid["timestamp"] <= calibration_cut)]
    test = frame[frame["timestamp"] > calibration_cut].copy()
    return train, calibration, test


def run_pipeline(config_path: str, seed: int = 42, output_dir: str = "outputs"):
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    started = time.perf_counter()
    frame = generate_data(seed=seed, n_bonds=config["n_bonds"], n_days=config["n_days"])
    train, calibration, test = time_split(frame, config["calibration_fraction"])

    baseline = MatrixPricingBaseline().fit(train)
    train_features = build_features(train)
    cal_features = build_features(calibration, train)
    test_features = build_features(test, train)

    model_params = dict(config["lightgbm"])
    model_params.setdefault("verbosity", -1)
    model = GBMSpreadModel(model_params).fit(train_features, train["spread_bps"].to_numpy())

    point_cal = model.predict(cal_features)
    low_cal, high_cal = model.predict_quantiles(cal_features)
    conformal = MondrianConformal().fit(
        calibration["spread_bps"].to_numpy(), low_cal, high_cal,
        calibration["liquidity_bucket"].to_numpy(), config["alpha"])

    point = model.predict(test_features)
    low_raw, high_raw = model.predict_quantiles(test_features)
    low, high = conformal.calibrate(low_raw, high_raw, test["liquidity_bucket"].to_numpy())

    baseline_point = baseline.predict(test)
    ensemble_weight = 0.7
    point = ensemble_weight * point + (1 - ensemble_weight) * baseline_point

    actual = test["spread_bps"].to_numpy()
    observed_mask = np.isfinite(actual)
    liquidity = test["liquidity_bucket"].to_numpy()

    price_actual = test["price"].to_numpy()
    benchmark = test["benchmark_yield"].to_numpy()
    price_point = 100 / (1 + (benchmark + point / 10000))
    price_lower = 100 / (1 + (benchmark + high / 10000))
    price_upper = 100 / (1 + (benchmark + low / 10000))

    widths = high - low
    wide = config["confidence_width_bps"]["wide"]
    refer = config["confidence_width_bps"]["refer"]
    flags = np.where(widths >= refer, "REFER_TO_HUMAN", np.where(widths >= wide, "WIDE", "OK"))

    results = test[["bond_id", "timestamp", "rating", "sector", "liquidity_bucket"]].copy()
    results["point_spread_bps"] = point
    results["lower_spread_bps"] = low
    results["upper_spread_bps"] = high
    results["point_price"] = price_point
    results["lower_price"] = price_lower
    results["upper_price"] = price_upper
    results["confidence_flag"] = flags

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    results.to_csv(Path(output_dir) / "valuations.csv", index=False)

    benchmark_frame = test[["bond_id", "spread_bps", "liquidity_bucket"]].copy()
    benchmark_frame["baseline"] = baseline_point
    benchmark_frame["gbm"] = point
    benchmark_frame["lower"] = low
    benchmark_frame["upper"] = high
    benchmark_frame.to_csv(Path(output_dir) / "predictions.csv", index=False)

    elapsed = time.perf_counter() - started
    return frame, test, results, elapsed
