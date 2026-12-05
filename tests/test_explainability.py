import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from yubi_val.explain.ood import OutOfDistributionDetector
from yubi_val.explain.shap_utils import shap_values, write_shap_artifacts
from yubi_val.data.generator import generate_data


def _features(rows=12):
    return pd.DataFrame({
        "maturity_years": np.linspace(1.0, 10.0, rows),
        "coupon": np.linspace(2.0, 6.0, rows),
        "benchmark_yield": np.linspace(0.02, 0.05, rows),
    })


def test_tree_shap_adds_up_to_lightgbm_prediction():
    features = _features()
    target = 20.0 + 5.0 * features["maturity_years"].to_numpy()
    model = LGBMRegressor(n_estimators=12, num_leaves=4, verbosity=-1, random_state=2).fit(
        features, target
    )

    values, base = shap_values(model, features)

    assert values.shape == features.shape
    assert np.allclose(base + values.sum(axis=1), model.predict(features), atol=1e-5)


def test_shap_artifacts_include_global_and_per_bond_explanations(tmp_path):
    features = _features()
    target = 20.0 + 5.0 * features["maturity_years"].to_numpy()
    model = LGBMRegressor(n_estimators=12, num_leaves=4, verbosity=-1, random_state=2).fit(
        features, target
    )

    artifact = write_shap_artifacts(
        model,
        features,
        pd.Series([f"B{i:03d}" for i in range(len(features))]),
        tmp_path,
        lightgbm_weight=0.75,
        waterfall_index=0,
    )

    assert artifact["model_component"] == "LightGBM"
    assert artifact["ensemble_weight"] == 0.75
    assert artifact["waterfall_bond_id"] == "B000"
    assert len(artifact["local"]["B000"]) == 3
    assert (tmp_path / "shap_global_importance.png").is_file()
    assert (tmp_path / "shap_dependence.png").is_file()
    assert (tmp_path / "shap_waterfall.png").is_file()


def test_ood_detector_flags_out_of_range_numeric_and_unseen_category():
    reference = generate_data(seed=10, n_bonds=60, n_days=20).dropna(subset=["spread_bps"])
    detector = OutOfDistributionDetector().fit(reference)

    unusual = reference.iloc[[0]].copy()
    unusual["maturity_years"] = 1000.0
    unusual["rating"] = "UNSEEN"
    score = detector.score(unusual).iloc[0]

    assert bool(score["is_ood"])
    assert "maturity_years" in score["ood_reasons"]
    assert "unseen rating category" in score["ood_reasons"]
