from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def shap_values(model, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(features, check_additivity=True)
    if isinstance(values, list):
        if len(values) != 1:
            raise ValueError("multi-output SHAP is not supported for bond spread explanations")
        values = values[0]
    values = np.asarray(values, dtype=float)
    if values.shape != features.shape:
        raise ValueError("SHAP output shape does not match the feature matrix")
    base_value = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    if len(base_value) != 1:
        raise ValueError("expected a single-output LightGBM model")
    base_values = np.full(len(features), float(base_value[0]), dtype=float)
    return values, base_values


def write_shap_artifacts(
    model,
    features: pd.DataFrame,
    bond_ids: pd.Series,
    output_dir: Path,
    lightgbm_weight: float,
    waterfall_index: int,
    top_features: int = 12,
) -> dict:
    if len(features) != len(bond_ids):
        raise ValueError("features and bond IDs must have the same number of rows")
    if not 0 <= waterfall_index < len(features):
        raise ValueError("waterfall_index is outside the feature matrix")

    values, base_values = shap_values(model, features)
    mean_abs = np.mean(np.abs(values), axis=0)
    global_summary = pd.DataFrame({
        "feature": features.columns,
        "mean_abs_shap_bps": mean_abs,
        "mean_abs_ensemble_component_bps": mean_abs * lightgbm_weight,
    }).sort_values("mean_abs_shap_bps", ascending=False)
    global_summary.to_csv(output_dir / "shap_global.csv", index=False)

    ranking = np.argsort(mean_abs)[::-1]
    top_count = min(top_features, features.shape[1])
    figure_height = max(4.0, 0.32 * top_count + 1.2)
    plt.figure(figsize=(9, figure_height))
    selected = ranking[:top_count][::-1]
    plt.barh(
        [features.columns[index] for index in selected],
        mean_abs[selected] * lightgbm_weight,
        color="#168f79",
    )
    plt.xlabel("Mean absolute ensemble-component SHAP contribution (bps)")
    plt.title("Global LightGBM feature importance")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_global_importance.png", dpi=160)
    plt.close()

    dependence_index = int(ranking[0])
    dependence_feature = features.columns[dependence_index]
    plt.figure(figsize=(8, 5))
    plt.scatter(
        features.iloc[:, dependence_index],
        values[:, dependence_index] * lightgbm_weight,
        alpha=0.45,
        s=14,
        color="#168f79",
    )
    plt.xlabel(f"{dependence_feature} value")
    plt.ylabel("Ensemble-component SHAP contribution (bps)")
    plt.title(f"SHAP dependence: {dependence_feature}")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_dependence.png", dpi=160)
    plt.close()

    records: dict[str, list[dict]] = {}
    waterfall_values = values[waterfall_index]
    waterfall_features = features.columns.to_numpy()
    waterfall_order = np.argsort(np.abs(waterfall_values))[::-1]
    waterfall_count = min(15, len(waterfall_order))
    waterfall_order = waterfall_order[:waterfall_count]
    local_values = waterfall_values[waterfall_order]
    local_features = waterfall_features[waterfall_order]
    waterfall_data = features.iloc[waterfall_index].to_numpy(dtype=float)[waterfall_order]
    contributions = list(zip(local_features, waterfall_data, local_values))
    omitted = len(waterfall_order) < len(waterfall_values)
    if omitted:
        included = set(waterfall_order.tolist())
        remaining_value = float(sum(
            value for index, value in enumerate(waterfall_values) if index not in included
        ))
        contributions.append((f"Other {len(waterfall_values) - len(waterfall_order)} features", np.nan, remaining_value))

    cumulative = [float(base_values[waterfall_index])]
    for _, _, contribution in contributions:
        cumulative.append(cumulative[-1] + float(contribution))
    labels = [f"Base value ({base_values[waterfall_index]:.1f})"]
    labels.extend(
        f"{feature} = {value:.3g}" if np.isfinite(value) else feature
        for feature, value, _ in contributions
    )
    labels.append(f"LightGBM prediction ({cumulative[-1]:.1f})")
    positions = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(11, max(5.5, 0.38 * len(labels))))
    axis.barh(positions[0], cumulative[0], color="#5b7085")
    for index, (_, _, contribution) in enumerate(contributions, start=1):
        start = cumulative[index - 1]
        end = cumulative[index]
        axis.barh(
            positions[index],
            abs(end - start),
            left=min(start, end),
            color="#d95f59" if contribution >= 0 else "#268f79",
        )
    axis.barh(positions[-1], cumulative[-1], color="#5b7085")
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlabel("LightGBM spread output (bps)")
    axis.set_title(f"SHAP waterfall: {bond_ids.iloc[waterfall_index]}")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "shap_waterfall.png", dpi=160)
    plt.close(figure)

    for row_index, bond_id in enumerate(bond_ids.astype(str)):
        order = np.argsort(np.abs(values[row_index]))[::-1][:top_features]
        records[bond_id] = [
            {
                "feature": str(features.columns[index]),
                "feature_value": float(features.iloc[row_index, index]),
                "shap_bps": float(values[row_index, index]),
                "ensemble_component_bps": float(values[row_index, index] * lightgbm_weight),
            }
            for index in order
        ]

    artifact = {
        "model_component": "LightGBM",
        "ensemble_weight": float(lightgbm_weight),
        "base_value_bps": float(base_values[waterfall_index]),
        "waterfall_bond_id": str(bond_ids.iloc[waterfall_index]),
        "dependence_feature": str(dependence_feature),
        "global_features": global_summary.head(top_features).to_dict(orient="records"),
        "local": records,
    }
    with (output_dir / "shap_explanations.json").open("w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, allow_nan=False)
    return artifact
