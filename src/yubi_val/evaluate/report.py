from html import escape
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _format_metric(value: float | int | None, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    return f"{value:.3f}{suffix}"


def write_report(
    output_dir: Path,
    frame: pd.DataFrame,
    test: pd.DataFrame,
    results: pd.DataFrame,
    elapsed: float,
) -> None:
    del frame
    metrics_path = output_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"pipeline metrics are missing: {metrics_path}")
    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)

    observed_mask = np.isfinite(test["spread_bps"].to_numpy(dtype=float))
    observed = test.loc[observed_mask]
    observed_results = results.loc[observed.index]
    actual = observed["spread_bps"].to_numpy(dtype=float)
    point = observed_results["point_spread_bps"].to_numpy(dtype=float)
    lower_90 = observed_results["lower_spread_bps_90"].to_numpy(dtype=float)
    upper_90 = observed_results["upper_spread_bps_90"].to_numpy(dtype=float)

    plt.figure(figsize=(7, 5))
    if len(actual):
        plt.scatter(actual, point, s=8, alpha=0.5)
        minimum = min(float(actual.min()), float(point.min()))
        maximum = max(float(actual.max()), float(point.max()))
        plt.plot([minimum, maximum], [minimum, maximum], "k--", label="Parity")
        plt.xlabel("Observed spread (bps)")
        plt.ylabel("Optimized ensemble spread (bps)")
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "predicted_vs_actual.png", dpi=150)
    plt.close()

    buckets = observed_results[["liquidity_bucket"]].copy()
    buckets["covered"] = (actual >= lower_90) & (actual <= upper_90)
    coverage_by_bucket = buckets.groupby("liquidity_bucket", observed=True)["covered"].mean()
    if not coverage_by_bucket.empty:
        plt.figure(figsize=(7, 4))
        plt.bar(coverage_by_bucket.index, coverage_by_bucket.values)
        plt.axhline(0.90, color="red", linestyle="--", label="90% target")
        plt.ylim(0, 1)
        plt.ylabel("Empirical coverage")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "coverage_by_bucket.png", dpi=150)
        plt.close()

    rows = [
        "<html><head><meta charset='utf-8'><title>Illiquid Bond Valuation Report</title>",
        "<style>body{font:15px system-ui;max-width:1000px;margin:40px auto;padding:0 20px;color:#172538}"
        "table{border-collapse:collapse;margin:16px 0 32px;width:100%}td,th{border:1px solid #d5dde5;"
        "padding:9px;text-align:left}th{background:#edf2f6}img{max-width:100%}</style></head><body>",
        "<h1>Illiquid Bond Valuation Report</h1>",
        "<p>Synthetic data only; no real-market performance claim. ",
        f"Pipeline runtime: {_format_metric(elapsed, ' seconds')}.</p>",
        "<h2>Point-model comparison</h2><table><thead><tr><th>Model</th><th>N</th><th>MAE (bps)</th>"
        "<th>RMSE (bps)</th><th>R²</th><th>MAPE (%)*</th></tr></thead><tbody>",
    ]
    for model_name, model_metrics in metrics["model_comparison"].items():
        rows.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                escape(model_name.replace("_", " ").title()),
                model_metrics["sample_count"],
                _format_metric(model_metrics["mae_bps"]),
                _format_metric(model_metrics["rmse_bps"]),
                _format_metric(model_metrics["r2"]),
                _format_metric(model_metrics["mape_pct"]),
            )
        )
    rows.extend([
        "</tbody></table><h2>Prediction interval evaluation</h2>",
        "<table><thead><tr><th>Interval</th><th>N</th><th>Target coverage</th><th>Observed coverage</th>"
        "<th>Mean width (bps)</th><th>Winkler score</th><th>Pinball loss (lower / upper)</th>"
        "</tr></thead><tbody>",
    ])
    for level, interval in metrics["intervals"].items():
        rows.append(
            "<tr><td>{}%</td><td>{}</td><td>{:.1%}</td><td>{:.1%}</td><td>{}</td><td>{}</td>"
            "<td>{} / {}</td></tr>".format(
                escape(level),
                interval["sample_count"],
                interval["target_coverage"],
                interval["coverage"],
                _format_metric(interval["mean_width_bps"]),
                _format_metric(interval["winkler_score"]),
                _format_metric(interval["lower_pinball_loss"]),
                _format_metric(interval["upper_pinball_loss"]),
            )
        )
    rows.extend([
        "</tbody></table><h2>Calibration sample sufficiency</h2>",
        "<table><thead><tr><th>Interval</th><th>Calibration rows</th><th>Minimum per group</th>"
        "<th>Groups using pooled fallback</th><th>Global sample sufficient</th></tr></thead><tbody>",
    ])
    for level, interval in metrics["intervals"].items():
        calibration = interval["calibration"]
        rows.append(
            "<tr><td>{}%</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                escape(level),
                calibration["global_calibration_count"],
                calibration["minimum_group_samples"],
                escape(", ".join(calibration["groups_using_pooled_fallback"]) or "None"),
                calibration["global_sample_sufficient"],
            )
        )
    rows.extend([
        "</tbody></table><p>*MAPE excludes observations with absolute spreads below 1 bp.</p>",
        "<h2>Coverage by liquidity (90% interval)</h2>",
        "<table><thead><tr><th>Liquidity</th><th>N</th><th>Coverage</th><th>Mean width (bps)</th>"
        "</tr></thead><tbody>",
    ])
    for group, group_metrics in metrics["intervals"]["90"]["coverage_by_liquidity"].items():
        rows.append(
            "<tr><td>{}</td><td>{}</td><td>{:.1%}</td><td>{}</td></tr>".format(
                escape(group),
                group_metrics["sample_count"],
                group_metrics["coverage"],
                _format_metric(group_metrics["mean_width_bps"]),
            )
        )
    rows.extend(["</tbody></table><h2>Coverage by regime (90% interval)</h2>"])
    for regime, group_metrics in metrics["regimes"]["test_metrics_by_regime"].items():
        point_metrics = group_metrics["point_metrics"]
        rows.append(
            "<p>{}: N={}, MAE={} bps, coverage={:.1%}, mean width={} bps</p>".format(
                escape(regime),
                group_metrics["sample_count"],
                _format_metric(point_metrics["mae_bps"]),
                group_metrics["coverage_90"],
                _format_metric(group_metrics["mean_width_90_bps"]),
            )
        )
    rows.extend([
        "<h2>Human-review queue</h2>",
        "<p>Flagged: {} of {}. Priority counts: {}. Reasons are stored row-by-row in review_queue.csv.</p>".format(
            metrics["human_review"]["priority_counts"].get("high", 0)
            + metrics["human_review"]["priority_counts"].get("medium", 0),
            metrics["valuations"],
            escape(str(metrics["human_review"]["priority_counts"])),
        ),
        "<h2>Stress scenarios</h2>",
        "<p>{}</p>".format(escape(metrics["stress_scenarios"]["interpretation"])),
        "<table><thead><tr><th>Scenario</th><th>Mean spread change (bps)</th>"
        "<th>Mean price change</th><th>Mean 90% width (bps)</th>"
        "<th>Coverage guarantee</th></tr></thead><tbody>",
    ])
    for scenario in metrics["stress_scenarios"]["scenarios"]:
        rows.append(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>No</td></tr>".format(
                escape(scenario["scenario"]),
                _format_metric(scenario["mean_spread_change_bps"]),
                _format_metric(scenario["mean_price_change"]),
                _format_metric(scenario["mean_90_interval_width_bps"]),
            )
        )
    rows.extend(["</tbody></table><h2>Explainability</h2>"])
    rows.append(
        "<p>TreeSHAP explains the LightGBM component only. Each feature attribution is scaled by "
        "the validation-selected LightGBM ensemble weight; matrix-pricing contribution is not "
        "feature-attributed here. Example waterfall bond: {}.</p>".format(
            escape(metrics["explainability"]["waterfall_bond_id"])
        )
    )
    for image, alt in (
        ("shap_global_importance.png", "Global mean absolute SHAP feature importance"),
        ("shap_dependence.png", "SHAP dependence for the most important feature"),
        ("shap_waterfall.png", "SHAP waterfall for an escalated example bond"),
    ):
        rows.append(f"<img src='{image}' alt='{escape(alt)}'>")
    rows.extend(["<h2>Diagnostics</h2>"])
    rows.append("<img src='predicted_vs_actual.png' alt='Predicted versus observed spreads'>")
    if not coverage_by_bucket.empty:
        rows.append("<img src='coverage_by_bucket.png' alt='Coverage by liquidity bucket'>")
    rows.append("</body></html>")
    (output_dir / "report.html").write_text("".join(rows), encoding="utf-8")
