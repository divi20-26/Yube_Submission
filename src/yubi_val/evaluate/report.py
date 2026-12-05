from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .metrics import spread_metrics, coverage, mean_width, winkler_score


def write_report(output_dir: Path, frame: pd.DataFrame, test: pd.DataFrame,
                 results: pd.DataFrame, elapsed: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    observed = test.dropna(subset=["spread_bps"])
    if len(observed):
        lower = results.loc[results["bond_id"].isin(observed["bond_id"]), "lower_spread_bps"].to_numpy()
        upper = results.loc[results["bond_id"].isin(observed["bond_id"]), "upper_spread_bps"].to_numpy()
        point = results.loc[results["bond_id"].isin(observed["bond_id"]), "point_spread_bps"].to_numpy()
        actual = observed["spread_bps"].to_numpy()
    else:
        lower = upper = point = actual = np.array([])

    nominal = 0.90
    metrics = {
        "runtime_seconds": elapsed,
        "valuations": len(results),
        "mae_bps": float(spread_metrics(actual, point)["mae_bps"]) if len(actual) else None,
        "rmse_bps": float(spread_metrics(actual, point)["rmse_bps"]) if len(actual) else None,
        "coverage": float(coverage(actual, lower, upper)) if len(actual) else None,
        "mean_width_bps": float(mean_width(lower, upper)) if len(actual) else None,
        "winkler_score": float(winkler_score(actual, lower, upper, 1 - nominal)) if len(actual) else None,
    }

    plt.figure(figsize=(7, 5))
    if len(actual):
        order = np.argsort(actual)
        plt.scatter(actual, point, s=8, alpha=0.5)
        plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], "k--", label="Parity")
        plt.xlabel("Observed spread (bps)")
        plt.ylabel("Predicted spread (bps)")
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "predicted_vs_actual.png", dpi=150)
    plt.close()

    bucket_rows = []
    if len(actual):
        observed_results = results.set_index("bond_id").loc[observed["bond_id"]].copy()
        for bucket, group in observed_results.groupby("liquidity_bucket"):
            ids = group.index
            mask = observed["bond_id"].isin(ids)
            bucket_actual = observed.loc[mask, "spread_bps"].to_numpy()
            bucket_rows.append({"bucket": bucket, "coverage": coverage(bucket_actual, group["lower_spread_bps"].to_numpy(), group["upper_spread_bps"].to_numpy()), "mean_width_bps": mean_width(group["lower_spread_bps"].to_numpy(), group["upper_spread_bps"].to_numpy())})

    buckets = pd.DataFrame(bucket_rows)
    if not buckets.empty:
        plt.figure(figsize=(7, 4))
        plt.bar(buckets["bucket"], buckets["coverage"])
        plt.axhline(nominal, color="red", linestyle="--", label="90% target")
        plt.ylim(0, 1)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "coverage_by_bucket.png", dpi=150)
        plt.close()

    html = ["<html><head><title>Illiquid Bond Valuation Report</title></head><body>", "<h1>Illiquid Bond Valuation Report</h1>", "<p>Synthetic data; no real-market claims.</p>", "<h2>Metrics</h2><table border='1'>"]
    for key, value in metrics.items():
        html.append(f"<tr><td>{key}</td><td>{value}</td></tr>")
    html.append("</table><h2>Plots</h2>")
    html.append("<img src='predicted_vs_actual.png' width='700'><br>")
    if not buckets.empty:
        html.append("<img src='coverage_by_bucket.png' width='700'>")
    html.append("</body></html>")
    (output_dir / "report.html").write_text("".join(html), encoding="utf-8")
