from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs"
DESTINATION = ROOT / "public"
ASSETS = (
    "valuations.csv",
    "metrics.json",
    "review_queue.csv",
    "stress_scenarios.csv",
    "shap_explanations.json",
    "predicted_vs_actual.png",
    "coverage_by_bucket.png",
    "shap_global_importance.png",
    "shap_dependence.png",
    "shap_waterfall.png",
    "shap_global.csv",
)


def main() -> None:
    for asset in ASSETS:
        shutil.copy2(SOURCE / asset, DESTINATION / asset)
    print(f"Dashboard data and charts synced from {SOURCE} to {DESTINATION}.")


if __name__ == "__main__":
    main()
