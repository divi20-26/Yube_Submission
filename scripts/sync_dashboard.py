from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs"
DESTINATION = ROOT / "public"
ASSETS = ("valuations.csv", "metrics.json", "predicted_vs_actual.png", "coverage_by_bucket.png")


def main() -> None:
    for asset in ASSETS:
        shutil.copy2(SOURCE / asset, DESTINATION / asset)
    print(f"Dashboard data and charts synced from {SOURCE} to {DESTINATION}.")


if __name__ == "__main__":
    main()
