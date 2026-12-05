import argparse
from pathlib import Path

from .pipeline import run_pipeline
from .evaluate.report import write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Illiquid bond valuation pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", default="configs/default.yaml")
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument("--output", default="outputs")

    args = parser.parse_args()
    if args.command == "run":
        frame, test, results, elapsed = run_pipeline(args.config, args.seed, args.output)
        write_report(Path(args.output), frame, test, results, elapsed)
        print(f"Valuated {len(results)} bonds in {elapsed:.2f}s")
        print(results[["bond_id", "point_spread_bps", "lower_spread_bps", "upper_spread_bps", "confidence_flag"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
