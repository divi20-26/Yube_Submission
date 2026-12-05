# Illiquid Bond Valuation

Synthetic illiquid-asset valuation pipeline for the Yubi challenge.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
make run
```

Open `outputs/report.html` for plots and metrics. The CLI writes `outputs/valuations.csv` and `outputs/predictions.csv`.
The report compares the matrix-pricing baseline, LightGBM, and a blend whose weight is tuned on a chronological validation window inside the training period. Calibration uses a later, separate window; the test window is later still. Mondrian CQR provides nested 80%, 90%, and 95% intervals; each interval reports coverage, width, Winkler score, and endpoint pinball loss. Small liquidity groups fall back to the pooled calibration quantile, and those decisions are reported. Subgroup coverage by liquidity, rating, and sector is available in `outputs/metrics.json`.

The pipeline prices each spread estimate by discounting the bond's scheduled coupon and principal cash flows. It derives a synthetic maturity date from the configured maturity tenor and the row's valuation date, since the generated dataset does not include an original issue date. The selected ACT/365, 30/360, or ACT/ACT convention is used for discount-time calculation.

## Web demo

The static dashboard in `public/` displays the generated synthetic valuation results with search, filters, and CSV download. It does not run new valuations or accept user bond data. The dashboard can be deployed on Vercel from the repository root; the static assets in `public/` must be included in the repository.

After regenerating results with `make run`, refresh the dashboard's checked-in assets with `python scripts/sync_dashboard.py`. To publish, push the repository to GitHub, import it in Vercel, and deploy from the repository root. `vercel.json` configures the static output directory.

## Test

```bash
make test
```

## Docker

```bash
make docker-run
```

The Docker image runs the command-line pipeline. It is separate from the static Vercel dashboard.

## Notes

This repository uses generated synthetic bonds, not real market data. The generator creates a benchmark curve, ratings, sectors, liquidity, observed liquid trades, missing values, outliers, and a regime shift. The model predicts spread in basis points, converts spreads to prices with cash-flow math, and applies liquidity-bucket Mondrian conformal calibration.
