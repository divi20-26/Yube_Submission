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
