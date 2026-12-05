# Illiquid Bond Valuation

Synthetic illiquid-asset valuation pipeline for the Yubi challenge.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
make run
```

Open `outputs/report.html` for plots and metrics. The CLI writes `outputs/valuations.csv` and `outputs/predictions.csv`.

## Test

```bash
make test
```

## Docker

```bash
make docker-run
```

## Notes

This repository uses generated synthetic bonds, not real market data. The generator creates a benchmark curve, ratings, sectors, liquidity, observed liquid trades, missing values, outliers, and a regime shift. The model predicts spread in basis points, converts spreads to prices with cash-flow math, and applies liquidity-bucket Mondrian conformal calibration.
