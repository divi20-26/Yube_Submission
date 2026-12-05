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

## Explainability, market stress, and review

- TreeSHAP global importance, a dependence plot, and a representative waterfall are generated from the LightGBM component. The dashboard also provides top attributions for each bond; SHAP does not explain the matrix-pricing part of the ensemble.
- The stress simulator applies transparent parallel-rate, rating-downgrade, liquidity, and combined scenarios. Rate shifts alter the benchmark-yield input, so spread responses are the model's response rather than a direct spread shock. Stress outputs are counterfactuals; they reuse historical conformal corrections, so interval coverage is **not guaranteed** after a scenario transformation.
- Market regimes are diagnostic, rule-based labels using lagged matrix-pricing residuals and current observable quote/liquidity signals. Same-day test spread outcomes are excluded from their own regime label. A label is not a validated crisis forecast.
- OOD scores compare numerical inputs with training ranges and check for unseen categories. Review reasons identify interval width, OOD inputs, model disagreement, recent regime, calibration fallback, or missing ratings. Thresholds are transparent configuration rules, not a learned analyst policy.
- Outputs include `outputs/shap_explanations.json`, `outputs/shap_global.csv`, `outputs/stress_scenarios.csv`, and `outputs/review_queue.csv`. `python scripts/sync_dashboard.py` copies the generated outputs and charts into the static Vercel dashboard.

## Web demo

**Live public demo:** [https://yubi-challenge-problem2.vercel.app/](https://yubi-challenge-problem2.vercel.app/)

**GitHub repository:** [divi20-26/Yube_Submission](https://github.com/divi20-26/Yube_Submission)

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

The Docker image runs the command-line pipeline, including SHAP artifact generation and the stress/regime analysis. It is separate from the static Vercel dashboard.

## Notes

This repository uses generated synthetic bonds, not real market data. The generator creates a benchmark curve, ratings, sectors, liquidity, observed liquid trades, missing values, outliers, and a regime shift. The model predicts spread in basis points, converts spreads to prices with cash-flow math, and applies liquidity-bucket Mondrian conformal calibration.
