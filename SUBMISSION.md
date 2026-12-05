# Submission

**Candidate Full Name:** Divita Dubey  
**College & Roll Number:** VIT Vellore | 23BAI0204
**Problem:** Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration  
**Repository:** [divi20-26/Yube_Submission](https://github.com/divi20-26/Yube_Submission)

**Public Live Demo:** [https://yubi-challenge-problem2.vercel.app/](https://yubi-challenge-problem2.vercel.app/)
**Frozen Commit SHA:** 631e19f8ced8c423dd2a1ebe8102a2367529cf37

## Problem

We estimate the spread of bonds that rarely trade, then convert spread to price. The dataset is synthetic and designed to resemble missing, stale, noisy, and regime-shifted market observations. No real-market performance claim is made.

## Approach

1. Generate and validate bond attributes and observable-liquid spread observations.
2. Split chronologically into train, calibration, and test periods.
3. Compare a matrix-pricing baseline with LightGBM; tune their blend on a chronological validation window.
4. Calibrate nested 80%, 90%, and 95% spread intervals with Mondrian CQR by liquidity bucket.
5. Convert point and interval spreads to cash-flow prices using each bond's day-count convention.
6. Route wide, out-of-distribution, model-disagreement, or stressed-regime cases to a reasoned human-review queue.
7. Generate global and bond-level TreeSHAP explanations and transparent counterfactual rate, credit, and liquidity stresses.

Trade-offs: spread is modeled because it is stable relative to price; CQR avoids distributional assumptions; small liquidity groups use a pooled calibration quantile and report that fallback explicitly. Stress coverage is not guaranteed because the scenarios reuse historical corrections.

## Architecture

CQR conformity scores are `max(q_lo-s, s-q_hi)`. Each sufficiently populated liquidity group gets an empirical correction quantile; undersized groups use the pooled correction. The resulting 80%, 90%, and 95% intervals are nested and include the point estimate. The ensemble weight is chosen on a validation window that precedes the independent conformal calibration window. Cash-flow prices discount scheduled coupons and principal with the row's ACT/365, 30/360, or ACT/ACT convention. Since the synthetic data has no issue date, the cash-flow schedule is anchored at the valuation date and uses a maturity date derived from the generated tenor. TreeSHAP explanations are for the LightGBM component and are weighted by the ensemble's LightGBM coefficient; the matrix-pricing component is shown separately.

## Invariants

- Low, point, and high spreads remain ordered.
- 80%, 90%, and 95% intervals are nested and contain the point spread.
- Price decreases as spread rises.
- Cash-flow point prices remain within the 90% price interval.
- Yield and price round trips are tested.
- Train/validation/calibration/test timestamps are strictly chronological.
- Conformal intervals are calibrated outside training data.
- A fixed seed reproduces generated data and valuation outputs.
- Regime labels for a date are independent of that date's observed test spreads.
- Stress outputs explicitly mark coverage guarantees as unavailable.

## Benchmarks

With the checked-in default configuration and seed 42, 275 observed out-of-time rows produced 48.44 bps MAE for matrix pricing, 50.84 bps for LightGBM, and 47.78 bps for the validation-tuned blend. Empirical 80%/90%/95% overall interval coverage was 80.4%/95.3%/99.3%. Group coverage varies on finite samples; for example, the 80% interval covered 67.6% of the 37 high-liquidity test observations. These results are synthetic-only and should not be read as market performance or as a claim of uniformly calibrated subgroup coverage. `make run` writes detailed model, interval, subgroup, review, stress, and explainability metrics to `outputs/metrics.json` and a summary to `outputs/report.html`.

## Scale and trade-offs

Inference runs in batches for the model; cash-flow valuations are generated row by row. Recalibration cost grows with the number of calibration rows, interval levels, and liquidity buckets. The pipeline uses a pooled calibration quantile when a bucket has too few samples for the finite-sample quantile rank.

## AI audit log

Tools used: GitHub Copilot, VS Code, Pylance, Python, pytest. One real bug caught during implementation was an environment mismatch where the workspace package installer and terminal interpreter did not initially share installed packages; LightGBM was then installed explicitly for the selected Python 3.11 interpreter.
