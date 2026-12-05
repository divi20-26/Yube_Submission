# Submission

**Candidate Full Name:** Divita Dubey  
**College & Roll Number:** VIT Vellore | 23BAI0204
**Problem:** Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration  
**Repository:** https://github.com/divi20-26/Yube_Submission
**Live Demo:** https://yubi-challenge-problem2.vercel.app/
**Frozen Commit SHA:** 8204abf7fb684f8d91d461f9fe47256a9ac492e2

## Problem

We estimate the spread of bonds that rarely trade, then convert spread to price. The dataset is synthetic and designed to resemble missing, stale, noisy, and regime-shifted market observations. No real-market performance claim is made.

## Approach

1. Generate and validate bond attributes and observable-liquid spread observations.
2. Split chronologically into train, calibration, and test periods.
3. Predict spread with matrix pricing and LightGBM point/quantile models.
4. Calibrate residual uncertainty with Mondrian CQR by liquidity bucket.
5. Convert low/high spread to price, assigning OK, WIDE, or REFER_TO_HUMAN flags.

Trade-offs: spread is modeled because it is stable relative to price; CQR avoids distributional assumptions; Mondrian improves liquidity-tier conditional coverage.

## Architecture

CQR conformity scores are `max(q_lo-s, s-q_hi)`. Each bucket gets an empirical quantile `Q`, and the interval becomes `[q_lo-Q, q_hi+Q]`. Price decreases with spread, so `[P(s_hi), P(s_lo)]` is returned. Cash flows use configurable day-count conventions and exact schedules.

## Invariants

- Low, point, and high spreads remain ordered.
- Price decreases as spread rises.
- Yield and price round trips are tested.
- Train/calibration/test timestamps are strictly chronological.
- Conformal intervals are calibrated outside training data.
- A fixed seed reproduces generated data and valuation outputs.

## Benchmarks

Environment and final benchmark values are emitted by `make run` in `outputs/report.html`. Synthetic observed trades are used for evaluation; illiquid or missing observations are excluded from spread coverage calculations.

## Scale and trade-offs

The 10x path is batch inference over feature matrices, reusable cash-flow schedules, and cached conformal quantiles. Recalibration cost grows with the number of calibration rows and bucket count. Small liquidity buckets require rolling or pooled fallback to avoid unstable quantiles.

## AI audit log

Tools used: GitHub Copilot, VS Code, Pylance, Python, pytest. One real bug caught during implementation was an environment mismatch where the workspace package installer and terminal interpreter did not initially share installed packages; LightGBM was then installed explicitly for the selected Python 3.11 interpreter.
