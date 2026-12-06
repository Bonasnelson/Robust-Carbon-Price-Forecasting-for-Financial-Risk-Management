# 06 — Statistical and Feature Baselines (E0)

**Workstream:** Agent 2 (implementation), with an independent review by Agent 4. **Date:** 2026-12-06.

**Reproduce:**
```
python -m src.training.run_baselines
python -m src.evaluation.report_tables
```
All numbers come from [06_baselines_tables.md](06_baselines_tables.md), which is generated from `experiments/runs/E0/*`.

**Development period only.** The 2023+ test period was not used.

## Setup

- **Folds:** walk-forward with expanding windows. The test years are 2019, 2020, 2021 and 2022; the model is refit before each one, and the last h training origins are purged.
- **Samples:**
  - S-long trains from 2014-01-01 without TTF.
  - S-full trains from 2017-11-01 with TTF.
  - Both are scored on the *same* 849 (h = 1) or 833 (h = 5) test origins. That is why the random walk scores identically in both.
- **Models:**

  | Model | Specification |
  |---|---|
  | Random walk | Zero return |
  | Historical mean | Mean training return |
  | AR(p) | p ≤ 10 chosen by AIC, iterated to h |
  | SES | ETS(A,N,N) on the log price |
  | AR(1)-GARCH(1,1)-t | Mean forecast |
  | Ridge | Engineered features, α chosen by purged time-series CV *inside* the training window |
  | LightGBM | Huber loss, small trees, early stopping on a purged inner validation split |

## Results (pooled 2019–2022)

| | best R²_oos vs random walk | best model | any significant improvement after Holm? |
|---|---|---|---|
| S-long, h = 1 | +1.2% | LightGBM | No (smallest adjusted p ≥ 0.5) |
| S-long, h = 5 | +1.1% | Ridge | No |
| S-full, h = 1 | +0.2% | LightGBM | No |
| S-full, h = 5 | +0.01% | SES | No. Unadjusted DM p = 0.043, but the RMSE is identical to 4 decimal places |

- **No baseline beats the random walk significantly in squared or absolute loss, at either horizon.**
- On S-full, the feature models (ridge, LightGBM) and AR do *worse* than the random walk at h = 5. **Ridge at h = 1 is significantly worse before adjustment** (DM = +2.04, p = 0.042).
- Directional accuracy (0.53 at h = 1, 0.56 at h = 5) **equals the share of up-moves** in the test years (0.529 and 0.562). These models have no directional skill; they only pick up the 2019–2022 upward drift.
- The negative lag-1 autocorrelation found in the EDA (−0.063) gives AR only +0.1% R²_oos on S-long. **It is too weak and too unstable to exploit.** On S-full, the AR model selected on the shorter sample overfits (R²_oos −2.8%).

## Interpretation (Agent 4 review)

1. **The bar for the neural models is "match the random walk", not "beat ARIMA".** This is what weak-form efficiency predicts for a liquid, traded allowance. It also agrees with the EDA: mean dependence is tiny, while volatility dependence is strong.
2. **Model capacity is a risk on short samples.** S-full has about 400–1,200 training origins per fold, and the flexible linear and tree models already lose to the random walk there. GRU/LSTM with EDAIN have far more parameters, so heavy regularization, small models and early stopping are mandatory. Any neural gain must be shown against the random walk *and* LightGBM, with Holm correction.
3. **Point accuracy will not be where this project's contribution lies,** unless the news shows something the market variables do not. The plan's fallback (charter §3) therefore becomes the main line:
   - **(a) probabilistic and volatility forecasts,** where the EDA shows strong predictable structure (ARCH-LM p ≈ 10⁻¹¹);
   - **(b) whether EDAIN and news help *those* forecasts and their stability across regimes.**
   - Point forecasts are still evaluated in full, as the spec requires.
4. **What this implies for Phase 4 (architecture):**
   - Every neural model gets a **quantile or distributional head**: pinball loss over τ ∈ {0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99}.
   - The **GARCH-t volatility forecast is the probabilistic benchmark**; its sigma is already saved in the E0 prediction files.
   - The evaluation metrics shift weight to pinball loss, CRPS, interval coverage and VaR backtests (RQ5).

## Fold-level behavior

The RMSE in each fold follows the volatility regime: 2020 (COVID) and 2022 (energy crisis) are the hard years. No model's ranking is stable across folds; the best model changes from year to year. **This is the instability that adaptive normalization claims to address.** RQ1 will test it with the per-fold breakdown, not only the pooled number.
