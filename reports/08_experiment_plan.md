# 08 — Experiment Plan, Validation Protocol and Evaluation Framework

**Workstream:** Agent 4, with Agents 3 and 5. **Date:** 2026-12-06.

**Status:** this plan is the pre-registration for Phases 6–8. Any change after this commit needs a dated decision-log entry giving the reason, and it is allowed **only before the test period is opened**.

## 1. Data partitions

| Partition | Dates | Use | Enforced by |
|---|---|---|---|
| Development | sample start → 2022-12-31 | All training, tuning, model selection and ablations | `protocol.assert_dev_only` on every train and eval index (raises `ProtocolError`) |
| Development folds | test years 2019, 2020, 2021, 2022; expanding window; refit yearly; h-row purge | The selection metric is the pooled score over the 4 folds | `splits.walk_forward` (tested) |
| Inner validation | last 15% of each fold's training window, after an h-row purge | Early stopping only | `splits.train_val_split` (tested) |
| **Final test** | **2023-01-01 → 2026-12-04**; test years 2023–2026; refit yearly with **frozen** configs | Opened **once**, after the freeze | `protocol.verify_frozen()` must pass. `FROZEN.lock` holds the SHA-256 of every file in `configs/experiments/final/` |

**Refitting during the test period.** The model is refit at the start of each test year on all data before that year, using the frozen hyperparameters. That mirrors how a risk desk would deploy the model. Nothing is re-tuned.

**Same information for every model.** All models, E0 baselines included, are scored on the *same* origins:
- the same masks (`y_h{h}_valid`);
- the same fold boundaries;
- the same feature cut-off (the as-of rule, D-014).

Text arms are compared with no-text arms on identical S-full dates (D-013).

## 2. Horizons and targets
- **Targets:** y^(h) = log P_{t+h} − log P_t for h = 1 (next auction) and h = 5 (about one week), in auction days (D-004, D-010).
- **h = 20 is dropped.** With about 210 auctions a year, a 4-year test set holds only about 40 non-overlapping 20-step windows. That is too few for meaningful DM or VaR tests (decision D-024).

## 3. Experiment matrix (from 07_architecture.md §10)

| Exp | Question | Normalization | Encoder | Text | Samples |
|---|---|---|---|---|---|
| E0 / E0q | Baselines | — | RW, mean, AR, SES, GARCH-t, ridge, LightGBM; RW-normal, HS, GARCH-t, LightGBM-quantile | — | S-long, S-full |
| E1 / E2 | Neural baseline | standard | GRU / LSTM | — | S-long, S-full |
| E3 / E4 | RQ1 EDAIN | EDAIN-global and local | GRU / LSTM | — | S-long, S-full |
| E6a–d | RQ1 alternatives | rolling / RevIN / DAIN / EDAIN on raw input | best encoder | — | S-long, S-full |
| E5 | RQ3 text | best normalization | best encoder | concat | S-full |
| E7a–c | RQ4 fusion | best normalization | best encoder | late / gated / cross-attention | S-full |
| E8a–b | RQ3 placebo | as the best text model | | shuffled / lagged-60 news | S-full |
| E9 | text alone | — | — | text-only | S-full |
| E11 | text without EDAIN | standard | best encoder | best fusion | S-full |
| E10 | RQ2 (optional) | best | TCN | — | S-long |

**Which effect each experiment isolates:**

| Effect | Comparison |
|---|---|
| Normalization | E3 vs E1, E4 vs E2, E3/E4 vs E6 (same encoder and tuning budget) |
| Encoder | E1 vs E2, E3 vs E4, best neural vs E0 |
| Text | E5/E7-best vs the same model without text, and vs E8 placebos |
| Fusion | E7a–c vs E5 |
| Hyperparameter tuning | Default-config vs tuned-config results are both logged (§5) |

## 4. Metrics (computed by `src/evaluation/`)

| Family | Metrics | Primary? |
|---|---|---|
| **Probabilistic** | Mean pinball loss over the 7 quantiles; CRPS_q (quantile approximation); hit rate for each τ; coverage and width of the 50/90/98% intervals | **Pinball loss is the primary selection and comparison metric** (D-018, D-020) |
| Point (median) | RMSE, MAE, MASE (random-walk scaled), R²_oos vs the random walk; sMAPE on price levels | Secondary. Reported for every model |
| Directional | Directional accuracy, up-precision and up-recall, compared with the **up-move base rate** | Secondary. Accuracy is only meaningful above the base rate |
| Risk | 1-day and 5-day VaR at 95% and 99% for a long EUA position (VaR = −q_a); Kupiec POF; Christoffersen independence and conditional coverage; average expected shortfall vs realized tail loss (§7) | RQ5 |
| Robustness | All of the above in the calm and stressed sub-periods (D-017), per fold or year, and on the CO2.L series during the test period | Reported for the final models |
| Cost | Training wall time per fit, inference time per 1,000 origins, parameter count | Reported |

**Raw vs ACI-calibrated quantiles (D-023).** On the development folds, ACI (γ = 0.005, W = 250) brought 90%-interval coverage close to nominal (for example GARCH-t at h = 1: 0.920 → 0.898). But it **increased** pinball loss for every baseline, at both horizons, and at h = 5 it moved the VaR rates away from nominal. So:
- the **raw quantiles are the primary output** of every model;
- ACI is reported as a secondary calibration analysis;
- γ is not tuned on the test period.

## 5. Hyperparameter policy (fixed budget, development folds only)

1. **Shared backbone grid.** Tuned once per horizon on **E1 (standard-GRU), S-long**:
   - window L ∈ {10, 20, 40}, hidden size H ∈ {16, 32, 64}, dropout ∈ {0.1, 0.3}, learning rate ∈ {1e-3, 3e-4}. That is 36 configurations × 2 seeds.
   - Selection is by pooled development-fold pinball loss.
   - The winning backbone is then **used by every neural arm**, which removes tuning budget as a confounder.
2. **Component-specific mini-grids,** each at most 4 configurations × 2 seeds:
   - EDAIN learning-rate multipliers: the paper's tuned defaults, all ×10, all ×0.1, and all equal to 1;
   - DAIN multipliers: the reference-code defaults and all equal to 1;
   - fusion: text window k ∈ {5, 10}.
3. **Evaluation:** after selection, each chosen configuration is re-run with **5 fresh seeds (10–14)**, so the selection seeds are not reused. These are the reported development results.
4. **Two tuning views.** Both the "default backbone" (L = 20, H = 32, dropout 0.2, lr 1e-3) and the "tuned backbone" results are logged. This separates the gain from tuning from the gain from the architecture, as the spec requires.
5. **Hard limit.** No grid is extended after its results are seen, unless a decision-log entry explains why.

## 6. Statistical comparison procedure

- **Unit of comparison:** the 5-seed ensemble's forecasts (quantiles averaged across seeds, then sorted).
  - Seed variability is reported separately as mean ± SD of each metric across the single-seed runs.
  - Each comparison also gets a seed-paired win rate: the share of seed pairs where A beats B.
- **Tests:**
  - **DM-HLN** on per-origin loss differentials (pinball for the primary comparisons; squared and absolute error for points), with HAC lag h − 1.
  - **Moving-block bootstrap 95% CIs** (block length 10) for the mean loss difference.
  - **Holm correction within each family of pre-specified comparisons:**

  | Family | Comparisons |
  |---|---|
  | F1 (RQ1) | EDAIN-best vs standard, rolling, RevIN, DAIN; ×2 horizons |
  | F2 (RQ2) | best neural vs RW-normal, GARCH-t, LightGBM-quantile; ×2 horizons |
  | F3 (RQ3) | best text model vs the same model without text, shuffled placebo, lagged placebo; ×2 horizons |
  | F4 (RQ4) | each of late, gated and cross-attention vs concat; ×2 horizons |
  | F5 (RQ5) | VaR backtests (Kupiec and Christoffersen) per model, level and horizon. Reported as pass/fail at 5%, without a winner claim |

- **When to claim a significant improvement:** only when (i) the Holm-adjusted DM p < 0.05, **and** (ii) the bootstrap CI excludes 0. Anything else is "no evidence of a difference", including a raw p < 0.05.
- **Serial dependence:** at h = 5, consecutive origins overlap. The HAC lag h − 1 and the block bootstrap handle this. VaR backtests at h = 5 use **non-overlapping origins only** (every 5th origin), because Kupiec and Christoffersen assume independent trials.
- **Economic significance:** next to each p-value, the loss difference is reported as a % of the benchmark's loss. A significant gain smaller than 1% of the pinball loss is reported as negligible.

## 7. Financial-risk evaluation (RQ5)
- **Position:** a long holding of 1 EUA (for example, a compliance buyer pre-hedging). Its P&L over h auctions is P_t(e^{y} − 1). We work in log-return space, and VaR_a = −q̂_a.
- **Expected shortfall:** ES_a is estimated as the mean of the quantiles below a, which uses the 0.01 and 0.05 levels. With only 7 levels, ES at 99% rests on a single quantile, so ES at 1% is reported only descriptively. **The Acerbi-Székely test is not used,** because it needs a full predictive distribution and we have 7 quantiles (D-025).
- **Benchmarks:** historical simulation (250 days), GARCH-t, and LightGBM-quantile.
- **Carbon-cost scenario.** For a hypothetical buyer of 100,000 EUAs per year, translate the 95% and 99% 5-day VaR into € at risk, and compare it with the realized worst 5-day loss in each test year. This is illustrative only, not a claim about trading P&L.

## 8. Execution order and compute budget

1. Phase 6:
   - implement the models, text pipeline and fusion;
   - run a **smoke test** of every config on one fold with 1 seed;
   - measure the time per fit.
2. Phase 7:
   - backbone grid (E1): about 36 × 2 × 4 folds × 2 horizons ≈ 576 fits;
   - mini-grids for E3, E4, E6 and E7;
   - 5-seed evaluation runs;
   - write `configs/experiments/final/*.yaml`;
   - `python -m src.training.protocol freeze`, then commit the lock.
3. Phase 8: `verify_frozen()`, then the single test-period run, statistics, risk evaluation and independent review.

If the measured time per fit makes the grid infeasible (more than about 8 hours in total), the backbone grid is cut to **L ∈ {20, 40} × H ∈ {16, 32}** before any results are seen. That cut is logged.

## 9. Probabilistic baseline results (development folds, E0q)

These come from `experiments/E0q_summary.json` (raw quantiles, pooled 2019–2022):

| Sample, h | RW-normal | Hist. sim. | GARCH-t | LightGBM-q | 90% coverage (GARCH-t) |
|---|---|---|---|---|---|
| S-long, 1 | 5.726e-3 | 5.742e-3 | **5.581e-3** | 5.585e-3 | 0.906 |
| S-full, 1 | 5.746e-3 | 5.747e-3 | **5.580e-3** | 5.685e-3 | 0.920 |
| S-long, 5 | 12.974e-3 | 13.373e-3 | 12.957e-3 | **12.861e-3** | 0.899 |
| S-full, 5 | **13.028e-3** | 13.382e-3 | 13.031e-3 | 13.088e-3 | 0.910 |

**The bar for the neural models:**
- **h = 1:** beat GARCH-t's pinball loss of about 5.58e-3. That is roughly 2.6% better than a constant-volatility normal model.
- **h = 5:** at least match RW-normal and GARCH-t, which are nearly tied.

No formal tests among the baselines are pre-registered; these numbers serve as reference points.
