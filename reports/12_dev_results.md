# 12 — Development results: price-only neural arms (E1–E4, E6)

**Workstreams:** Agent 4 (validation) with Agent 3 (models). **Date:** 2026-12-06.

**Status:** development-stage evidence (2019–2022 walk-forward folds). It is **not** a final result. The confirmatory test is the frozen 2023–2026 test set, opened once in Phase 8.

**Sources:** all numbers come from [12_dev_results_tables.md](12_dev_results_tables.md), which `src/evaluation/dev_compare.py` generates from the run logs (`E1_E4_E6_tuned`, `E1_E4_E6`, `E0q`).

**What was run:**
- 10 arms × 2 samples × 2 horizons × 4 folds × 5 fresh seeds (10–14), in two configurations:
  - **tuned**: the D-029 backbone and the D-031 multipliers;
  - **default**: L = 20, H = 32, dropout 0.2, lr 1e-3, with the paper and reference multipliers.
- 1,600 fits, about 75 minutes on the GPU. No fit diverged.
- The unit of comparison is the 5-seed ensemble, following the plan in 08 §6.

## Headline findings

1. **No neural arm beats the econometric benchmark.**
   - In every sample × horizon cell, the best neural arm shows **no evidence of a difference** from GARCH-t or LightGBM-quantile (F2: all Holm p ≥ 0.06).
   - Its point estimate is *worse* than GARCH-t in 3 of 4 cells:
     - S-long, h = 1: +0.8%.
     - S-full, h = 1: +2.5%. This has raw p = 0.010 and a bootstrap CI that excludes 0, so it is close to significantly worse.
     - S-full, h = 5: +0.4%.
   - The exception is S-long, h = 5 (−0.5%, CI −3.5% to +2.1%).
   - Seed-paired win rates against GARCH-t are between 0.0 and 0.2.
   - The only significant win is over the naive **RW-normal** at S-long, h = 1 (−1.8%, Holm p = 0.005).
   - This repeats the D-030 observation, now with fresh seeds and the tuned normalizers.
2. **RQ1, EDAIN: the effect depends on the sample.**
   - **S-long** (training from 2014):
     - EDAIN-best beats only RevIN: −3.2% at h = 1 and −8.1% at h = 5.
     - Against standard, rolling and DAIN scaling there is no evidence of a difference. EDAIN vs standard is −1.5% at both horizons, Holm p = 0.088 and 1.0. The seed win rate is 0.96 at h = 1, which is suggestive but not significant.
   - **S-full** (training from 2017-11, with TTF):
     - EDAIN-best significantly beats standard, rolling, RevIN and DAIN at h = 1 (−2.8% to −5.6%).
     - At h = 5 it beats standard (−15%), rolling and RevIN. Against DAIN (−2.6%) there is no evidence.
   - **Interpretation, a hypothesis and not a tested claim:** EDAIN helps most when the baseline is fragile, not when it is competitive.
     - The S-full training windows are short. The 2019 fold trains on about 13 months.
     - The standard-scaled GRU breaks down on them: pinball 15.40 at h = 5, against 13.08 on S-long; R²_oos is −40%.
     - EDAIN's outlier and adaptive-shift sublayers recover most of that loss. Where the standard GRU has enough history (S-long), EDAIN's edge shrinks to noise level.
   - **Confound:** S-full also adds the TTF features, so the "short history" and "extra features" explanations are not separated.
3. **RQ2, architecture: no consistent GRU/LSTM difference.**
   - This comparison is exploratory and was not pre-registered. Only 1 of 12 comparisons is significant: EDAIN-local LSTM beats GRU at S-full, h = 1, by −1.3%.
   - EDAIN-global LSTM ranks first in 2 of 4 cells, but every margin is within about 1 seed SD.
4. **RevIN is the worst normalizer everywhere,** and it is under-dispersed (90% interval coverage 0.80–0.84).
   - Mechanism: RevIN removes each window's own mean and scale, and adds back the window scale at the output. With returns that are close to zero-mean and heavy-tailed, the window SD is a noisy scale estimate. The quantile spread inherits that noise.
5. **Tuning barely matters.**
   - The tuned configuration beat the default in **23 of 40** arm × cell comparisons, which is close to a coin flip.
   - Example: on S-long at h = 5, EDAIN-global GRU reached 12.825 in the selection stage, 12.886 tuned with fresh seeds, and 12.770 with the default config.
   - The selection-stage gains are mostly winner's curse, as 11_selection_backbone.md already warned at h = 1.
   - The pre-registered tuned configuration stays primary (08 §5.3), and the default results are kept as the sensitivity view.
6. **Risk calibration is acceptable for all arms except RevIN.**
   - The 1% VaR exception rates are 0.8–1.8%, and Christoffersen conditional-coverage p is above 0.1, except RevIN at S-full, h = 1 (p = 0.014).
   - 90% central coverage at h = 5 is 0.86–0.90, slightly too narrow.

## Ranking by pooled pinball (×1e3, tuned, 5-seed ensemble)

| Cell | Best neural (arm, pinball) | Standard GRU | GARCH-t | LightGBM-q | RW-normal |
|---|---|---|---|---|---|
| S-long, h = 1 | E4 EDAIN-g LSTM, 5.624 | 5.694 | **5.581** | 5.585 | 5.726 |
| S-long, h = 5 | E3 EDAIN-g GRU, 12.886 | 13.084 | 12.957 | **12.861** | 12.974 |
| S-full, h = 1 | E4 EDAIN-g LSTM, 5.719 | 5.987 | **5.580** | 5.685 | 5.746 |
| S-full, h = 5 | E6 EDAIN-raw GRU, 13.089 | 15.396 | 13.031 | 13.088 | **13.028** |

## Consequences for the rest of the project

- **Arms frozen for the test set (D-033):**
  - all 10 price-only arms in the tuned configuration;
  - the E0 and E0q baselines;
  - the text arms after their own selection.
- **The pre-registered "best neural" per cell** is the arm in the table above. The F1 and F2 test-set comparisons will use these arms. They are fixed now, before the test set is opened.
- **News arms (E5, E7–E9, E11):** they run on S-full. Their reference is E4 EDAIN-g LSTM at h = 1 and E6 EDAIN-raw GRU at h = 5, with the same backbone. The question for RQ3 is whether text closes the gap to GARCH-t, not whether it beats a broken baseline.
- **Wording for the final report:** "EDAIN improves robustness of a small recurrent model on short, non-stationary training windows; it does not make the model competitive with GARCH-t on this market at h ∈ {1, 5} in development." This wording is only replaced if the test set says otherwise.
