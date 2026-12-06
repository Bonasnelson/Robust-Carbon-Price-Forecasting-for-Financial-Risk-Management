# 01 — Project Charter

**Project:** Robust Carbon Price Forecasting for Financial Risk Management
**Course:** COMP5116F (Carleton University)
**Charter date:** 2026-12-05
**Status:** Phase 1 (Discovery & Planning) — complete when this charter and `decision_log.md` are committed.

> **How the five agents were run:** The five "agents" are five separate workstreams with their own roles, done one after another by a single AI assistant (Claude) working with the student. They did **not** run independently or in parallel. Each deliverable is labeled with the workstream that owns it.

---

## 1. Problem statement

Carbon allowance prices, especially EU Allowances (EUAs) under the EU ETS, change their statistical behavior over time. Policy reforms, energy-market shocks and macro events shift both the level and the volatility of prices. A model trained on one period and normalized with fixed statistics may therefore miss later periods. Firms with compliance obligations and traders holding carbon need forecasts they can trust in risk terms: well-calibrated distributions of future price moves, not only point estimates.

This project tests empirically, against strong baselines, whether three things improve carbon price forecasts and the risk estimates built on them:

- **(a) adaptive input normalization (EDAIN);**
- **(b) recurrent neural architectures;**
- **(c) climate-policy news processed with pretrained transformers and fused with market data.**

The project is **set up to test these claims, not to confirm them.** Negative results are kept and reported.

## 2. Scope

| In scope | Out of scope (for this course project) |
|---|---|
| EU ETS EUA daily prices (primary market) | Full empirical work on UK ETS, CCA, RGGI. These appear only in the market report |
| Horizons h = 1 and h = 5 trading days (h = 20 if time allows) | Intraday or high-frequency forecasting |
| Free public data (prices, energy drivers, macro, news) | Paid terminals (Bloomberg, Refinitiv, ICE) |
| Frozen pretrained text encoders | Fine-tuning large language models (the hardware is a 4 GB GTX 1650) |
| Point, directional and quantile forecasts; VaR and ES backtests | Trading strategy P&L optimization |

## 3. Research questions and hypotheses

| ID | Research question | Null hypothesis tested |
|---|---|---|
| RQ1 | Does EDAIN improve out-of-sample accuracy and robustness over standard, rolling, RevIN and DAIN normalization, especially across regime shifts? | H1₀: Forecast loss is equal for EDAIN and the best alternative normalization (DM test, h = 1, 5). |
| RQ2 | Do GRU or LSTM models beat strong non-neural baselines (random walk, ARIMA, GARCH, HAR-ridge, LightGBM) and each other? | H2₀: The neural model has equal predictive accuracy to the best statistical or GBM baseline. |
| RQ3 | Does climate-policy news add information beyond market variables? | H3₀: Adding news features does not reduce loss, and real news does no better than shuffled-news and lagged-news placebos. |
| RQ4 | Which fusion mechanism (late, concatenation, gated, cross-attention) uses text best, if text helps at all? | H4₀: All fusion methods have equal loss. |
| RQ5 | Are quantile and conformal forecasts calibrated, and do they give better VaR and ES estimates than historical simulation and GARCH-t? | H5₀: VaR exceptions are consistent with nominal coverage for the benchmarks too, and the proposed model has no advantage under Kupiec, Christoffersen or ES backtests. |

**Prior expectation, stated before seeing any results:** daily carbon returns are close to unpredictable in the mean. Beating the random walk on point RMSE at h = 1 would be unusual. The most likely place to find real value is volatility and tail calibration (RQ5), and possibly direction or volatility around policy events (RQ3). The project will report whatever the evidence shows.

## 4. Responsibility matrix (RACI)

R = Responsible, A = Accountable, C = Consulted, I = Informed.

| Deliverable | A1 Director | A2 Markets/Data/Stats | A3 ML/NLP | A4 Validation/Risk | A5 Engineering/QA |
|---|---|---|---|---|---|
| Charter, roadmap, decision log | **R/A** | C | C | C | C |
| Market selection, literature review | A | **R** | C | I | I |
| Data pipeline, data dictionary, EDA | I | **R/A** | I | C | C |
| Statistical baselines | I | **R** | I | A | C |
| EDAIN and normalization comparison | C | I | **R/A** | C | C |
| Neural models, NLP pipeline, fusion | C | I | **R/A** | C | C |
| Experiment plan and validation protocol | C | C | C | **R/A** | C |
| Code, automation, tests | I | C | C | C | **R/A** |
| Final evaluation, statistics, risk backtests | C | I | I | **R/A** | C |
| Independent scientific review | I | C | C | **R/A** | I |
| Final report and presentation | **R/A** | C | C | C | C |

## 5. Roadmap and milestones (about 3 weeks)

| # | Milestone | Phases | Gate (exit criterion) |
|---|---|---|---|
| M1 | Environment and planning | 1 | venv with CUDA torch works; charter and decision log committed |
| M2 | Research and data | 2–3 | Literature table with verified sources; cleaned, aligned, hashed datasets; EDA report; baseline scores on development folds |
| M3 | Architecture and implementation | 4–6 | Architecture report; EDAIN and models pass unit, integration and leakage tests |
| M4 | Development experiments | 7 | Full matrix run on walk-forward development folds; configs frozen in `FROZEN.lock` |
| M5 | Final test and risk | 8 | Single test-period run; DM, Holm, VaR and ES backtests; independent review |
| M6 | QA, report and presentation | 9–10 | All tests pass; every number in the report traces to a run log |

**Dependencies:** M3 implementation starts only after the market, target and data are fixed in M2. M5 starts only after the M4 freeze. The report (M6) is written only from M5 artifacts.

## 6. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| A free, long EUA futures history is hard to obtain | Medium | High | Try several sources (Ember, investing.com export, ETF proxies); document the source; robustness check on a second series |
| News coverage is thin early in the sample | High | Medium | Run the multimodal experiments on the period with coverage; use an explicit "no-news" mask; report the sample sizes |
| No model beats the random walk | High | Medium (scientific) | Report it honestly; shift weight to calibration and risk evaluation; this is still a valid finding |
| Leakage from future news or full-sample scaling | Medium | High | Timestamp cutoff rule; normalizers fitted only on training indices; dedicated leakage tests |
| Overfitting from heavy tuning on a small sample | High | High | Small models, nested temporal selection, a bounded tuning budget, 5 seeds, test set used once |
| Windows file locks or the GPU limit tooling | Medium | Low | Already seen while installing the venv; work around it; keep models small |

## 7. Working principles

1. Research before coding; no model code before the M2 gate.
2. No hyperparameter or architecture decision uses test-period data.
3. Every methodological decision gets a dated entry in `decision_log.md`.
4. All experiment outputs are only ever appended, never overwritten; failed and negative runs are kept.
5. Citations are included only after checking them against the actual source.
