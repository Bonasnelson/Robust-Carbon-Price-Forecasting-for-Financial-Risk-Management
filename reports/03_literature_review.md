# 03 — Literature Review and Research Gap

**Workstream:** Agent 2, with Agent 3 for the normalization and NLP sections. **Date:** 2026-12-05.

**Verification codes** (the rule is: nothing is cited from memory alone):
- **P** — read in the primary source (arXiv full text or the proceedings page).
- **B** — bibliographic details checked against a bibliographic record (RePEc/EconPapers, NeurIPS/ICLR/PMLR listing, arXiv abstract page), abstract only.
- **A** — abstract-level finding from search results. Numbers must not be quoted until the full text is read.

---

## 1. Adaptive input normalization

### 1.1 EDAIN — September, Sanna Passino, Goldmann & Hinel (2024) [P]
*Extended Deep Adaptive Input Normalization for Preprocessing Time Series Data for Neural Networks.* AISTATS 2024, PMLR 238:1891–1899. arXiv:2310.14720 (v2, 29 Feb 2024). Code: github.com/marcusGH/edain_paper.

- **Problem:** irregular time-series inputs (skew, heavy tails, outliers, mixed scales) to neural networks; fixed preprocessing is suboptimal.
- **Method (verified equations, arXiv v2):** four sublayers applied in order, all learned end-to-end with the network:
  - **Outlier mitigation (Eq. 7–8):** x̆ = β ⊙ tanh((x − μ̂) ⊘ β) + μ̂, then h₁(x) = α ⊙ x̆ + (1 − α) ⊙ x, with α ∈ [0,1]ᵈ and β ≥ 1.
  - **Shift and scale (Eq. 9):** (x − m) ⊘ s.
  - **Yeo-Johnson power transform (Eq. 12–13):** per-feature λ.
  - **Two variants:**
    - *global-aware:* μ̂ is a running mean over the dataset (Eq. 26); the transform is order-preserving.
    - *local-aware (Eq. 14–16):* shift and scale are multiplied by the series' own mean and standard deviation, (x − m⊙μₓ) ⊘ (s⊙σₓ), like DAIN; not order-preserving.
  - **Training:** sublayer-specific learning-rate multipliers η₁…η₄ (Eq. 18), tuned by grid search.
  - **EDAIN-KL variant:** the same transform without α, fitted *before* the network by minimizing KL divergence to a standard normal (an unsupervised normalizing-flow fit).
- **Data and metrics:**
  - Synthetic data (BCE, accuracy).
  - American Express Default Prediction from Kaggle (BCE, Amex metric).
  - FI-2010 limit-order-book data, 3-class classification (Cohen's κ, macro-F1).
  - **All tasks are classification. The paper reports no RMSE or regression result.** The spec asks to "verify EDAIN's reported RMSE improvements", but no such numbers exist in the source.
- **Reported findings:**
  - **Amex:** global EDAIN BCE 0.2199 ± 0.0015 vs z-score 0.2213 ± 0.0017. The 95% intervals overlap.
  - **FI-2010:** local EDAIN κ 0.3836 ± 0.0185 vs BIN 0.3670 ± 0.0213 and DAIN 0.3588 ± 0.0169, with overlapping intervals. Global EDAIN (0.2820) is no better than z-score (0.2777) on FI-2010.
  - **Synthetic data:** the KDIT and CDF-inversion baselines match or beat EDAIN.
  - **Which variant wins depends on the dataset:** global on Amex and synthetic, local on LOB.
- **Limitations (from the paper and our reading):**
  - Only GRU networks were tested; no forecasting or regression task.
  - The global/local choice is made by hand.
  - Missing values are not handled.
  - Initial values of α, β, m, s and λ, and how the constraints are enforced, are **not stated**.
  - The learning-rate multipliers were tuned on single short runs.
  - In FI-2010, the tuning split overlaps fold 1's validation data.
- **Relevance:** this is the central method under test. The gains it reports are small and depend on the dataset. **H1 must therefore be tested against strong simple normalizers, not assumed.** We also have to make and document the missing implementation choices (decision log D-011).

### 1.2 DAIN — Passalis, Tefas, Kanniainen, Gabbouj & Iosifidis (2020) [B]
*Deep Adaptive Input Normalization for Time Series Forecasting.* IEEE TNNLS 31(9):3760–3765. arXiv:1902.07892. Code: github.com/passalis/dain.

- Adaptive shift, scale and gating learned from each series' own summary statistics. Tested on limit-order-book data (FI-2010) and load forecasting.
- No denormalization of outputs.
- **Relevance:** EDAIN's direct predecessor; an E6 comparison arm.

### 1.3 RevIN — Kim, Kim, Tae, Park, Choi & Choo (2022) [B]
*Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift.* ICLR 2022. Code: github.com/ts-kim/RevIN.

- Normalizes each input window by its own mean and standard deviation, applies a learnable affine map, and **denormalizes the output** with the same statistics. Model-agnostic and aimed at distribution shift.
- A 2026 preprint (arXiv:2603.11869) argues through ablations that some RevIN components are redundant [A].
- **Relevance:** the main alternative for non-stationarity; an E6 arm. Unlike EDAIN, it restores the input statistics to the output.

## 2. Carbon price forecasting

| Study | Setting | Method | Finding | Status |
|---|---|---|---|---|
| Ewald & Li (Univ. of Glasgow eprint 390894) | EU carbon price, **weekly**, 2020–2024 | Financial and commodity indicators, Google Trends, **FinBERT news sentiment**, PCA, deep learning vs traditional models | DL models give lower errors; notes that the literature on sentiment in carbon forecasting is limited | A |
| Liu et al. (2025), *Mathematics* 13(3):455 | **Interval-valued** EUA futures | Multi-task Transformer with news-sentiment intensity and a search index | Ablation: sentiment and search index improve accuracy | A |
| Transformer with self-decomposition (Cambridge repository 1810/393432; published in *Int. Review of Financial Analysis*) | EU ETS, daily | Decomposition-based Transformer | Reports MAPE 1.73% on price levels | A |
| Decomposition hybrids (e.g., VMD + CEEMDAN + LSTM, *Frontiers in Energy Research* 2022/23; secondary decomposition + Transformer, PLOS ONE/PMC12140658) | EU ETS | Signal decomposition, then neural networks | Report accuracy gains | A |
| Structural-break and wavelet hybrids (arXiv:2511.04988) | EU carbon | Bai-Perron / ICSS / PELT breaks + wavelets + LSTM/GRU | Argues structure-awareness helps | A |

**Critical note (Agent 4):** much of this literature reports MAPE on price *levels*. A random walk already scores very well on that metric for a persistent series. Many decomposition hybrids also decompose the *whole* series before splitting it into train and test, which leaks future information through the decomposition filters. The papers do not report results against a random walk with significance tests. So reported gains are **not** evidence that returns are predictable. Our design uses returns, MASE scaled by the random walk, and DM tests against the random walk to avoid both problems.

## 3. Carbon volatility and risk

| Study | Method | Finding | Status |
|---|---|---|---|
| Feng, Wei & Wang (CEEP-BIT working paper) | GARCH + extreme value theory dynamic VaR, spot and futures | GARCH-EVT VaR measures EU ETS risk effectively | A |
| EGARCH/GJR with structural breaks (*Int. J. Managerial Finance*, DOI 10.1108/IJMF-01-2019-0045) | Asymmetric GARCH, VaR evaluation | Ignoring breaks overstates persistence; including breaks improves forecasts | A |
| GARCH-MIDAS with geopolitical risk (*Review of Managerial Science*, DOI 10.1007/s11846-023-00722-0) | EUA futures volatility | Geopolitical-risk indices improve volatility forecasts | A |
| ARIMA-TX-GARCH (arXiv:2510.07568) | EUA futures | Student-t GARCH beats Gaussian GARCH (heavy tails) | A |

**Relevance:** GARCH-t with structural-break awareness is the **benchmark our risk model has to beat** for RQ5.

## 4. NLP for financial and climate text

- **FinBERT — Araci (2019)** [B], arXiv:1908.10063 (MSc thesis, University of Amsterdam). BERT further pretrained and fine-tuned for financial sentiment (positive/negative/neutral). Not the same model as Liu et al.'s IJCAI 2020 "FinBERT".
- **ClimateBERT — Webersinke, Kraus, Bingler & Leippold (2022)** [B], AAAI Fall Symposium; arXiv:2110.12010. DistilRoBERTa further pretrained on more than 2 million climate paragraphs (the figures changed between arXiv versions). Fine-tuned heads for climate detection and sentiment are on Hugging Face (`climatebert/*`).
- **Gap:** both are trained for *sentiment* or *topic*, not for the *price direction* of a policy event. For example, a stricter cap is "negative" in tone but bullish for EUAs. So generic sentiment may be uninformative or even have the wrong sign. We therefore also test **relevance-weighted contextual embeddings and policy-event categories**, and include a **shuffled-news placebo** (H3).

## 5. Probabilistic forecasting and evaluation

- **Adaptive Conformal Inference — Gibbs & Candès (2021)** [B], NeurIPS 34; arXiv:2106.00170. Online update α_{t+1} = α_t + γ(α − err_t). Guarantees long-run coverage under any distribution shift. **Relevance:** calibrates our quantile forecasts under regime change (RQ5).
- **Harvey, Leybourne & Newbold (1997)** [B], *Int. J. Forecasting* 13(2):281–291, DOI 10.1016/S0169-2070(96)00719-4. A small-sample correction to the Diebold-Mariano test; we use it for all pairwise comparisons.
- **Diebold & Mariano (1995)**, *J. Business & Economic Statistics*: the original DM test. Bibliographic details still to be checked [to verify].
- **Kupiec (1995)** [B], *J. Derivatives* 3:73–84: the proportion-of-failures VaR test. **Christoffersen (1998)** [B], *Int. Economic Review* 39:841–862: tests of independence and conditional coverage.
- **Acerbi & Székely (2014)**, an expected-shortfall backtest [to verify before use].

## 6. Research gap (defined from the review above)

1. **EDAIN has never been evaluated on a regression or forecasting task, or on carbon markets.** Its evidence comes from three classification datasets, the gains over z-score are small and depend on the dataset, and the global and local variants trade places.
2. **News-augmented carbon models are evaluated mostly on price levels with MAPE, without random-walk baselines or significance tests.** None runs a placebo (shuffled news) to separate real information from added model capacity.
3. **Few carbon forecasting papers evaluate the downstream risk product** (calibrated quantiles, backtested VaR and ES) together with point accuracy, under regime shift.

**This project's contribution, stated as a testable claim:**

> A controlled, leakage-audited comparison — on EUA returns with walk-forward validation across the 2018–2022 regime shifts — of (i) EDAIN versus simpler and reversible normalizers, (ii) recurrent versus strong statistical and GBM baselines, and (iii) news versus placebo news, judged by point accuracy and by the calibration and backtest performance of the resulting VaR/ES.

A negative answer to any part is still a contribution.

## 7. Revised hypotheses (supersedes charter §3 where they differ)

- **H1:** EDAIN reduces the h-step loss on returns compared with train-fitted z-score. It is also tested separately against RevIN and DAIN, with Holm correction across the comparisons.
- **H2:** The best neural model beats the random walk *and* LightGBM (DM-HLN, α = 0.05).
- **H3:** Models with real news beat (a) the same model without news and (b) the same model with shuffled news.
- **H4:** Gated or cross-attention fusion beats concatenation, *conditional on H3 holding*. If H3 fails, H4 is reported as untestable.
- **H5:** Quantile models with ACI calibration pass Kupiec and Christoffersen tests at 95% and 99%, and have lower pinball loss than GARCH-t and historical simulation.

## Sources

Sources consulted on 2026-12-05:

- **Normalization:**
  - [arXiv 2310.14720 (EDAIN)](https://arxiv.org/html/2310.14720v2)
  - [PMLR v238 (EDAIN)](https://proceedings.mlr.press/v238/september24a.html)
  - [arXiv 1902.07892 (DAIN)](https://arxiv.org/abs/1902.07892v1)
  - [ICLR 2022 RevIN poster](https://iclr.cc/virtual/2022/poster/6034)
  - [RevIN code](https://github.com/ts-kim/RevIN)
  - [arXiv 2603.11869 (RevIN ablation)](https://arxiv.org/html/2603.11869v1)
- **Carbon forecasting:**
  - [Glasgow eprint 390894](https://eprints.gla.ac.uk/390894/)
  - [MDPI Mathematics 13(3):455](https://www.mdpi.com/2227-7390/13/3/455)
  - [Cambridge repository 1810/393432](https://www.repository.cam.ac.uk/handle/1810/393432)
  - [Frontiers in Energy Research (2022)](https://www.frontiersin.org/journals/energy-research/articles/10.3389/fenrg.2022.991570/epub)
  - [PMC12140658](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12140658/)
  - [arXiv 2511.04988](https://arxiv.org/html/2511.04988v1)
- **Carbon volatility and risk:**
  - [CEEP-BIT working paper](https://ceep.bit.edu.cn/english/docs/2018-10/d81b04115b164971a109fdb1b8d8c178.pdf)
  - [IJMF-01-2019-0045](https://emerald.com/insight/content/doi/10.1108/IJMF-01-2019-0045/full/html)
  - [s11846-023-00722-0](https://link.springer.com/10.1007/s11846-023-00722-0)
  - [arXiv 2510.07568](https://arxiv.org/pdf/2510.07568)
- **NLP:**
  - [arXiv 1908.10063 (FinBERT)](https://arxiv.org/abs/1908.10063v1)
  - [arXiv 2110.12010 (ClimateBERT)](https://arxiv.org/abs/2110.12010v1)
- **Evaluation:**
  - [NeurIPS 2021 ACI](https://proceedings.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html)
  - [RePEc HLN 1997](https://ideas.repec.org/a/eee/intfor/v13y1997i2p281-291.html)
  - [MathWorks VaR backtesting overview (Kupiec, Christoffersen)](https://www.mathworks.com/help/risk/overview-of-var-backtesting.html)
