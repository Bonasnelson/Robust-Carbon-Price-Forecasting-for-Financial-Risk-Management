# 07 — Architecture and Mathematical Design

**Workstream:** Agent 3, reviewed by Agents 1 and 4. **Date:** 2026-12-06.

**Status:** the design is frozen for Phase 6 implementation.
- Normalization layers: implemented and tested (`src/normalization/layers.py`, 21 tests).
- Models, NLP and fusion: specified here; implemented in Phase 6.

## 0. Design principles (set by the Phase 3 evidence, D-018)

1. **The target is close to unpredictable in the mean.** No baseline beats the random walk, and S-full gives only about 400–1,200 training origins per fold. So **small models**, strong regularization and early stopping. The parameter budget is about 10k per numerical encoder.
2. **Volatility and tails are predictable** (ARCH-LM p ≈ 10⁻¹¹, Student-t df ≈ 3.4). So every model outputs **quantiles**, and the point forecast is the median.
3. **Every component must justify itself with an ablation against a simpler alternative,** as the spec's rules require. Nothing ships because it was in the original sketch.

## 1. Overall architecture

```mermaid
flowchart LR
  subgraph NUM[Numerical branch]
    X["Window X_t ∈ ℝ^{L×d}<br/>(L=20 auction days, d≈36 features)"] --> S["Fixed scaling<br/>standard | rolling | scale-only"]
    S --> N["Adaptive normalizer N_φ<br/>identity | RevIN | DAIN | EDAIN-g | EDAIN-l"]
    N --> R["GRU / LSTM encoder<br/>hidden 32, 1 layer"]
    R --> HN["h_num ∈ ℝ^{32}"]
  end
  subgraph TXT[Text branch]
    A["GDELT headlines<br/>seendate ≤ origin t"] --> E["Frozen encoders<br/>FinBERT · ClimateBERT · MiniLM"]
    E --> G["Daily news vector n_t ∈ ℝ^{m}<br/>(+ no-news mask)"]
    G --> TW["Window n_{t-k+1..t}"]
    TW --> HT["Text encoder → h_txt"]
  end
  HN --> F{"Fusion<br/>concat | gated | cross-attn | late"}
  HT --> F
  F --> Q["Quantile head<br/>7 monotone quantiles"]
  Q --> D["Denorm (RevIN only)<br/>× σ_y,train"]
  D --> OUT["q̂_τ(y_t^(h)), point = q̂_0.5"]
  OUT --> C["ACI calibration<br/>(online, delayed by h)"]
```

The numerical-only models (E1–E4, E6) use the top branch with the quantile head and no fusion.

## 2. Inputs

- **Numerical window:** X_t = [x_{t−L+1}, …, x_t] ∈ ℝ^{L×d}, using the features in `04_data_dictionary.md`. That is d = 36 on S-full and 34 on S-long (no TTF), with L = 20 auction days (about 4 calendar weeks).
  - L is tuned over {10, 20, 40} in Phase 7, on validation data only.
  - The 60-day realized volatility and 20-day return sums already summarize longer memory.
- **Target scaling:** ỹ = y / σ_{y,train}, a per-fold constant. This is for numerical conditioning only and is not part of the normalization comparison.
- **Fixed scaling, by arm:**

  | Arm | Fixed scaling | Adaptive layer N_φ |
  |---|---|---|
  | E1/E2 standard | z-score from the training window | identity |
  | E6-rolling | causal trailing 250-day z-score | identity |
  | E6-RevIN, E6-DAIN, E3/E4 EDAIN | scale-only (÷ training SD, no centering) | RevIN / DAIN / EDAIN |

  Scale-only input (D-019) makes EDAIN's β ≥ 1 bound mean "at least about 1 training SD". It also leaves the shift to the adaptive layer. On raw inputs, returns of order 0.03 would make β ≥ 1 a no-op. A **raw-input EDAIN** run is kept as an ablation, to check that this choice does not drive the result.

## 3. Normalization layers (implemented)

For a window x ∈ ℝ^{L×d}; ⊙ and ⊘ are element-wise and broadcast over time.

**EDAIN** (September et al. 2024; the equations were checked against arXiv v2):

- Outlier mitigation:
  - x̆ = β ⊙ tanh((x − μ̂) ⊘ β) + μ̂
  - h₁(x) = α ⊙ x̆ + (1 − α) ⊙ x    (Eq. 7–8)
- **Global-aware:**
  - h₃(h₂(u)) = (u − m) ⊘ s    (Eq. 9)
  - μ̂ is the cumulative mean of the training inputs (Eq. 26), frozen at evaluation.
- **Local-aware:**
  - h₃(h₂(u)) = (u − m ⊙ μ_u) ⊘ (s ⊙ σ_u), where μ_u and σ_u are the window's own mean and SD over time (Eq. 14–16).
  - μ̂ is also the window mean.
- Power transform: h₄(u)_j = YJ_{λ_j}(u_j)    (Eq. 12–13)
- **Reparameterization (our choice, D-011):**
  - α = sigmoid(a), β = 1 + softplus(b), s = softplus(c); m and λ are free.
  - Initial values α = ½, β = 2, s = 1, λ = 1 (YJ is the identity there).
  - m = 0 (global) or m = 1 (local, so it starts as per-window standardization).
- **Optimization:** jointly with the network, with sublayer learning-rate multipliers η_outlier, η_shift, η_scale, η_pow (Eq. 18).
  - Defaults are the paper's tuned values: Amex for global {10², 10⁻², 10⁻², 10}, FI-2010 for local {10, 10⁻², 10⁻⁴, 10}.
  - In Phase 7 they are re-tuned on a small grid using validation data.

**DAIN** follows the authors' reference code, `full` mode. With x̄ the window mean over time:
- adaptive shift: a = W_a x̄, x ← x − a
- adaptive scale: b = W_b √(mean_t x²), x ← x ⊘ b
- gate: c = σ(W_c x̄ + d), x ← x ⊙ c
- W_a and W_b start at the identity.

**RevIN:** z = γ ⊙ (x − μ_x) ⊘ σ_x + β. The output is denormalized with the target channel's window statistics, scaled for the h-step cumulative target:

ŷ = ((ŷ_n − β_r)/γ_r) · √h · σ_{r,x} + h · μ_{r,x}    (our adaptation, D-019)

## 4. Numerical encoders

- **GRU:** h_t = GRU(N_φ(X_t)), 1 layer, hidden size H ∈ {16, 32, 64} (tuned), dropout 0.2 on the input to the head. About 6.7k parameters at H = 32, d = 36.
- **LSTM:** the same interface; about 8.9k parameters at H = 32.
- **E10 (optional, only if time permits):** a 3-block dilated TCN (kernel 3, 16 channels), as a non-recurrent check for RQ2.
- **Rejected:** a Transformer encoder over the numerical window. With fewer than 1,500 training windows, attention models are known to overfit, and E0 already showed that flexible models lose to the random walk on S-full. This rejection can be revisited only if the recurrent models show capacity-limited behavior, meaning training loss is not the bottleneck.

## 5. Text pipeline (frozen encoders, D-007)

1. **Collect** GDELT headlines (2017+) with `seendate` in UTC.
   - Deduplicate by URL and normalized title, keep English only, and drop titles shorter than 4 tokens.
2. **Encode each headline once**, with results cached by SHA-1 of the title (Agent 5 efficiency rule). Encoders:

   | Encoder | Output | License |
   |---|---|---|
   | `ProsusAI/finbert` | P(pos), P(neg), P(neutral) | CC-BY-NC-SA-4.0, fine for academic use |
   | `climatebert/distilroberta-base-climate-detector` | P(climate-related), the relevance weight w | Apache-2.0 |
   | `climatebert/distilroberta-base-climate-sentiment` | Probabilities over its classes. The label names are read from the model config at load time, not assumed | Apache-2.0 |
   | `sentence-transformers/all-MiniLM-L6-v2` | 384-d embedding, reduced to 16 by PCA **fitted on training-fold headlines only** | Apache-2.0 |

3. **Policy-event tags.** Transparent keyword rules, no learning: auction/supply, MSR/reform, legislation/Fit-for-55/CBAM, energy-crisis/gas, court/legal, and international (COP, China ETS). Each headline gets a multi-hot vector.
4. **Daily vector at origin t.** It covers the headlines in the window (end of auction day t−1, end of auction day t], so news from weekends and auction-free days rolls into the next auction day:
   - n_t = [log(1 + count), mean w, w-weighted FinBERT (pos − neg), w-weighted ClimateBERT sentiment, w-weighted PCA embedding (16), event-tag shares (6), no-news flag], giving m ≈ 28.
   - It also includes an exponentially decayed "news stock" (half-life 5 auction days) of the sentiment and count, because the effect of news may persist.
5. **Leakage control.** An article enters n_t only if seendate ≤ 23:59:59 UTC on auction day t (D-012). There is a unit test, and an audit that compares GDELT seendates with the article publication dates where available.

**Why not plain sentiment only (spec §C):** a "negative" headline such as "EU tightens carbon cap" is bullish for EUAs. So beyond generic sentiment, the design carries relevance, event categories and contextual embeddings, and lets the network learn their sign.

## 6. Fusion candidates (three required; four specified)

With h_num ∈ ℝ^H from the recurrent encoder, and text window N_t = [n_{t−k+1}, …, n_t] with k = 10:

1. **Late fusion (decision level).** Separate numerical and text models each produce quantiles q^num and q^txt. Then q = π q^num + (1 − π) q^txt, with π ∈ [0, 1] learned on the validation split. Monotonicity is preserved, since this is a convex combination of monotone vectors.
2. **Intermediate concatenation (E5).**
   - h_txt = MLP(mean_k N_t ⊕ n_t), giving 16 dimensions.
   - z = [h_num ; h_txt], then the quantile head.
3. **Gated fusion.**
   - g = σ(W_g [h_num ; h_txt] + b_g) ∈ (0, 1)^H
   - z = h_num + g ⊙ (W_t h_txt)
   - b_g is initialized to −2, so the gate starts mostly closed and text must earn its influence. The mean gate value on no-news days vs news days is reported for interpretability.
4. **Cross-attention fusion.**
   - query q = W_q h_num; keys K = W_k(N_t + P), values V = W_v N_t, where P is a learned recency embedding.
   - attention a = softmax(qKᵀ/√d_k + M), where the mask M = −∞ on no-news days.
   - z = h_num + W_o(aV). Single head, d_k = 16.

All four share the same quantile head and training loop. **Placebo controls (E8)** are run in the best fusion configuration:
- **shuffled-news:** the n_t vectors are permuted across dates within each split;
- **lagged-news:** n_{t−60} is used in place of n_t.

Real news must beat both placebos for H3.

## 7. Output head and loss

- **Quantile head:** τ = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99).
  - q_{τ₁} = u₁, and q_{τ_k} = q_{τ_{k−1}} + softplus(u_k), so the quantiles cannot cross.
- **Loss:** mean pinball loss Σ_k ρ_{τ_k}(ỹ − q̃_{τ_k}), where ρ_τ(e) = max(τe, (τ − 1)e).
  - It is robust to the heavy tails (D-016), and the median quantile gives the point forecast.
  - The point metrics (RMSE, MAE) are computed on q̂_{0.5}.
- **Calibration:** ACI (Gibbs & Candès 2021), applied separately to each of the six non-median quantile levels during the walk-forward test years. The update is α_{t+1} = α_t + γ(α − err_t), with γ = 0.005.
  - The outcome of origin t is observed only at t + h, so updates are **delayed by h**.
  - Raw and ACI-calibrated outputs are both reported.

## 8. Training protocol (fixed before any results; Agent 4 sign-off)

- **Optimizer:** AdamW, base learning rate 1e-3, weight decay 1e-4, batch size 64, gradient-norm clip 1.0, at most 300 epochs.
- **Early stopping:** patience 20 on the validation pinball loss. The validation split is the last 15% of the training window, with an h-row purge before it (`train_val_split`).
- **Normalizer learning rates:** the normalizer gets its own parameter groups, with EDAIN and DAIN multipliers as in §3.
- **Seeds:** 5 per configuration (0–4). We report the mean ± SD across seeds, plus a **seed ensemble** (the average of the quantiles, which stays monotone).
- **Refitting:** one refit per walk-forward fold, matching E0, and identical origins and masks to E0. Comparisons with E0 are therefore paired.
- **Budget:** about 15 configurations × 2 horizons × 4 folds × 5 seeds ≈ 600 fits. A fit is expected to take 10–40 s on the GTX 1650 or the CPU, so about 2–7 hours in total. This is measured in Phase 6 before committing to the full grid.

## 9. Probabilistic and risk benchmarks

- **Statistical benchmarks for the quantile forecasts:**
  - AR(1)-GARCH(1,1)-t quantiles, from the mean and sigma already logged in E0, with the fitted t df;
  - historical simulation (the empirical quantiles of the last 250 training returns);
  - **quantile regression LightGBM** (one model per τ), the strongest non-neural distributional baseline.
- All of them also get the same ACI step, so the comparison is fair.

## 10. Mapping to the experiment matrix

| Exp | Normalization | Encoder | Text / fusion | Sample |
|---|---|---|---|---|
| E1 / E2 | standard | GRU / LSTM | — | S-long and S-full |
| E3 / E4 | EDAIN (global and local) | GRU / LSTM | — | S-long and S-full |
| E5 | EDAIN (best variant) | best of E3/E4 | concat | S-full |
| E6 | rolling, RevIN, DAIN, raw-input EDAIN | best encoder | — | S-long and S-full |
| E7 | EDAIN | best encoder | late, gated, cross-attention | S-full |
| E8 | as the best E5/E7 | | shuffled and lagged placebos | S-full |
| E9 | — | — | text-only (h_txt → head) | S-full |
| E10 | best | TCN | — | optional |
| E11 | standard | best encoder | best fusion **without EDAIN** | S-full. Separates the text gain from the normalization gain |

The detailed protocol (folds, statistics, freezing) is in Phase 5 (`08_experiment_plan.md`).
