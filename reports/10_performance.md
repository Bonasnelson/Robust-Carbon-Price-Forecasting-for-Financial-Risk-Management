# 10 — Performance profile and optimization notes

**Workstream:** Agent 5. **Date:** 2026-12-06.

**Hardware:** NVIDIA GTX 1650 Max-Q with 4 GB; PyTorch 2.14.1+cu126; 6 CPU threads.

## Measured before optimizing (Phase 6 profile)

One full fit on S-long, h = 1, fold 2022, seed 10, default backbone (L = 20, H = 32, batch size 64, early-stopping patience 20):

| Arm | Device | Epochs to stop | Train time | s/epoch |
|---|---|---|---|---|
| standard-GRU | CPU | 33 | 5.7 s | 0.172 |
| standard-GRU | GPU | 33 | 3.0 s | 0.090 |
| EDAIN-global-GRU | CPU | 39 | 11.1 s | 0.286 |
| EDAIN-global-GRU | GPU | 43 | 8.9 s | 0.206 |
| EDAIN-global-LSTM | CPU | 21 | 4.1 s | 0.194 |
| EDAIN-global-LSTM | GPU | 21 | 4.4 s | 0.208 |

**Observations:**
- Fits stop early, after 20–40 epochs, because the validation pinball loss stops improving within the first few epochs. This is consistent with a target that is close to unpredictable in the mean.
- **The GPU helps cuDNN GRUs by about 2×, and gives nothing for the LSTM.** The models are so small that kernel-launch overhead dominates.
- EDAIN adds roughly 2× per-epoch cost. The Yeo-Johnson branches and the running-mean update are element-wise operations on small tensors, which are launch-bound.
- CPU and GPU runs can stop at different epochs (39 vs 43). The training curve is the same on each device but not bit-identical across devices. Reproducibility is guaranteed **per device**: same seed, same device, same result (tested).

## Implications for scheduling

- About 5 s per fit on average, so the numerical matrix (10 arms × 2 samples × 2 horizons × 4 folds × 5 seeds = 800 fits) takes about 70 minutes. The backbone grid (576 fits) takes about 50 minutes.
- **No grid cut is needed** (08_experiment_plan.md §8 threshold: about 8 hours).
- **Not used, deliberately:**
  - **Mixed precision:** no speed-up at this size, and a risk of quantile-head underflow.
  - **Multi-process parallel fits:** there is one GPU, and its 4 GB would allow it, but the gain is small and it complicates determinism.
  - These can be revisited under "Optimize Performance" if the grid runs long.
- **Already efficient:**
  - Features are computed once per run, not per fold.
  - Windows are built by vectorized NumPy indexing.
  - Each headline is encoded once, cached by title hash (`news_encodings.parquet`).
  - Each news-PCA is fitted once per fold.
