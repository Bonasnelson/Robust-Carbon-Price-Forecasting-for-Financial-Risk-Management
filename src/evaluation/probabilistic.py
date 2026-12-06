"""Probabilistic and risk evaluation for quantile forecasts of log returns.

Quantile forecasts Q have shape (n, K) for the levels `taus` (increasing).

* pinball loss per level and averaged
* CRPS approximated from the quantiles: CRPS ≈ 2 * mean_k pinball_k (the quantile decomposition of
  CRPS; it is exact as K grows on a uniform τ grid). With our 7 uneven levels it is an approximation,
  so it is labelled "CRPS_q" and used only for ranking models on the same grid.
* coverage of the central intervals and their mean width
* VaR backtests at level a (lower tail of a long position: VaR_a = -q_a):
    Kupiec (1995) POF likelihood-ratio test of the exception rate;
    Christoffersen (1998) independence test and conditional-coverage test (LR_cc = LR_pof + LR_ind)
* moving-block bootstrap CI for the mean of a loss differential (handles serial dependence)
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def pinball(y, Q, taus) -> np.ndarray:
    y = np.asarray(y)[:, None]
    taus = np.asarray(taus)[None, :]
    e = y - np.asarray(Q)
    return np.maximum(taus * e, (taus - 1) * e)  # (n, K)


def prob_metrics(y, Q, taus) -> dict:
    taus = np.asarray(taus)
    pl = pinball(y, Q, taus)
    y = np.asarray(y)
    out = {"pinball": float(pl.mean()), "crps_q": float(2 * pl.mean())}
    for k, t in enumerate(taus):
        out[f"pinball_{t:g}"] = float(pl[:, k].mean())
        out[f"hit_{t:g}"] = float(np.mean(y < Q[:, k]))  # calibration: should be about τ
    for lo, hi in ((0.05, 0.95), (0.25, 0.75), (0.01, 0.99)):
        if lo in taus and hi in taus:
            i, j = int(np.where(taus == lo)[0][0]), int(np.where(taus == hi)[0][0])
            out[f"cov_{int(round((hi - lo) * 100))}"] = float(np.mean((y >= Q[:, i]) & (y <= Q[:, j])))
            out[f"width_{int(round((hi - lo) * 100))}"] = float(np.mean(Q[:, j] - Q[:, i]))
    return out


def _lr_safe(x):
    return np.where(x > 0, np.log(np.clip(x, 1e-300, None)), 0.0)


def kupiec_pof(hits, a: float) -> dict:
    hits = np.asarray(hits, bool)
    n, x = len(hits), int(hits.sum())
    pi = x / n
    ll0 = (n - x) * np.log(1 - a) + x * np.log(a)
    ll1 = (n - x) * _lr_safe(1 - pi) + x * _lr_safe(pi)
    lr = -2 * (ll0 - ll1)
    return {"n": n, "exceptions": x, "rate": pi, "lr_pof": float(lr), "p_pof": float(stats.chi2.sf(lr, 1))}


def christoffersen(hits, a: float) -> dict:
    h = np.asarray(hits, int)
    prev, cur = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0))); n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0))); n11 = int(np.sum((prev == 1) & (cur == 1)))
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_ind = (n00 * _lr_safe(1 - p01) + n01 * _lr_safe(p01) + n10 * _lr_safe(1 - p11) + n11 * _lr_safe(p11))
    ll_null = (n00 + n10) * _lr_safe(1 - p) + (n01 + n11) * _lr_safe(p)
    lr_ind = float(-2 * (ll_null - ll_ind))
    pof = kupiec_pof(h, a)
    lr_cc = pof["lr_pof"] + lr_ind
    return {**pof, "lr_ind": lr_ind, "p_ind": float(stats.chi2.sf(lr_ind, 1)),
            "lr_cc": lr_cc, "p_cc": float(stats.chi2.sf(lr_cc, 2)), "n11": n11}


def var_backtest(y, q_a, a: float) -> dict:
    """Long position: an exception occurs when the realised return falls below the a-quantile forecast."""
    return christoffersen(np.asarray(y) < np.asarray(q_a), a)


def block_bootstrap_ci(d, block: int = 10, n_boot: int = 2000, level: float = 0.95, seed: int = 0) -> tuple:
    """Moving-block bootstrap CI for mean(d)."""
    d = np.asarray(d, float)
    n = len(d)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(d.mean()), float(lo), float(hi)
