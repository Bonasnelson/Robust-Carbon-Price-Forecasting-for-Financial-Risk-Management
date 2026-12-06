"""Diebold-Mariano test with the Harvey-Leybourne-Newbold (1997) small-sample correction.

d_t = L(e1_t) - L(e2_t). The long-run variance of d uses autocovariances up to lag h-1 (h-step
forecasts are MA(h-1) under the null). If that rectangular estimate is not positive, a Bartlett
(Newey-West) kernel with the same bandwidth is used. The HLN statistic is compared with a Student-t
distribution with n-1 degrees of freedom.

A negative statistic means model 1 has the lower loss.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _autocov(x: np.ndarray, k: int) -> float:
    n = len(x)
    return float(np.sum((x[k:] - x.mean()) * (x[: n - k] - x.mean())) / n)


def dm_test(e1, e2, h: int = 1, loss: str = "se") -> dict:
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    if loss == "se":
        d = e1 ** 2 - e2 ** 2
    elif loss == "ae":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError(loss)
    return dm_diff(d, h)


def dm_diff(d, h: int = 1) -> dict:
    """DM-HLN test on a given per-origin loss differential d_t = L1_t - L2_t (any loss, e.g. pinball)."""
    d = np.asarray(d, float)
    n = len(d)
    gam = [_autocov(d, k) for k in range(h)]
    lrv = gam[0] + 2 * sum(gam[1:])
    kernel = "rectangular"
    if lrv <= 0:
        lrv = gam[0] + 2 * sum((1 - k / h) * gam[k] for k in range(1, h))
        kernel = "bartlett"
    if lrv <= 0:
        return {"dm": np.nan, "p_value": np.nan, "n": n, "kernel": "degenerate", "mean_d": float(d.mean())}
    dm = d.mean() / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = hln * dm
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"dm": float(stat), "p_value": float(p), "n": n, "kernel": kernel, "mean_d": float(d.mean())}


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values for a family of tests."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out
