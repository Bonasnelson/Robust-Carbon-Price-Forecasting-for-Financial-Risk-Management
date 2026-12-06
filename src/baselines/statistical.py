"""Statistical baselines. Each one is fitted on a training window and produces h-step forecasts of
y_t^(h) = log P_{t+h} - log P_t at every test origin. Parameters are frozen at the fit, and states
are updated with data dated on or before t (standard walk-forward with refits per fold).

All functions take the full dataset `d` (from make_dataset), the training and test positions, and h,
and return (mean_forecast[test], sigma_forecast[test] or None).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def random_walk(d, tr, te, h):
    return np.zeros(len(te)), None


def historical_mean(d, tr, te, h):
    y = d[f"y_h{h}"].to_numpy()
    ok = d[f"y_h{h}_valid"].to_numpy()
    return np.full(len(te), np.nanmean(y[tr][ok[tr]])), None


# ---------------- AR(p) on one-step returns, iterated to h ----------------
def _lag_matrix(r: np.ndarray, p: int) -> np.ndarray:
    return np.column_stack([np.r_[np.full(k, np.nan), r[:-k] if k else r] for k in range(p)])  # col k = r_{t-k}


def fit_ar(r_train: np.ndarray, max_p: int = 10) -> tuple[int, np.ndarray]:
    """OLS AR(p) with intercept, p chosen by AIC on a common estimation sample."""
    best = None
    Y = r_train[max_p:]
    for p in range(0, max_p + 1):
        X = np.ones((len(Y), 1))
        if p:
            X = np.column_stack([X] + [r_train[max_p - k : len(r_train) - k] for k in range(1, p + 1)])
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        sse = float(np.sum((Y - X @ beta) ** 2))
        aic = len(Y) * np.log(sse / len(Y)) + 2 * (p + 1)
        if best is None or aic < best[0]:
            best = (aic, p, beta)
    return best[1], best[2]


def ar(d, tr, te, h, max_p: int = 10):
    r = d["ret_clean"].to_numpy()  # pauses zeroed; known at t
    p, beta = fit_ar(r[tr], max_p)
    out = np.empty(len(te))
    for j, t in enumerate(te):
        hist = list(r[max(0, t - p + 1) : t + 1][::-1]) if p else []  # r_t, r_{t-1}, ...
        s = 0.0
        for _ in range(h):
            nxt = beta[0] + (np.dot(beta[1:], hist[:p]) if p else 0.0)
            s += nxt
            hist = [nxt] + hist
        out[j] = s
    return out, None


# ---------------- simple exponential smoothing on log price ----------------
def _ses_levels(x: np.ndarray, a: float) -> np.ndarray:
    lev = np.empty_like(x)
    lev[0] = x[0]
    for t in range(1, len(x)):
        lev[t] = a * x[t] + (1 - a) * lev[t - 1]
    return lev


def ses(d, tr, te, h):
    """ETS(A,N,N) on the log price. The h-step forecast of log P is the current level, so the
    return forecast is level_t - log P_t."""
    x = d["log_price"].to_numpy()
    xt = x[tr]

    def sse(a):
        lev = _ses_levels(xt, a)
        return float(np.sum((xt[1:] - lev[:-1]) ** 2))

    a = minimize_scalar(sse, bounds=(1e-3, 1.0), method="bounded").x
    lev = _ses_levels(x[: te.max() + 1], a)
    return lev[te] - x[te], None


# ---------------- AR(1)-GARCH(1,1) with Student-t errors ----------------
def garch_t(d, tr, te, h):
    """arch package. Fitted on data up to the training end (last_obs), parameters frozen, filtered
    through the test period. Returns are in percent internally for numerical stability. The h-step
    mean and variance are the sums of the step forecasts (this ignores the small AR(1) covariance
    terms; documented)."""
    from arch import arch_model

    r = d["ret_clean"] * 100.0
    r = r.iloc[: te.max() + 1]
    start = tr[0]
    am = arch_model(r.iloc[start:], mean="AR", lags=1, vol="GARCH", p=1, q=1, dist="t", rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(last_obs=r.index[tr[-1] + 1] if tr[-1] + 1 < len(r) else None, disp="off")
        fc = res.forecast(horizon=h, start=r.index[te[0]], reindex=False)
    mean = fc.mean.loc[r.index[te]].sum(axis=1).to_numpy() / 100.0
    var = fc.variance.loc[r.index[te]].sum(axis=1).to_numpy() / 1e4
    return mean, np.sqrt(var)


REGISTRY = {"random_walk": random_walk, "hist_mean": historical_mean, "ar": ar, "ses": ses, "garch_t": garch_t}
