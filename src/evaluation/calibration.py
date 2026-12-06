"""Online calibration of quantile forecasts with Adaptive Conformal Inference (Gibbs & Candès 2021).

For each quantile level τ, separately:
    score       s_i = y_i - q_τ,i                         (signed residual)
    calibrated  q*_τ,t = q_τ,t + Quantile_{α_t}({s_i : i <= t - h, the last W such i})
    error       err_t = 1{ y_t < q*_τ,t }
    update      α_{t+1} = α_t + γ (τ - err_t)              (ACI, Gibbs & Candès Eq. 2, written for the lower-tail event)
Delay: y_t (the h-step return from origin t) is known only at t + h. So the score and err from
origin t enter the updates of origins t + h onward.

Until `min_scores` scores exist, the offset is 0 (the raw quantile is used).
After calibrating each level separately, the levels can cross. They are sorted per row (monotone
rearrangement, which never increases the pinball loss).
"""
from __future__ import annotations

import numpy as np


def aci(y, Q, taus, h: int, gamma: float = 0.005, window: int = 250, min_scores: int = 50) -> np.ndarray:
    y, Q = np.asarray(y, float), np.asarray(Q, float)
    n, K = Q.shape
    out = Q.copy()
    for k, tau in enumerate(taus):
        if tau == 0.5:
            continue  # the median (point forecast) is left untouched
        alpha = float(tau)
        scores: list[float] = []
        pending: list[tuple[int, float]] = []  # (origin index, calibrated quantile) awaiting their outcomes
        for t in range(n):
            # outcomes of origins <= t - h are now observed
            while pending and pending[0][0] <= t - h:
                i, q_star_i = pending.pop(0)
                scores.append(y[i] - Q[i, k])
                err = float(y[i] < q_star_i)
                alpha = float(np.clip(alpha + gamma * (tau - err), 1e-4, 1 - 1e-4))
            if len(scores) >= min_scores:
                off = np.quantile(scores[-window:], alpha)
            else:
                off = 0.0
            out[t, k] = Q[t, k] + off
            pending.append((t, out[t, k]))
    return np.sort(out, axis=1)
