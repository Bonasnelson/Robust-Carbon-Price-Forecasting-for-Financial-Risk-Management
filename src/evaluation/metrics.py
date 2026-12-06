"""Point and directional forecast metrics for log-return targets.

MASE here is scaled by the in-sample MAE of the random-walk forecast, which for a log-return target
is the zero forecast (P_{t+h} = P_t): scale = mean|y_train|. So MASE < 1 means the model beats the
random walk out of sample, relative to its in-sample difficulty. This differs from Hyndman's
seasonal-naive scaling, which would scale by the in-sample MAE of the forecast y_t = y_{t-1}.
(Decision log D-016.)

R2_oos (Campbell & Thompson style, against the zero forecast) = 1 - SSE_model / SSE_zero.
MAPE is deliberately absent: the returns cross zero (D-016).
"""
from __future__ import annotations

import numpy as np


def rmse(y, f):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def mae(y, f):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def mase(y, f, y_train):
    return mae(y, f) / float(np.mean(np.abs(np.asarray(y_train))))


def r2_oos(y, f):
    y, f = np.asarray(y), np.asarray(f)
    return float(1.0 - np.sum((y - f) ** 2) / np.sum(y ** 2))


def directional(y, f) -> dict:
    """Sign accuracy, and precision/recall for the 'up' class. Zero actuals and zero forecasts are
    excluded (a zero forecast has no direction), and the coverage of the remaining set is reported."""
    y, f = np.asarray(y), np.asarray(f)
    m = (y != 0) & (f != 0)
    if m.sum() == 0:
        return {"dir_acc": np.nan, "up_precision": np.nan, "up_recall": np.nan, "dir_coverage": 0.0}
    ys, fs = np.sign(y[m]), np.sign(f[m])
    tp = np.sum((fs > 0) & (ys > 0))
    return {
        "dir_acc": float(np.mean(ys == fs)),
        "up_precision": float(tp / max(np.sum(fs > 0), 1)),
        "up_recall": float(tp / max(np.sum(ys > 0), 1)),
        "dir_coverage": float(m.mean()),
    }


def smape_price(p_true, p_pred):
    """sMAPE on price levels only (strictly positive), in %."""
    p_true, p_pred = np.asarray(p_true), np.asarray(p_pred)
    return float(100 * np.mean(2 * np.abs(p_pred - p_true) / (np.abs(p_true) + np.abs(p_pred))))


def point_metrics(y, f, y_train, log_p0=None) -> dict:
    out = {"n": int(len(y)), "rmse": rmse(y, f), "mae": mae(y, f), "mase": mase(y, f, y_train),
           "r2_oos": r2_oos(y, f)}
    out.update(directional(y, f))
    if log_p0 is not None:
        p0 = np.exp(np.asarray(log_p0))
        out["smape_price"] = smape_price(p0 * np.exp(y), p0 * np.exp(f))
    return out
