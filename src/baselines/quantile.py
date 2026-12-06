"""Probabilistic baselines: quantile forecasts of y_t^(h) at every test origin.

* garch_t    - AR(1)-GARCH(1,1) with standardised-t innovations. q_τ = μ + σ · t_ν^{-1}(τ) · sqrt((ν-2)/ν).
               For h > 1 the sum of h t-innovations is not t-distributed. We use the same standardised t
               with the h-step sigma (approximation; documented, and checked by the backtests).
* hist_sim   - historical simulation: empirical τ-quantiles of the last 250 valid training targets y^(h).
* rw_normal  - zero mean, with SD equal to that of the training targets (the naive Gaussian benchmark).
* lgbm_q     - LightGBM quantile regression, one model per τ, with the same features and early stopping as
               the E0 point model. Rows are sorted afterwards so the quantiles cannot cross.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

from src.preprocessing.splits import train_val_split

TAUS = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])


def _train_targets(d, tr, h):
    ok = d[f"y_h{h}_valid"].to_numpy()[tr]
    return d[f"y_h{h}"].to_numpy()[tr][ok]


def rw_normal(d, tr, te, h, cols=None, seed=0):
    sd = np.std(_train_targets(d, tr, h))
    return np.tile(stats.norm.ppf(TAUS) * sd, (len(te), 1))


def hist_sim(d, tr, te, h, cols=None, seed=0, window=250):
    y = _train_targets(d, tr, h)[-window:]
    return np.tile(np.quantile(y, TAUS), (len(te), 1))


def garch_t(d, tr, te, h, cols=None, seed=0):
    from arch import arch_model

    r = d["ret_clean"].iloc[: te.max() + 1] * 100.0
    am = arch_model(r.iloc[tr[0]:], mean="AR", lags=1, vol="GARCH", p=1, q=1, dist="t", rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(last_obs=r.index[tr[-1] + 1], disp="off")
        fc = res.forecast(horizon=h, start=r.index[te[0]], reindex=False)
    mu = fc.mean.loc[r.index[te]].sum(axis=1).to_numpy() / 100.0
    sig = np.sqrt(fc.variance.loc[r.index[te]].sum(axis=1).to_numpy()) / 100.0
    nu = float(res.params["nu"])
    z = stats.t.ppf(TAUS, nu) * np.sqrt((nu - 2) / nu)
    return mu[:, None] + sig[:, None] * z[None, :]


def lgbm_q(d, tr, te, h, cols, seed=0):
    import lightgbm as lgb

    fit_idx, val_idx = train_val_split(tr, 0.15, h)
    ok = d[f"y_h{h}_valid"].to_numpy()
    X, y = d[cols].to_numpy(), d[f"y_h{h}"].to_numpy()
    fi, vi = fit_idx[ok[fit_idx]], val_idx[ok[val_idx]]
    out = np.empty((len(te), len(TAUS)))
    for k, tau in enumerate(TAUS):
        p = dict(objective="quantile", alpha=float(tau), learning_rate=0.02, num_leaves=8, min_data_in_leaf=60,
                 feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                 seed=seed, deterministic=True, force_row_wise=True, num_threads=4)
        b = lgb.train(p, lgb.Dataset(X[fi], y[fi]), num_boost_round=2000, valid_sets=[lgb.Dataset(X[vi], y[vi])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        out[:, k] = b.predict(X[te], num_iteration=b.best_iteration)
    return np.sort(out, axis=1)


REGISTRY = {"rw_normal": rw_normal, "hist_sim": hist_sim, "garch_t": garch_t, "lgbm_q": lgbm_q}
