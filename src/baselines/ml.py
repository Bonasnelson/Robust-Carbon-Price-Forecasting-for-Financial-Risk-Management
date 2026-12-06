"""Feature-based baselines: ridge regression and LightGBM on the engineered features (direct h-step).

Hyperparameter selection uses only the training window:
  * Ridge: alpha chosen by expanding-window CV inside the training window, with gap=h (purge).
  * LightGBM: fixed, conservative parameters (from the config); the number of trees is chosen by
    early stopping on the last 15% of the training window, after an h-row purge.
"""
from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing.splits import train_val_split


def _xy(d, idx, cols, h):
    ok = d[f"y_h{h}_valid"].to_numpy()[idx]
    idx = idx[ok]
    return d[cols].to_numpy()[idx], d[f"y_h{h}"].to_numpy()[idx]


def ridge(d, tr, te, h, cols, alphas=(0.1, 1, 10, 100, 1000, 1e4)):
    X, y = _xy(d, tr, cols, h)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          RidgeCV(alphas=alphas, cv=TimeSeriesSplit(n_splits=5, gap=h)))
    model.fit(X, y)
    return model.predict(d[cols].to_numpy()[te]), None


def lightgbm(d, tr, te, h, cols, params: dict | None = None, seed: int = 0):
    import lightgbm as lgb

    p = dict(objective="huber", alpha=0.05, learning_rate=0.02, num_leaves=8, min_data_in_leaf=60,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
             verbose=-1, seed=seed, deterministic=True, force_row_wise=True, num_threads=4)
    p.update(params or {})
    fit_idx, val_idx = train_val_split(tr, 0.15, h)
    Xf, yf = _xy(d, fit_idx, cols, h)
    Xv, yv = _xy(d, val_idx, cols, h)
    booster = lgb.train(p, lgb.Dataset(Xf, yf), num_boost_round=2000,
                        valid_sets=[lgb.Dataset(Xv, yv)],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    return booster.predict(d[cols].to_numpy()[te], num_iteration=booster.best_iteration), None
