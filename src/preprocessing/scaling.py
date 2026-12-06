"""Feature scaling done outside the network (fitted on training rows only, or causal).

standard   : z-score with the mean and SD of the training window (the conventional baseline, E1/E2).
rolling    : causal z-score with a trailing window of `window` rows (min_periods 60). At row t it uses
             rows <= t only, so it needs no fit. E6 arm.
scale_only : divide by the training-window SD, without centring. This is the input to the adaptive
             layers (EDAIN, DAIN, RevIN), so their learned shift has work to do and EDAIN's beta >= 1
             bound is in units of about one training SD (decision D-019).
All modes impute remaining NaNs with 0 *after* scaling (0 = mean or no signal) and return a missing-mask.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class FeatureScaler:
    def __init__(self, mode: str = "standard", window: int = 250):
        assert mode in ("standard", "rolling", "scale_only", "none")
        self.mode, self.window = mode, window

    def fit(self, X: pd.DataFrame, train_idx: np.ndarray) -> "FeatureScaler":
        tr = X.iloc[train_idx]
        self.mean_ = tr.mean()
        self.sd_ = tr.std().replace(0, 1.0).fillna(1.0)
        return self

    def transform(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        miss = X.isna().to_numpy()
        if self.mode == "standard":
            Z = (X - self.mean_) / self.sd_
        elif self.mode == "scale_only":
            Z = X / self.sd_
        elif self.mode == "rolling":
            mu = X.rolling(self.window, min_periods=60).mean()
            sd = X.rolling(self.window, min_periods=60).std().replace(0, np.nan)
            Z = (X - mu) / sd
        else:
            Z = X
        Z = Z.to_numpy(dtype=np.float32)
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(Z, -50, 50), miss
