"""Walk-forward (expanding-window) splits on the auction-day index.

Fold for year Y: train = [sample_start, Y-01-01), test = [Y-01-01, Y+1-01-01).
Purging: a training target y_t^(h) uses P_{t+h}. So training origins whose target date t+h falls on
or after the test start are removed, which drops the last h training rows. Without this, an h=5
training target would contain test-period prices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    name: str
    train_idx: np.ndarray  # integer positions into the dataset
    test_idx: np.ndarray


def walk_forward(index: pd.DatetimeIndex, test_years, h: int, sample_start: str | None = None,
                 val_frac: float = 0.0) -> list[Fold]:
    """Build one fold per test year. With val_frac > 0, the last val_frac of each (purged) training
    window is returned separately (see train_val_split) for early stopping or tuning."""
    pos = np.arange(len(index))
    start_ok = np.ones(len(index), bool) if sample_start is None else index >= pd.Timestamp(sample_start)
    folds = []
    for y in test_years:
        t0, t1 = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")
        test = pos[(index >= t0) & (index < t1)]
        if len(test) == 0:
            continue
        train = pos[start_ok & (index < t0)]
        train = train[: max(len(train) - h, 0)]  # purge the last h origins (targets reach into test)
        folds.append(Fold(str(y), train, test))
    return folds


def train_val_split(train_idx: np.ndarray, val_frac: float, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Chronological split inside a training window, with an h-row purge between the parts."""
    n_val = int(round(len(train_idx) * val_frac))
    tr = train_idx[: len(train_idx) - n_val]
    va = train_idx[len(train_idx) - n_val :]
    return tr[: max(len(tr) - h, 0)], va
