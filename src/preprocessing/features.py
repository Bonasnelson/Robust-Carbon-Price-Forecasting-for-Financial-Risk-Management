"""Targets and features on the auction-day index.

Notation: P_t = EUA auction price on auction day t; r_t = log(P_t / P_{t-1}).

Target for horizon h at origin t:  y_t^(h) = log(P_{t+h} / P_t) = r_{t+1} + ... + r_{t+h}.
It is *valid* only if every gap in (t, t+h] is at most `max_gap_days` calendar days
(D-010: returns across year-end auction pauses are masked).

Every feature at t uses data dated on or before t only. This is checked in tests/test_features.py
by perturbing future rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DRIVER_COLS = ["ttf_gas", "hh_gas", "brent", "coal", "stoxx50", "eurusd", "vix", "us10y", "ecb_dfr"]
RATE_COLS = {"us10y", "ecb_dfr"}  # in percent: use first differences, not log returns


def add_returns(panel: pd.DataFrame, max_gap_days: int = 7) -> pd.DataFrame:
    df = panel.copy()
    df["log_price"] = np.log(df["eua_auction_price"])
    df["ret"] = df["log_price"].diff()
    df["ret_valid"] = df["gap_days"] <= max_gap_days
    return df


def add_targets(df: pd.DataFrame, horizons=(1, 5), max_gap_days: int = 7) -> pd.DataFrame:
    df = df.copy()
    lp = df["log_price"]
    small_gap = (df["gap_days"] <= max_gap_days).astype(float)
    for h in horizons:
        df[f"y_h{h}"] = lp.shift(-h) - lp
        # valid iff gaps at t+1..t+h are all small: rolling min over the next h rows
        ok = small_gap.shift(-1).rolling(h, min_periods=h).min().shift(-(h - 1))
        df[f"y_h{h}_valid"] = (ok == 1.0) & df[f"y_h{h}"].notna()
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking features at origin t (dated on or before t)."""
    df = df.copy()
    r = df["ret"].where(df["ret_valid"])  # a return across a pause is not a normal daily move
    df["ret_clean"] = r.fillna(0.0)
    for k in (1, 2, 3, 4, 5):
        df[f"ret_lag{k - 1}"] = df["ret_clean"].shift(k - 1)  # lag0 = r_t (known at t)
    df["ret_5"] = df["ret_clean"].rolling(5).sum()
    df["ret_20"] = df["ret_clean"].rolling(20).sum()
    df["rv_5"] = np.sqrt((df["ret_clean"] ** 2).rolling(5).mean())
    df["rv_20"] = np.sqrt((df["ret_clean"] ** 2).rolling(20).mean())
    df["rv_60"] = np.sqrt((df["ret_clean"] ** 2).rolling(60).mean())
    df["log_cover"] = np.log(df["eua_cover_ratio"])
    df["log_auction_vol"] = np.log(df["eua_auction_volume"])
    df["log_gap"] = np.log(df["gap_days"].fillna(1.0))
    df["dow"] = df.index.day_of_week
    for k, name in enumerate(["mon", "tue", "wed", "thu", "fri"]):
        df[f"dow_{name}"] = (df["dow"] == k).astype(float)
    # Next auction's platform and date are published in advance in the EEX auction calendar
    # (checked: the calendar for the following year is released by about September), so they are
    # known at origin t. These are the only "future" columns, and the leakage test whitelists them.
    for c in ("plat_de", "plat_pl"):
        if c in df:
            df[f"next_{c}"] = df[c].shift(-1)
    df["next_gap_days"] = df["gap_days"].shift(-1)
    df["month"] = df.index.month
    for c in DRIVER_COLS:
        if c not in df:
            continue
        x = df[c]
        chg = x.diff() if c in RATE_COLS else np.log(x).diff()
        df[f"{c}_chg"] = chg
        df[f"{c}_chg5"] = chg.rolling(5).sum()
    return df


def feature_columns(df: pd.DataFrame, use_ttf: bool = True) -> list[str]:
    base = ["ret_lag0", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4", "ret_5", "ret_20",
            "rv_5", "rv_20", "rv_60", "log_cover", "log_auction_vol", "log_gap",
            # auction calendar (D-015): platform of auction t, platform of the *next* auction is
            # known in advance from the published EEX auction calendar, so it is not leakage
            "plat_de", "plat_pl", "plat_eu", "next_plat_de", "next_plat_pl", "next_gap_days",
            "dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri"]
    drv = [c for c in df.columns if c.endswith("_chg") or c.endswith("_chg5")]
    if not use_ttf:
        drv = [c for c in drv if not c.startswith("ttf_gas")]
    return base + drv


def make_dataset(panel: pd.DataFrame, horizons=(1, 5), max_gap_days: int = 7) -> pd.DataFrame:
    df = add_returns(panel, max_gap_days)
    df = add_targets(df, horizons, max_gap_days)
    return add_features(df)
