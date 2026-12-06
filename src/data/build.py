"""Build the integrated panel: one row per EUA auction day with as-of-aligned drivers.

Information rule (D-014): the forecast origin t is the end of auction day t (UTC). A driver value is
usable at t only if its own date is on or before t. Each driver is joined with its last observation
on or before t (`merge_asof`, direction="backward"). Observations older than `max_stale_days` are set
to NaN, so a discontinued series (e.g. coal after 2025-12-26) is not carried forward for months.

Usage:
    python -m src.data.build --config configs/data/sources.yaml
Output:
    data/processed/panel.parquet
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.eex import daily_eua_price, load_auctions


def load_eua(raw_dir: str | Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    files = sorted(glob.glob(str(raw_dir / "eex/extracted/*/*-data.xls*")))
    files += sorted(glob.glob(str(raw_dir / "eex/emission-spot-primary-market-auction-report-20*-data.xlsx")))
    daily = daily_eua_price(load_auctions(files))
    daily.index = daily.index.normalize()  # a few 2016 rows carry a 09:00 time stamp
    daily = daily.groupby(level=0).last()  # guards against a duplicate day after normalising
    return daily


def asof_join(base: pd.DatetimeIndex, series: pd.Series, name: str, max_stale_days: int) -> pd.DataFrame:
    """For each date in base, take the last observation of `series` dated on or before it."""
    s = series.dropna().sort_index()
    left = pd.DataFrame({"date": base})
    right = pd.DataFrame({"date": s.index.normalize(), name: s.values, f"{name}_obs_date": s.index.normalize()})
    right = right.groupby("date").last().reset_index()
    m = pd.merge_asof(left, right, on="date", direction="backward")
    stale = (m["date"] - m[f"{name}_obs_date"]).dt.days > max_stale_days
    m.loc[stale, name] = np.nan
    return m.set_index("date")[[name]]


def build_panel(cfg: dict, max_stale_days: int = 5) -> pd.DataFrame:
    raw = Path(cfg["raw_dir"])
    eua = load_eua(raw)
    panel = eua.copy()
    panel["gap_days"] = panel.index.to_series().diff().dt.days
    for name in cfg["drivers"]:
        path = raw / "market" / f"{name}.csv"
        if not path.exists():
            print(f"missing driver file {path}; skipped")
            continue
        df = pd.read_csv(path, parse_dates=["date"], index_col="date")
        panel = panel.join(asof_join(panel.index, df["close"], name, max_stale_days))
    panel.index.name = "date"
    return panel


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/data/sources.yaml")
    p.add_argument("--out", default="data/processed/panel.parquet")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    panel = build_panel(cfg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(a.out)
    print(f"panel: {panel.shape}, {panel.index.min().date()} -> {panel.index.max().date()}")
    print(panel.notna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
