"""Download daily market drivers (yfinance, FRED) into data/raw/market/ and record them in the manifest.

Tickers were checked against yfinance on 2026-12-05 (see reports/04_data_dictionary.md):
coverage differs by series, and alignment handles that later rather than here.

Usage:
    python -m src.data.market --config configs/data/sources.yaml
"""
from __future__ import annotations

import argparse
import io
import warnings
from pathlib import Path

import pandas as pd
import requests
import yaml

from src.data.manifest import record

warnings.filterwarnings("ignore", category=FutureWarning)


def fetch_yahoo(ticker: str, start: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, start=start, progress=False, auto_adjust=False, multi_level_index=False)
    if df.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    df.index.name = "date"
    return df[["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower)


def fetch_fred(series_id: str, start: str) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}"
    r = requests.get(url, timeout=60)  # FRED drops connections with a browser-like UA
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", "close"]
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")  # FRED uses "." for missing values
    return df.set_index("date")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/data/sources.yaml")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = Path(cfg["raw_dir"]) / "market"
    out.mkdir(parents=True, exist_ok=True)
    start = cfg["start"]
    for name, spec in cfg["drivers"].items():
        try:
            if spec["source"] == "yahoo":
                df = fetch_yahoo(spec["ticker"], start)
            elif spec["source"] == "fred":
                df = fetch_fred(spec["ticker"], start)
            else:
                raise ValueError(spec["source"])
        except Exception as e:  # keep going; a missing driver is reported, not fatal
            print(f"FAILED {name} ({spec['ticker']}): {e}")
            continue
        path = out / f"{name}.csv"
        df.to_csv(path)
        record(path, source=f"{spec['source']}:{spec['ticker']}", note=spec.get("desc", ""))
        print(f"{name:14s} {spec['ticker']:12s} {len(df):5d} rows  {df.index.min().date()} -> {df.index.max().date()}")


if __name__ == "__main__":
    main()
