"""EEX EU ETS primary-market auction results -> one daily EUA price series.

Source: EEX "Emission Spot Primary Market Auction Report"
  archive 2012-2025: https://www.eex.com/fileadmin/EEX/Downloads/Markets/Environmentals/
                     EUA_Emission_Spot_Primary_Market_Auction_Report/Archive_Reports/
                     emission-spot-primary-market-auction-report-2012-2025-data.zip
  current year:      https://public.eex-group.com/eex/eua-auction-report/
                     emission-spot-primary-market-auction-report-<YEAR>-data.xlsx

The files differ by year (.xls/.xlsx, banner rows, extra columns), so columns are
found by header text rather than by position.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas as pd

# Canonical name -> regex matched against the header cell (case-insensitive).
COLUMNS = {
    "date": r"^date$",
    "time": r"^time$",
    "auction_name": r"^auction name$",
    "contract": r"^contract$",
    "status": r"^status$",
    "price": r"^auction price",
    "min_bid": r"^minimum bid",
    "max_bid": r"^maximum bid",
    "volume": r"^auction volume",
    "bids_total": r"^total amount of bids",
    "cover_ratio": r"^cover ratio",
    "n_bidders": r"^total number of bidders",
}

# T3PA = EUA (phase 3/4 general allowances). Aviation allowances (EUAA) and the
# phase-2 contract are excluded because they trade at different prices.
EUA_CONTRACTS = {"T3PA"}


def _find_header_row(raw: pd.DataFrame) -> int:
    for i in range(min(len(raw), 30)):
        cells = [str(c).strip().lower() for c in raw.iloc[i].tolist()]
        if "date" in cells and any(c.startswith("auction price") for c in cells):
            return i
    raise ValueError("header row with 'Date' and 'Auction Price' not found")


def read_report(path: str | Path) -> pd.DataFrame:
    """Parse one yearly EEX auction report into a tidy per-auction table."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = pd.read_excel(path, sheet_name=0, header=None)
    h = _find_header_row(raw)
    header = [str(c).strip().replace("\n", " ") for c in raw.iloc[h].tolist()]
    body = raw.iloc[h + 1 :].reset_index(drop=True)

    out = {}
    for name, pat in COLUMNS.items():
        idx = [j for j, c in enumerate(header) if re.search(pat, c, re.I)]
        if idx:
            out[name] = body.iloc[:, idx[0]]
    df = pd.DataFrame(out)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    for c in ["price", "min_bid", "max_bid", "volume", "bids_total", "cover_ratio", "n_bidders"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["contract"] = df["contract"].astype(str).str.strip()
    if "status" not in df:
        df["status"] = "successful"
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    df["source_file"] = Path(path).name
    return df


def load_auctions(paths: list[str | Path]) -> pd.DataFrame:
    df = pd.concat([read_report(p) for p in paths], ignore_index=True)
    return df.sort_values(["date", "auction_name"]).reset_index(drop=True)


def daily_eua_price(auctions: pd.DataFrame) -> pd.DataFrame:
    """Collapse to one row per auction day: volume-weighted clearing price.

    Only successful EUA (T3PA) auctions with a positive price are kept.
    Cancelled auctions are dropped here, but their count is reported by the
    data-quality step.
    """
    a = auctions[
        auctions["contract"].isin(EUA_CONTRACTS)
        & ~auctions["status"].str.contains("cancel", na=False)
        & (auctions["price"] > 0)
    ].copy()
    a["pv"] = a["price"] * a["volume"]
    # Auction platform from the last token of the auction name (checked 2026-12-06):
    # EU / CAP2-EU / (TCAP) = EU common platform, DE = Germany, PL / CAP2-PL = Poland, NIR = N. Ireland.
    tok = a["auction_name"].astype(str).str.split().str[-1].str.upper()
    a["plat_de"] = (tok == "DE").astype(float)
    a["plat_pl"] = tok.str.contains("PL").astype(float)
    a["plat_eu"] = (tok.str.contains("EU") | tok.str.contains("TCAP")).astype(float)
    g = a.groupby("date")
    daily = pd.DataFrame(
        {
            "eua_auction_price": g["pv"].sum() / g["volume"].sum(),
            "eua_auction_volume": g["volume"].sum(),
            "eua_cover_ratio": g.apply(
                lambda x: (x["cover_ratio"] * x["volume"]).sum() / x["volume"].sum(),
                include_groups=False,
            ),
            "n_auctions": g.size(),
            "plat_de": g["plat_de"].max(),
            "plat_pl": g["plat_pl"].max(),
            "plat_eu": g["plat_eu"].max(),
        }
    )
    daily.index.name = "date"
    return daily
