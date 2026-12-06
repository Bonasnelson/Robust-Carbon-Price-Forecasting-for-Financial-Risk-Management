# 04 — Data Dictionary

**Workstream:** Agent 2. **Date:** 2026-12-06.

- **Panel:** `data/processed/panel.parquet`, built by `python -m src.data.build`. One row per EUA auction day.
- **Modelling table:** created in memory by `src.preprocessing.features.make_dataset`.
- **Raw files and their SHA-256 hashes:** `data/processed/manifest.json`.

## Panel (`build.py`)

| Column | Unit | Source | Definition / alignment |
|---|---|---|---|
| `date` (index) | day | EEX | EUA auction day (T3PA contract, successful auctions only) |
| `eua_auction_price` | €/tCO₂ | EEX | Volume-weighted clearing price of that day's auctions |
| `eua_auction_volume` | tCO₂ | EEX | Total auctioned volume that day |
| `eua_cover_ratio` | ratio | EEX | Volume-weighted cover ratio (bids / volume) |
| `n_auctions` | count | EEX | Number of auctions that day |
| `plat_eu`, `plat_de`, `plat_pl` | 0/1 | EEX | Platform(s) auctioning that day: EU common platform (EU, CAP2-EU, TCAP), Germany, Poland |
| `gap_days` | days | derived | Calendar days since the previous auction day |
| `ttf_gas`, `hh_gas`, `brent`, `coal` | price | Yahoo: TTF=F, NG=F, BZ=F, MTF=F | Last close dated on or before the auction day. NaN if the latest observation is more than 5 days old |
| `stoxx50`, `eurusd`, `vix` | index / FX | Yahoo: ^STOXX50E, EURUSD=X, ^VIX | Same as-of rule |
| `us10y`, `ecb_dfr` | % | FRED: DGS10, ECBDFR | Same as-of rule |
| `co2_etc`, `krbn` | USD | Yahoo: CO2.L, KRBN | Same as-of rule. Used for the robustness check only, never as features |

**As-of rule (D-014):** the forecast origin is the end of auction day t. A driver close dated on day t counts as known at t. This holds for all drivers listed: the European closes come before the end of the day, and the US closes come before midnight UTC.

## Modelling table (`features.py`)

| Column | Definition | Known at origin t? |
|---|---|---|
| `log_price` | log P_t | yes |
| `ret` | r_t = log P_t − log P_{t−1} | yes |
| `ret_valid` | gap_t ≤ 7 days | yes |
| `y_h1`, `y_h5` | **Targets:** log P_{t+h} − log P_t | no (future) |
| `y_h1_valid`, `y_h5_valid` | Every gap in (t, t+h] is ≤ 7 days | used only for masking |
| `ret_clean` | r_t with pause-spanning returns set to 0 | yes |
| `ret_lag0..4` | r_t … r_{t−4} (cleaned) | yes |
| `ret_5`, `ret_20` | Sums of cleaned returns over 5 and 20 auctions | yes |
| `rv_5`, `rv_20`, `rv_60` | Root mean square of cleaned returns over 5, 20 and 60 auctions | yes |
| `log_cover`, `log_auction_vol`, `log_gap` | Logs of the auction fields above | yes |
| `dow_mon..dow_fri` | Weekday dummies of day t | yes |
| `next_plat_de`, `next_plat_pl`, `next_gap_days` | Platform and gap of the next auction | **yes, from the published EEX auction calendar** (the 2027 calendar was published on 30.9.2026). Exception: unscheduled cancellations (4 in 2012–2026) |
| `<driver>_chg`, `<driver>_chg5` | Log change (rates: level change) of the driver since the previous auction day, and over 5 auction days | yes |

**Tests:** `tests/test_data_pipeline.py` checks the as-of join, target construction, masking, purged splits, and that features are unchanged when future rows are perturbed.

## Coverage summary

| Series | First date | Last date | Notes |
|---|---|---|---|
| EUA (EEX) | 2012-10-26 | 2026-12-04 | About 210 auction days per year; Dec–Jan pauses |
| TTF | 2017-10-23 | 2026-12-04 | Sets the start of S-full |
| Coal (MTF=F) | 2012 | 2025-12-26 | Discontinued on Yahoo; NaN after 5 stale days |
| GDELT news | 2017-01-01 (API limit) | pending | Collection in progress (rate-limited) |
