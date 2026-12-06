# 02 — Carbon Market Selection and Data Sources

**Workstream:** Agent 2. **Date:** 2026-12-05. **Decision:** EU ETS (EUA) is the primary market. This confirms D-003 in the decision log.

## 1. Candidate markets

| Market | Price history | Liquidity / relevance | Free daily data found (checked 2026-12-05) | Verdict |
|---|---|---|---|---|
| **EU ETS (EUA)** | Phase 3 from 2013, Phase 4 from 2021 | Largest and most liquid compliance market; most of the forecasting literature | **EEX primary auction results, 2012-10 → 2026-12** (official, free download); CO2.L ETC from 2021-10 | **Selected** |
| UK ETS (UKA) | Only since 2021 | Smaller; prices linked to EUA | Only short ETF exposure (part of KRBN) | Too short |
| California (CCA) | Since 2012, quarterly auctions | Price-floor dominated, low volatility | No free daily series found | Rejected |
| RGGI | Since 2008, quarterly auctions | Small; price-floor and reserve effects | Quarterly auctions only | Rejected |

## 2. Primary price series: EEX EU ETS auction clearing price

- **Source:** EEX "Emission Spot Primary Market Auction Report".
  - 2012–2025 archive: https://www.eex.com/fileadmin/EEX/Downloads/Markets/Environmentals/EUA_Emission_Spot_Primary_Market_Auction_Report/Archive_Reports/emission-spot-primary-market-auction-report-2012-2025-data.zip
  - Current year: `https://public.eex-group.com/eex/eua-auction-report/emission-spot-primary-market-auction-report-<YEAR>-data.xlsx`
- **Content:** one row per auction, with clearing price (€/tCO₂), min/max/mean/median bid, volume, total bids, cover ratio, number of bidders, and the auctioning member state. After filtering to the T3PA (EUA) contract: 2,907 auctions. 81 aviation (EAA) and 65 Phase-2 (T2PA) auctions are excluded, and 4 cancelled auctions are dropped.
- **Daily series:** a volume-weighted clearing price on each auction day, **2,889 days, 2012-10-26 → 2026-12-04**. The yearly means match the known EUA history: about €4–8 in 2013–17, €15.5 in 2018 (MSR reform), €54 in 2021, €80–84 in 2022–23, and €65 in 2024.
- **Strengths:**
  - Official exchange data, free, covering the whole post-2013 period.
  - The clearing price is a market-clearing spot price near the secondary spot (auctions clear at 11:00 CET).
  - It also carries **auction-specific information** (cover ratio, bidder count), which works as a demand signal.
- **Limitations (stated openly, not hidden):**
  - **About 205–220 auction days per year**, against roughly 255 trading days. Within a week there are often one-day gaps (Mon/Tue/Thu EU auctions, plus Friday DE and periodic PL auctions).
  - **Auction pauses of 3–6 weeks every December–January**, and 46 days at the start of Phase 4 (2020-12 → 2021-01-29).
  - Clearing at 11:00 CET, not at the close. This differs from futures-settlement series used in most papers, so our numbers are not directly comparable to them.

### Consequences for the forecasting design (provisional decision D-010)
- **Time index = auction days.** The target is the **log return between consecutive auction days**, and horizons are counted in auction days (h = 1 is next auction; h = 5 is about one calendar week).
- Returns that span a gap of **more than 7 calendar days** (the year-end and Phase-4 pauses) are **masked out of the training loss and of evaluation**, and listed separately. A gap feature (days since the previous auction) is included.
- **Robustness:** CO2.L (WisdomTree Carbon ETC, which tracks ICE EUA futures, priced daily) is evaluated on the overlapping test period as a second series.
- **Alternative not used:** a continuous daily secondary-market series from ICAP's Allowance Price Explorer. Its data is reachable only through its web app, and we did not call its internal API. The student can download it manually and drop it in `data/external/` as a replacement target.

## 3. Drivers (downloaded and recorded in the manifest)

| Name | Ticker | Coverage | Role |
|---|---|---|---|
| TTF gas | TTF=F (Yahoo) | **2017-10-23 →** | Fuel-switching driver; **sets the start of the full-feature sample** |
| Henry Hub gas | NG=F | 2012 → | Gas proxy available before 2017 |
| Brent | BZ=F | 2012 → | Energy and macro |
| Rotterdam coal | MTF=F | 2012 → **2025-12-26** (series ends) | Fuel switching; missing in 2026 |
| Euro Stoxx 50 | ^STOXX50E | 2012 → | Economic activity / risk appetite |
| EUR/USD | EURUSD=X | 2012 → | FX |
| VIX | ^VIX | 2012 → | Global risk aversion (VSTOXX not on Yahoo) |
| US 10Y, ECB deposit rate | FRED DGS10, ECBDFR | Download timed out on 2026-12-05; retry pending | Rates |
| CO2.L, KRBN | Yahoo | 2021-10 →, 2020-07 → | Robustness only |

**Licensing:** Yahoo Finance data is for personal and research use and is not redistributed (raw files are git-ignored; only hashes are committed). EEX publishes the auction reports publicly. FRED is public domain for these series. GDELT is open with attribution.

## 4. News: GDELT DOC 2.0 API

- Checked on 2026-12-05: **coverage starts 2017-01-01** (earlier start dates are rejected), at most 250 articles per query, and a strict rate limit. After the initial probes the API refused requests for long periods; the collector backs off and resumes.
- Data obtained: headline, URL, domain, language, source country, and `seendate` (UTC time GDELT first saw the article). **No full article text.** We use headlines only (and possibly a first-paragraph fetch later, if it can be justified).
- Leakage rule: an article is usable at forecast origin t only if `seendate` ≤ 23:59:59 UTC on day t. Origin t is after auction t and before auction t+1 at 11:00 CET.

## 5. Implied samples (to be confirmed in the EDA, Phase 3)

| Sample | Period | Features | Used for |
|---|---|---|---|
| S-long | 2013-01 → end | EUA, HH gas, Brent, coal, Stoxx, FX, VIX | Statistical baselines, numerical-only models (E1–E4, E6) |
| S-full | 2017-11 → end | S-long + TTF + news | Multimodal experiments (E5, E7–E9), and numerical models re-run on the same sample for a like-for-like comparison |

The multimodal comparison is valid only within S-full. Both the text and no-text arms are trained and evaluated on identical dates.
