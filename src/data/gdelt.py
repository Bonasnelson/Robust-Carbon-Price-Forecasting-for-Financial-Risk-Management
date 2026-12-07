"""Collect EU carbon-market news headlines from the GDELT DOC 2.0 API.

Facts checked on 2026-12-05:
  * Coverage starts 2017-01-01 (earlier start dates return "Invalid query start date").
  * One query returns at most 250 articles.
  * The rate limit is strict (HTTP 429). After bursts, even 1 request per 5-30 s is refused,
    so we wait at least `min_interval` between requests and back off exponentially on 429.

Fields kept: url, title, seendate (UTC crawl time), domain, language, sourcecountry.
`seendate` is when GDELT first saw the article, which is never earlier than publication.
This makes it a conservative timestamp for preventing leakage.

Each window is cached as data/raw/gdelt/<start>_<end>.json, so the run can be resumed.
A window that hits the 250 cap is bisected (halves, then quarters, ... down to single days), which
needs far fewer requests than splitting straight into days. A single day that still hits the cap is
kept and flagged `capped` (its headlines are a 250-article sample).

The interval adapts to the rate limit: each 429 raises it by 1.5x (up to `max_backoff`), and every
10 consecutive successes lower it by 10% (never below the starting interval).

Usage:
    python -m src.data.gdelt --start 2017-01-01 --end 2026-12-04
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests

API = "https://api.gdeltproject.org/api/v2/doc/doc"
CAP = 250
# GDELT rejects long queries ("too short or too long"); the 10-phrase version failed on 2026-12-05.
# Phrases are merged: "emissions trading" covers both "...system" and "...scheme".
QUERY = (
    '("emissions trading" OR "EU ETS" OR "carbon price" OR "carbon market" '
    'OR "carbon allowances" OR "market stability reserve") sourcelang:english'
)
HEADERS = {"User-Agent": "Mozilla/5.0 (academic course project; carbon-price research)"}


def _fmt(d: date, end: bool = False) -> str:
    return d.strftime("%Y%m%d") + ("235959" if end else "000000")


class Client:
    def __init__(self, min_interval: float = 12.0, max_backoff: float = 600.0):
        self.base_interval = self.min_interval = min_interval
        self.max_backoff = max_backoff
        self._last = 0.0
        self._ok = 0

    def fetch(self, start: date, end: date) -> list[dict]:
        params = dict(
            query=QUERY, mode="artlist", format="json", maxrecords=CAP, sort="dateasc",
            startdatetime=_fmt(start), enddatetime=_fmt(end, end=True),
        )
        backoff = max(30.0, self.min_interval)
        while True:
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = requests.get(API, params=params, headers=HEADERS, timeout=120)
            except requests.RequestException as e:
                print(f"  network error {e!r}; retry in {backoff:.0f}s", flush=True)
                time.sleep(backoff); backoff = min(backoff * 2, self.max_backoff); continue
            if r.status_code == 429 or "limit requests" in r.text[:200]:
                self.min_interval = min(self.min_interval * 1.5, self.max_backoff)
                self._ok = 0
                print(f"  429; backing off {backoff:.0f}s (interval now {self.min_interval:.0f}s)", flush=True)
                time.sleep(backoff); backoff = min(backoff * 2, self.max_backoff); continue
            r.raise_for_status()
            self._ok += 1
            if self._ok % 10 == 0:
                self.min_interval = max(self.base_interval, self.min_interval * 0.9)
            txt = r.text.strip()
            if not txt or txt == "{}":
                return []
            try:
                return json.loads(txt).get("articles", [])
            except json.JSONDecodeError:
                raise RuntimeError(f"unexpected GDELT response: {txt[:200]}")


def collect(start: date, end: date, out_dir: Path, client: Client, window_days: int = 7) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cur = start
    while cur <= end:
        w_end = min(cur + timedelta(days=window_days - 1), end)
        _collect_window(cur, w_end, out_dir, client)
        cur = w_end + timedelta(days=1)


def _collect_window(s: date, e: date, out_dir: Path, client: Client) -> None:
    path = out_dir / f"{s:%Y%m%d}_{e:%Y%m%d}.json"
    if path.exists():
        return
    arts = client.fetch(s, e)
    if len(arts) >= CAP and s < e:  # capped: bisect
        mid = s + timedelta(days=(e - s).days // 2)
        print(f"{s}..{e}: hit cap, splitting into {s}..{mid} and {mid + timedelta(days=1)}..{e}", flush=True)
        _collect_window(s, mid, out_dir, client)
        _collect_window(mid + timedelta(days=1), e, out_dir, client)
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"start": str(s), "end": str(e), "query": QUERY,
                               "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                               "capped": len(arts) >= CAP, "articles": arts}), encoding="utf-8")
    tmp.replace(path)
    print(f"{s}..{e}: {len(arts)} articles", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2017-01-01")
    p.add_argument("--end", default=date.today().isoformat())
    p.add_argument("--out", default="data/raw/gdelt")
    p.add_argument("--interval", type=float, default=12.0)
    p.add_argument("--max-backoff", type=float, default=600.0, help="cap on the wait after a 429 (s)")
    p.add_argument("--delay-hours", type=float, default=0.0, help="wait before the first request (lets an IP block expire)")
    a = p.parse_args()
    if a.delay_hours > 0:
        print(f"waiting {a.delay_hours} h before the first request", flush=True)
        time.sleep(a.delay_hours * 3600)
    collect(date.fromisoformat(a.start), date.fromisoformat(a.end), Path(a.out),
            Client(a.interval, a.max_backoff))


if __name__ == "__main__":
    main()
