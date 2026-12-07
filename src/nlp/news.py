"""GDELT headlines -> per-article encodings (cached) -> daily news vectors on the auction-day index.

Pipeline (07_architecture.md §5):
  load_articles   : read data/raw/gdelt/*.json; dedupe by URL and by normalised title; English only;
                    drop titles with fewer than 4 tokens
  event_tags      : transparent keyword rules (multi-hot, 6 categories)
  encode_articles : FinBERT probabilities, ClimateBERT relevance and sentiment, MiniLM 384-d embedding.
                    Each headline is encoded once and cached in data/processed/news_encodings.parquet,
                    keyed by sha1(title)
  daily_features  : for auction day t, aggregate the articles with seendate in (end of t_prev, end of t]
                    (UTC dates). Weekend and no-auction news rolls into the next auction day. Leakage
                    rule D-012: no article with seendate after day t can enter row t (unit-tested).

    python -m src.nlp.news --encode      (encode new headlines; GPU if available)
    python -m src.nlp.news --daily       (write data/processed/news_daily.parquet)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/gdelt")
ENC = Path("data/processed/news_encodings.parquet")
DAILY = Path("data/processed/news_daily.parquet")
EMB_DIM = 384
# Headline coverage starts here (D-035): GDELT rate limits made 2017-2020 infeasible to collect.
# Auction days before it are NaN in news_daily ("no coverage"), never "no news".
NEWS_START = pd.Timestamp("2021-01-01")

EVENT_RULES = {
    "ev_supply": r"\bauction|allowance supply|backload|free allocation|cap\b|surplus",
    "ev_reform": r"market stability reserve|\bmsr\b|reform|revision|tighten",
    "ev_legislation": r"fit for 55|fit-for-55|parliament|council|directive|legislat|cbam|border (?:carbon )?adjust|commission propos",
    "ev_energy": r"\bgas\b|\bcoal\b|power price|electricity|energy crisis|\blng\b|nord stream",
    "ev_legal": r"court|lawsuit|fraud|vat|hack|theft",
    "ev_international": r"\bcop\d*\b|paris agreement|china.{0,20}(?:ets|carbon market)|\bunfccc\b|article 6",
}

MODELS = {
    "finbert": "ProsusAI/finbert",
    "clim_det": "climatebert/distilroberta-base-climate-detector",
    "clim_sent": "climatebert/distilroberta-base-climate-sentiment",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
}


def title_key(t: str) -> str:
    return hashlib.sha1(norm_title(t).encode("utf-8")).hexdigest()


def norm_title(t: str) -> str:
    t = re.sub(r"\s+[-–|]\s+[^-–|]{2,40}$", "", str(t))  # strip a trailing " - Publisher Name"
    return re.sub(r"\s+", " ", t).strip().lower()


def load_articles(raw_dir: Path = RAW, start: pd.Timestamp | None = NEWS_START) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(raw_dir / "*.json"))):
        rows += json.loads(Path(f).read_text(encoding="utf-8")).get("articles", [])
    if not rows:
        return pd.DataFrame(columns=["url", "title", "seendate", "domain", "language", "sourcecountry", "key"])
    df = pd.DataFrame(rows)
    df["seendate"] = pd.to_datetime(df["seendate"], format="%Y%m%dT%H%M%SZ", utc=True)
    if start is not None:
        df = df[df["seendate"] >= start.tz_localize("UTC")]
    df = df[df["language"].fillna("English").str.lower().eq("english")]
    df["title"] = df["title"].astype(str).str.strip()
    df = df[df["title"].str.split().str.len() >= 4]
    df = df.sort_values("seendate").drop_duplicates("url")
    df["key"] = df["title"].map(title_key)
    df = df.drop_duplicates("key", keep="first")  # syndicated copies: keep the earliest sighting
    return df.reset_index(drop=True)


def event_tags(titles: pd.Series) -> pd.DataFrame:
    low = titles.str.lower()
    return pd.DataFrame({k: low.str.contains(p, regex=True).astype(float) for k, p in EVENT_RULES.items()},
                        index=titles.index)


def _classify(texts, name, device, bs=64):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    mdl = AutoModelForSequenceClassification.from_pretrained(MODELS[name]).to(device).eval()
    labels = [mdl.config.id2label[i].lower() for i in range(mdl.config.num_labels)]
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            out.append(torch.softmax(mdl(**enc).logits.float(), -1).cpu().numpy())
    return pd.DataFrame(np.vstack(out), columns=[f"{name}_{l}" for l in labels])


def encode_articles(arts: pd.DataFrame, device: str | None = None) -> pd.DataFrame:
    """Encode the headlines not yet in the cache; return the cache rows for all `arts`."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache = pd.read_parquet(ENC) if ENC.exists() else pd.DataFrame({"key": []})
    new = arts[~arts["key"].isin(cache["key"])].drop_duplicates("key")
    if len(new):
        texts = new["title"].tolist()
        parts = [new[["key"]].reset_index(drop=True)]
        for name in ("finbert", "clim_det", "clim_sent"):
            parts.append(_classify(texts, name, device))
            print(f"encoded {len(texts)} titles with {name}", flush=True)
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(MODELS["minilm"], device=device)
        emb = st.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        parts.append(pd.DataFrame(emb.astype(np.float32), columns=[f"emb_{i}" for i in range(EMB_DIM)]))
        enc = pd.concat(parts, axis=1)
        cache = pd.concat([cache, enc], ignore_index=True) if len(cache) else enc
        ENC.parent.mkdir(parents=True, exist_ok=True)
        cache.to_parquet(ENC)
    return arts[["key"]].merge(cache, on="key", how="left")


def _col(df, prefix, *names):
    for n in names:
        c = f"{prefix}_{n}"
        if c in df:
            return df[c]
    raise KeyError(f"none of {names} in the {prefix} outputs: {[c for c in df if c.startswith(prefix)]}")


def daily_features(arts: pd.DataFrame, enc: pd.DataFrame, auction_days: pd.DatetimeIndex,
                   half_life: float = 5.0, coverage_start: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per auction day t, built from the articles with seendate (UTC date) in (t_prev, t].
    With coverage_start, auction days before it are all-NaN (outside the news coverage)."""
    all_days = auction_days.sort_values()
    if coverage_start is not None:
        auction_days = all_days[all_days >= coverage_start]
    a = arts.reset_index(drop=True).copy()
    e = enc.reset_index(drop=True)
    a["day"] = a["seendate"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    if coverage_start is not None:
        keep0 = (a["day"] >= coverage_start).to_numpy()
        a, e = a[keep0].reset_index(drop=True), e[keep0].reset_index(drop=True)
    w = _col(e, "clim_det", "yes", "label_1", "climate")                     # relevance weight in [0,1]
    a["w"] = w.to_numpy()
    a["fin_sent"] = (_col(e, "finbert", "positive") - _col(e, "finbert", "negative")).to_numpy()
    cs_pos = _col(e, "clim_sent", "opportunity", "positive", "label_2")
    cs_neg = _col(e, "clim_sent", "risk", "negative", "label_0")
    a["clim_sent"] = (cs_pos - cs_neg).to_numpy()
    tags = event_tags(a["title"])
    emb = e[[f"emb_{i}" for i in range(EMB_DIM)]].to_numpy()

    # map each article to the first auction day >= its date (articles after the last auction day are dropped)
    days = auction_days.sort_values()
    pos = days.searchsorted(a["day"].to_numpy(), side="left")
    keep = pos < len(days)
    a, tags, emb, pos = a[keep], tags[keep], emb[keep], pos[keep]
    a["t"] = days[pos]

    g = a.assign(**tags, ws=a["w"]).groupby("t")
    wsum = g["ws"].sum().clip(lower=1e-6)
    out = pd.DataFrame(index=days)
    out["news_count"] = np.log1p(g.size()).reindex(days).fillna(0.0)
    out["news_relevance"] = g["w"].mean().reindex(days)
    out["news_fin_sent"] = (a["fin_sent"] * a["w"]).groupby(a["t"]).sum().div(wsum).reindex(days)
    out["news_clim_sent"] = (a["clim_sent"] * a["w"]).groupby(a["t"]).sum().div(wsum).reindex(days)
    for k in EVENT_RULES:
        out[k] = g[k].mean().reindex(days)
    E = pd.DataFrame(emb * a["w"].to_numpy()[:, None], index=a.index).groupby(a["t"].to_numpy()).sum()
    E = E.div(wsum.reindex(E.index).to_numpy(), axis=0).reindex(days)
    E.columns = [f"emb_{i}" for i in range(EMB_DIM)]
    out = pd.concat([out, E], axis=1)
    out["no_news"] = out["news_relevance"].isna().astype(float)
    out = out.fillna(0.0)
    alpha = 1 - 0.5 ** (1 / half_life)  # exponentially decayed news stock (causal)
    for c in ("news_count", "news_fin_sent", "news_clim_sent"):
        out[f"{c}_stock"] = out[c].ewm(alpha=alpha, adjust=False).mean()
    out = out.reindex(all_days)
    out.index.name = "date"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encode", action="store_true")
    p.add_argument("--daily", action="store_true")
    a = p.parse_args()
    arts = load_articles()
    print(f"articles after cleaning: {len(arts)}")
    if a.encode or a.daily:
        enc = encode_articles(arts)
    if a.daily:
        panel = pd.read_parquet("data/processed/panel.parquet")
        df = daily_features(arts, enc, panel.index, coverage_start=NEWS_START)
        df.to_parquet(DAILY)
        print(f"wrote {DAILY}: {df.shape}, days with news: {(df['no_news'] == 0).mean():.3f}")


if __name__ == "__main__":
    main()
