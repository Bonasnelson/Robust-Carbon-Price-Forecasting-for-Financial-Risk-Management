"""Development-period (2019–2022 walk-forward) comparison tables, generated from the run logs.

    python -m src.evaluation.dev_compare --exp E1_E4_E6_tuned --alt E1_E4_E6 --out reports/12_dev_results_tables.md

For every (sample, h) cell it reports:
  1. a ranking of the neural arms (5-seed ensemble pooled pinball, seed SD) next to the E0q baselines,
     with the alternative configuration (--alt, e.g. the untuned defaults) beside it;
  2. DM-HLN tests on the per-origin pinball-loss differential (mean over the 7 levels; HAC lag h-1),
     a moving-block bootstrap 95% CI (block 10) and the seed-paired win rate, in the families
     pre-registered in 08_experiment_plan.md §6, Holm-adjusted per family across both horizons:
       F1 (RQ1)  EDAIN-best vs standard, rolling, RevIN and DAIN
       F2 (RQ2)  best neural arm vs RW-normal, GARCH-t and LightGBM-q
     plus an exploratory (not pre-registered) LSTM-vs-GRU table, Holm-adjusted the same way.
Claim rule (§6): significant only if the Holm p < 0.05 AND the bootstrap CI excludes 0; a gain below 1%
of the benchmark loss is negligible. "Best" arms are selected on the same data, so these dev p-values are
optimistic and diagnostic; the confirmatory test is the frozen 2023+ test set (Phase 8).
These numbers are development-stage evidence, not final results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.dm_test import dm_diff, holm
from src.evaluation.probabilistic import block_bootstrap_ci, pinball
from src.evaluation.report_tables import md
from src.models.nets import TAUS

QCOLS = [f"q{t:g}" for t in TAUS]
EDAIN = ["E3_edain_g_gru", "E3_edain_l_gru", "E4_edain_g_lstm", "E4_edain_l_lstm", "E6_edain_raw_gru"]
OTHER_NORMS = ["E6_rolling_gru", "E6_revin_gru", "E6_dain_gru"]
CELL = [("E2_std_lstm", "E1_std_gru"), ("E4_edain_g_lstm", "E3_edain_g_gru"), ("E4_edain_l_lstm", "E3_edain_l_gru")]
BASELINES = ["garch_t", "lgbm_q", "rw_normal"]


def load_preds(exp: str) -> dict:
    """{(arm_or_model, sample, h): DataFrame(date, y, q...)}; the newest re-run of a configuration wins."""
    out = {}
    for d in sorted(Path("experiments/runs", exp).iterdir()):
        cfg = json.loads((d / "config.json").read_text())
        name = cfg.get("arm", cfg.get("model"))
        out[(name, cfg["sample"], int(cfg["h"]))] = pd.read_parquet(d / "preds.parquet")
    return out


def origin_loss(p: pd.DataFrame) -> pd.Series:
    return pd.Series(pinball(p["y"].to_numpy(), p[QCOLS].to_numpy(), TAUS).mean(axis=1), index=p["date"].to_numpy())


def seed_losses(p: pd.DataFrame) -> list:
    seeds = sorted({c.split("_")[0] for c in p.columns if c.startswith("s") and c[1:2].isdigit()})
    if not seeds:  # a deterministic baseline: one forecast
        return [origin_loss(p)]
    return [origin_loss(pd.DataFrame({"date": p["date"], "y": p["y"], **{c: p[f"{s}_{c}"] for c in QCOLS}}))
            for s in seeds]


def compare(a: pd.DataFrame, b: pd.DataFrame, h: int) -> dict:
    la, lb = origin_loss(a), origin_loss(b)
    la, lb = la.align(lb, join="inner")
    assert len(la) > 100, "the two forecasts share too few origins"
    d = (la - lb).to_numpy()
    t = dm_diff(d, h)
    m, lo, hi = block_bootstrap_ci(d, block=10)
    sa, sb = seed_losses(a), seed_losses(b)
    win = np.mean([x.loc[la.index].mean() < y.loc[la.index].mean() for x in sa for y in sb])
    return {"n": len(d), "rel_%": 100 * d.mean() / lb.mean(), "ci_lo_%": 100 * lo / lb.mean(),
            "ci_hi_%": 100 * hi / lb.mean(), "seed_win": win, "dm": t["dm"], "p": t["p_value"]}


def family(rows: list, label: str) -> str:
    """rows span both horizons; Holm is applied across all of them (the pre-registered family)."""
    df = pd.DataFrame(rows)
    adj = holm(dict(zip(df["h"].astype(str) + ":" + df["pair"], df["p"])))
    df["p_holm"] = (df["h"].astype(str) + ":" + df["pair"]).map(adj)
    sig = (df["p_holm"] < 0.05) & (np.sign(df["ci_lo_%"]) == np.sign(df["ci_hi_%"]))
    df["verdict"] = np.where(~sig, "no evidence",
                             np.where(df["dm"] < 0, "first better", "first worse")
                             + np.where(df["rel_%"].abs() < 1, " (negligible)", ""))
    return (f"**{label}** — negative rel_% = the first model has lower pinball loss; seed_win = share of "
            "seed pairs where the first model wins\n\n" + md(df, "{:.3f}") + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--alt", default=None, help="second configuration of the same arms, shown side by side")
    ap.add_argument("--base", default="E0q")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    summ = lambda e: pd.DataFrame(json.loads(Path(f"experiments/{e}_summary.json").read_text())) \
        .drop_duplicates(["arm", "sample", "h"], keep="last")
    s = summ(a.exp)
    alt = summ(a.alt) if a.alt else None
    q = pd.DataFrame(json.loads(Path(f"experiments/{a.base}_summary.json").read_text()))
    q = q[q["calib"] == "raw"].drop_duplicates(["sample", "h", "model"], keep="last")
    P, B = load_preds(a.exp), load_preds(a.base)

    out = [f"# Development-period comparison: `{a.exp}`" + (f" (alternative: `{a.alt}`)" if a.alt else ""),
           "", "Generated by `src/evaluation/dev_compare.py` from the run logs. Pooled over the 2019–2022 "
           "walk-forward folds; pinball values ×1e3. Development-stage evidence only: the \"best\" arms are "
           "chosen on these same folds, so the p-values are optimistic.", ""]
    wins, fams = [], {}
    for (sample, h), g in s.groupby(["sample", "h"], sort=False):
        h = int(h)
        b = q[(q["sample"] == sample) & (q["h"] == h)].set_index("model")["pinball"]
        out.append(f"## {sample}, h = {h}\n")
        out.append("Baselines (E0q, raw quantiles): " + ", ".join(f"{k} {1e3 * v:.3f}" for k, v in b.sort_values().items()) + "\n")
        t = g.sort_values("ens_pinball")
        tab = pd.DataFrame({"arm": t["arm"], "pinball": 1e3 * t["ens_pinball"], "seed_sd": 1e3 * t["seed_pinball_sd"],
                            "vs_garch_%": 100 * (t["ens_pinball"] / b["garch_t"] - 1),
                            "vs_lgbm_q_%": 100 * (t["ens_pinball"] / b["lgbm_q"] - 1),
                            "r2_oos": t["ens_pt_r2_oos"], "cov_90": t["ens_cov_90"], "var1_rate": t["ens_var1_rate"],
                            "var1_p_cc": t["ens_var1_p_cc"]})
        if alt is not None:
            ga = alt[(alt["sample"] == sample) & (alt["h"] == h)].set_index("arm")
            tab.insert(3, "alt_pinball", 1e3 * t["arm"].map(ga["ens_pinball"]).to_numpy())
            tab.insert(4, "alt_seed_sd", 1e3 * t["arm"].map(ga["seed_pinball_sd"]).to_numpy())
            wins += list(tab["pinball"] < tab["alt_pinball"])
        out.append(md(tab.reset_index(drop=True)))
        key = lambda arm: (arm, sample, h)
        best = t.iloc[0]["arm"]
        ed = t[t["arm"].isin(EDAIN)].iloc[0]["arm"]
        std = "E2_std_lstm" if "lstm" in ed else "E1_std_gru"
        f = fams.setdefault(sample, {"F1": [], "F2": [], "X": []})
        f["F1"] += [{"h": h, "pair": f"{ed} − {o}", **compare(P[key(ed)], P[key(o)], h)} for o in [std] + OTHER_NORMS]
        f["F2"] += [{"h": h, "pair": f"{best} − {m}", **compare(P[key(best)], B[key(m)], h)} for m in BASELINES]
        f["X"] += [{"h": h, "pair": f"{x} − {y}", **compare(P[key(x)], P[key(y)], h)} for x, y in CELL]
    for sample, f in fams.items():
        out += [f"## Hypothesis tests, {sample} (Holm across h = 1 and h = 5)\n",
                family(f["F1"], "F1 (RQ1): EDAIN-best vs the other normalizations"),
                family(f["F2"], "F2 (RQ2): best neural arm vs the probabilistic baselines"),
                family(f["X"], "Exploratory, not pre-registered: LSTM vs GRU at equal normalization")]
    if wins:
        out.append(f"\nThe main configuration had lower pooled pinball than the alternative in "
                   f"{sum(wins)} of {len(wins)} arm × cell comparisons.\n")
    Path(a.out).write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
