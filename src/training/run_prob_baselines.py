"""E0q: probabilistic baselines on the development folds (raw and ACI-calibrated quantiles).

    python -m src.training.run_prob_baselines --config configs/experiments/E0_baselines.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines.quantile import REGISTRY, TAUS
from src.evaluation.calibration import aci
from src.evaluation.probabilistic import prob_metrics, var_backtest
from src.preprocessing.features import feature_columns, make_dataset
from src.preprocessing.splits import walk_forward
from src.training.protocol import assert_dev_only
from src.training.runlog import save_run


def evaluate(y, Q, h):
    m = prob_metrics(y, Q, TAUS)
    for a in (0.01, 0.05):
        k = int(np.where(TAUS == a)[0][0])
        bt = var_backtest(y, Q[:, k], a)
        m.update({f"var{int(a*100)}_rate": bt["rate"], f"var{int(a*100)}_p_pof": bt["p_pof"],
                  f"var{int(a*100)}_p_cc": bt["p_cc"]})
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/experiments/E0_baselines.yaml")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    d = make_dataset(pd.read_parquet(cfg["panel"]), tuple(cfg["horizons"]), cfg["max_gap_days"])
    summary = []
    for sname, scfg in cfg["samples"].items():
        cols = feature_columns(d, use_ttf=scfg["use_ttf"])
        for h in cfg["horizons"]:
            folds = walk_forward(d.index, cfg["test_years"], h=h, sample_start=scfg["start"])
            valid = d[f"y_h{h}_valid"].to_numpy()
            for model, fn in REGISTRY.items():
                t0 = time.perf_counter()
                ys, Qs, dates, fold_names = [], [], [], []
                for f in folds:
                    assert_dev_only(d.index[f.train_idx], "train"); assert_dev_only(d.index[f.test_idx], "eval")
                    Q = fn(d, f.train_idx, f.test_idx, h, cols, cfg["seed"])
                    keep = valid[f.test_idx]
                    ys.append(d[f"y_h{h}"].to_numpy()[f.test_idx][keep]); Qs.append(Q[keep])
                    dates.append(d.index[f.test_idx][keep]); fold_names += [f.name] * int(keep.sum())
                y, Q = np.concatenate(ys), np.vstack(Qs)
                Qc = aci(y, Q, TAUS, h=h)
                raw, cal = evaluate(y, Q, h), evaluate(y, Qc, h)
                preds = pd.DataFrame(np.c_[Q, Qc], columns=[f"q{t:g}" for t in TAUS] + [f"aci_q{t:g}" for t in TAUS])
                preds.insert(0, "y", y); preds.insert(0, "fold", fold_names); preds.insert(0, "date", np.concatenate(dates))
                el = time.perf_counter() - t0
                run = save_run("E0q", f"{sname}_h{h}_{model}", {**cfg, "sample": sname, "h": h, "model": model,
                               "taus": TAUS.tolist(), "aci": {"gamma": 0.005, "window": 250}},
                               {"raw": raw, "aci": cal}, preds, {"wall_seconds": round(el, 2)})
                for kind, m in (("raw", raw), ("aci", cal)):
                    summary.append({"sample": sname, "h": h, "model": model, "calib": kind, **m, "run": run.as_posix()})
                print(f"{sname} h={h} {model:9s} pinball raw={raw['pinball']*1e3:.3f}e-3 aci={cal['pinball']*1e3:.3f}e-3 "
                      f"cov90 raw={raw['cov_90']:.3f} aci={cal['cov_90']:.3f} VaR1% rate raw={raw['var1_rate']:.3f} "
                      f"aci={cal['var1_rate']:.3f} VaR5% raw={raw['var5_rate']:.3f} aci={cal['var5_rate']:.3f} ({el:.1f}s)", flush=True)
    Path("experiments/E0q_summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
