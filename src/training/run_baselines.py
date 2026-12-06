"""Run the E0 baselines over walk-forward development folds and log every run.

    python -m src.training.run_baselines --config configs/experiments/E0_baselines.yaml

For each (sample, horizon, model): fit per fold, predict the fold's test year, then pool the four
folds. Metrics are reported pooled and per fold. DM-HLN tests against the random walk and against
AR are computed on the pooled out-of-sample errors.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines import ml, statistical
from src.evaluation.dm_test import dm_test
from src.evaluation.metrics import point_metrics
from src.preprocessing.features import feature_columns, make_dataset
from src.preprocessing.splits import walk_forward
from src.training.protocol import assert_dev_only
from src.training.runlog import save_run


def predict(model, d, tr, te, h, cols, seed):
    if model in statistical.REGISTRY:
        return statistical.REGISTRY[model](d, tr, te, h)
    if model == "ridge":
        return ml.ridge(d, tr, te, h, cols)
    if model == "lightgbm":
        return ml.lightgbm(d, tr, te, h, cols, seed=seed)
    raise ValueError(model)


def main() -> None:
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
            pooled: dict[str, pd.DataFrame] = {}
            for model in cfg["models"]:
                t0 = time.perf_counter()
                rows, fold_metrics = [], {}
                for f in folds:
                    assert_dev_only(d.index[f.train_idx], "train"); assert_dev_only(d.index[f.test_idx], "eval")
                    mu, sig = predict(model, d, f.train_idx, f.test_idx, h, cols, cfg["seed"])
                    keep = valid[f.test_idx]
                    te = f.test_idx[keep]
                    y = d[f"y_h{h}"].to_numpy()[te]
                    y_tr = d[f"y_h{h}"].to_numpy()[f.train_idx][valid[f.train_idx]]
                    fold_metrics[f.name] = point_metrics(y, mu[keep], y_tr, d["log_price"].to_numpy()[te])
                    rows.append(pd.DataFrame({"date": d.index[te], "fold": f.name, "y": y, "mu": mu[keep],
                                              "sigma": sig[keep] if sig is not None else np.nan,
                                              "train_mean_abs_y": np.mean(np.abs(y_tr))}))
                preds = pd.concat(rows, ignore_index=True)
                # pooled MASE: per-fold scales weighted by fold size, i.e. the mean of |e| / scale
                pm = point_metrics(preds["y"], preds["mu"], [1.0], None)
                pm["mase"] = float(np.mean(np.abs(preds["y"] - preds["mu"]) / preds["train_mean_abs_y"]))
                pooled[model] = preds
                elapsed = time.perf_counter() - t0
                metrics = {"pooled": pm, "folds": fold_metrics}
                run = save_run("E0", f"{sname}_h{h}_{model}",
                               {**cfg, "sample": sname, "h": h, "model": model, "features": cols},
                               metrics, preds, {"wall_seconds": round(elapsed, 2)})
                summary.append({"sample": sname, "h": h, "model": model, **{k: pm[k] for k in
                                ("n", "rmse", "mae", "mase", "r2_oos", "dir_acc")}, "sec": round(elapsed, 1),
                                "run": run.as_posix()})
                print(f"{sname} h={h} {model:12s} rmse={pm['rmse']:.5f} mae={pm['mae']:.5f} "
                      f"mase={pm['mase']:.3f} r2oos={pm['r2_oos']:+.4f} da={pm['dir_acc']:.3f}  ({elapsed:.1f}s)", flush=True)
            # DM-HLN: each model vs the random walk and vs AR (squared and absolute loss)
            rw = pooled["random_walk"]
            for model, pr in pooled.items():
                if model == "random_walk":
                    continue
                e = pr["y"] - pr["mu"]
                for ref in ("random_walk", "ar"):
                    if ref == model:
                        continue
                    er = pooled[ref]["y"] - pooled[ref]["mu"]
                    for loss in ("se", "ae"):
                        r = dm_test(e, er, h=h, loss=loss)
                        summary.append({"sample": sname, "h": h, "model": model, "dm_vs": ref, "loss": loss,
                                        "dm": r["dm"], "p_value": r["p_value"]})
    out = Path("experiments/E0_summary.json")
    out.write_text(json.dumps(summary, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
