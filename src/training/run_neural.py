"""Neural experiment runner (E1-E11) on the walk-forward folds.

    python -m src.training.run_neural --config configs/experiments/E1.yaml [--smoke] [--device cuda]
            [--arms a,b] [--seeds 0,1] [--mode dev|test]

Config: exp_id, horizons, samples, seeds, base (model/training settings), arms: {name: overrides}.
Per (arm, sample, h): for each fold and seed -> fit the scaler on training rows, build windows, train,
predict -> quantiles in return units. Per-seed and seed-ensemble predictions and metrics are logged
under experiments/runs/<exp_id>/<arm>__<sample>_h<h>/.
In test mode the frozen lock is verified first, and the folds are the test years.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import PCA

from src.evaluation.calibration import aci
from src.evaluation.metrics import point_metrics
from src.evaluation.probabilistic import prob_metrics, var_backtest
from src.models.nets import TAUS
from src.preprocessing.features import feature_columns, make_dataset
from src.preprocessing.scaling import FeatureScaler
from src.preprocessing.splits import train_val_split, walk_forward
from src.training import protocol
from src.training.runlog import save_run
from src.training.trainer import Batchable, make_windows, predict, save_checkpoint, train

TAU = np.array(TAUS)
NEWS_DAILY = Path("data/processed/news_daily.parquet")


# ----------------------------------------------------------------------------- news features
def news_matrix(index: pd.DatetimeIndex, fit_rows: np.ndarray, n_pca: int, placebo: str, seed: int):
    """Daily news vectors aligned to `index`: scalar features z-scored on fit_rows, plus the PCA of the
    embedding fitted on fit_rows only. Returns (N (n, m) float32, has_news (n,) float32)."""
    nd = pd.read_parquet(NEWS_DAILY).reindex(index)
    cov = nd["no_news"].notna().to_numpy()                       # inside the news coverage (D-035)
    has = ((nd["no_news"] == 0).to_numpy() & cov).astype(np.float32)
    nd = nd.fillna(0.0)
    emb_cols = [c for c in nd.columns if c.startswith("emb_")]
    sc_cols = [c for c in nd.columns if not c.startswith("emb_") and c != "no_news"]
    fit_c = fit_rows[cov[fit_rows]]
    assert len(fit_c) > 50, "too few covered news rows in the training window for this fold"
    S = nd[sc_cols].to_numpy(np.float64)
    mu, sd = S[fit_c].mean(0), S[fit_c].std(0) + 1e-8
    S = (S - mu) / sd
    S[~cov] = 0.0                                                # outside coverage: neutral, not "quiet day"
    E = nd[emb_cols].to_numpy(np.float64)
    fit_e = fit_rows[has[fit_rows] > 0]
    pca = PCA(n_components=n_pca, random_state=0).fit(E[fit_e])
    P = pca.transform(E) * has[:, None]
    P = P / (P[fit_e].std(0) + 1e-8)
    N = np.c_[S, P, has].astype(np.float32)
    if placebo == "shuffle":   # permute news rows among covered dates (the mask moves with them)
        ci = np.flatnonzero(cov)
        perm = ci[np.random.default_rng(1000 + seed).permutation(len(ci))]
        N[ci], has[ci] = N[perm], has[perm]
    elif placebo == "lag60":   # stale news: what happened 60 auction days earlier
        N, has = np.roll(N, 60, axis=0), np.roll(has, 60)
        N[:60], has[:60] = 0.0, 0.0
    return N, has


def text_windows(N, has, origins, k):
    idx = origins[:, None] + np.arange(-k + 1, 1)[None, :]
    return N[idx], has[idx]


# ----------------------------------------------------------------------------- one fold
def run_fold(d, cols, cfg, fold, h, seed, device, sample_start_pos, ckpt_path=None):
    L, k = cfg["window"], cfg.get("text_window", 10)
    need_text = cfg.get("fusion", "none") != "none" or cfg.get("model") == "text_only"
    valid = d[f"y_h{h}_valid"].to_numpy()
    lo = sample_start_pos + max(L, k) - 1
    tr_all = fold.train_idx[(fold.train_idx >= lo)]
    fit_idx, val_idx = train_val_split(tr_all, cfg.get("val_frac", 0.15), h)
    fit_idx, val_idx = fit_idx[valid[fit_idx]], val_idx[valid[val_idx]]
    te = fold.test_idx[valid[fold.test_idx]]

    fit_rows = np.arange(sample_start_pos, tr_all.max() + 1)      # rows whose features the scaler may see
    X = d[cols]
    scaler = FeatureScaler(cfg["scaling"]).fit(X, fit_rows)
    Z, _ = scaler.transform(X)
    y = d[f"y_h{h}"].to_numpy()
    sigma_y = float(np.std(y[fit_idx]))
    ys = (y / sigma_y).astype(np.float32)

    model_cfg = dict(cfg, h=h, target_channel=cols.index("ret_lag0"))
    if cfg["norm"] == "revin":
        feat_scale = float(scaler.sd_["ret_lag0"])  # scale_only: z = r / sd_r
        model_cfg["norm_kw"] = {**cfg.get("norm_kw", {}), "out_scale": feat_scale / sigma_y}

    def pack(idx, N=None, H=None):
        b = Batchable(make_windows(Z, idx, L), ys[idx])
        if need_text:
            b.n, b.mask = text_windows(N, H, idx, k)
        return b

    N = H = None
    m = 0
    if need_text:
        N, H = news_matrix(d.index, fit_rows, cfg.get("n_pca", 16), cfg.get("news_placebo", "none"), seed)
        m = N.shape[1]
    tr_b, va_b, te_b = pack(fit_idx, N, H), pack(val_idx, N, H), pack(te, N, H)

    if cfg.get("fusion") == "late":
        num_cfg = dict(model_cfg, fusion="none")
        txt_cfg = dict(model_cfg, model="text_only")
        m_num, info_n = train(num_cfg, tr_b, va_b, len(cols), m, seed, device)
        m_txt, info_t = train(txt_cfg, tr_b, va_b, len(cols), m, seed, device)
        qv_n, qv_t = predict(m_num, va_b, device), predict(m_txt, va_b, device)
        grid = np.linspace(0, 1, 11)
        losses = [prob_metrics(va_b.y, np.sort(p * qv_n + (1 - p) * qv_t, 1), TAU)["pinball"] for p in grid]
        pi = float(grid[int(np.argmin(losses))])
        q = pi * predict(m_num, te_b, device) + (1 - pi) * predict(m_txt, te_b, device)
        info = {"late_pi": pi, "num": info_n, "txt": info_t, "train_seconds": info_n["train_seconds"] + info_t["train_seconds"]}
        model = m_num
    else:
        model, info = train(model_cfg, tr_b, va_b, len(cols), m, seed, device)
        t0 = time.perf_counter()
        q = predict(model, te_b, device)
        info["infer_seconds"] = round(time.perf_counter() - t0, 4)
        if getattr(getattr(model, "fusion", None), "last_gate", None) is not None:
            info["mean_gate"] = float(model.fusion.last_gate.mean())
    if ckpt_path is not None:
        save_checkpoint(ckpt_path, model, model_cfg, {"d": len(cols), "m": m, "sigma_y": sigma_y,
                        "scaler_mean": scaler.mean_.to_dict(), "scaler_sd": scaler.sd_.to_dict()})
    return te, np.sort(q, axis=1) * sigma_y, info


# ----------------------------------------------------------------------------- evaluation helpers
def evaluate(y, Q, y_train_abs_mean, h):
    m = prob_metrics(y, Q, TAU)
    med = Q[:, int(np.where(TAU == 0.5)[0][0])]
    pm = point_metrics(y, med, [1.0])
    pm["mase"] = float(np.mean(np.abs(y - med) / y_train_abs_mean))
    m.update({f"pt_{k}": v for k, v in pm.items()})
    step = h  # non-overlapping origins for the VaR backtests at h > 1 (D-025)
    for a in (0.01, 0.05):
        kk = int(np.where(TAU == a)[0][0])
        bt = var_backtest(y[::step], Q[::step, kk], a)
        m.update({f"var{int(a * 100)}_rate": bt["rate"], f"var{int(a * 100)}_p_pof": bt["p_pof"],
                  f"var{int(a * 100)}_p_cc": bt["p_cc"]})
    return m


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true", help="1 fold, 1 seed, 3 epochs: plumbing check only")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--arms", default=None)
    p.add_argument("--seeds", default=None)
    p.add_argument("--horizons", default=None)
    p.add_argument("--samples", default=None)
    p.add_argument("--mode", choices=["dev", "test"], default="dev")
    a = p.parse_args()

    cfg_all = yaml.safe_load(Path(a.config).read_text())
    exp = cfg_all["exp_id"] + ("_smoke" if a.smoke else "") + ("_TEST" if a.mode == "test" else "")
    if a.mode == "test":
        protocol.verify_frozen()
        years = protocol.TEST_YEARS
    else:
        years = cfg_all.get("test_years", protocol.DEV_TEST_YEARS)
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else cfg_all["seeds"]
    horizons = [int(x) for x in a.horizons.split(",")] if a.horizons else cfg_all["horizons"]
    samples = {k: v for k, v in cfg_all["samples"].items() if not a.samples or k in a.samples.split(",")}
    arms = {k: v for k, v in cfg_all["arms"].items() if not a.arms or k in a.arms.split(",")}
    if a.smoke:
        seeds, years = seeds[:1], years[-1:]

    d = make_dataset(pd.read_parquet(cfg_all.get("panel", "data/processed/panel.parquet")), (1, 5), 7)
    summary_path = Path(f"experiments/{exp}_summary.json")
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else []

    for arm, over in arms.items():
        for sname, scfg in samples.items():
            if over.get("fusion", cfg_all["base"].get("fusion", "none")) != "none" or over.get("model") == "text_only":
                if not NEWS_DAILY.exists():
                    print(f"SKIP {arm} {sname}: {NEWS_DAILY} not built yet"); continue
            cols = feature_columns(d, use_ttf=scfg["use_ttf"])
            start_pos = int(np.searchsorted(d.index, pd.Timestamp(scfg["start"])))
            for h in horizons:
                # base -> per-horizon tuned backbone (base_by_h, from the Phase 7 grid) -> arm overrides
                arm_over = {k: v for k, v in over.items() if k != "by_h"}
                cfg = {**cfg_all["base"], **cfg_all.get("base_by_h", {}).get(h, {}), **arm_over,
                       **over.get("by_h", {}).get(h, {})}
                if a.smoke:
                    cfg["max_epochs"] = 3
                folds = walk_forward(d.index, years, h=h, sample_start=scfg["start"])
                t_run = time.perf_counter()
                per_seed, infos = {}, []
                for seed in seeds:
                    parts = []
                    for f in folds:
                        if a.mode == "dev":
                            protocol.assert_dev_only(d.index[f.train_idx], "train")
                            protocol.assert_dev_only(d.index[f.test_idx], "eval")
                        ck = Path(f"checkpoints/{exp}/{arm}/{sname}_h{h}/{f.name}_s{seed}.pt")
                        te, Q, info = run_fold(d, cols, cfg, f, h, seed, a.device, start_pos, ck)
                        y_tr = d[f"y_h{h}"].to_numpy()[f.train_idx][d[f"y_h{h}_valid"].to_numpy()[f.train_idx]]
                        parts.append(pd.DataFrame({"date": d.index[te], "fold": f.name, "y": d[f"y_h{h}"].to_numpy()[te],
                                                   "scale": np.mean(np.abs(y_tr)),
                                                   **{f"q{t:g}": Q[:, j] for j, t in enumerate(TAU)}}))
                        infos.append({"seed": seed, "fold": f.name, **info})
                        print(f"  {arm} {sname} h={h} fold={f.name} seed={seed}: val={info.get('best_val_pinball', float('nan')):.4f} "
                              f"ep={info.get('epochs', '-')} {info['train_seconds']}s", flush=True)
                    per_seed[seed] = pd.concat(parts, ignore_index=True)
                qcols = [f"q{t:g}" for t in TAU]
                base = per_seed[seeds[0]]
                ens = base.copy()
                ens[qcols] = np.sort(np.mean([per_seed[s][qcols].to_numpy() for s in seeds], axis=0), axis=1)
                y, sc = base["y"].to_numpy(), base["scale"].to_numpy()
                seed_metrics = {s: evaluate(y, per_seed[s][qcols].to_numpy(), sc, h) for s in seeds}
                ens_m = evaluate(y, ens[qcols].to_numpy(), sc, h)
                ens_aci = evaluate(y, aci(y, ens[qcols].to_numpy(), TAU, h=h), sc, h)
                keys = ["pinball", "crps_q", "cov_90", "pt_rmse", "pt_mae", "pt_mase", "pt_r2_oos", "pt_dir_acc"]
                seed_stats = {k: {"mean": float(np.mean([seed_metrics[s][k] for s in seeds])),
                                  "sd": float(np.std([seed_metrics[s][k] for s in seeds], ddof=1)) if len(seeds) > 1 else 0.0}
                              for k in keys}
                fold_m = {fn: evaluate(g["y"].to_numpy(), g[qcols].to_numpy(), g["scale"].to_numpy(), h)["pinball"]
                          for fn, g in ens.groupby("fold")}
                preds = ens.copy()
                for s in seeds:
                    preds[[f"s{s}_{c}" for c in qcols]] = per_seed[s][qcols].to_numpy()
                elapsed = time.perf_counter() - t_run
                run = save_run(exp, f"{arm}__{sname}_h{h}", {**cfg, "arm": arm, "sample": sname, "h": h, "seeds": seeds,
                               "years": years, "features": cols, "device": a.device},
                               {"ensemble": ens_m, "ensemble_aci": ens_aci, "seed_stats": seed_stats,
                                "fold_pinball": fold_m, "per_seed": seed_metrics, "fits": infos},
                               preds, {"wall_seconds": round(elapsed, 1)})
                summary.append({"arm": arm, "sample": sname, "h": h, "n_seeds": len(seeds),
                                **{f"ens_{k}": ens_m[k] for k in keys + ["var1_rate", "var5_rate", "var1_p_cc", "var5_p_cc"]},
                                **{f"seed_{k}_sd": seed_stats[k]["sd"] for k in ("pinball", "pt_rmse")},
                                "fold_pinball": fold_m, "wall_seconds": round(elapsed, 1),
                                "mean_epochs": float(np.mean([i.get("epochs", np.nan) for i in infos])),
                                "run": run.as_posix()})
                summary_path.write_text(json.dumps(summary, indent=1, default=float))
                print(f"{arm} {sname} h={h}: ens pinball={ens_m['pinball'] * 1e3:.3f}e-3 rmse={ens_m['pt_rmse']:.5f} "
                      f"r2oos={ens_m['pt_r2_oos']:+.4f} cov90={ens_m['cov_90']:.3f} ({elapsed:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
