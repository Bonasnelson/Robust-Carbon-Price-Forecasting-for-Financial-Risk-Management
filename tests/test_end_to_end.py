"""End-to-end: synthetic panel -> make_dataset -> walk-forward fold -> scaling -> windows -> train -> forecast
-> evaluate -> checkpoint save/reload gives identical forecasts. No downloads; CPU only."""
import numpy as np
import pandas as pd

from src.preprocessing.features import feature_columns, make_dataset
from src.preprocessing.splits import walk_forward
from src.training.run_neural import evaluate, run_fold
from src.training.trainer import Batchable, load_checkpoint, make_windows, predict


def synthetic_panel(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    vol = 0.02 * np.exp(np.cumsum(rng.normal(0, 0.05, n)).clip(-1, 1))
    p = pd.DataFrame({
        "eua_auction_price": 20 * np.exp(np.cumsum(rng.standard_t(4, n) * vol)),
        "eua_auction_volume": rng.uniform(1e6, 4e6, n), "eua_cover_ratio": rng.uniform(1.2, 3, n),
        "n_auctions": 1.0, "plat_de": (idx.day_of_week == 4).astype(float),
        "plat_pl": 0.0, "plat_eu": (idx.day_of_week != 4).astype(float)}, index=idx)
    for c in ["hh_gas", "brent", "coal", "stoxx50", "eurusd", "vix", "ttf_gas"]:
        p[c] = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    for c in ["us10y", "ecb_dfr"]:
        p[c] = 1 + np.cumsum(rng.normal(0, 0.01, n))
    p["gap_days"] = p.index.to_series().diff().dt.days
    p.index.name = "date"
    return p


def test_full_pipeline_fold_train_forecast_evaluate_reload(tmp_path):
    d = make_dataset(synthetic_panel(), (1, 5), 7)
    cols = feature_columns(d, use_ttf=True)
    fold = walk_forward(d.index, [2021], h=5, sample_start="2018-03-01")[0]
    start = int(np.searchsorted(d.index, pd.Timestamp("2018-03-01")))
    cfg = dict(window=10, hidden=8, layers=1, dropout=0.1, lr=1e-3, weight_decay=1e-4, batch_size=64,
               max_epochs=4, patience=3, val_frac=0.15, clip=1.0, fusion="none", cell="gru",
               scaling="scale_only", norm="edain_global")
    ck = tmp_path / "fold.pt"
    te, Q, info = run_fold(d, cols, cfg, fold, 5, seed=0, device="cpu", sample_start_pos=start, ckpt_path=ck)
    assert Q.shape == (len(te), 7) and np.isfinite(Q).all() and (np.diff(Q, axis=1) >= 0).all()
    assert d.index[te].min() >= pd.Timestamp("2021-01-01")
    y = d["y_h5"].to_numpy()[te]
    m = evaluate(y, Q, np.full(len(y), np.mean(np.abs(y))), 5)
    for k in ("pinball", "cov_90", "pt_rmse", "var5_rate"):
        assert np.isfinite(m[k])
    # reload the checkpoint and rebuild the test inputs from the stored scaler: identical forecasts
    model, meta = load_checkpoint(ck)
    Z = ((d[cols] / pd.Series(meta["scaler_sd"])).to_numpy(np.float32))
    Z = np.clip(np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0), -50, 50)
    q2 = np.sort(predict(model, Batchable(make_windows(Z, te, 10), np.zeros(len(te), np.float32))), 1) * meta["sigma_y"]
    assert np.allclose(q2, Q, atol=1e-5)
