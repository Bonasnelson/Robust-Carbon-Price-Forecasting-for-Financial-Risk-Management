"""Unit, integration and end-to-end tests for the models, the trainer and the news pipeline (synthetic data, CPU)."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.models.nets import TAUS, CrossAttentionFusion, ForecastNet, GatedFusion, QuantileHead, TextOnlyNet, pinball_loss
from src.training.trainer import Batchable, load_checkpoint, make_windows, predict, save_checkpoint, train

B, L, D, K, M = 16, 20, 6, 10, 9
BASE = dict(window=L, hidden=8, dropout=0.0, lr=3e-3, weight_decay=0.0, batch_size=32, max_epochs=40,
            patience=10, clip=1.0, h=1, target_channel=0)


def batch(n=B, text=False, seed=0):
    g = np.random.default_rng(seed)
    b = Batchable(g.normal(size=(n, L, D)).astype(np.float32), g.normal(size=n).astype(np.float32))
    if text:
        b.n = g.normal(size=(n, K, M)).astype(np.float32)
        b.mask = (g.random((n, K)) > 0.3).astype(np.float32)
    return b


# ---------- shapes and monotonicity ----------
@pytest.mark.parametrize("norm", ["standard", "revin", "dain", "edain_global", "edain_local"])
@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_forecastnet_shapes_and_monotone_quantiles(norm, cell):
    net = ForecastNet(D, dict(BASE, norm=norm, cell=cell))
    b = batch()
    q = net(torch.tensor(b.x))
    assert q.shape == (B, len(TAUS)) and torch.isfinite(q).all()
    assert (q[:, 1:] >= q[:, :-1]).all()


@pytest.mark.parametrize("fusion", ["concat", "gated", "xattn"])
def test_fusion_models_shapes(fusion):
    net = ForecastNet(D, dict(BASE, norm="standard", cell="gru", fusion=fusion, text_window=K), m=M)
    b = batch(text=True)
    q = net(torch.tensor(b.x), torch.tensor(b.n), torch.tensor(b.mask))
    assert q.shape == (B, len(TAUS)) and (q[:, 1:] >= q[:, :-1]).all()


def test_text_only_model_ignores_numeric_input():
    net = TextOnlyNet(M, dict(BASE)).eval()
    b = batch(text=True)
    q1 = net(torch.tensor(b.x), torch.tensor(b.n), torch.tensor(b.mask))
    q2 = net(torch.zeros_like(torch.tensor(b.x)), torch.tensor(b.n), torch.tensor(b.mask))
    assert torch.allclose(q1, q2)


def test_cross_attention_without_news_leaves_numeric_state_unchanged():
    f = CrossAttentionFusion(8, M, K)
    h = torch.randn(4, 8)
    out = f(h, None, torch.randn(4, K, M), torch.zeros(4, K))
    assert torch.allclose(out, h)


def test_gated_fusion_starts_mostly_closed():
    f = GatedFusion(8, 16)
    f(torch.randn(64, 8), torch.randn(64, 16))
    assert f.last_gate.mean() < 0.25  # sigmoid(-2) is about 0.12 at init


def test_quantile_head_never_crosses_under_extreme_weights():
    head = QuantileHead(4, dropout=0.0)
    with torch.no_grad():
        head.lin.weight.normal_(0, 100)
    q = head(torch.randn(100, 4) * 100)
    assert (q[:, 1:] >= q[:, :-1]).all()


# ---------- training ----------
def test_training_learns_a_learnable_signal():
    g = np.random.default_rng(0)
    x = g.normal(size=(600, L, D)).astype(np.float32)
    y = (x[:, -1, 0] * 1.5 + 0.1 * g.normal(size=600)).astype(np.float32)  # y depends on the last input
    tr, va = Batchable(x[:500], y[:500]), Batchable(x[500:], y[500:])
    model, info = train(dict(BASE, norm="standard", cell="gru"), tr, va, D, 0, seed=0)
    q = predict(model, va)
    base = pinball_loss(torch.zeros(100, len(TAUS)), torch.tensor(va.y)).item()
    assert info["best_val_pinball"] < 0.5 * base
    assert np.corrcoef(q[:, 3], va.y)[0, 1] > 0.9


def test_training_is_reproducible_with_same_seed():
    tr, va = batch(200, seed=1), batch(50, seed=2)
    cfg = dict(BASE, norm="edain_global", cell="gru", max_epochs=5)
    m1, _ = train(cfg, tr, va, D, 0, seed=7)
    m2, _ = train(cfg, tr, va, D, 0, seed=7)
    assert np.allclose(predict(m1, va), predict(m2, va))


def test_checkpoint_roundtrip_gives_identical_predictions(tmp_path):
    tr, va = batch(100, seed=3), batch(30, seed=4)
    cfg = dict(BASE, norm="edain_global", cell="lstm", max_epochs=3)
    model, _ = train(cfg, tr, va, D, 0, seed=0)
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, cfg, {"d": D, "m": 0})
    model2, ck = load_checkpoint(path)
    assert np.allclose(predict(model, va), predict(model2, va))
    assert torch.equal(model.norm.mu_hat, model2.norm.mu_hat)  # the EDAIN running mean is persisted


# ---------- windows ----------
def test_windows_end_at_origin_and_are_causal():
    Z = np.arange(50, dtype=np.float32).reshape(-1, 1)
    w = make_windows(Z, np.array([19, 30]), 20)
    assert w[0, -1, 0] == 19 and w[0, 0, 0] == 0 and w[1, -1, 0] == 30
    with pytest.raises(AssertionError):
        make_windows(Z, np.array([5]), 20)


# ---------- news pipeline ----------
def _fake_news():
    days = pd.DatetimeIndex(["2021-01-04", "2021-01-05", "2021-01-07", "2021-01-08"])
    arts = pd.DataFrame({
        "title": ["EU carbon auction draws strong demand today", "Parliament backs Fit for 55 reform package",
                  "Gas prices surge as coal returns", "Weekend article about carbon market news",
                  "Late article seen after last auction day"],
        "seendate": pd.to_datetime(["2021-01-04T10:00:00Z", "2021-01-05T23:59:00Z", "2021-01-06T08:00:00Z",
                                    "2021-01-08T12:00:00Z", "2021-01-09T09:00:00Z"], utc=True)})
    n = len(arts)
    enc = pd.DataFrame({"clim_det_yes": np.ones(n), "finbert_positive": [0.9, 0.1, 0.2, 0.5, 0.5],
                        "finbert_negative": [0.05, 0.8, 0.7, 0.2, 0.2], "clim_sent_opportunity": np.full(n, 0.5),
                        "clim_sent_risk": np.full(n, 0.2),
                        **{f"emb_{i}": np.full(n, float(i == 0)) for i in range(384)}})
    return days, arts, enc


def test_daily_news_respects_cutoff_and_rolls_forward():
    from src.nlp.news import daily_features
    days, arts, enc = _fake_news()
    out = daily_features(arts, enc, days)
    assert out.loc["2021-01-04", "news_count"] == pytest.approx(np.log1p(1))
    # an article seen at 23:59 UTC on 01-05 belongs to 01-05, not later
    assert out.loc["2021-01-05", "news_fin_sent"] == pytest.approx(0.1 - 0.8)
    # an article from 01-06 (no auction) rolls into the next auction day, 01-07
    assert out.loc["2021-01-07", "news_count"] == pytest.approx(np.log1p(1))
    # an article seen after the last auction day is dropped, never assigned backwards
    assert out.loc["2021-01-08", "news_count"] == pytest.approx(np.log1p(1))


def test_daily_news_row_t_unaffected_by_later_articles():
    from src.nlp.news import daily_features
    days, arts, enc = _fake_news()
    base = daily_features(arts, enc, days)
    arts2 = arts.copy(); arts2.loc[3, "title"] = "Totally different later headline about auctions"
    enc2 = enc.copy(); enc2.loc[3, "finbert_positive"] = 0.0
    changed = daily_features(arts2, enc2, days)
    pd.testing.assert_frame_equal(base.loc[:"2021-01-07"], changed.loc[:"2021-01-07"])


def test_event_tags():
    from src.nlp.news import event_tags
    t = event_tags(pd.Series(["Court rules on VAT fraud in carbon permits", "MSR reform tightens supply"]))
    assert t.loc[0, "ev_legal"] == 1.0 and t.loc[1, "ev_reform"] == 1.0 and t.loc[0, "ev_reform"] == 0.0


def test_daily_news_marks_days_before_coverage_as_missing():
    from src.nlp.news import daily_features
    days, arts, enc = _fake_news()
    out = daily_features(arts, enc, days, coverage_start=pd.Timestamp("2021-01-05"))
    assert out.loc["2021-01-04"].isna().all()                     # outside coverage: NaN, not "no news"
    assert out.loc["2021-01-05", "news_count"] == pytest.approx(np.log1p(1))


def test_news_matrix_neutral_outside_coverage_and_shuffle_stays_inside(tmp_path, monkeypatch):
    import src.training.run_neural as rn
    g = np.random.default_rng(0)
    idx = pd.bdate_range("2020-06-01", periods=400)
    nd = pd.DataFrame({"news_count": g.random(400), "no_news": (g.random(400) < 0.3).astype(float),
                       **{f"emb_{i}": g.normal(size=400) for i in range(8)}}, index=idx)
    nd.iloc[:150] = np.nan                                        # first 150 days: no coverage
    path = tmp_path / "nd.parquet"; nd.to_parquet(path)
    monkeypatch.setattr(rn, "NEWS_DAILY", path)
    fit = np.arange(0, 300)
    N, has = rn.news_matrix(idx, fit, 4, "none", 0)
    assert np.all(N[:150] == 0) and np.all(has[:150] == 0)
    assert abs(N[150:300, 0].mean()) < 1e-6                       # z-scored on covered training rows only
    Ns, hs = rn.news_matrix(idx, fit, 4, "shuffle", 0)
    assert np.all(Ns[:150] == 0) and hs[150:].sum() == has[150:].sum()
