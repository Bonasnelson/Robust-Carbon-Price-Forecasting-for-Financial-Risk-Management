"""Unit and leakage tests for alignment, targets, features and splits (synthetic data, no downloads)."""
import numpy as np
import pandas as pd
import pytest

from src.data.build import asof_join
from src.preprocessing.features import add_features, add_returns, add_targets, make_dataset
from src.preprocessing.splits import train_val_split, walk_forward


def synthetic_panel(n=120, seed=0):
    rng = np.random.default_rng(seed)
    # auction-like calendar: business days with some skipped, plus one 20-day pause
    days = pd.bdate_range("2020-01-01", periods=n + 30)
    keep = rng.random(len(days)) > 0.15
    idx = days[keep][:n]
    idx = idx.append(pd.DatetimeIndex([idx[-1] + pd.Timedelta(days=20)]))
    m = len(idx)
    price = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, m)))
    p = pd.DataFrame({
        "eua_auction_price": price,
        "eua_auction_volume": rng.integers(1e6, 4e6, m).astype(float),
        "eua_cover_ratio": rng.uniform(1.2, 3, m),
        "brent": 60 * np.exp(np.cumsum(rng.normal(0, 0.02, m))),
        "us10y": 2 + np.cumsum(rng.normal(0, 0.02, m)),
    }, index=idx)
    p["gap_days"] = p.index.to_series().diff().dt.days
    p.index.name = "date"
    return p


# ---------- as-of alignment ----------
def test_asof_join_uses_only_past_observations():
    base = pd.DatetimeIndex(["2021-01-04", "2021-01-06", "2021-01-08"])
    s = pd.Series([1.0, 2.0, 3.0], index=pd.DatetimeIndex(["2021-01-04", "2021-01-07", "2021-01-08"]))
    out = asof_join(base, s, "x", max_stale_days=5)
    assert out["x"].tolist() == [1.0, 1.0, 3.0]  # 01-06 must not see the 01-07 value


def test_asof_join_marks_stale_values_missing():
    base = pd.DatetimeIndex(["2021-01-04", "2021-02-04"])
    s = pd.Series([1.0], index=pd.DatetimeIndex(["2021-01-04"]))
    out = asof_join(base, s, "x", max_stale_days=5)
    assert out["x"].iloc[0] == 1.0 and np.isnan(out["x"].iloc[1])


# ---------- targets ----------
def test_targets_are_future_log_returns():
    d = add_targets(add_returns(synthetic_panel()), horizons=(1, 5))
    lp = d["log_price"].to_numpy()
    t = 10
    assert d["y_h1"].iloc[t] == pytest.approx(lp[t + 1] - lp[t])
    assert d["y_h5"].iloc[t] == pytest.approx(lp[t + 5] - lp[t])


def test_targets_across_long_gap_are_masked():
    d = add_targets(add_returns(synthetic_panel()), horizons=(1, 5))
    last_before_gap = len(d) - 2  # the final row comes after a 20-day pause
    assert not d["y_h1_valid"].iloc[last_before_gap]
    assert not d["y_h5_valid"].iloc[last_before_gap - 3]  # the 5-step window includes the pause
    assert not d["y_h1_valid"].iloc[-1]  # no future price at all


# ---------- leakage: features must not depend on the future ----------
def test_features_do_not_change_when_future_is_perturbed():
    p = synthetic_panel()
    t = 60
    base = make_dataset(p)
    q = p.copy()
    q.iloc[t + 1 :, q.columns.get_loc("eua_auction_price")] *= 3.0
    q.iloc[t + 1 :, q.columns.get_loc("brent")] *= 0.5
    pert = make_dataset(q)
    feat = [c for c in base.columns if not c.startswith("y_")]
    pd.testing.assert_frame_equal(base[feat].iloc[: t + 1], pert[feat].iloc[: t + 1])
    # ...while the targets at t must change, so the check is not trivially passing
    assert base["y_h1"].iloc[t] != pert["y_h1"].iloc[t]


def test_return_across_pause_is_zeroed_in_features():
    d = make_dataset(synthetic_panel())
    assert d["ret_lag0"].iloc[-1] == 0.0


# ---------- splits ----------
def test_walk_forward_folds_are_chronological_and_purged():
    idx = pd.bdate_range("2015-01-01", "2022-12-31")
    for h in (1, 5):
        folds = walk_forward(idx, [2019, 2020, 2021, 2022], h=h)
        assert [f.name for f in folds] == ["2019", "2020", "2021", "2022"]
        for f in folds:
            assert idx[f.train_idx].max() < idx[f.test_idx].min()
            # the purge leaves exactly h origins between the train end and the test start
            assert f.test_idx.min() - f.train_idx.max() == h + 1
            assert len(np.intersect1d(f.train_idx, f.test_idx)) == 0


def test_train_val_split_has_purge_gap():
    tr, va = train_val_split(np.arange(100), 0.2, h=5)
    assert tr.max() < va.min() and va.min() - tr.max() == 6 and len(va) == 20
