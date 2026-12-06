"""Protocol guards (test-period isolation, freeze lock) and probabilistic / VaR evaluation."""
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.probabilistic import (block_bootstrap_ci, christoffersen, kupiec_pof, pinball,
                                          prob_metrics, var_backtest)
from src.training import protocol
from src.training.protocol import ProtocolError, assert_dev_only

TAUS = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])


# ---------- protocol ----------
def test_dev_guard_rejects_test_period_dates():
    assert_dev_only(pd.date_range("2019-01-01", "2022-12-31"))
    with pytest.raises(ProtocolError):
        assert_dev_only(pd.date_range("2022-12-20", "2023-01-03"))


def test_freeze_and_verify_detects_changes(tmp_path):
    folder, lock = tmp_path / "final", tmp_path / "FROZEN.lock"
    folder.mkdir()
    (folder / "E3.yaml").write_text("h: 1\n")
    with pytest.raises(ProtocolError):
        protocol.verify_frozen(folder, lock)  # not frozen yet
    protocol.freeze(folder, lock)
    protocol.verify_frozen(folder, lock)  # unchanged: passes
    with pytest.raises(ProtocolError):
        protocol.freeze(folder, lock)  # cannot freeze twice
    (folder / "E3.yaml").write_text("h: 5\n")
    with pytest.raises(ProtocolError):
        protocol.verify_frozen(folder, lock)


# ---------- pinball / calibration ----------
def test_pinball_hand_computed():
    pl = pinball([1.0], np.array([[0.0, 2.0]]), [0.1, 0.9])
    assert pl[0, 0] == pytest.approx(0.1 * 1.0)      # y above q: tau * e
    assert pl[0, 1] == pytest.approx((0.9 - 1) * -1.0)  # y below q: (tau - 1) * e


def test_true_quantiles_are_calibrated_and_beat_wrong_ones():
    from scipy import stats
    rng = np.random.default_rng(0)
    y = rng.standard_t(4, 20000) * 0.02
    true_q = np.tile(stats.t.ppf(TAUS, 4) * 0.02, (len(y), 1))
    wide_q = true_q * 2
    m_true, m_wide = prob_metrics(y, true_q, TAUS), prob_metrics(y, wide_q, TAUS)
    for t in TAUS:
        assert abs(m_true[f"hit_{t:g}"] - t) < 0.01
    assert m_true["pinball"] < m_wide["pinball"]
    assert abs(m_true["cov_90"] - 0.90) < 0.01


# ---------- VaR backtests ----------
def test_kupiec_accepts_correct_rate_and_rejects_wrong_rate():
    rng = np.random.default_rng(1)
    ok = rng.random(2000) < 0.05
    bad = rng.random(2000) < 0.12
    assert kupiec_pof(ok, 0.05)["p_pof"] > 0.05
    assert kupiec_pof(bad, 0.05)["p_pof"] < 1e-6


def test_christoffersen_detects_clustered_exceptions():
    hits = np.zeros(1000, bool)
    for s in range(0, 1000, 100):
        hits[s:s + 5] = True  # rate 5% but heavily clustered
    r = christoffersen(hits, 0.05)
    assert r["p_pof"] > 0.5 and r["p_ind"] < 1e-6 and r["p_cc"] < 1e-6


def test_var_backtest_counts_lower_tail_exceptions():
    y = np.array([-0.05, 0.01, -0.01, -0.03])
    r = var_backtest(y, np.full(4, -0.02), 0.05)
    assert r["exceptions"] == 2


# ---------- bootstrap ----------
def test_block_bootstrap_ci_contains_mean_and_widens_with_dependence():
    rng = np.random.default_rng(0)
    iid = rng.normal(size=1000)
    ar = np.zeros(1000)
    for t in range(1, 1000):
        ar[t] = 0.8 * ar[t - 1] + rng.normal()
    m, lo, hi = block_bootstrap_ci(iid, block=1)
    assert lo < m < hi
    _, lo_b1, hi_b1 = block_bootstrap_ci(ar, block=1)
    _, lo_b20, hi_b20 = block_bootstrap_ci(ar, block=20)
    assert (hi_b20 - lo_b20) > 1.5 * (hi_b1 - lo_b1)


# ---------- ACI ----------
def test_aci_repairs_too_narrow_quantiles():
    from scipy import stats
    from src.evaluation.calibration import aci
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.02, 3000)
    narrow = np.tile(stats.norm.ppf(TAUS) * 0.01, (len(y), 1))  # SD understated by half
    cal = aci(y, narrow, TAUS, h=1, gamma=0.01)
    tail = slice(1000, None)  # after burn-in
    k05 = int(np.where(TAUS == 0.05)[0][0])
    raw_rate = np.mean(y[tail] < narrow[tail, k05])
    cal_rate = np.mean(y[tail] < cal[tail, k05])
    assert raw_rate > 0.15 and abs(cal_rate - 0.05) < 0.02
    assert np.all(np.diff(cal, axis=1) >= 0)  # no crossing


def test_aci_with_delay_uses_only_matured_outcomes():
    from src.evaluation.calibration import aci
    y = np.zeros(200); Q = np.tile(np.linspace(-1, 1, len(TAUS)), (200, 1))
    y2 = y.copy(); y2[150:] = 100.0  # future outcomes changed
    a1 = aci(y, Q, TAUS, h=5, min_scores=10)
    a2 = aci(y2, Q, TAUS, h=5, min_scores=10)
    assert np.allclose(a1[:155], a2[:155])  # origin t only sees outcomes of origins <= t-5
