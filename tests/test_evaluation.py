"""Metrics and DM test against hand-computed values."""
import numpy as np
import pytest

from src.evaluation.dm_test import dm_diff, dm_test, holm
from src.evaluation.metrics import directional, mae, mase, point_metrics, r2_oos, rmse


def test_point_metrics_hand_computed():
    y = np.array([0.01, -0.02, 0.03, 0.00])
    f = np.array([0.00, -0.01, 0.01, 0.01])
    # errors: 0.01, -0.01, 0.02, -0.01
    assert rmse(y, f) == pytest.approx(np.sqrt((1e-4 + 1e-4 + 4e-4 + 1e-4) / 4))
    assert mae(y, f) == pytest.approx(0.0125)
    assert mase(y, f, y_train=[0.02, -0.03]) == pytest.approx(0.0125 / 0.025)
    assert r2_oos(y, f) == pytest.approx(1 - 7e-4 / 14e-4)


def test_zero_forecast_is_the_random_walk_reference():
    y = np.random.default_rng(1).normal(0, 0.02, 200)
    assert r2_oos(y, np.zeros_like(y)) == 0.0


def test_directional_excludes_zero_forecasts():
    y = np.array([0.01, -0.01, 0.02, -0.03])
    f = np.array([0.02, 0.01, 0.0, -0.01])
    dmet = directional(y, f)
    assert dmet["dir_coverage"] == 0.75
    assert dmet["dir_acc"] == pytest.approx(2 / 3)
    assert dmet["up_precision"] == pytest.approx(0.5) and dmet["up_recall"] == pytest.approx(1.0)


def test_dm_identical_forecasts_is_degenerate():
    e = np.random.default_rng(0).normal(size=100)
    assert np.isnan(dm_test(e, e)["dm"])


def test_dm_hand_computed_h1():
    e1 = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    e2 = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    d = e1 ** 2 - e2 ** 2  # [-3, 0, -3, 0, -3, 0], mean -1.5, var (1/n) = 2.25
    n = 6
    dm_raw = -1.5 / np.sqrt(2.25 / n)
    hln = np.sqrt((n + 1 - 2 + 0) / n)
    r = dm_test(e1, e2, h=1)
    assert r["dm"] == pytest.approx(hln * dm_raw)
    assert r["dm"] < 0  # model 1 is better


def test_dm_detects_clearly_better_model():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 500)
    good = y + rng.normal(0, 0.3, 500)
    bad = y + rng.normal(0, 1.0, 500)
    r = dm_test(y - good, y - bad, h=5)
    assert r["dm"] < -5 and r["p_value"] < 1e-4


def test_holm_adjustment():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)  # monotone: max(0.06, 0.04)


def test_dm_diff_matches_dm_test_on_squared_errors():
    g = np.random.default_rng(3)
    e1, e2 = g.normal(size=300), 1.1 * g.normal(size=300)
    for h in (1, 5):
        assert dm_diff(e1 ** 2 - e2 ** 2, h) == dm_test(e1, e2, h=h)
