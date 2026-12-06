"""Tests that tie the normalisation code to the papers' equations and to causality."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.normalization.layers import DAIN, EDAIN, RevIN, build_normalizer, yeo_johnson
from src.preprocessing.scaling import FeatureScaler

torch.manual_seed(0)
B, T, D = 8, 20, 5


def x_batch(scale=1.0, shift=0.0):
    return torch.randn(B, T, D) * scale + shift


# ---------- Yeo-Johnson (Eq. 12) ----------
def test_yeo_johnson_identity_at_lambda_one():
    x = torch.linspace(-5, 5, 101)
    assert torch.allclose(yeo_johnson(x, torch.tensor(1.0)), x, atol=1e-6)


def test_yeo_johnson_matches_scipy():
    from scipy.stats import yeojohnson
    x = np.linspace(-4, 4, 41)
    for lam in (0.0, 0.5, 1.5, 2.0, -0.7):
        ours = yeo_johnson(torch.tensor(x, dtype=torch.float64), torch.tensor(lam, dtype=torch.float64)).numpy()
        assert np.allclose(ours, yeojohnson(x, lmbda=lam), atol=1e-5), lam


# ---------- EDAIN ----------
@pytest.mark.parametrize("mode", ["global", "local"])
def test_edain_shapes_finite_and_differentiable(mode):
    layer = EDAIN(D, mode)
    x = x_batch(3.0, 1.0).requires_grad_(True)
    y = layer(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.pow(2).mean().backward()
    for p in (layer.a, layer.b, layer.m, layer.c, layer.lam):
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_edain_constraints_hold_after_init():
    layer = EDAIN(D)
    assert torch.allclose(layer.alpha, torch.full((D,), 0.5))
    assert torch.allclose(layer.beta, torch.full((D,), 2.0), atol=1e-5)
    assert torch.allclose(layer.s, torch.ones(D), atol=1e-5)
    with torch.no_grad():
        layer.b.fill_(-50.0); layer.c.fill_(-50.0)
    assert (layer.beta >= 1.0).all() and (layer.s > 0).all()


def test_edain_global_near_identity_for_small_inputs_at_init():
    """With m=0, s=1, lambda=1 and |x - mu_hat| << beta, tanh is about linear, so EDAIN is about the identity."""
    layer = EDAIN(D, "global").eval()
    x = x_batch(0.01)
    assert torch.allclose(layer(x), x, atol=1e-4)


def test_edain_outlier_sublayer_bounds_extremes():
    layer = EDAIN(D, "global").eval()
    with torch.no_grad():
        layer.a.fill_(20.0)  # alpha -> 1: full winsorisation
    layer.enabled.update(shift=False, scale=False, power=False)
    x = torch.zeros(1, T, D); x[0, 5, 0] = 100.0
    assert layer(x).abs().max() <= layer.beta.max() + 1e-4  # |output| <= beta, since mu_hat = 0


def test_edain_global_mu_hat_updates_only_in_training():
    layer = EDAIN(D, "global")
    layer.train(); layer(x_batch(1.0, 5.0))
    mu_after_train = layer.mu_hat.clone()
    assert (mu_after_train > 3).all()
    layer.eval(); layer(x_batch(1.0, -100.0))
    assert torch.equal(layer.mu_hat, mu_after_train)


def test_edain_global_mu_hat_is_cumulative_mean_eq26():
    layer = EDAIN(D, "global").train()
    x1, x2 = x_batch(1.0, 2.0), x_batch(1.0, -1.0)
    layer(x1); layer(x2)
    expected = torch.cat([x1, x2]).reshape(-1, D).mean(0)
    assert torch.allclose(layer.mu_hat, expected, atol=1e-5)


def test_edain_local_is_invariant_to_per_window_level_shift_at_init():
    layer = EDAIN(D, "local").eval()
    x = x_batch(2.0)
    shift = torch.randn(B, 1, D) * 50
    assert torch.allclose(layer(x), layer(x + shift), atol=1e-3)


def test_edain_param_groups_cover_all_params_with_multipliers():
    layer = EDAIN(D, "global")
    groups = layer.param_groups(1e-3)
    ids = {id(p) for g in groups for p in g["params"]}
    assert ids == {id(p) for p in layer.parameters()}
    assert {g["lr"] for g in groups} == {1e-3 * 1e2, 1e-3 * 1e-2, 1e-3 * 10.0}


# ---------- DAIN / RevIN ----------
def test_dain_full_mode_at_init_standardises_then_gates():
    layer = DAIN(D)
    with torch.no_grad():
        layer.gating_layer.weight.zero_(); layer.gating_layer.bias.fill_(50.0)  # gate -> 1
    x = x_batch(3.0, 7.0)
    y = layer(x)
    assert torch.allclose(y.mean(1), torch.zeros(B, D), atol=1e-4)
    assert torch.allclose((y ** 2).mean(1), torch.ones(B, D), atol=1e-3)


def test_revin_roundtrip_of_target_channel():
    layer = RevIN(D, target_channel=0, h=5)
    x = x_batch(0.02, 0.001)
    z = layer(x)
    assert torch.allclose(z.mean(1), torch.zeros(B, D), atol=1e-5)
    mu = x[:, :, 0].mean(1, keepdim=True)
    out = layer.denorm(torch.zeros(B, 1), x)  # normalised 0 -> h * window mean
    assert torch.allclose(out, 5 * mu, atol=1e-6)


@pytest.mark.parametrize("kind", ["standard", "rolling", "revin", "dain", "edain_global", "edain_local"])
def test_factory_builds_every_kind(kind):
    layer = build_normalizer(kind, D, target_channel=0, h=1)
    assert layer(x_batch()).shape == (B, T, D)


# ---------- preprocessing scalers ----------
def test_standard_scaler_uses_training_rows_only():
    X = pd.DataFrame({"a": np.r_[np.zeros(50), np.full(50, 100.0)]})
    sc = FeatureScaler("standard").fit(X, np.arange(50))
    assert sc.mean_["a"] == 0.0  # the test rows (100s) did not enter the fit


def test_rolling_scaler_is_causal():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=400)})
    Z1, _ = FeatureScaler("rolling").transform(X)
    X2 = X.copy(); X2.iloc[300:] *= 10
    Z2, _ = FeatureScaler("rolling").transform(X2)
    assert np.allclose(Z1[:300], Z2[:300])
