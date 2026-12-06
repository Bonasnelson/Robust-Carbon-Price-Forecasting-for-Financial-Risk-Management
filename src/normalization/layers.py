"""Input-normalization layers for windows X of shape (B, T, d): batch, time, features.

All layers expose:
    forward(x) -> x_normalized                     (B, T, d)
    denorm(y_hat, x) -> y_hat in model units        (only RevIN changes the output; the rest return y_hat unchanged)
    param_groups(base_lr) -> list of optimizer groups (sublayer-specific learning rates for DAIN/EDAIN)

Sources (decision log D-011, D-019):
  * EDAIN  - September et al., AISTATS 2024, arXiv 2310.14720v2: Eq. 7-8 (outlier mitigation), Eq. 9
             (shift/scale, global-aware), Eq. 14-16 (local-aware), Eq. 12-13 (Yeo-Johnson), Eq. 18
             (sublayer learning-rate multipliers), Eq. 26 (running mean mu_hat).
             Choices the paper leaves open, and that we fix: parameter initialisation, enforcement of the
             constraints by reparameterisation, and the input scale (see D-019).
  * DAIN   - Passalis et al., IEEE TNNLS 2020; follows the authors' reference code
             (github.com/passalis/dain, dain.py, mode='full').
  * RevIN  - Kim et al., ICLR 2022: instance normalisation with a learnable affine map, and
             denormalisation of the output.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


class Identity(nn.Module):
    """'Standard' normalisation: the inputs were already z-scored with training-window statistics
    outside the network, so the layer itself is the identity."""

    def forward(self, x):
        return x

    def denorm(self, y_hat, x):
        return y_hat

    def param_groups(self, base_lr):
        return []


# ----------------------------------------------------------------------------- RevIN
class RevIN(nn.Module):
    """Normalise each window and feature by its own mean and SD over time, then apply a learnable
    affine map. Denormalisation maps the prediction back using the statistics of the target channel.

    The target is an h-step *cumulative* log return. So the denormalisation scales by sqrt(h)*sigma
    and shifts by h*mu of the one-step return channel. This adapts RevIN to a cumulative target
    (decision D-019).
    """

    def __init__(self, d: int, target_channel: int, h: int, eps: float = 1e-5, affine: bool = True,
                 out_scale: float = 1.0):
        super().__init__()
        self.c, self.h, self.eps, self.affine = target_channel, h, eps, affine
        # out_scale converts target-channel feature units into model target units
        # (= feature scale of the return channel / sigma_y,train); it is set by the runner per fold
        self.out_scale = out_scale
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))

    def _stats(self, x):
        mu = x.mean(dim=1, keepdim=True)
        sd = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        return mu, sd

    def forward(self, x):
        mu, sd = self._stats(x)
        z = (x - mu) / sd
        return z * self.gamma + self.beta if self.affine else z

    def denorm(self, y_hat, x):
        mu, sd = self._stats(x)
        mu_c, sd_c = mu[:, 0, self.c:self.c + 1], sd[:, 0, self.c:self.c + 1]  # (B,1)
        if self.affine:
            y_hat = (y_hat - self.beta[self.c]) / (self.gamma[self.c] + self.eps)
        return (y_hat * sd_c * math.sqrt(self.h) + mu_c * self.h) * self.out_scale

    def param_groups(self, base_lr):
        return [{"params": [self.gamma, self.beta], "lr": base_lr}]


# ----------------------------------------------------------------------------- DAIN
class DAIN(nn.Module):
    """DAIN 'full' mode as in the authors' code: adaptive shift, adaptive scale and a gate, all
    computed from the window's own summary statistics."""

    def __init__(self, d: int, mean_lr_mult: float = 1e-2, scale_lr_mult: float = 1e-2, gate_lr_mult: float = 1.0,
                 eps: float = 1e-8):
        super().__init__()
        self.mean_layer = nn.Linear(d, d, bias=False)
        self.scaling_layer = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.mean_layer.weight)
        nn.init.eye_(self.scaling_layer.weight)
        self.gating_layer = nn.Linear(d, d)
        self.eps = eps
        self.mult = (mean_lr_mult, scale_lr_mult, gate_lr_mult)

    def forward(self, x):
        x = x - self.mean_layer(x.mean(dim=1)).unsqueeze(1)
        std = torch.sqrt((x ** 2).mean(dim=1) + self.eps)
        a_std = self.scaling_layer(std)
        a_std = torch.where(a_std <= self.eps, torch.ones_like(a_std), a_std)  # as in the reference code
        x = x / a_std.unsqueeze(1)
        gate = torch.sigmoid(self.gating_layer(x.mean(dim=1)))
        return x * gate.unsqueeze(1)

    def denorm(self, y_hat, x):
        return y_hat

    def param_groups(self, base_lr):
        m, s, g = self.mult
        return [{"params": self.mean_layer.parameters(), "lr": base_lr * m},
                {"params": self.scaling_layer.parameters(), "lr": base_lr * s},
                {"params": self.gating_layer.parameters(), "lr": base_lr * g}]


# ----------------------------------------------------------------------------- EDAIN
def yeo_johnson(x: torch.Tensor, lam: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Eq. 12, applied per feature (lam broadcasts over the last dimension). The lam == 0 and lam == 2
    branches use their limits, with a smooth switch when |lam| or |lam-2| < eps."""
    pos = x >= 0
    xp = torch.where(pos, x, torch.zeros_like(x))
    xn = torch.where(pos, torch.zeros_like(x), x)
    lam_safe = torch.where(lam.abs() < eps, torch.full_like(lam, eps), lam)
    two_m = 2 - lam
    two_m_safe = torch.where(two_m.abs() < eps, torch.full_like(two_m, eps), two_m)
    y_pos = torch.where(lam.abs() < eps, torch.log1p(xp), (torch.pow(xp + 1, lam_safe) - 1) / lam_safe)
    y_neg = torch.where(two_m.abs() < eps, -torch.log1p(-xn), -(torch.pow(1 - xn, two_m_safe) - 1) / two_m_safe)
    return torch.where(pos, y_pos, y_neg)


class EDAIN(nn.Module):
    """EDAIN: outlier mitigation -> shift -> scale -> Yeo-Johnson power transform.

    mode="global": Eq. 7-9, with mu_hat the cumulative mean of the training inputs (Eq. 26). It is
                   updated only in training mode and frozen at evaluation.
    mode="local":  Eq. 14-16; mu_hat, mu_x and sigma_x are each window's own mean and SD over time.

    Reparameterisation (constraints in the paper: alpha in [0,1], beta >= 1, s > 0):
        alpha = sigmoid(a),  beta = 1 + softplus(b),  s = softplus(c),  m and lambda unconstrained.
    Initialisation (not given in the paper; D-011): alpha = 0.5, beta = 2, s = 1, lambda = 1 (YJ is
    the identity at lambda = 1). Shift m = 0 (global) or m = 1 (local, so it starts as per-window
    standardisation).
    """

    def __init__(self, d: int, mode: str = "global", lr_mult: dict | None = None, eps: float = 1e-5):
        super().__init__()
        assert mode in ("global", "local")
        self.mode, self.eps = mode, eps
        self.a = nn.Parameter(torch.zeros(d))                          # alpha = 0.5
        self.b = nn.Parameter(torch.full((d,), _inv_softplus(1.0)))   # beta  = 2.0
        self.m = nn.Parameter(torch.zeros(d) if mode == "global" else torch.ones(d))
        self.c = nn.Parameter(torch.full((d,), _inv_softplus(1.0)))   # s     = 1.0
        self.lam = nn.Parameter(torch.ones(d))                         # YJ identity
        self.register_buffer("mu_hat", torch.zeros(d))
        self.register_buffer("n_seen", torch.zeros((), dtype=torch.float64))
        default = ({"outlier": 1e2, "shift": 1e-2, "scale": 1e-2, "power": 10.0} if mode == "global" else
                   {"outlier": 10.0, "shift": 1e-2, "scale": 1e-4, "power": 10.0})  # paper App. C, Amex / FI-2010 values
        self.lr_mult = {**default, **(lr_mult or {})}
        self.enabled = {"outlier": True, "shift": True, "scale": True, "power": True}  # for ablations

    @property
    def alpha(self):
        return torch.sigmoid(self.a)

    @property
    def beta(self):
        return 1.0 + F.softplus(self.b)

    @property
    def s(self):
        return F.softplus(self.c)

    def _update_mu_hat(self, x):
        # Eq. 26: cumulative average over every element seen so far
        with torch.no_grad():
            k = x.shape[0] * x.shape[1]
            batch_sum = x.detach().reshape(-1, x.shape[-1]).sum(0)
            n = self.n_seen
            self.mu_hat.copy_(((n * self.mu_hat.double() + batch_sum.double()) / (n + k)).float())
            self.n_seen += k

    def forward(self, x):
        if self.mode == "global":
            if self.training:
                self._update_mu_hat(x)
            mu_hat = self.mu_hat.view(1, 1, -1)
        else:
            mu_hat = x.mean(dim=1, keepdim=True)
        if self.enabled["outlier"]:  # Eq. 7-8
            beta = self.beta.view(1, 1, -1)
            x_w = beta * torch.tanh((x - mu_hat) / beta) + mu_hat
            alpha = self.alpha.view(1, 1, -1)
            x = alpha * x_w + (1 - alpha) * x
        if self.mode == "global":  # Eq. 9
            if self.enabled["shift"]:
                x = x - self.m.view(1, 1, -1)
            if self.enabled["scale"]:
                x = x / self.s.view(1, 1, -1)
        else:  # Eq. 14-15
            mu_x = x.mean(dim=1, keepdim=True)
            sd_x = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
            if self.enabled["shift"]:
                x = x - self.m.view(1, 1, -1) * mu_x
            if self.enabled["scale"]:
                x = x / (self.s.view(1, 1, -1) * sd_x)
        if self.enabled["power"]:  # Eq. 12-13
            x = yeo_johnson(x, self.lam.view(1, 1, -1))
        return x

    def denorm(self, y_hat, x):
        return y_hat  # EDAIN has no output denormalisation (as in the paper)

    def param_groups(self, base_lr):
        lm = self.lr_mult
        return [{"params": [self.a, self.b], "lr": base_lr * lm["outlier"]},
                {"params": [self.m], "lr": base_lr * lm["shift"]},
                {"params": [self.c], "lr": base_lr * lm["scale"]},
                {"params": [self.lam], "lr": base_lr * lm["power"]}]


def build_normalizer(kind: str, d: int, target_channel: int = 0, h: int = 1, **kw) -> nn.Module:
    if kind in ("standard", "rolling", "none"):
        return Identity()  # standard and rolling z-scores are applied in preprocessing (src/preprocessing/scaling.py)
    if kind == "revin":
        return RevIN(d, target_channel, h, **kw)
    if kind == "dain":
        return DAIN(d, **kw)
    if kind == "edain_global":
        return EDAIN(d, "global", **kw)
    if kind == "edain_local":
        return EDAIN(d, "local", **kw)
    raise ValueError(kind)
