"""Forecasting networks (07_architecture.md §4-7).

ForecastNet = fixed-scaled window -> adaptive normaliser N_phi -> GRU/LSTM -> [fusion with text] -> monotone quantile head
              -> (RevIN denormalisation) -> quantiles of y / sigma_y,train.
TextOnlyNet = text window -> text encoder -> quantile head (E9, and the text half of late fusion).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.normalization.layers import build_normalizer

TAUS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


class QuantileHead(nn.Module):
    """q_1 = u_1, q_k = q_{k-1} + softplus(u_k): the quantiles cannot cross."""

    def __init__(self, d_in: int, n_q: int = len(TAUS), dropout: float = 0.2):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.lin = nn.Linear(d_in, n_q)
        # start from a symmetric spread of roughly N(0,1) quantiles, so early epochs are sane
        with torch.no_grad():
            init = torch.tensor([-2.33, 1.69, 0.97, 0.67, 0.67, 0.97, 1.69])[:n_q]
            self.lin.bias.copy_(torch.cat([init[:1], torch.log(torch.expm1(init[1:]))]))
            self.lin.weight.mul_(0.1)

    def forward(self, z):
        u = self.lin(self.drop(z))
        return torch.cumsum(torch.cat([u[:, :1], F.softplus(u[:, 1:])], dim=1), dim=1)


class RNNEncoder(nn.Module):
    def __init__(self, d_in: int, hidden: int = 32, cell: str = "gru", layers: int = 1):
        super().__init__()
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.rnn = rnn(d_in, hidden, num_layers=layers, batch_first=True)

    def forward(self, x):
        out, _ = self.rnn(x)
        return out[:, -1]  # last hidden state (B, H)


class TextEncoder(nn.Module):
    """h_txt = MLP([mean over the k-day window ; today's vector])."""

    def __init__(self, m: int, d_out: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * m, 32), nn.GELU(), nn.Linear(32, d_out))

    def forward(self, n_win, mask):
        w = mask.unsqueeze(-1)  # 1 = news present
        mean = (n_win * w).sum(1) / w.sum(1).clamp(min=1.0)
        return self.net(torch.cat([mean, n_win[:, -1]], dim=-1))


class ConcatFusion(nn.Module):
    def __init__(self, H, T):
        super().__init__()
        self.d_out = H + T

    def forward(self, h_num, h_txt, n_win=None, mask=None):
        return torch.cat([h_num, h_txt], dim=-1)


class GatedFusion(nn.Module):
    """z = h_num + g ⊙ W_t h_txt, with g = sigmoid(W_g [h_num; h_txt] + b_g) and b_g = -2 at init (gate mostly closed)."""

    def __init__(self, H, T):
        super().__init__()
        self.proj = nn.Linear(T, H)
        self.gate = nn.Linear(H + T, H)
        nn.init.constant_(self.gate.bias, -2.0)
        self.d_out = H
        self.last_gate = None

    def forward(self, h_num, h_txt, n_win=None, mask=None):
        g = torch.sigmoid(self.gate(torch.cat([h_num, h_txt], -1)))
        self.last_gate = g.detach()
        return h_num + g * self.proj(h_txt)


class CrossAttentionFusion(nn.Module):
    """The numerical state queries the last k daily news vectors. Days without news are masked out;
    a window with no news at all leaves h_num unchanged."""

    def __init__(self, H, m, k: int, d_k: int = 16):
        super().__init__()
        self.q, self.kp, self.vp = nn.Linear(H, d_k), nn.Linear(m, d_k), nn.Linear(m, d_k)
        self.pos = nn.Parameter(torch.zeros(k, m))
        self.o = nn.Linear(d_k, H)
        self.d_k, self.d_out = d_k, H
        self.last_attn = None

    def forward(self, h_num, h_txt, n_win, mask):
        q = self.q(h_num).unsqueeze(1)                       # (B,1,dk)
        K = self.kp(n_win + self.pos[-n_win.shape[1]:])      # (B,k,dk)
        V = self.vp(n_win)
        s = (q @ K.transpose(1, 2)).squeeze(1) / self.d_k ** 0.5  # (B,k)
        s = s.masked_fill(mask < 0.5, float("-inf"))
        any_news = (mask > 0.5).any(1, keepdim=True)
        a = torch.softmax(torch.where(any_news, s, torch.zeros_like(s)), dim=1) * any_news
        self.last_attn = a.detach()
        # gate the whole term (W_o has a bias): a window without news must leave h_num unchanged
        return h_num + self.o((a.unsqueeze(1) @ V).squeeze(1)) * any_news


class ForecastNet(nn.Module):
    def __init__(self, d: int, cfg: dict, m: int = 0):
        super().__init__()
        self.cfg = cfg
        H = cfg.get("hidden", 32)
        self.norm = build_normalizer(cfg.get("norm", "standard"), d, target_channel=cfg.get("target_channel", 0),
                                     h=cfg.get("h", 1), **cfg.get("norm_kw", {}))
        self.enc = RNNEncoder(d, H, cfg.get("cell", "gru"), cfg.get("layers", 1))
        self.fusion_kind = cfg.get("fusion", "none")
        if self.fusion_kind == "none":
            self.fusion, d_head = None, H
        else:
            T = cfg.get("text_dim", 16)
            self.txt = TextEncoder(m, T)
            self.fusion = {"concat": lambda: ConcatFusion(H, T), "gated": lambda: GatedFusion(H, T),
                           "xattn": lambda: CrossAttentionFusion(H, m, cfg.get("text_window", 10))}[self.fusion_kind]()
            d_head = self.fusion.d_out
        self.head = QuantileHead(d_head, dropout=cfg.get("dropout", 0.2))

    def forward(self, x, n_win=None, mask=None):
        z = self.enc(self.norm(x))
        if self.fusion is not None:
            z = self.fusion(z, self.txt(n_win, mask), n_win, mask)
        q = self.head(z)
        return self.norm.denorm(q, x) if hasattr(self.norm, "denorm") else q

    def param_groups(self, lr: float, weight_decay: float):
        norm_ids = {id(p) for p in self.norm.parameters()}
        groups = [{"params": [p for p in self.parameters() if id(p) not in norm_ids], "lr": lr,
                   "weight_decay": weight_decay}]
        for g in self.norm.param_groups(lr):
            groups.append({**g, "params": list(g["params"]), "weight_decay": 0.0})
        return groups


class TextOnlyNet(nn.Module):
    def __init__(self, m: int, cfg: dict):
        super().__init__()
        T = cfg.get("text_dim", 16)
        self.txt = TextEncoder(m, T)
        self.head = QuantileHead(T, dropout=cfg.get("dropout", 0.2))

    def forward(self, x, n_win=None, mask=None):
        return self.head(self.txt(n_win, mask))

    def param_groups(self, lr, weight_decay):
        return [{"params": list(self.parameters()), "lr": lr, "weight_decay": weight_decay}]


def pinball_loss(q, y, taus=TAUS):
    t = torch.tensor(taus, device=q.device, dtype=q.dtype).view(1, -1)
    e = y.view(-1, 1) - q
    return torch.maximum(t * e, (t - 1) * e).mean()
