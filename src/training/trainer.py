"""Window construction, training with early stopping, prediction, checkpoints."""
from __future__ import annotations

import copy
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.models.nets import ForecastNet, TextOnlyNet, pinball_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_windows(Z: np.ndarray, origins: np.ndarray, L: int) -> np.ndarray:
    """Z: (N, d) scaled features. Returns (len(origins), L, d) with rows origin-L+1 .. origin (inclusive).
    Origins with origin < L-1 are not allowed; the caller filters them."""
    assert (origins >= L - 1).all()
    idx = origins[:, None] + np.arange(-L + 1, 1)[None, :]
    return Z[idx]


@dataclass
class Batchable:
    x: np.ndarray                   # (n, L, d)
    y: np.ndarray                   # (n,) scaled target
    n: np.ndarray | None = None     # (n, k, m) text windows
    mask: np.ndarray | None = None  # (n, k) 1 = news present

    def tensors(self, device):
        f = lambda a: None if a is None else torch.as_tensor(a, dtype=torch.float32, device=device)
        return f(self.x), f(self.y), f(self.n), f(self.mask)


def build_model(cfg: dict, d: int, m: int):
    return TextOnlyNet(m, cfg) if cfg.get("model") == "text_only" else ForecastNet(d, cfg, m)


def train(cfg: dict, tr: Batchable, va: Batchable, d: int, m: int, seed: int, device: str = "cpu"):
    """Returns (best model, info). Early stopping on the validation pinball loss."""
    set_seed(seed)
    model = build_model(cfg, d, m).to(device)
    opt = torch.optim.AdamW(model.param_groups(cfg.get("lr", 1e-3), cfg.get("weight_decay", 1e-4)))
    Xtr, ytr, Ntr, Mtr = tr.tensors(device)
    Xva, yva, Nva, Mva = va.tensors(device)
    bs, patience, max_epochs = cfg.get("batch_size", 64), cfg.get("patience", 20), cfg.get("max_epochs", 300)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad, ep, t0 = float("inf"), None, 0, 0, time.perf_counter()
    history = []
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr), generator=gen)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs].to(device)
            q = model(Xtr[b], None if Ntr is None else Ntr[b], None if Mtr is None else Mtr[b])
            loss = pinball_loss(q, ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip", 1.0))
            opt.step()
        model.eval()
        with torch.no_grad():
            v = pinball_loss(model(Xva, Nva, Mva), yva).item()
        history.append(v)
        if not np.isfinite(v):
            break  # numerical instability: keep the best state seen so far (logged as diverged)
        if v < best - 1e-7:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    info = {"best_val_pinball": best, "epochs": ep, "best_epoch": int(np.argmin(history)) + 1 if history else 0,
            "train_seconds": round(time.perf_counter() - t0, 2), "diverged": not np.isfinite(history[-1]) if history else False,
            "n_params": sum(p.numel() for p in model.parameters())}
    return model, info


@torch.no_grad()
def predict(model, data: Batchable, device: str = "cpu", bs: int = 4096) -> np.ndarray:
    model.eval()
    X, _, N, M = data.tensors(device)
    out = [model(X[i:i + bs], None if N is None else N[i:i + bs], None if M is None else M[i:i + bs]).cpu().numpy()
           for i in range(0, len(X), bs)]
    return np.concatenate(out)


def save_checkpoint(path: Path, model, cfg: dict, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, **extra}, path)


def load_checkpoint(path: Path, device: str = "cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["cfg"], ck["d"], ck["m"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model, ck
