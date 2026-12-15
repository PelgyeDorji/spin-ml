"""Supervised training of effective-energy models (Module B2): MSE on energy per spin."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn


@dataclass
class EnergyTrainSettings:
    steps: int = 3000
    batch_size: int = 64
    lr: float = 3e-3
    eval_every: int = 100
    seed: int = 0
    augment_rotation: bool = False  # random global rotation of each training config


@dataclass
class EnergyTrainResult:
    best_val_rmse: float
    best_step: int
    seconds: float
    history: list[tuple[int, float]] = field(default_factory=list)  # (step, val RMSE per spin)


def random_rotation_torch(n: int, generator: torch.Generator) -> torch.Tensor:
    """n Haar-random SO(3) matrices from random unit quaternions."""
    q = torch.randn(n, 4, generator=generator)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q.unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=1).view(n, 3, 3)


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    model.eval()
    return torch.cat([model(X[a : a + batch_size]) for a in range(0, len(X), batch_size)])


def rmse_per_spin(model: nn.Module, X: torch.Tensor, E: torch.Tensor) -> float:
    N = X.shape[1] * X.shape[2]
    return float(((predict(model, X) - E) / N).pow(2).mean().sqrt())


def train_energy_model(model: nn.Module, X: torch.Tensor, E: torch.Tensor, X_val: torch.Tensor, E_val: torch.Tensor,
                       s: EnergyTrainSettings) -> EnergyTrainResult:
    """Adam + cosine decay on standardised energy per spin; returns with the best-validation weights loaded."""
    torch.manual_seed(s.seed)
    g = torch.Generator().manual_seed(s.seed)
    N = X.shape[1] * X.shape[2]
    y = E / N
    mu, sigma = float(y.mean()), float(y.std()) if len(y) > 1 else 1.0
    opt = torch.optim.Adam(model.parameters(), lr=s.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s.steps)
    best = (float("inf"), 0, copy.deepcopy(model.state_dict()))
    hist = []
    t0 = time.perf_counter()
    for step in range(1, s.steps + 1):
        model.train()
        idx = torch.randint(0, len(X), (min(s.batch_size, len(X)),), generator=g)
        xb, yb = X[idx], y[idx]
        if s.augment_rotation:
            R = random_rotation_torch(len(idx), g)
            xb = torch.einsum("bij,bxyj->bxyi", R, xb)
        loss = (((model(xb) / N - mu) - (yb - mu)) / sigma).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % s.eval_every == 0 or step == s.steps:
            v = rmse_per_spin(model, X_val, E_val)
            hist.append((step, v))
            if v < best[0]:
                best = (v, step, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    return EnergyTrainResult(best_val_rmse=best[0], best_step=best[1], seconds=time.perf_counter() - t0, history=hist)
