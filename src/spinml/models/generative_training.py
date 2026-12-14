"""Training and evaluation helpers for the conditional autoregressive model (Milestone A3)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from spinml.models.generative import ConditionalPixelCNN


@dataclass
class GenTrainSettings:
    epochs: int = 10
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 0.0
    seed: int = 0
    augment_flip: bool = True  # random global spin flips (Z2 data augmentation)


@dataclass
class GenTrainHistory:
    train_nll: list[float] = field(default_factory=list)  # per spin, nats
    val_nll: list[float] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)


def nll_per_spin(model: ConditionalPixelCNN, configs: np.ndarray, temps: np.ndarray,
                 symmetrized: bool = True, batch_size: int = 512) -> np.ndarray:
    """-log q(s|T) / N for every configuration (exact). Returns float64 array (n,)."""
    model.eval()
    N = configs.shape[-1] * configs.shape[-2]
    out = []
    with torch.no_grad():
        for a in range(0, len(configs), batch_size):
            s = torch.as_tensor(configs[a : a + batch_size], dtype=torch.float32)
            T = torch.as_tensor(temps[a : a + batch_size], dtype=torch.float32)
            lp = model.log_prob_sym(s, T) if symmetrized else model.log_prob(s, T)
            out.append((-lp / N).double().numpy())
    return np.concatenate(out)


def train_generative(model: ConditionalPixelCNN, X: np.ndarray, T: np.ndarray, settings: GenTrainSettings,
                     X_val: np.ndarray | None = None, T_val: np.ndarray | None = None,
                     log: bool = True) -> GenTrainHistory:
    """Maximum-likelihood training: minimise mean -log q(s|T) per spin with Adam + cosine decay."""
    torch.manual_seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    opt = torch.optim.Adam(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    steps_per_epoch = math.ceil(len(X) / settings.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=settings.epochs * steps_per_epoch)
    N = X.shape[-1] * X.shape[-2]
    hist = GenTrainHistory()
    Xt = torch.as_tensor(X, dtype=torch.float32)
    Tt = torch.as_tensor(T, dtype=torch.float32)
    for epoch in range(settings.epochs):
        model.train()
        t0 = time.perf_counter()
        perm = torch.as_tensor(rng.permutation(len(X)))
        total = 0.0
        for a in range(0, len(X), settings.batch_size):
            idx = perm[a : a + settings.batch_size]
            s, temps = Xt[idx], Tt[idx]
            if settings.augment_flip:
                sign = torch.where(torch.rand(len(idx)) < 0.5, -1.0, 1.0)
                s = s * sign[:, None, None]
            loss = -model.log_prob(s, temps).mean() / N
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        hist.train_nll.append(total / len(X))
        hist.seconds.append(time.perf_counter() - t0)
        if X_val is not None:
            hist.val_nll.append(float(nll_per_spin(model, X_val, T_val).mean()))
        if log:
            val = f"  val {hist.val_nll[-1]:.4f}" if X_val is not None else ""
            print(f"    epoch {epoch + 1}/{settings.epochs}: train {hist.train_nll[-1]:.4f}{val} nats/spin"
                  f"  ({hist.seconds[-1]:.0f} s)", flush=True)
    return hist
