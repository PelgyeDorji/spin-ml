"""Minimal, deterministic PyTorch training utilities for binary classifiers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class TrainSettings:
    epochs: int = 8
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.0
    augment_flip: bool = False  # random global spin flip (Z2 data augmentation)
    seed: int = 0


def train_binary_classifier(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    settings: TrainSettings,
) -> list[float]:
    """Train ``model`` (outputs logits) with binary cross-entropy. Returns per-epoch mean loss.

    ``X``: int8 spins (n, L, L); ``y``: 0/1 labels (n,).
    """
    torch.manual_seed(settings.seed)
    gen = torch.Generator().manual_seed(settings.seed)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    n = len(Xt)
    history = []
    model.train()
    for _ in range(settings.epochs):
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for start in range(0, n, settings.batch_size):
            idx = perm[start : start + settings.batch_size]
            xb, yb = Xt[idx], yt[idx]
            if settings.augment_flip:
                signs = torch.randint(0, 2, (len(idx), 1, 1), generator=gen).float() * 2 - 1
                xb = xb * signs
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / n)
    model.eval()
    return history


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    """P(class 1) for each configuration."""
    model.eval()
    out = []
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32))
    for start in range(0, len(Xt), batch_size):
        out.append(torch.sigmoid(model(Xt[start : start + batch_size])))
    return torch.cat(out).numpy()
