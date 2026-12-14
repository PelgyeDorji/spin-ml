"""CNN phase classifiers for Ising configurations (Milestone A2).

Symmetries of the problem and how each model treats them
--------------------------------------------------------
* **Translations** (shifting the whole lattice) leave the physics unchanged. All models
  use *circular* padding (the lattice is a torus) followed by *global average pooling*,
  so the output is exactly invariant to lattice translations. The architecture builds
  this in, so it needs no data.
* **Z2 spin flip** (s -> -s for every spin) also leaves the energy, and therefore the
  phase, unchanged. We compare three treatments:
    1. ``plain``      -- nothing; the network may or may not learn the symmetry.
    2. ``augmented``  -- same network, but each training batch is randomly flipped,
                         so it *learns* the symmetry from data (approximately).
    3. ``invariant``  -- symmetrised by construction, f(s) = 1/2 [g(s) + g(-s)].
                         Exactly invariant for *any* weights: averaging over the
                         group {identity, flip} (a "group average", or Reynolds operator).
"""

from __future__ import annotations

import torch
from torch import nn


class IsingCNN(nn.Module):
    """Small translation-invariant CNN: 2 circular conv layers -> global mean -> MLP -> logit."""

    def __init__(self, channels: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
            nn.Conv2d(channels, 2 * channels, 3, padding=1, padding_mode="circular"),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """``s``: (batch, L, L) spins in {-1, +1}. Returns logits of P(ordered), shape (batch,)."""
        x = self.features(s.unsqueeze(1).float())
        x = x.mean(dim=(-2, -1))  # global average pooling -> translation invariance
        return self.head(x).squeeze(-1)


class Z2SymmetrizedCNN(nn.Module):
    """Exactly spin-flip-invariant wrapper: logit(s) = 1/2 [g(s) + g(-s)]."""

    def __init__(self, channels: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.g = IsingCNN(channels, hidden)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return 0.5 * (self.g(s) + self.g(-s))


def build_classifier(variant: str, channels: int = 16, hidden: int = 32) -> nn.Module:
    """``variant`` in {'plain', 'augmented', 'invariant'} ('augmented' differs only in training)."""
    if variant in ("plain", "augmented"):
        return IsingCNN(channels, hidden)
    if variant == "invariant":
        return Z2SymmetrizedCNN(channels, hidden)
    raise ValueError(f"unknown variant {variant!r}")


class MagnetizationLogistic(nn.Module):
    """Baseline with 2 parameters: P(ordered) = sigmoid(a * |m| + b).

    If the CNN does no better than this, it has (mostly) learned the order parameter |m|.
    """

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(1, 1)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        m = s.float().mean(dim=(-2, -1)).abs().unsqueeze(-1)
        return self.lin(m).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
