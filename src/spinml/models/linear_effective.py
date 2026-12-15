"""Linear effective model for SLMC (the standard baseline; Liu et al. 2017):

    H_eff(S) = E0 * N  -  sum_shells J(r) sum_i sum_{offsets d in shell r} S_i . S_{i+d}

Each shell groups the lattice offsets at one distance (1, sqrt2, 2, sqrt5, sqrt8). The model is
linear in its parameters, so the least-squares fit is exact (closed form). Being built from
dot products it is exactly O(3) invariant.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

# offsets (dy, dx), one direction per bond so each bond is counted once
SHELLS: list[list[tuple[int, int]]] = [
    [(0, 1), (1, 0)],                      # r = 1
    [(1, 1), (1, -1)],                     # r = sqrt 2
    [(0, 2), (2, 0)],                      # r = 2
    [(1, 2), (2, 1), (2, -1), (1, -2)],    # r = sqrt 5
    [(2, 2), (2, -2)],                     # r = sqrt 8
]


def shell_features(S: torch.Tensor, n_shells: int = len(SHELLS)) -> torch.Tensor:
    """Per-configuration bond sums  f_r = sum_i sum_{d in shell r} S_i . S_{i+d}.  (B, L, L, 3) -> (B, n_shells)."""
    feats = []
    for shell in SHELLS[:n_shells]:
        f = 0.0
        for dy, dx in shell:
            f = f + (S * torch.roll(S, shifts=(-dy, -dx), dims=(1, 2))).sum(dim=(1, 2, 3))
        feats.append(f)
    return torch.stack(feats, dim=1)


class LinearEffective(nn.Module):
    """E_eff per configuration (total, not per spin). Works for any lattice size."""

    def __init__(self, n_shells: int = len(SHELLS)):
        super().__init__()
        self.n_shells = n_shells
        self.J = nn.Parameter(torch.zeros(n_shells))
        self.e0 = nn.Parameter(torch.zeros(()))

    def forward(self, S: torch.Tensor) -> torch.Tensor:
        N = S.shape[1] * S.shape[2]
        return self.e0 * N - shell_features(S, self.n_shells) @ self.J

    @torch.no_grad()
    def fit(self, S: torch.Tensor, E: torch.Tensor) -> "LinearEffective":
        """Exact least-squares fit of J and E0 to total energies E."""
        N = S.shape[1] * S.shape[2]
        A = torch.cat([-shell_features(S, self.n_shells), torch.full((len(S), 1), float(N))], 1).double()
        sol = torch.linalg.lstsq(A, E.double().unsqueeze(1)).solution.squeeze(1)
        self.J.copy_(sol[:-1].to(self.J.dtype))
        self.e0.copy_(sol[-1].to(self.e0.dtype))
        return self


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def to_tensor(configs: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(configs), dtype=torch.float32)
