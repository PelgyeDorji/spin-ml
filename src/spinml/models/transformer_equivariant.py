"""O(3)-equivariant Transformer effective model (Module B main model).

In the spirit of Nagai & Tomiya (2024): attention produces "effective spins" that rotate exactly
like the real spins, and a linear Heisenberg read-out on the effective spins gives an energy that
is exactly invariant.

One layer (for every site i, attending to the sites j in a (2R+1) x (2R+1) window, j != i):

    d_ij   = S_i . S_j                                    (rotation-invariant)
    score  = MLP_h( d_ij, d_ij^2, emb(r_ij) )             (invariant; r_ij = lattice offset)
    a_ij^h = softmax_j(score)                             (invariant attention weights)
    h_i    = sum_h sum_j a_ij^h  w_h(r_ij)  S_j           (scalar weights times vectors)
    S_i   <- normalise(S_i + h_i)

Why it is equivariant: rotate every spin, S_j -> R S_j. Each d_ij is unchanged, so every score,
attention weight and w is unchanged, and h_i -> sum (same scalars) R S_j = R h_i. Then
S_i + h_i -> R (S_i + h_i), and normalising keeps the factor R because |R v| = |v|.
The read-out  E = E0 N - sum_shells J(r) sum_i S_i^eff . S_{i+r}^eff  is built from dot
products of equivariant vectors, so it is invariant: E(R S) = E(S). The same holds for
reflections (any orthogonal R), i.e. full O(3). Weights depend only on offsets, so the model
is also translation invariant and works on any lattice size.

With n_layers = 0 the model *is* the linear effective model.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from spinml.models.linear_effective import SHELLS, shell_features


def window_offsets(R: int) -> list[tuple[int, int]]:
    return [(dy, dx) for dy in range(-R, R + 1) for dx in range(-R, R + 1) if (dy, dx) != (0, 0)]


class EquivariantLayer(nn.Module):
    def __init__(self, n_offsets: int, n_heads: int = 4, emb_dim: int = 4, hidden: int = 16):
        super().__init__()
        self.n_heads = n_heads
        self.emb = nn.Parameter(0.5 * torch.randn(n_offsets, emb_dim))
        self.score = nn.Sequential(nn.Linear(2 + emb_dim, hidden), nn.SiLU(), nn.Linear(hidden, n_heads))
        self.w = nn.Parameter(0.1 * torch.randn(n_heads, n_offsets))

    def forward(self, S: torch.Tensor, neigh: torch.Tensor) -> torch.Tensor:
        """S: (B, N, 3) spins; neigh: (N, W) neighbour indices. Returns updated (B, N, 3)."""
        Sj = S[:, neigh]                                   # (B, N, W, 3)
        d = (S.unsqueeze(2) * Sj).sum(-1)                  # (B, N, W)  invariant dot products
        # score = MLP([d, d^2, emb(r)]). The first linear layer is applied term by term, so the
        # offset part (emb(r) W + b) is computed once per offset instead of once per (B, N, W).
        lin1, act, lin2 = self.score
        w = lin1.weight                                    # (hidden, 2 + emb_dim)
        hidden = (d.unsqueeze(-1) * w[:, 0] + (d * d).unsqueeze(-1) * w[:, 1]
                  + (self.emb @ w[:, 2:].T + lin1.bias))   # (B, N, W, hidden)
        a = torch.softmax(lin2(act(hidden)), dim=2)        # (B, N, W, H): softmax over j
        coef = (a * self.w.T).sum(-1)                      # (B, N, W): sum_h a_ij^h w_h(r_ij)
        h = (coef.unsqueeze(-1) * Sj).sum(2)               # (B, N, 3): equivariant field
        return F.normalize(S + h, dim=-1, eps=1e-8)


class EquivariantTransformer(nn.Module):
    def __init__(self, n_layers: int = 2, window: int = 2, n_heads: int = 4, n_shells: int = len(SHELLS)):
        super().__init__()
        self.offsets = window_offsets(window)
        self.layers = nn.ModuleList([EquivariantLayer(len(self.offsets), n_heads) for _ in range(n_layers)])
        self.n_shells = n_shells
        self.J = nn.Parameter(torch.zeros(n_shells))
        self.e0 = nn.Parameter(torch.zeros(()))
        self._neigh: dict[tuple[int, int], torch.Tensor] = {}

    def neighbours(self, Ly: int, Lx: int) -> torch.Tensor:
        key = (Ly, Lx)
        if key not in self._neigh:
            idx = torch.arange(Ly * Lx).view(Ly, Lx)
            cols = [torch.roll(idx, shifts=(-dy, -dx), dims=(0, 1)).reshape(-1) for dy, dx in self.offsets]
            self._neigh[key] = torch.stack(cols, dim=1)  # (N, W): index of site i + offset
        return self._neigh[key]

    def effective_spins(self, S: torch.Tensor) -> torch.Tensor:
        B, Ly, Lx, _ = S.shape
        neigh = self.neighbours(Ly, Lx)
        x = S.reshape(B, Ly * Lx, 3)
        for layer in self.layers:
            x = layer(x, neigh)
        return x.view(B, Ly, Lx, 3)

    def forward(self, S: torch.Tensor) -> torch.Tensor:
        """Total energy per configuration. S: (B, L, L, 3)."""
        N = S.shape[1] * S.shape[2]
        return self.e0 * N - shell_features(self.effective_spins(S), self.n_shells) @ self.J

    @torch.no_grad()
    def init_from_linear(self, J: torch.Tensor, e0: torch.Tensor) -> None:
        """Start the read-out at the linear model's fit (a good, symmetric initial guess)."""
        self.J.copy_(J)
        self.e0.copy_(e0)
