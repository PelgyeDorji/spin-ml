"""Plain Transformer effective model: no symmetry built in (the control for Module B).

Tokens are the raw spin vectors (x, y, z), linearly embedded, plus a learned positional
embedding per lattice site. A standard Transformer encoder mixes them and the energy is the
sum of a per-token MLP read-out (so it is extensive). Nothing forces the output to be
unchanged under a global spin rotation: it can only learn that from data.
"""

from __future__ import annotations

import torch
from torch import nn


class PlainTransformer(nn.Module):
    def __init__(self, L: int, d_model: int = 32, n_heads: int = 4, n_layers: int = 2, d_ff: int = 64):
        super().__init__()
        self.L = L
        self.embed = nn.Linear(3, d_model)
        self.pos = nn.Parameter(0.02 * torch.randn(L * L, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.readout = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        self.scale = nn.Parameter(torch.ones(()))
        self.shift = nn.Parameter(torch.zeros(()))

    def forward(self, S: torch.Tensor) -> torch.Tensor:
        """Total energy per configuration. S: (B, L, L, 3)."""
        B = S.shape[0]
        x = self.embed(S.reshape(B, -1, 3)) + self.pos
        h = self.encoder(x)
        per_site = self.readout(h).squeeze(-1)  # (B, N)
        return (per_site * self.scale + self.shift).sum(dim=1)
