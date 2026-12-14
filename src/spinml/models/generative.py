"""Temperature-conditioned autoregressive model of Ising configurations (Milestone A3).

The model factorises the probability of a configuration s (L x L spins, raster order) exactly:

    q(s | T) = prod_k  q(s_k | s_1 .. s_{k-1}, T),

each factor a Bernoulli whose logit is produced by a *gated PixelCNN* (van den Oord et al. 2016).
Because the factorisation is exact, ``log q(s | T)`` is exact and cheap: one forward pass. That
gives two things a VAE or GAN cannot: an exact KL divergence to the Boltzmann distribution (via
Kaufman's exact free energy), and an exact proposal probability for neural Monte Carlo.

Causality without a "blind spot": two stacks of convolutions.

* vertical stack ``v``: features at row i depend only on rows < i (any column within reach);
* horizontal stack ``h``: features at (i, j) depend on row i, columns < j, plus ``v`` at row i.

So ``h`` at (i, j) depends only on spins that come before (i, j) in raster order. Tests check
this by perturbing one spin and confirming that only later logits change.

Z2 symmetry (flip every spin): the trained model q need not be symmetric, so we use
``q_sym(s) = [q(s) + q(-s)] / 2``. Sampling from q_sym is exact and trivial: sample from q, then
flip the whole configuration with probability 1/2.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

T_REF = 2.269185  # exact T_c, used only to centre the temperature features


def temperature_features(T: torch.Tensor) -> torch.Tensor:
    """Smooth features of T for conditioning: (T - T_c), (1/T - 1/T_c). Shape (B,) -> (B, 2)."""
    T = T.reshape(-1, 1).to(torch.float32)
    return torch.cat([T - T_REF, 1.0 / T - 1.0 / T_REF], dim=1)


class _VerticalConv(nn.Module):
    """Conv whose output at row i sees input rows [i - kh + 1, i], columns j +- kw // 2."""

    def __init__(self, cin: int, cout: int, kh: int, kw: int):
        super().__init__()
        self.kh, self.kw = kh, kw
        self.conv = nn.Conv2d(cin, cout, (kh, kw))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.kw // 2, self.kw // 2, self.kh - 1, 0)))


class _RowConv(nn.Module):
    """Conv along a row whose output at column j sees input columns [j - kw + 1, j]."""

    def __init__(self, cin: int, cout: int, kw: int):
        super().__init__()
        self.kw = kw
        self.conv = nn.Conv2d(cin, cout, (1, kw))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.kw - 1, 0, 0, 0)))


def _shift_down(x: torch.Tensor) -> torch.Tensor:
    return F.pad(x, (0, 0, 1, 0))[:, :, :-1, :]


def _shift_right(x: torch.Tensor) -> torch.Tensor:
    return F.pad(x, (1, 0, 0, 0))[:, :, :, :-1]


def _gate(a: torch.Tensor) -> torch.Tensor:
    x, g = a.chunk(2, dim=1)
    return torch.tanh(x) * torch.sigmoid(g)


class ConditionalPixelCNN(nn.Module):
    """Gated PixelCNN over +-1 spins, conditioned on temperature.

    Args:
        channels: feature channels C in both stacks.
        n_layers: number of gated layers after the first (causal) layer.
        kh, kw: vertical-stack kernel height and width; ``kw`` is also the row-kernel width.
        cond_hidden: width of the MLP that maps temperature features to per-layer biases.
    """

    def __init__(self, channels: int = 32, n_layers: int = 5, kh: int = 3, kw: int = 5, cond_hidden: int = 32):
        super().__init__()
        C = channels
        self.channels, self.n_layers = C, n_layers
        n_gated = n_layers + 1
        # conditioning: T -> one (2C) bias per stack per layer
        self.cond = nn.Sequential(nn.Linear(2, cond_hidden), nn.SiLU(), nn.Linear(cond_hidden, 2 * 2 * C * n_gated))
        # first layer: reads the spins, strictly causal (shifted)
        self.v0 = _VerticalConv(1, 2 * C, kh, kw)
        self.h0 = _RowConv(1, 2 * C, kw)
        self.v0_to_h = nn.Conv2d(2 * C, 2 * C, 1)
        self.h0_out = nn.Conv2d(C, C, 1)
        # later layers
        self.v_convs = nn.ModuleList([_VerticalConv(C, 2 * C, kh, kw) for _ in range(n_layers)])
        self.v_to_h = nn.ModuleList([nn.Conv2d(2 * C, 2 * C, 1) for _ in range(n_layers)])
        self.h_convs = nn.ModuleList([_RowConv(C, 2 * C, kw) for _ in range(n_layers)])
        self.h_outs = nn.ModuleList([nn.Conv2d(C, C, 1) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Conv2d(C, C, 1), nn.SiLU(), nn.Conv2d(C, 1, 1))

    # ---- conditioning ---------------------------------------------------------------------
    def _biases(self, T: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        B = T.shape[0]
        c = self.cond(temperature_features(T)).view(B, self.n_layers + 1, 2, 2 * self.channels, 1, 1)
        return [c[:, l, 0] for l in range(self.n_layers + 1)], [c[:, l, 1] for l in range(self.n_layers + 1)]

    # ---- vertical stack (needs the whole lattice; depends only on rows above) -------------
    def vertical(self, x: torch.Tensor, bv: list[torch.Tensor]) -> list[torch.Tensor]:
        """Pre-activations of the vertical stack at every layer, each shape (B, 2C, L, L).

        The layer-0 entry is shifted down by one row, so entry l at row i depends only on spins
        in rows < i.
        """
        pre = [_shift_down(self.v0(x))]
        v = _gate(pre[0] + bv[0])
        for l, conv in enumerate(self.v_convs):
            pre.append(conv(v))
            v = v + _gate(pre[-1] + bv[l + 1])
        return pre

    # ---- horizontal stack (row-local given the vertical features) ------------------------
    def horizontal(self, x: torch.Tensor, v_pre: list[torch.Tensor], bh: list[torch.Tensor]) -> torch.Tensor:
        """Logits for every site of the given rows. ``x`` and ``v_pre[l]`` cover the same rows."""
        h = self.h0_out(_gate(_shift_right(self.h0(x)) + self.v0_to_h(v_pre[0]) + bh[0]))
        for l in range(self.n_layers):
            a = self.h_convs[l](h) + self.v_to_h[l](v_pre[l + 1]) + bh[l + 1]
            h = h + self.h_outs[l](_gate(a))
        return self.head(h).squeeze(1)

    def logits(self, s: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """Logit of P(s_k = +1 | earlier spins, T) at every site. ``s``: (B, L, L) of +-1."""
        x = s.unsqueeze(1).to(torch.float32)
        bv, bh = self._biases(T)
        return self.horizontal(x, self.vertical(x, bv), bh)

    def log_prob(self, s: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """Exact log q(s | T), summed over sites. Shape (B,)."""
        z = self.logits(s, T)
        # log sigmoid(s * z): log P(+1) = log sigmoid(z), log P(-1) = log sigmoid(-z)
        return F.logsigmoid(s.to(torch.float32) * z).sum(dim=(1, 2))

    def log_prob_sym(self, s: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        """Exact log of the Z2-symmetrised model q_sym(s) = [q(s) + q(-s)] / 2."""
        both = torch.stack([self.log_prob(s, T), self.log_prob(-s, T)])
        return torch.logsumexp(both, dim=0) - math.log(2.0)

    @torch.no_grad()
    def sample(self, n: int, L: int, T: float | torch.Tensor, generator: torch.Generator | None = None,
               symmetrize: bool = True) -> torch.Tensor:
        """Draw ``n`` exact samples from q (or q_sym) at temperature(s) T. Returns int8 (n, L, L).

        Row by row: the vertical stack is recomputed once per row (it never sees the current
        row), then the horizontal stack runs on that single row once per site. This gives the
        same logits as :meth:`logits` (tested) at about 1/L of the naive cost.
        """
        T = torch.as_tensor(T, dtype=torch.float32).expand(n).contiguous()
        bv, bh = self._biases(T)
        s = torch.zeros(n, 1, L, L)
        for i in range(L):
            v_pre = [p[:, :, i : i + 1, :] for p in self.vertical(s, bv)]
            for j in range(L):
                z = self.horizontal(s[:, :, i : i + 1, :], v_pre, bh)[:, 0, j]
                u = torch.rand(n, generator=generator)
                s[:, 0, i, j] = torch.where(u < torch.sigmoid(z), 1.0, -1.0)
        out = s[:, 0]
        if symmetrize:
            flip = torch.rand(n, generator=generator) < 0.5
            out = torch.where(flip[:, None, None], -out, out)
        return out.to(torch.int8)
