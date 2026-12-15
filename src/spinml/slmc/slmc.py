"""Self-Learning Monte Carlo (Liu, Qi, Meng & Fu 2017; Nagai & Tomiya 2024 for Transformers).

One SLMC step from configuration S:
  1. Propose S' by running n_local single-spin Metropolis updates under the cheap effective
     model H_eff (exact detailed balance with respect to exp(-beta H_eff)).
  2. Accept S' with
         A = min(1, exp(-beta [ (E(S') - E(S)) - (E_eff(S') - E_eff(S)) ]))
     using the exact ("expensive") Hamiltonian E once per step.

Why this is exact: the proposal kernel T satisfies  T(S->S') / T(S'->S) = exp(-beta[E_eff(S') -
E_eff(S)]), because a fixed number of random-site Metropolis updates is a power of a reversible
kernel, hence reversible. Plugging this ratio into Metropolis-Hastings,
min(1, p(S') T(S'->S) / (p(S) T(S->S'))), gives exactly A above. A perfect effective model
(E_eff = E + const) accepts everything; a poor one is rejected more often, but the samples
remain exact either way: the model only changes the efficiency, never the answer.

The effective model runs many chains in parallel as a batch; each local update is one batched
forward pass (simple and model-agnostic; works for any differentiable or black-box H_eff).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from spinml.heisenberg.hamiltonian import Couplings, energies


@dataclass
class SLMCResult:
    energies: np.ndarray        # (n_steps, n_chains) exact total energy after each SLMC step
    acceptance: float           # SLMC (exact-Hamiltonian) acceptance rate
    local_acceptance: float     # acceptance of the inner H_eff Metropolis updates
    final: np.ndarray           # final configurations (n_chains, L, L, 3)
    configs: np.ndarray         # saved configurations for observables (n_saved, L, L, 3)
    seconds: float
    n_exact_evaluations: int


class EffectiveSampler:
    """Batched single-spin Metropolis under H_eff (a torch module returning total energies)."""

    def __init__(self, model: nn.Module, beta: float, delta: float, generator: torch.Generator):
        self.model, self.beta, self.delta, self.g = model, beta, delta, generator

    @torch.no_grad()
    def run(self, S: torch.Tensor, E_eff: torch.Tensor, n_updates: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        B, Ly, Lx, _ = S.shape
        rows = torch.arange(B)
        acc = 0
        S = S.clone()
        for _ in range(n_updates):
            k = torch.randint(0, Ly * Lx, (B,), generator=self.g)
            y, x = k // Lx, k % Lx
            old = S[rows, y, x].clone()
            new = old + self.delta * torch.randn(B, 3, generator=self.g, dtype=S.dtype)
            new = new / new.norm(dim=1, keepdim=True)
            S[rows, y, x] = new
            E_new = self.model(S)
            ok = torch.rand(B, generator=self.g, dtype=S.dtype) < torch.exp(-self.beta * (E_new - E_eff))
            S[rows[~ok], y[~ok], x[~ok]] = old[~ok]
            E_eff = torch.where(ok, E_new, E_eff)
            acc += int(ok.sum())
        return S, E_eff, acc / (n_updates * B)


def tune_effective_delta(model: nn.Module, S: torch.Tensor, beta: float, generator: torch.Generator,
                         n_rounds: int = 12, n_updates: int = 64, target: float = 0.4) -> float:
    """Pick the inner step size for ~40% inner acceptance (done before, never during, sampling)."""
    delta = 0.8
    with torch.no_grad():
        E_eff = model(S)
    for _ in range(n_rounds):
        sampler = EffectiveSampler(model, beta, delta, generator)
        S, E_eff, rate = sampler.run(S, E_eff, n_updates)
        delta = float(np.clip(delta * np.exp(1.5 * (rate - target)), 0.05, 3.0))
    return delta


def run_slmc(model: nn.Module, S0: np.ndarray, couplings: Couplings, T: float, n_steps: int,
             n_local: int, seed: int, delta: float | None = None, save_every: int = 0) -> SLMCResult:
    """Run independent SLMC chains in parallel from S0 (n_chains, L, L, 3)."""
    model.eval()
    beta = 1.0 / T
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    S = torch.as_tensor(S0, dtype=torch.float32)
    if delta is None:
        delta = tune_effective_delta(model, S.clone(), beta, g)
    sampler = EffectiveSampler(model, beta, delta, g)
    with torch.no_grad():
        E_eff = model(S)
    E = energies(S.double().numpy(), couplings)
    n_chains = len(S)
    out = np.empty((n_steps, n_chains))
    saved = []
    acc_total, loc_total = 0, 0.0
    t0 = time.perf_counter()
    for t in range(n_steps):
        S_prop, E_eff_prop, loc = sampler.run(S, E_eff, n_local)
        E_prop = energies(S_prop.double().numpy(), couplings)
        log_a = -beta * ((E_prop - E) - (E_eff_prop - E_eff).double().numpy())
        ok = np.log(rng.random(n_chains)) < log_a
        okt = torch.as_tensor(ok)
        S = torch.where(okt[:, None, None, None], S_prop, S)
        E_eff = torch.where(okt, E_eff_prop, E_eff)
        E = np.where(ok, E_prop, E)
        out[t] = E
        acc_total += int(ok.sum())
        loc_total += loc
        if save_every and (t + 1) % save_every == 0:
            saved.append(S.numpy().copy())
    seconds = time.perf_counter() - t0
    configs = np.concatenate(saved) if saved else np.empty((0,) + tuple(S.shape[1:]), dtype=np.float32)
    return SLMCResult(energies=out, acceptance=acc_total / (n_steps * n_chains), local_acceptance=loc_total / n_steps,
                      final=S.numpy(), configs=configs, seconds=seconds, n_exact_evaluations=n_steps * n_chains)
