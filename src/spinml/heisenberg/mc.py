"""Single-spin Metropolis for classical O(3) spins (Numba).

Move: S_i -> normalise(S_i + delta * g), g ~ N(0, I_3). The probability density of the new
direction depends only on the angle between old and new spin, and the same construction
taken backwards gives the same density, so the proposal is symmetric and the plain Metropolis
rule  accept with min(1, exp(-beta dE))  satisfies detailed balance.

The step size delta is tuned during burn-in only (target 30-50% acceptance) and then frozen:
changing it during measurement would break the Markov property.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from spinml.heisenberg.hamiltonian import local_energy, total_energy


@njit(cache=True)
def metropolis_sweep(S, beta, J1, J2, K, J4, delta):
    """L*L random-site single-spin updates. Returns (accepted count, total energy change)."""
    Ly, Lx = S.shape[0], S.shape[1]
    N = Ly * Lx
    acc = 0
    dE_total = 0.0
    old = np.empty(3)
    for _ in range(N):
        k = np.random.randint(N)
        y, x = k // Lx, k % Lx
        e_old = local_energy(S, y, x, J1, J2, K, J4)
        for a in range(3):
            old[a] = S[y, x, a]
        n0 = S[y, x, 0] + delta * np.random.normal()
        n1 = S[y, x, 1] + delta * np.random.normal()
        n2 = S[y, x, 2] + delta * np.random.normal()
        norm = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        S[y, x, 0], S[y, x, 1], S[y, x, 2] = n0 / norm, n1 / norm, n2 / norm
        dE = local_energy(S, y, x, J1, J2, K, J4) - e_old
        if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
            acc += 1
            dE_total += dE
        else:
            for a in range(3):
                S[y, x, a] = old[a]
    return acc, dE_total


def tune_step(S: np.ndarray, beta: float, couplings: tuple, n_sweeps: int = 400,
              delta: float = 0.5, target: tuple[float, float] = (0.35, 0.45)) -> float:
    """Burn-in that also adapts delta towards the target acceptance band. Returns the final delta."""
    for i in range(n_sweeps):
        acc, _ = metropolis_sweep(S, beta, *couplings, delta)
        rate = acc / (S.shape[0] * S.shape[1])
        if i % 10 == 9:
            if rate < target[0]:
                delta *= 0.85
            elif rate > target[1]:
                delta = min(delta * 1.15, 4.0)
    return delta


def sample_chain(S: np.ndarray, beta: float, couplings: tuple, delta: float, n_sweeps: int,
                 save_every: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """Run n_sweeps; record total energy after each sweep and (optionally) every save_every-th config.

    Returns (energies, configs (n_saved, Ly, Lx, 3) float32, acceptance rate).
    """
    E = np.empty(n_sweeps)
    e = total_energy(S, *couplings)
    saved = []
    acc_total = 0
    for t in range(n_sweeps):
        acc, dE = metropolis_sweep(S, beta, *couplings, delta)
        acc_total += acc
        e += dE
        E[t] = e
        if save_every and (t + 1) % save_every == 0:
            saved.append(S.astype(np.float32).copy())
    configs = np.stack(saved) if saved else np.empty((0,) + S.shape, dtype=np.float32)
    return E, configs, acc_total / (n_sweeps * S.shape[0] * S.shape[1])
