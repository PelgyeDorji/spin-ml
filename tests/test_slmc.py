"""SLMC must sample the exact Boltzmann distribution, whatever the effective model."""

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from spinml.heisenberg.hamiltonian import Couplings, random_configuration
from spinml.models.linear_effective import LinearEffective
from spinml.slmc.slmc import run_slmc


@pytest.mark.parametrize("J_eff", [0.6, 1.0])
def test_slmc_is_exact_even_with_a_wrong_effective_model(J_eff):
    """Chain (1 x 32 ring) with a biquadratic term; the effective model is a deliberately
    imperfect linear one. SLMC must still reproduce the exact per-bond energy (1D integral)."""
    J1, K, T, Lx = 1.0, 0.8, 0.9, 32
    c = Couplings(J1=J1, K=K)
    beta = 1.0 / T
    w = lambda x: np.exp(beta * (J1 * x + K * x * x))  # noqa: E731
    u_exact = quad(lambda x: (-J1 * x - K * x * x) * w(x), -1, 1)[0] / quad(w, -1, 1)[0]

    model = LinearEffective(n_shells=1)
    with torch.no_grad():
        model.J.fill_(J_eff)
    rng = np.random.default_rng(0)
    S0 = np.stack([random_configuration(1, Lx, rng) for _ in range(16)])
    res = run_slmc(model, S0, c, T, n_steps=700, n_local=2 * Lx, seed=1)
    u = res.energies[100:] / Lx - (-J1 - K)  # remove the constant self-bond (Ly = 1)
    per_chain = u.mean(axis=0)
    mean, err = per_chain.mean(), per_chain.std(ddof=1) / np.sqrt(len(per_chain))
    assert abs(mean - u_exact) < 4 * err + 1e-3, (mean, err, u_exact)
    assert 0.02 < res.acceptance < 1.0
