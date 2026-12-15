"""Physics checks for the classical O(3) spin model (Module B1)."""

import numpy as np
import pytest
from scipy.integrate import quad

from spinml.heisenberg.hamiltonian import Couplings, local_energy, random_configuration, total_energy
from spinml.heisenberg.mc import metropolis_sweep, sample_chain, tune_step
from spinml.utils.rotations import random_rotation, rotate_configs
from spinml.utils.seeding import seed_numba
from spinml.utils.stats import integrated_autocorr_time, mean_and_error

FULL = Couplings(J1=1.0, J2=0.3, K=0.5, J4=0.25)


def test_rotation_matrices_are_orthogonal():
    rng = np.random.default_rng(0)
    for _ in range(20):
        R = random_rotation(rng)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("L", [4, 6, 9])
def test_energy_invariant_under_global_rotation_and_reflection(L):
    rng = np.random.default_rng(L)
    for _ in range(10):
        S = random_configuration(L, L, rng)
        E = total_energy(S, *FULL.as_tuple())
        R = random_rotation(rng)
        assert total_energy(np.ascontiguousarray(rotate_configs(S, R)), *FULL.as_tuple()) == pytest.approx(E, abs=1e-11)
        P = R @ np.diag([1.0, 1.0, -1.0])  # improper rotation (reflection): O(3), not just SO(3)
        assert total_energy(np.ascontiguousarray(rotate_configs(S, P)), *FULL.as_tuple()) == pytest.approx(E, abs=1e-11)


def test_each_term_matters_and_is_not_trivially_zero():
    rng = np.random.default_rng(1)
    S = random_configuration(6, 6, rng)
    for c in (Couplings(1, 0, 0, 0), Couplings(0, 1, 0, 0), Couplings(0, 0, 1, 0), Couplings(0, 0, 0, 1)):
        assert abs(total_energy(S, *c.as_tuple())) > 1e-3
    # ferromagnet ground state: N * (-2 J1 - 2 J2 - 2 K - J4)
    G = np.zeros((6, 6, 3))
    G[..., 2] = 1.0
    assert total_energy(G, *FULL.as_tuple()) == pytest.approx(36 * (-2 * 1.0 - 2 * 0.3 - 2 * 0.5 - 0.25))


@pytest.mark.parametrize("shape", [(4, 4), (5, 7), (6, 6)])
def test_local_energy_difference_matches_full_recomputation(shape):
    rng = np.random.default_rng(2)
    S = random_configuration(*shape, rng)
    for _ in range(40):
        y, x = rng.integers(shape[0]), rng.integers(shape[1])
        E0 = total_energy(S, *FULL.as_tuple())
        l0 = local_energy(S, y, x, *FULL.as_tuple())
        v = rng.normal(size=3)
        S[y, x] = v / np.linalg.norm(v)
        dE_full = total_energy(S, *FULL.as_tuple()) - E0
        dE_local = local_energy(S, y, x, *FULL.as_tuple()) - l0
        assert dE_local == pytest.approx(dE_full, abs=1e-11)


def test_metropolis_energy_bookkeeping():
    rng = np.random.default_rng(3)
    S = random_configuration(6, 6, rng)
    seed_numba(3)
    E, _, _ = sample_chain(S, 1.0, FULL.as_tuple(), 0.7, 50)
    assert E[-1] == pytest.approx(total_energy(S, *FULL.as_tuple()), abs=1e-9)
    assert np.allclose(np.linalg.norm(S, axis=-1), 1.0, atol=1e-12)


@pytest.mark.parametrize("J1,K,T", [(1.0, 0.0, 0.7), (1.0, 0.8, 0.9), (-0.5, 1.2, 0.6)])
def test_sampler_reproduces_exact_bond_distribution_on_a_chain(J1, K, T):
    """Detailed-balance check with an exact answer.

    On a 1 x Lx ring (Ly = 1) the vertical bonds join each spin to itself (constant energy) and
    the horizontal bonds form a chain. For a long chain each bond's x = S_i . S_{i+1} is
    independently distributed as  p(x) ~ exp(beta (J1 x + K x^2))  on [-1, 1] (uniform measure,
    as for the cosine of a random angle). The ring's correction is exponentially small for
    Lx = 64. So the Metropolis average energy per bond must match a 1D integral.
    """
    beta = 1.0 / T
    w = lambda x: np.exp(beta * (J1 * x + K * x * x))  # noqa: E731
    Z = quad(w, -1, 1)[0]
    u_exact = quad(lambda x: (-J1 * x - K * x * x) * w(x), -1, 1)[0] / Z

    Lx = 64
    rng = np.random.default_rng(4)
    S = random_configuration(1, Lx, rng)
    c = (J1, 0.0, K, 0.0)
    seed_numba(4)
    delta = tune_step(S, beta, c, n_sweeps=500)
    E, _, _ = sample_chain(S, beta, c, delta, 30000)
    self_bond = -J1 - K  # each site's vertical bond to itself: S.S = 1, constant
    u = (E / Lx - self_bond)
    mean, err = mean_and_error(u, integrated_autocorr_time(u))
    assert abs(mean - u_exact) < 4 * err + 1e-4, (mean, err, u_exact)


def test_step_tuning_reaches_target_acceptance():
    rng = np.random.default_rng(5)
    S = random_configuration(8, 8, rng)
    seed_numba(5)
    delta = tune_step(S, 1.0, FULL.as_tuple(), n_sweeps=400)
    total = 0
    for _ in range(100):
        a, _ = metropolis_sweep(S, 1.0, *FULL.as_tuple(), delta)
        total += a
    assert 0.28 < total / (100 * 64) < 0.52
