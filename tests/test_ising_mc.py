"""Physics validation of the Ising Monte Carlo samplers.

Every check compares simulation to an *exact* answer: brute-force enumeration (L = 4)
or Kaufman's finite-lattice solution (L = 8). Statistical checks allow 4 sigma, so a
correct sampler fails one of them by chance roughly 1 time in 16,000.
"""

import numpy as np
import pytest

from spinml.ising import mc
from spinml.ising.exact import (
    T_C,
    brute_force,
    exact_energy_distribution,
    exact_finite_energy,
    exact_finite_specific_heat,
)
from spinml.ising.observables import correlation_function, thermodynamics
from spinml.ising.simulate import ChainSettings, run_temperature
from spinml.utils.seeding import seed_numba


def _chain(L, T, algorithm, n_sweeps, seed, n_burn=2000):
    rng = np.random.default_rng(seed)
    seed_numba(seed)
    spins = mc.random_configuration(L, rng)
    algo = mc.ALGORITHMS[algorithm]
    k = mc.equilibrate(spins, 1.0 / T, n_burn, algo)
    E, M, _ = mc.sample_chain(spins, 1.0 / T, n_sweeps, algo, n_sweeps + 1, k)
    return E, M


# ---------------------------------------------------------------- deterministic checks
def test_energy_of_simple_states():
    L = 6
    up = np.ones((L, L), dtype=np.int8)
    assert mc.total_energy(up) == -2 * L * L
    checker = np.where((np.add.outer(np.arange(L), np.arange(L)) % 2) == 0, 1, -1).astype(np.int8)
    assert mc.total_energy(checker) == 2 * L * L
    assert mc.total_magnetization(up) == L * L
    assert mc.total_magnetization(checker) == 0


def test_local_energy_change_matches_full_recomputation():
    """dE from the 4 neighbours must equal E(after flip) - E(before) for every site."""
    rng = np.random.default_rng(0)
    for L in (3, 4, 7):
        s = mc.random_configuration(L, rng)
        for i in range(L):
            for j in range(L):
                e0 = mc.total_energy(s)
                d = mc.delta_energy(s, i, j)
                s[i, j] *= -1
                assert mc.total_energy(s) - e0 == d
                s[i, j] *= -1


def test_spin_flip_symmetry_of_energy():
    """Z2 symmetry: flipping every spin leaves the energy unchanged."""
    rng = np.random.default_rng(1)
    s = mc.random_configuration(10, rng)
    assert mc.total_energy(s) == mc.total_energy((-s).astype(np.int8))


def test_wolff_cluster_is_connected_and_aligned():
    """A Wolff move flips one connected cluster of originally-aligned spins."""
    rng = np.random.default_rng(2)
    seed_numba(2)
    L = 12
    s0 = mc.random_configuration(L, rng)
    s = s0.copy()
    stack = np.empty(L * L, dtype=np.int64)
    size = mc.wolff_cluster(s, 0.6, stack)
    flipped = s != s0
    assert flipped.sum() == size
    assert len(np.unique(s0[flipped])) == 1  # all had the same original sign
    # connectivity via flood fill on the flipped mask (periodic)
    start = tuple(np.argwhere(flipped)[0])
    seen = {start}
    todo = [start]
    while todo:
        i, j = todo.pop()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = ((i + di) % L, (j + dj) % L)
            if flipped[n] and n not in seen:
                seen.add(n)
                todo.append(n)
    assert len(seen) == size


# ----------------------------------------------------------- statistical checks
@pytest.mark.parametrize("algorithm", ["metropolis", "wolff"])
@pytest.mark.parametrize("T", [1.8, T_C, 3.0])
def test_energy_histogram_matches_enumeration_L4(algorithm, T):
    """Detailed-balance check on a 4x4 lattice: the *whole* energy distribution sampled by
    MC must match the exact Boltzmann distribution from enumerating all 65,536 states."""
    E, M = _chain(4, T, algorithm, 200_000, seed=10)
    levels, p_exact = exact_energy_distribution(4, T)
    p_mc = np.array([(E == lv).mean() for lv in levels])
    assert np.abs(p_mc - p_exact).sum() / 2 < 0.01  # total variation distance
    obs = thermodynamics(E, M, 4, T)
    bf = brute_force(4, T)
    assert abs(obs["energy"] - bf["energy"]) < 4 * obs["energy_err"]
    assert abs(obs["abs_m"] - bf["abs_m"]) < 4 * obs["abs_m_err"]


@pytest.mark.parametrize("algorithm", ["metropolis", "wolff"])
@pytest.mark.parametrize("T", [2.0, T_C, 2.6])
def test_energy_and_specific_heat_match_kaufman_L8(algorithm, T):
    n = 100_000 if algorithm == "wolff" else 300_000
    E, M = _chain(8, T, algorithm, n, seed=20)
    obs = thermodynamics(E, M, 8, T)
    e_ex = exact_finite_energy(8, T)
    c_ex = exact_finite_specific_heat(8, T)
    assert abs(obs["energy"] - e_ex) < 4 * obs["energy_err"]
    assert abs(obs["specific_heat"] - c_ex) < 4 * obs["specific_heat_err"]


def test_low_and_high_temperature_limits():
    E, M = _chain(16, 1.0, "wolff", 5_000, seed=30)
    assert thermodynamics(E, M, 16, 1.0)["abs_m"] > 0.99  # ordered: |m| -> 1
    E, M = _chain(16, 3.5, "wolff", 5_000, seed=31)
    assert thermodynamics(E, M, 16, 3.5)["abs_m"] < 0.25  # disordered: |m| -> 0 (~1/sqrt(N))


def test_binder_cumulant_ordering_around_tc():
    """Below T_c the larger lattice has the larger U; above T_c the smaller. Hence a crossing."""
    U = {}
    for L in (8, 16):
        for T in (2.1, 2.45):
            E, M = _chain(L, T, "wolff", 30_000, seed=40 + L)
            U[L, T] = thermodynamics(E, M, L, T)["binder"]
    assert U[16, 2.1] > U[8, 2.1]
    assert U[16, 2.45] < U[8, 2.45]


def test_correlation_function_limits():
    ordered = np.ones((5, 8, 8), dtype=np.int8)
    assert np.allclose(correlation_function(ordered), 1.0)
    rng = np.random.default_rng(5)
    noise = rng.choice(np.array([-1, 1], dtype=np.int8), size=(2000, 8, 8))
    G = correlation_function(noise)
    assert G[0] == 1.0 and np.all(np.abs(G[1:]) < 0.02)


def test_run_temperature_is_reproducible():
    s = ChainSettings(n_burn=100, n_pilot=500, n_measure=500, n_configs=20)
    a = run_temperature(8, 2.3, s, seed=123)
    b = run_temperature(8, 2.3, s, seed=123)
    c = run_temperature(8, 2.3, s, seed=124)
    assert np.array_equal(a.energies, b.energies)
    assert np.array_equal(a.configs, b.configs)
    assert not np.array_equal(a.energies, c.energies)
    assert a.configs.shape == (20, 8, 8) and a.configs.dtype == np.int8
