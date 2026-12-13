"""Monte Carlo samplers for the 2D Ising model, compiled with Numba.

Model
-----
Square lattice of ``L x L`` spins ``s_i = +-1`` with periodic boundaries and

    H = -J * sum_<ij> s_i s_j ,   J = 1, k_B = 1.

The sum runs over each nearest-neighbour *bond* once (2N bonds for N = L^2 spins),
so the ground state has energy ``-2N``.

Algorithms
----------
* **Metropolis (single spin flip).** Pick a random site, propose flipping it, accept
  with probability ``min(1, exp(-beta * dE))``. One *sweep* = N attempted flips.
  Random site selection gives exact *detailed balance*:
  ``P(a) W(a->b) = P(b) W(b->a)`` with ``P ~ exp(-beta H)``.
* **Wolff cluster algorithm** (Wolff, PRL 62, 361 (1989)). Grow a cluster from a random
  seed spin by adding aligned neighbours with probability ``p_add = 1 - exp(-2 beta J)``,
  then flip the whole cluster. This ``p_add`` makes the move rejection-free *and*
  detailed-balanced. Near T_c clusters are as big as the correlation length, so the
  algorithm decorrelates large regions in one move and avoids *critical slowing down*.
  To compare fairly with Metropolis we define one *Wolff sweep* as a **fixed** number
  ``n_clusters`` of cluster flips, chosen during burn-in so that about N spins are flipped
  per sweep on average (``n_clusters = round(N / <cluster size>)``).

  Pitfall we hit (and caught with the exact tests): defining a sweep as "flip clusters
  *until* >= N spins have flipped" is **biased**. That stopping rule depends on the state
  (ordered states have big clusters, so sweeps that end there end sooner), and measuring
  at a state-dependent stopping time does not sample the Boltzmann distribution. A fixed
  number of valid moves per sweep is always safe.

All kernels use Numba's internal RNG; seed it with
:func:`spinml.utils.seeding.seed_numba` for reproducibility.
"""

from __future__ import annotations

import numpy as np
from numba import njit

METROPOLIS = 0
WOLFF = 1
ALGORITHMS = {"metropolis": METROPOLIS, "wolff": WOLFF}


def random_configuration(L: int, rng: np.random.Generator) -> np.ndarray:
    """Infinite-temperature ("hot") start: independent random spins, dtype int8."""
    return rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L))


def ordered_configuration(L: int) -> np.ndarray:
    """Zero-temperature ("cold") start: all spins up."""
    return np.ones((L, L), dtype=np.int8)


@njit(cache=True)
def total_energy(spins: np.ndarray) -> int:
    """Total energy ``H = -sum_<ij> s_i s_j`` (each bond counted once)."""
    L = spins.shape[0]
    e = 0
    for i in range(L):
        ip = (i + 1) % L
        for j in range(L):
            jp = (j + 1) % L
            e -= np.int64(spins[i, j]) * (np.int64(spins[ip, j]) + np.int64(spins[i, jp]))
    return e


@njit(cache=True)
def total_magnetization(spins: np.ndarray) -> int:
    """Total magnetisation ``M = sum_i s_i``."""
    m = 0
    for v in spins.ravel():
        m += np.int64(v)
    return m


@njit(cache=True)
def delta_energy(spins: np.ndarray, i: int, j: int) -> int:
    """Energy change if spin (i, j) were flipped: ``dE = 2 s_ij * (sum of 4 neighbours)``."""
    L = spins.shape[0]
    nb = (
        np.int64(spins[(i + 1) % L, j])
        + np.int64(spins[(i + L - 1) % L, j])
        + np.int64(spins[i, (j + 1) % L])
        + np.int64(spins[i, (j + L - 1) % L])
    )
    return 2 * np.int64(spins[i, j]) * nb


@njit(cache=True)
def metropolis_sweep(spins: np.ndarray, beta: float) -> int:
    """One Metropolis sweep (N random single-spin-flip attempts), in place.

    Returns the number of accepted flips. For +-1 spins on the square lattice the only
    positive energy changes are dE = 4 and dE = 8, so we precompute their Boltzmann
    factors.
    """
    L = spins.shape[0]
    n = L * L
    w4 = np.exp(-4.0 * beta)
    w8 = np.exp(-8.0 * beta)
    accepted = 0
    for _ in range(n):
        i = np.random.randint(0, L)
        j = np.random.randint(0, L)
        dE = delta_energy(spins, i, j)
        if dE <= 0:
            spins[i, j] = -spins[i, j]
            accepted += 1
        elif dE == 4:
            if np.random.random() < w4:
                spins[i, j] = -spins[i, j]
                accepted += 1
        else:  # dE == 8
            if np.random.random() < w8:
                spins[i, j] = -spins[i, j]
                accepted += 1
    return accepted


@njit(cache=True)
def wolff_cluster(spins: np.ndarray, p_add: float, stack: np.ndarray) -> int:
    """Grow and flip one Wolff cluster in place. Returns the cluster size.

    Spins are flipped as soon as they join the cluster, so "is this neighbour still
    equal to the original seed spin?" doubles as the "not yet in the cluster" test.
    ``stack`` is a work buffer of length >= N (each site is pushed at most once).
    """
    L = spins.shape[0]
    i0 = np.random.randint(0, L)
    j0 = np.random.randint(0, L)
    s0 = spins[i0, j0]
    spins[i0, j0] = -s0
    stack[0] = i0 * L + j0
    top = 1
    size = 1
    while top > 0:
        top -= 1
        site = stack[top]
        i = site // L
        j = site % L
        for k in range(4):
            if k == 0:
                ni, nj = (i + 1) % L, j
            elif k == 1:
                ni, nj = (i + L - 1) % L, j
            elif k == 2:
                ni, nj = i, (j + 1) % L
            else:
                ni, nj = i, (j + L - 1) % L
            if spins[ni, nj] == s0 and np.random.random() < p_add:
                spins[ni, nj] = -s0
                stack[top] = ni * L + nj
                top += 1
                size += 1
    return size


@njit(cache=True)
def wolff_sweep(spins: np.ndarray, beta: float, stack: np.ndarray, n_clusters: int) -> int:
    """Flip a fixed number ``n_clusters`` of Wolff clusters. Returns #spins flipped."""
    p_add = 1.0 - np.exp(-2.0 * beta)
    flipped = 0
    for _ in range(n_clusters):
        flipped += wolff_cluster(spins, p_add, stack)
    return flipped


@njit(cache=True)
def wolff_burn_in(spins: np.ndarray, beta: float, n_sweeps: int) -> int:
    """Equilibrate with Wolff moves and choose ``n_clusters`` per sweep.

    Runs about ``n_sweeps`` sweeps' worth of clusters (adapting as it goes) and returns
    ``max(1, round(N / <cluster size>))`` measured over the second half, when the chain
    should already be near equilibrium. Everything produced here is discarded.
    """
    L = spins.shape[0]
    n = L * L
    p_add = 1.0 - np.exp(-2.0 * beta)
    stack = np.empty(n, dtype=np.int64)
    sizes_total = 0
    count = 0
    for sweep in range(n_sweeps):
        flipped = 0
        while flipped < n:
            size = wolff_cluster(spins, p_add, stack)
            flipped += size
            if sweep >= n_sweeps // 2:
                sizes_total += size
                count += 1
    if count == 0:
        return 1
    mean_size = sizes_total / count
    return max(1, int(np.round(n / mean_size)))


@njit(cache=True)
def run_sweeps(
    spins: np.ndarray, beta: float, n_sweeps: int, algorithm: int, n_clusters: int = 1
) -> None:
    """Advance the chain by ``n_sweeps`` sweeps without measuring."""
    stack = np.empty(spins.size, dtype=np.int64)
    for _ in range(n_sweeps):
        if algorithm == METROPOLIS:
            metropolis_sweep(spins, beta)
        else:
            wolff_sweep(spins, beta, stack, n_clusters)


def equilibrate(spins: np.ndarray, beta: float, n_sweeps: int, algorithm: int) -> int:
    """Burn-in for either algorithm. Returns ``n_clusters`` per sweep (1 for Metropolis)."""
    if algorithm == METROPOLIS:
        run_sweeps(spins, beta, n_sweeps, METROPOLIS)
        return 1
    return int(wolff_burn_in(spins, beta, n_sweeps))


@njit(cache=True)
def sample_chain(
    spins: np.ndarray,
    beta: float,
    n_sweeps: int,
    algorithm: int,
    save_every: int,
    n_clusters: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ``n_sweeps`` sweeps, measuring after every sweep.

    ``n_clusters`` = Wolff clusters per sweep (ignored for Metropolis).

    Returns
    -------
    energies : int64[n_sweeps]        total energy after each sweep
    magnetizations : int64[n_sweeps]  total magnetisation after each sweep
    configs : int8[n_sweeps // save_every, L, L]
        snapshots taken every ``save_every`` sweeps (pass a large value to skip).
    """
    L = spins.shape[0]
    stack = np.empty(L * L, dtype=np.int64)
    energies = np.empty(n_sweeps, dtype=np.int64)
    mags = np.empty(n_sweeps, dtype=np.int64)
    n_saved = n_sweeps // save_every
    configs = np.empty((n_saved, L, L), dtype=np.int8)
    k = 0
    for t in range(n_sweeps):
        if algorithm == METROPOLIS:
            metropolis_sweep(spins, beta)
        else:
            wolff_sweep(spins, beta, stack, n_clusters)
        energies[t] = total_energy(spins)
        mags[t] = total_magnetization(spins)
        if (t + 1) % save_every == 0 and k < n_saved:
            configs[k] = spins
            k += 1
    return energies, mags, configs
