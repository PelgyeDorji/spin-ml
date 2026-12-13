"""High-level driver: equilibrate, measure autocorrelation, produce decorrelated samples.

Protocol for one (L, T) chain
-----------------------------
1. **Burn-in** (equilibration): start from random spins and run ``n_burn`` sweeps that
   are thrown away, so the chain "forgets" its arbitrary start and reaches the
   Boltzmann distribution.
2. **Pilot run**: ``n_pilot`` sweeps used only to estimate the integrated
   autocorrelation time ``tau`` of E and |m|.
3. **Production run**: measure E and M after every sweep (for observables + error bars)
   and save a snapshot every ``spacing = ceil(2 * tau_max)`` sweeps. Snapshots that far
   apart are effectively independent, which is what the ML models in A2/A3 want.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from spinml.ising import mc
from spinml.ising.observables import thermodynamics
from spinml.utils.seeding import seed_numba
from spinml.utils.stats import integrated_autocorr_time


@dataclass
class ChainSettings:
    """Run lengths (in sweeps) for one temperature."""

    n_burn: int = 1000
    n_pilot: int = 5000
    n_measure: int = 20000
    n_configs: int = 1000
    algorithm: str = "wolff"
    max_spacing: int = 1000


@dataclass
class ChainResult:
    L: int
    T: float
    observables: dict[str, float]
    configs: np.ndarray
    energies: np.ndarray
    magnetizations: np.ndarray
    spacing: int
    tau_pilot: float
    seconds: float


def run_temperature(L: int, T: float, settings: ChainSettings, seed: int) -> ChainResult:
    """Simulate one (L, T) point following the burn-in / pilot / production protocol."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    seed_numba(seed)
    algo = mc.ALGORITHMS[settings.algorithm]
    beta = 1.0 / T
    spins = mc.random_configuration(L, rng)

    n_clusters = mc.equilibrate(spins, beta, settings.n_burn, algo)

    E_p, M_p, _ = mc.sample_chain(
        spins, beta, settings.n_pilot, algo, settings.n_pilot + 1, n_clusters
    )
    N = L * L
    tau = max(
        integrated_autocorr_time(E_p / N),
        integrated_autocorr_time(np.abs(M_p) / N),
    )
    spacing = int(min(max(1, math.ceil(2.0 * tau)), settings.max_spacing))

    n_sweeps = max(settings.n_measure, settings.n_configs * spacing)
    E, M, configs = mc.sample_chain(spins, beta, n_sweeps, algo, spacing, n_clusters)
    configs = configs[: settings.n_configs]

    obs = thermodynamics(E, M, L, T)
    obs["n_clusters_per_sweep"] = n_clusters
    return ChainResult(
        L=L,
        T=T,
        observables=obs,
        configs=configs,
        energies=E,
        magnetizations=M,
        spacing=spacing,
        tau_pilot=tau,
        seconds=time.perf_counter() - t0,
    )
