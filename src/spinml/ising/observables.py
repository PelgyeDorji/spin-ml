"""Thermodynamic observables of the 2D Ising model, with honest error bars.

For a chain of per-spin energies ``e_t = E_t / N`` and magnetisations ``m_t = M_t / N``:

* energy per spin          <e>
* |magnetisation| per spin <|m|>   (|.| because on a finite lattice the sign of m flips
                                    over long times, so <m> = 0 at every T)
* specific heat per spin   c   = N (<e^2> - <e>^2) / T^2        (energy fluctuations)
* susceptibility per spin  chi = N (<m^2> - <|m|>^2) / T        (magnetisation fluctuations)
* Binder cumulant          U   = 1 - <m^4> / (3 <m^2>^2)
      U -> 2/3 deep in the ordered phase, U -> 0 in the disordered phase (Gaussian m),
      and at T_c it takes a universal value nearly independent of L, so curves for
      different L *cross* at T_c. That crossing is our finite-size estimate of T_c.
* spin-spin correlation    G(r) = <s_i s_{i+r}>  averaged over sites i and both lattice
                                  directions, for r = 0 .. L/2.

Error bars: means use the integrated autocorrelation time; non-linear quantities
(c, chi, U) use a blocked jackknife with 50 blocks (see :mod:`spinml.utils.stats`).
Why 50: the error bar is itself an estimate, with relative uncertainty about
1/sqrt(2 (n_blocks - 1)): 16% for 20 blocks, 10% for 50. Blocks must stay much
longer than tau_int (here >= 200 sweeps vs tau_int <~ 2 Wolff sweeps).
"""

from __future__ import annotations

import numpy as np

from spinml.utils.stats import integrated_autocorr_time, jackknife, mean_and_error


def thermodynamics(
    energies: np.ndarray,
    magnetizations: np.ndarray,
    L: int,
    T: float,
    n_blocks: int = 50,
) -> dict[str, float]:
    """Compute all scalar observables (value and error) from a measured chain.

    Parameters
    ----------
    energies, magnetizations
        *Total* E and M after each sweep (as returned by ``sample_chain``).
    """
    N = L * L
    e = np.asarray(energies, dtype=np.float64) / N
    m = np.abs(np.asarray(magnetizations, dtype=np.float64)) / N

    tau_e = integrated_autocorr_time(e)
    tau_m = integrated_autocorr_time(m)
    e_mean, e_err = mean_and_error(e, tau_e)
    m_mean, m_err = mean_and_error(m, tau_m)

    c, c_err = jackknife([e], lambda x: N * x.var() / T**2, n_blocks)
    chi, chi_err = jackknife([m], lambda x: N * (np.mean(x**2) - np.mean(x) ** 2) / T, n_blocks)
    U, U_err = jackknife([m], lambda x: 1.0 - np.mean(x**4) / (3.0 * np.mean(x**2) ** 2), n_blocks)

    return {
        "energy": e_mean,
        "energy_err": e_err,
        "abs_m": m_mean,
        "abs_m_err": m_err,
        "specific_heat": c,
        "specific_heat_err": c_err,
        "susceptibility": chi,
        "susceptibility_err": chi_err,
        "binder": U,
        "binder_err": U_err,
        "tau_energy": tau_e,
        "tau_abs_m": tau_m,
        "n_samples": len(e),
    }


def correlation_function(configs: np.ndarray) -> np.ndarray:
    """Spin-spin correlation ``G(r) = <s_i s_{i+r}>`` for r = 0..L//2.

    Averaged over all sites, both lattice axes and all configurations.
    ``configs`` has shape (n_samples, L, L).
    """
    s = np.asarray(configs, dtype=np.float64)
    L = s.shape[-1]
    G = np.empty(L // 2 + 1)
    for r in range(L // 2 + 1):
        gx = np.mean(s * np.roll(s, -r, axis=-1))
        gy = np.mean(s * np.roll(s, -r, axis=-2))
        G[r] = 0.5 * (gx + gy)
    return G


def binder_crossing(
    T: np.ndarray,
    U_small: np.ndarray,
    U_small_err: np.ndarray,
    U_large: np.ndarray,
    U_large_err: np.ndarray,
    bracket: tuple[float, float] = (2.0, 2.6),
    n_resample: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Temperature where Binder curves of two lattice sizes cross, with an error bar.

    The difference ``d(T) = U_large - U_small`` is positive below T_c and negative above.
    We take the first + to - sign change inside ``bracket`` and interpolate linearly.
    The error comes from re-doing this many times with each U perturbed by its own error
    bar (a parametric bootstrap). Returns (crossing, error); NaN if no crossing is found.
    """
    T = np.asarray(T, dtype=np.float64)
    sel = (T >= bracket[0]) & (T <= bracket[1])
    T = T[sel]

    def cross(d: np.ndarray) -> float:
        for k in range(len(d) - 1):
            if d[k] > 0 >= d[k + 1]:
                return float(T[k] + (T[k + 1] - T[k]) * d[k] / (d[k] - d[k + 1]))
        return float("nan")

    us, ul = np.asarray(U_small)[sel], np.asarray(U_large)[sel]
    es, el = np.asarray(U_small_err)[sel], np.asarray(U_large_err)[sel]
    best = cross(ul - us)
    rng = np.random.default_rng(seed)
    samples = np.array(
        [
            cross((ul + el * rng.normal(size=len(ul))) - (us + es * rng.normal(size=len(us))))
            for _ in range(n_resample)
        ]
    )
    samples = samples[np.isfinite(samples)]
    err = float(samples.std(ddof=1)) if len(samples) > 1 else float("nan")
    return best, err


def config_energy_per_spin(configs: np.ndarray) -> np.ndarray:
    """Vectorised energy per spin for a batch of configurations (n, L, L)."""
    s = np.asarray(configs, dtype=np.float64)
    L = s.shape[-1]
    E = -np.sum(s * (np.roll(s, -1, axis=-1) + np.roll(s, -1, axis=-2)), axis=(-2, -1))
    return E / (L * L)


def config_abs_magnetization(configs: np.ndarray) -> np.ndarray:
    """Vectorised |magnetisation| per spin for a batch of configurations (n, L, L)."""
    s = np.asarray(configs, dtype=np.float64)
    return np.abs(s.mean(axis=(-2, -1)))
