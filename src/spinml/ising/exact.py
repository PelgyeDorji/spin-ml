"""Exact results for the 2D square-lattice Ising model (J = 1, k_B = 1).

These are the "ground truth" the Monte Carlo code is validated against.

* :data:`T_C` -- exact critical temperature, ``2 / ln(1 + sqrt 2)`` (Onsager 1944).
* :func:`onsager_energy` -- exact energy per spin of the *infinite* lattice (Onsager 1944).
* :func:`yang_magnetization` -- exact spontaneous magnetisation of the infinite lattice
  (Onsager's announced result, proved by C. N. Yang, Phys. Rev. 85, 808 (1952)).
* :func:`kaufman_log_z` -- exact partition function of a *finite* ``L x L`` periodic
  lattice (B. Kaufman, Phys. Rev. 76, 1232 (1949); form used in P. D. Beale,
  PRL 76, 78 (1996)). This lets us check Monte Carlo at the same finite L, with no
  finite-size excuse.
* :func:`brute_force` -- enumerate all 2^(L^2) states for tiny lattices (L <= 4). Used to
  test both the Kaufman formula and the samplers (including the full energy histogram).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ellipk

T_C: float = 2.0 / np.log(1.0 + np.sqrt(2.0))  # = 2.269185...


def onsager_energy(T: np.ndarray | float) -> np.ndarray:
    """Exact energy per spin of the infinite 2D Ising model.

    u(T) = -coth(2K) * [1 + (2/pi) * (2 tanh^2(2K) - 1) * K1(k)],
    K = 1/T,  k = 2 sinh(2K) / cosh^2(2K),
    with K1 the complete elliptic integral of the first kind (SciPy's ``ellipk`` takes
    the parameter m = k^2). At T_c the bracket is 0 * infinity; the limit is
    u(T_c) = -sqrt(2), which we return explicitly.
    """
    T = np.atleast_1d(np.asarray(T, dtype=np.float64))
    K = 1.0 / T
    k = 2.0 * np.sinh(2 * K) / np.cosh(2 * K) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        u = -(1.0 / np.tanh(2 * K)) * (
            1.0 + (2.0 / np.pi) * (2.0 * np.tanh(2 * K) ** 2 - 1.0) * ellipk(k**2)
        )
    u = np.where(np.isclose(T, T_C, rtol=0, atol=1e-12), -np.sqrt(2.0), u)
    return u


def yang_magnetization(T: np.ndarray | float) -> np.ndarray:
    """Exact spontaneous magnetisation per spin: (1 - sinh(2/T)^-4)^(1/8) below T_c, else 0."""
    T = np.atleast_1d(np.asarray(T, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        x = 1.0 - np.sinh(2.0 / T) ** -4
    return np.where(T < T_C, np.clip(x, 0.0, None) ** 0.125, 0.0)


def _log_2cosh(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    return ax + np.log1p(np.exp(-2.0 * ax))


def _log_abs_2sinh(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    with np.errstate(divide="ignore"):
        return ax + np.log(-np.expm1(-2.0 * ax))


def kaufman_log_z(L: int, T: float) -> float:
    """``ln Z`` of the periodic ``L x L`` Ising model, exactly (Kaufman 1949).

    Z = 1/2 (2 sinh 2K)^(N/2) * (Z1 + Z2 + Z3 + Z4),  N = L^2, K = 1/T, with
        Z1 = prod_{r=0}^{L-1} 2 cosh(L g_{2r+1} / 2)   Z2 = prod 2 sinh(L g_{2r+1} / 2)
        Z3 = prod_{r=0}^{L-1} 2 cosh(L g_{2r}   / 2)   Z4 = prod 2 sinh(L g_{2r}   / 2)
    where cosh(g_k) = cosh(2K) coth(2K) - cos(pi k / L) for k >= 1 and the special
    g_0 = 2K + ln tanh K, which is negative above T_c (so Z4 < 0 there).
    Everything is done in log space with explicit signs to avoid overflow.
    """
    K = 1.0 / T
    k = np.arange(2 * L)
    cosh_g = np.cosh(2 * K) / np.tanh(2 * K) - np.cos(np.pi * k / L)
    gamma = np.arccosh(np.maximum(cosh_g, 1.0))
    gamma[0] = 2 * K + np.log(np.tanh(K))
    g_odd = gamma[1::2]
    g_even = gamma[0::2]

    logs = np.array(
        [
            np.sum(_log_2cosh(L * g_odd / 2)),
            np.sum(_log_abs_2sinh(L * g_odd / 2)),
            np.sum(_log_2cosh(L * g_even / 2)),
            np.sum(_log_abs_2sinh(L * g_even / 2)),
        ]
    )
    signs = np.array([1.0, np.prod(np.sign(g_odd)), 1.0, np.prod(np.sign(g_even))])
    keep = signs != 0
    logs, signs = logs[keep], signs[keep]
    lmax = logs.max()
    total = np.sum(signs * np.exp(logs - lmax))
    N = L * L
    return float(np.log(0.5) + 0.5 * N * np.log(2 * np.sinh(2 * K)) + lmax + np.log(total))


def exact_finite_energy(L: int, T: float, h: float = 1e-5) -> float:
    """Exact energy per spin of the finite L x L lattice: ``-(1/N) d lnZ / d beta``."""
    beta = 1.0 / T
    dlnz = (kaufman_log_z(L, 1.0 / (beta + h)) - kaufman_log_z(L, 1.0 / (beta - h))) / (2 * h)
    return -dlnz / (L * L)


def exact_finite_specific_heat(L: int, T: float, h: float = 1e-4) -> float:
    """Exact specific heat per spin of the finite lattice: ``beta^2/N d^2 lnZ / d beta^2``."""
    beta = 1.0 / T
    f = lambda b: kaufman_log_z(L, 1.0 / b)  # noqa: E731
    d2 = (f(beta + h) - 2 * f(beta) + f(beta - h)) / h**2
    return beta**2 * d2 / (L * L)


def enumerate_states(L: int) -> tuple[np.ndarray, np.ndarray]:
    """All 2^(L^2) states of an L x L periodic lattice: (total energies, total magnetisations)."""
    N = L * L
    if N > 20:
        raise ValueError("brute force only for tiny lattices (L <= 4)")
    idx = np.arange(2**N, dtype=np.int64)
    bits = (idx[:, None] >> np.arange(N)) & 1
    s = (2 * bits - 1).astype(np.int64).reshape(-1, L, L)
    E = -np.sum(s * (np.roll(s, -1, axis=1) + np.roll(s, -1, axis=2)), axis=(1, 2))
    M = s.sum(axis=(1, 2))
    return E, M


def brute_force(L: int, T: float) -> dict[str, float]:
    """Exact thermal averages for a tiny lattice by summing over every state."""
    E, M = enumerate_states(L)
    N = L * L
    logw = -E / T
    w = np.exp(logw - logw.max())
    Z_scaled = w.sum()
    p = w / Z_scaled
    e = E / N
    m = np.abs(M) / N
    return {
        "log_z": float(np.log(Z_scaled) + logw.max()),
        "energy": float(np.sum(p * e)),
        "abs_m": float(np.sum(p * m)),
        "specific_heat": float(N * (np.sum(p * e**2) - np.sum(p * e) ** 2) / T**2),
    }


def exact_energy_distribution(L: int, T: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact probability of each total-energy level for a tiny lattice (by enumeration)."""
    E, _ = enumerate_states(L)
    levels, counts = np.unique(E, return_counts=True)  # counts = density of states g(E)
    logw = np.log(counts) - levels / T
    p = np.exp(logw - logw.max())
    return levels, p / p.sum()
