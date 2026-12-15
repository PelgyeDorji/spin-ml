"""Statistics for correlated Monte Carlo time series.

Key idea: successive Markov-chain samples are *correlated*, so the naive error bar
``std / sqrt(n)`` is too small. We fix this in two standard ways:

1. **Integrated autocorrelation time** ``tau_int`` (Sokal 1997; Madras & Sokal 1988).
   With normalised autocorrelation function ``rho(t)``,

       tau_int = 1/2 + sum_{t>=1} rho(t),

   the chain of ``n`` samples contains roughly ``n / (2 tau_int)`` *independent*
   samples, so the error of the mean is ``sqrt(2 tau_int * var / n)``.
   (With this convention an uncorrelated series has ``tau_int = 1/2``.)
   The infinite sum is noisy, so we truncate it at the smallest window ``W`` with
   ``W >= c * tau_int(W)`` (Sokal's automatic windowing, c ~ 5).

2. **Jackknife over blocks** for non-linear quantities such as the specific heat
   (a variance) or the Binder cumulant (a ratio of moments): cut the series into
   blocks much longer than ``tau_int``, recompute the quantity leaving one block out
   each time, and use the spread of those estimates.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def autocorrelation_function(x: np.ndarray) -> np.ndarray:
    """Normalised autocorrelation ``rho(t)`` for t = 0..n-1, computed with an FFT.

    ``rho(t) = C(t) / C(0)`` with ``C(t) = mean_s[(x_s - xbar)(x_{s+t} - xbar)]``.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 2:
        raise ValueError("need at least 2 samples")
    xc = x - x.mean()
    if np.allclose(xc, 0.0):
        # Constant series (e.g. a frozen chain): treat as uncorrelated, rho = delta(t).
        rho = np.zeros(n)
        rho[0] = 1.0
        return rho
    nfft = 1 << (2 * n - 1).bit_length()  # zero-pad to avoid circular wrap-around
    f = np.fft.rfft(xc, n=nfft)
    acov = np.fft.irfft(f * np.conjugate(f), n=nfft)[:n]
    acov /= n  # biased estimator (standard; lower variance than dividing by n - t)
    return acov / acov[0]


def integrated_autocorr_time(x: np.ndarray, c: float = 5.0) -> float:
    """Integrated autocorrelation time with Sokal's automatic window.

    Returns ``tau_int`` in units of the sampling interval (e.g. sweeps).
    """
    rho = autocorrelation_function(x)
    n = len(rho)
    taus = 0.5 + np.cumsum(rho[1:])  # taus[W-1] = tau_int estimated with window W
    windows = np.arange(1, n)
    ok = windows >= c * taus
    if np.any(ok):
        w = int(np.argmax(ok))
    else:  # chain too short for a reliable estimate; return the last value
        w = len(taus) - 1
    return float(max(taus[w], 0.5))


def integrated_autocorr_time_chains(x: np.ndarray, c: float = 5.0) -> float:
    """tau_int from several independent chains of equal length, array (n_steps, n_chains).

    Each chain is centred on the grand mean, the autocovariances are averaged over chains, and
    Sokal's window is applied to the averaged function. Short chains therefore pool their
    information instead of each giving a noisy estimate.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    xc = x - x.mean()
    if np.allclose(xc, 0.0):
        return 0.5
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, n=nfft, axis=0)
    acov = np.fft.irfft(f * np.conjugate(f), n=nfft, axis=0)[:n].mean(axis=1) / n
    rho = acov / acov[0]
    taus = 0.5 + np.cumsum(rho[1:])
    ok = np.arange(1, n) >= c * taus
    w = int(np.argmax(ok)) if np.any(ok) else len(taus) - 1
    return float(max(taus[w], 0.5))


def mean_and_error(x: np.ndarray, tau: float | None = None) -> tuple[float, float]:
    """Mean and its autocorrelation-corrected standard error."""
    x = np.asarray(x, dtype=np.float64)
    if tau is None:
        tau = integrated_autocorr_time(x)
    n = len(x)
    var = x.var(ddof=1)
    return float(x.mean()), float(np.sqrt(2.0 * tau * var / n))


def level_crossing(x: np.ndarray, y: np.ndarray, level: float = 0.5) -> float:
    """First x where a (mostly decreasing) curve y(x) drops through ``level``.

    Linear interpolation between the two bracketing points; NaN if it never crosses.
    """
    x = np.asarray(x, dtype=np.float64)
    d = np.asarray(y, dtype=np.float64) - level
    for k in range(len(d) - 1):
        if d[k] >= 0 > d[k + 1]:
            return float(x[k] + (x[k + 1] - x[k]) * d[k] / (d[k] - d[k + 1]))
    return float("nan")


def jackknife(
    series: Sequence[np.ndarray],
    func: Callable[..., float],
    n_blocks: int = 20,
) -> tuple[float, float]:
    """Blocked jackknife estimate of ``func(*series)`` and its standard error.

    Parameters
    ----------
    series
        Equal-length time series (e.g. ``(e, m)``) that ``func`` combines.
    func
        Maps the series (or a subset of their samples) to one number,
        e.g. ``lambda e: N * e.var() / T**2`` for the specific heat.
    n_blocks
        Number of blocks. Each block should be much longer than ``tau_int``.
    """
    arrays = [np.asarray(s, dtype=np.float64) for s in series]
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("all series must have the same length")
    n_blocks = min(n_blocks, n)
    block = n // n_blocks
    arrays = [a[: block * n_blocks] for a in arrays]
    full = func(*arrays)
    estimates = np.empty(n_blocks)
    for b in range(n_blocks):
        keep = np.ones(block * n_blocks, dtype=bool)
        keep[b * block : (b + 1) * block] = False
        estimates[b] = func(*[a[keep] for a in arrays])
    mean_est = estimates.mean()
    err = np.sqrt((n_blocks - 1) / n_blocks * np.sum((estimates - mean_est) ** 2))
    # Bias-corrected estimate (standard jackknife bias correction).
    value = n_blocks * full - (n_blocks - 1) * mean_est
    return float(value), float(err)
