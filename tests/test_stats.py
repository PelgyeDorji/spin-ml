"""Tests for the autocorrelation and jackknife machinery (on processes with known answers)."""

import numpy as np

from spinml.utils.stats import (
    autocorrelation_function,
    integrated_autocorr_time,
    jackknife,
    mean_and_error,
)


def _ar1(rho: float, n: int, seed: int) -> np.ndarray:
    """AR(1) process x_t = rho x_{t-1} + noise, whose exact tau_int = (1+rho) / (2(1-rho))."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=n)
    x = np.empty(n)
    x[0] = noise[0] / np.sqrt(1 - rho**2)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + noise[t]
    return x


def test_white_noise_tau_is_one_half():
    x = np.random.default_rng(0).normal(size=100_000)
    assert abs(integrated_autocorr_time(x) - 0.5) < 0.05


def test_ar1_tau_matches_exact():
    rho = 0.9
    exact = (1 + rho) / (2 * (1 - rho))  # 9.5
    tau = integrated_autocorr_time(_ar1(rho, 400_000, seed=1))
    assert abs(tau - exact) / exact < 0.1


def test_ar1_autocorrelation_function_is_geometric():
    rho = 0.8
    acf = autocorrelation_function(_ar1(rho, 400_000, seed=2))
    assert np.allclose(acf[:6], rho ** np.arange(6), atol=0.02)


def test_error_bar_covers_true_mean_for_correlated_data():
    """Over many AR(1) chains, ~95% of 2-sigma intervals should contain the true mean 0."""
    hits = 0
    trials = 200
    for k in range(trials):
        x = _ar1(0.9, 5_000, seed=100 + k)
        mean, err = mean_and_error(x)
        hits += abs(mean) < 2 * err
    assert 0.88 < hits / trials < 0.99


def test_jackknife_of_mean_matches_standard_error_for_iid():
    x = np.random.default_rng(3).normal(size=20_000)
    val, err = jackknife([x], np.mean, n_blocks=50)
    assert abs(val - x.mean()) < 1e-12
    assert abs(err - x.std(ddof=1) / np.sqrt(len(x))) / err < 0.3
