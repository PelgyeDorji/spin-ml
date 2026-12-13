"""Check the exact reference solutions themselves before trusting them as ground truth."""

import numpy as np
import pytest

from spinml.ising.exact import (
    T_C,
    brute_force,
    exact_finite_energy,
    exact_finite_specific_heat,
    kaufman_log_z,
    onsager_energy,
    yang_magnetization,
)


def test_critical_temperature_value():
    assert T_C == pytest.approx(2.269185314, abs=1e-9)


@pytest.mark.parametrize("L", [2, 3, 4])
@pytest.mark.parametrize("T", [1.0, 2.0, T_C, 2.5, 4.0])
def test_kaufman_matches_brute_force(L, T):
    """Kaufman's closed form must equal the sum over all 2^(L^2) states."""
    bf = brute_force(L, T)
    assert kaufman_log_z(L, T) == pytest.approx(bf["log_z"], rel=1e-12)
    assert exact_finite_energy(L, T) == pytest.approx(bf["energy"], abs=1e-8)
    assert exact_finite_specific_heat(L, T) == pytest.approx(bf["specific_heat"], abs=1e-5)


def test_onsager_limits():
    assert onsager_energy(T_C)[0] == pytest.approx(-np.sqrt(2.0), abs=1e-12)
    assert onsager_energy(0.5)[0] == pytest.approx(-2.0, abs=1e-6)  # ground state
    assert abs(onsager_energy(1000.0)[0]) < 5e-3  # u ~ -2 tanh(1/T) -> 0
    # Continuity through T_c (the formula is 0 * infinity exactly at T_c).
    assert onsager_energy(T_C - 1e-6)[0] == pytest.approx(-np.sqrt(2.0), abs=1e-4)
    assert onsager_energy(T_C + 1e-6)[0] == pytest.approx(-np.sqrt(2.0), abs=1e-4)


@pytest.mark.parametrize("T", [1.5, 2.0, 2.6, 3.5])
def test_large_finite_lattice_approaches_onsager(T):
    """Away from T_c, finite-size corrections decay exponentially in L."""
    assert exact_finite_energy(64, T) == pytest.approx(onsager_energy(T)[0], abs=1e-4)


def test_yang_magnetization():
    assert yang_magnetization(1.0)[0] == pytest.approx(0.99928, abs=1e-5)
    assert yang_magnetization(2.5)[0] == 0.0
    assert yang_magnetization(T_C - 1e-3)[0] < 0.6  # m ~ (T_c - T)^(1/8): steep drop
