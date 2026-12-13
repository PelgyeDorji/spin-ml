"""Tests for I/O helpers and the Binder-crossing finder."""

import numpy as np

from spinml.ising.observables import binder_crossing
from spinml.utils.io import load_spin_configs, save_spin_configs
from spinml.utils.seeding import derive_seed


def test_spin_config_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    for L in (6, 8, 16):  # 6 is not a multiple of 8: checks the packbits padding
        x = rng.choice(np.array([-1, 1], dtype=np.int8), size=(3, 5, L, L))
        save_spin_configs(tmp_path / f"c{L}.npz", x, temperatures=np.arange(3.0))
        y, meta = load_spin_configs(tmp_path / f"c{L}.npz")
        assert y.dtype == np.int8 and np.array_equal(x, y)
        assert np.array_equal(meta["temperatures"], np.arange(3.0))


def test_binder_crossing_on_straight_lines():
    T = np.linspace(2.0, 2.6, 13)
    U_small = 0.6 - 0.5 * (T - 2.3)
    U_large = 0.6 - 1.0 * (T - 2.3)  # steeper; crosses U_small exactly at T = 2.3
    err = np.full_like(T, 1e-4)
    t, dt = binder_crossing(T, U_small, err, U_large, err)
    assert abs(t - 2.3) < 1e-9 and dt < 0.01


def test_derive_seed_is_deterministic_and_distinct():
    assert derive_seed(1, "L", 8) == derive_seed(1, "L", 8)
    assert derive_seed(1, "L", 8) != derive_seed(1, "L", 16)
