"""Symmetry and sanity tests for the A2 phase classifiers."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spinml.ising.datasets import IsingSnapshots, phase_dataset, split_indices  # noqa: E402
from spinml.models.cnn_classifier import (  # noqa: E402
    IsingCNN,
    MagnetizationLogistic,
    Z2SymmetrizedCNN,
    build_classifier,
)
from spinml.models.training import TrainSettings, predict_proba, train_binary_classifier  # noqa: E402
from spinml.utils.stats import level_crossing  # noqa: E402


def _random_spins(n, L, seed=0):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n, L, L)))


def test_symmetrized_model_is_exactly_z2_invariant():
    torch.manual_seed(0)
    model = Z2SymmetrizedCNN().eval()
    s = _random_spins(64, 16)
    with torch.no_grad():
        assert torch.max(torch.abs(model(s) - model(-s))) < 1e-6


def test_plain_model_is_not_z2_invariant_at_random_init():
    """Control for the previous test: invariance is not an accident of the architecture."""
    torch.manual_seed(0)
    model = IsingCNN().eval()
    s = _random_spins(64, 16)
    with torch.no_grad():
        assert torch.max(torch.abs(model(s) - model(-s))) > 1e-4


@pytest.mark.parametrize("variant", ["plain", "invariant"])
def test_models_are_translation_invariant(variant):
    """Circular padding + global average pooling -> invariant to shifts of the torus."""
    torch.manual_seed(1)
    model = build_classifier(variant).eval()
    s = _random_spins(16, 12, seed=3)
    with torch.no_grad():
        out = model(s)
        for shift in [(1, 0), (0, 5), (7, 3)]:
            out_shifted = model(torch.roll(s, shifts=shift, dims=(-2, -1)))
            assert torch.max(torch.abs(out - out_shifted)) < 1e-5


def test_models_accept_any_lattice_size():
    model = IsingCNN().eval()
    for L in (8, 16, 32):
        assert model(_random_spins(4, L)).shape == (4,)


def test_classifier_learns_trivial_ordered_vs_random():
    """Fully ordered vs fully random lattices must be separable in a couple of epochs."""
    rng = np.random.default_rng(0)
    n = 400
    ordered = np.ones((n, 8, 8), dtype=np.int8) * rng.choice([-1, 1], size=(n, 1, 1)).astype(np.int8)
    random = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n, 8, 8))
    X = np.concatenate([ordered, random])
    y = np.concatenate([np.ones(n), np.zeros(n)])
    for model in (build_classifier("invariant"), MagnetizationLogistic()):
        train_binary_classifier(model, X, y, TrainSettings(epochs=30, lr=1e-2, seed=0))
        p = predict_proba(model, X)
        assert np.mean((p > 0.5) == y) > 0.97


def test_level_crossing():
    T = np.linspace(1.0, 3.0, 21)
    p = 1.0 / (1.0 + np.exp(5 * (T - 2.27)))
    assert abs(level_crossing(T, p) - 2.27) < 0.01
    assert np.isnan(level_crossing(T, np.ones_like(T)))


def test_phase_dataset_never_labels_the_transition_region():
    temps = np.array([1.0, 2.0, 2.27, 2.6, 3.5])
    configs = np.ones((5, 50, 4, 4), dtype=np.int8)
    ds = phase_dataset(IsingSnapshots(4, temps, configs), 2.0, 2.6, None, 0.2, seed=0)
    assert set(np.unique(ds.T_test)) == {1.0, 2.0, 2.6, 3.5}
    assert len(ds.X_train) == 4 * 40 and len(ds.X_eval) == 5 * 10
    tr, te = split_indices(50, 0.2, 0)
    assert len(np.intersect1d(tr, te)) == 0
