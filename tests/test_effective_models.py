"""Symmetry and correctness checks for the Module B effective models."""

import numpy as np
import pytest
import torch

from spinml.heisenberg.hamiltonian import Couplings, energies, random_configuration
from spinml.models.linear_effective import LinearEffective
from spinml.models.transformer_equivariant import EquivariantTransformer
from spinml.models.transformer_plain import PlainTransformer
from spinml.utils.rotations import random_rotation

torch.set_default_dtype(torch.float32)


def _configs(n, L, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([random_configuration(L, L, rng) for _ in range(n)])


def _randomise(m, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.5)
    return m


def _rotate(S: torch.Tensor, R: np.ndarray) -> torch.Tensor:
    return S @ torch.as_tensor(R, dtype=S.dtype).T


def test_linear_fit_recovers_exact_couplings():
    """For a pure bilinear target (K = J4 = 0) the least-squares fit is exact."""
    c = Couplings(J1=1.0, J2=0.3)
    X = _configs(200, 6)
    E = torch.as_tensor(energies(X, c))
    m = LinearEffective().fit(torch.as_tensor(X, dtype=torch.float64), E)
    assert np.allclose(m.J.detach().numpy(), [1.0, 0.3, 0, 0, 0], atol=1e-6)


@pytest.mark.parametrize("n_layers", [1, 3])
def test_equivariant_spins_rotate_and_energy_is_invariant(n_layers):
    m = _randomise(EquivariantTransformer(n_layers=n_layers)).double()
    S = torch.as_tensor(_configs(8, 6, seed=1))
    rng = np.random.default_rng(2)
    E = m(S)
    eff = m.effective_spins(S)
    for proper in (True, False):
        R = random_rotation(rng) @ (np.eye(3) if proper else np.diag([1.0, 1.0, -1.0]))
        RS = _rotate(S, R)
        assert torch.allclose(m.effective_spins(RS), _rotate(eff, R), atol=1e-12)  # equivariant
        assert torch.allclose(m(RS), E, atol=1e-10)                                  # invariant


def test_equivariant_model_is_translation_invariant_and_size_agnostic():
    m = _randomise(EquivariantTransformer(n_layers=2), seed=3).double()
    S = torch.as_tensor(_configs(4, 7, seed=4))
    assert torch.allclose(m(torch.roll(S, shifts=(2, -3), dims=(1, 2))), m(S), atol=1e-10)
    assert m(torch.as_tensor(_configs(2, 10, seed=5))).shape == (2,)  # runs on another L


def test_zero_layers_equals_linear_model():
    lin = _randomise(LinearEffective(), seed=6).double()
    eq = EquivariantTransformer(n_layers=0).double()
    eq.init_from_linear(lin.J.detach(), lin.e0.detach())
    S = torch.as_tensor(_configs(5, 6, seed=7))
    assert torch.allclose(eq(S), lin(S), atol=1e-12)


def test_plain_transformer_is_not_rotation_invariant():
    """Control: without built-in symmetry, a random global rotation changes the prediction."""
    m = _randomise(PlainTransformer(L=6), seed=8).eval()
    S = torch.as_tensor(_configs(8, 6, seed=9), dtype=torch.float32)
    R = random_rotation(np.random.default_rng(10))
    with torch.no_grad():
        assert (m(_rotate(S, R)) - m(S)).abs().max() > 1e-2
