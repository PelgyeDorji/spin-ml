"""Correctness checks for the autoregressive generative model (Milestone A3)."""

import itertools

import numpy as np
import pytest
import torch

from spinml.ising.exact import brute_force, kaufman_log_z
from spinml.models.generative import ConditionalPixelCNN


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    m = ConditionalPixelCNN(channels=8, n_layers=2, **kw)
    # random (non-zero) weights everywhere so no dependency is hidden by a zero initialisation
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.3)
    return m.eval()


def _random_spins(n, L, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.where(torch.rand(n, L, L, generator=g) < 0.5, -1.0, 1.0)


def test_autoregressive_property():
    """The logit at site k may depend only on spins before k in raster order."""
    L = 6
    m = _model()
    s = _random_spins(1, L)
    T = torch.tensor([2.3])
    base = m.logits(s, T)
    for k in range(L * L):
        i, j = divmod(k, L)
        s2 = s.clone()
        s2[0, i, j] *= -1
        changed = (m.logits(s2, T) - base).abs()[0].flatten() > 1e-6
        assert not changed[: k + 1].any(), f"flipping site {k} changed a logit at or before it"


def test_receptive_field_has_no_blind_spot():
    """Every earlier site within reach should influence the last site (no PixelCNN blind spot)."""
    L = 5
    m = _model()
    s = _random_spins(1, L, seed=1)
    T = torch.tensor([2.0])
    last = L * L - 1
    base = m.logits(s, T)[0].flatten()[last]
    influenced = 0
    for k in range(last):
        i, j = divmod(k, L)
        s2 = s.clone()
        s2[0, i, j] *= -1
        influenced += abs(m.logits(s2, T)[0].flatten()[last] - base) > 1e-7
    assert influenced == last


def test_normalised_exactly():
    """Sum over all 2^(L*L) configurations of q(s|T) is 1 (L = 3: 512 states)."""
    L = 3
    m = _model()
    states = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=L * L))).view(-1, L, L)
    for T in (1.5, 2.27, 3.2):
        Tt = torch.full((len(states),), T)
        total = torch.logsumexp(m.log_prob(states, Tt), 0).exp().item()
        total_sym = torch.logsumexp(m.log_prob_sym(states, Tt), 0).exp().item()
        assert total == pytest.approx(1.0, abs=1e-5)
        assert total_sym == pytest.approx(1.0, abs=1e-5)


def test_symmetrised_likelihood_is_z2_invariant():
    m = _model()
    s = _random_spins(16, 6)
    T = torch.full((16,), 2.1)
    assert torch.allclose(m.log_prob_sym(s, T), m.log_prob_sym(-s, T), atol=1e-6)
    assert not torch.allclose(m.log_prob(s, T), m.log_prob(-s, T), atol=1e-3)  # control


def test_row_by_row_sampler_matches_full_forward():
    """Sampling with the same random numbers must reproduce the full-lattice logits' choices."""
    L, n = 5, 64
    m = _model()
    g = torch.Generator().manual_seed(3)
    s = m.sample(n, L, 2.4, generator=g, symmetrize=False).float()
    # replay: with the same uniforms, every spin must equal the choice the full forward pass implies
    g = torch.Generator().manual_seed(3)
    z = m.logits(s, torch.full((n,), 2.4))
    u = torch.empty(n, L, L)
    for i in range(L):
        for j in range(L):
            u[:, i, j] = torch.rand(n, generator=g)
    expected = torch.where(u < torch.sigmoid(z), 1.0, -1.0)
    assert torch.equal(expected, s)


def test_sample_frequencies_match_model_probabilities():
    """Empirical frequencies of the 16 states of a 2x2 lattice agree with exp(log_prob)."""
    L, n = 2, 40000
    m = _model(seed=4)
    g = torch.Generator().manual_seed(5)
    s = m.sample(n, L, 2.0, generator=g, symmetrize=True)
    codes = ((s.view(n, -1) > 0).long() * (2 ** torch.arange(4))).sum(1)
    freq = torch.bincount(codes, minlength=16).double() / n
    states = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=4))).view(-1, 2, 2)
    st_codes = ((states.view(16, -1) > 0).long() * (2 ** torch.arange(4))).sum(1)
    p = torch.zeros(16, dtype=torch.float64)
    p[st_codes] = m.log_prob_sym(states, torch.full((16,), 2.0)).exp().double()
    assert torch.allclose(freq, p, atol=4 * float(np.sqrt(0.25 / n)))


def test_exact_entropy_identity():
    """S = beta <E> + ln Z (used to turn the model's NLL into an exact KL divergence)."""
    L, T = 4, 2.3
    bf = brute_force(L, T)
    # entropy by direct summation over all states
    from spinml.ising.exact import enumerate_states

    E, _ = enumerate_states(L)
    logw = -E / T
    logZ = np.logaddexp.reduce(logw)
    p = np.exp(logw - logZ)
    S_direct = -(p * np.log(p)).sum()
    S_identity = bf["energy"] * L * L / T + kaufman_log_z(L, T)
    assert S_identity == pytest.approx(S_direct, rel=1e-9)
