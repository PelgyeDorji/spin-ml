"""Observables for classical O(3) spin configurations (arrays of shape (n, L, L, 3))."""

from __future__ import annotations

import numpy as np


def magnetization_per_spin(configs: np.ndarray) -> np.ndarray:
    """|m| = |sum_i S_i| / N for each configuration."""
    return np.linalg.norm(np.asarray(configs, dtype=np.float64).mean(axis=(1, 2)), axis=-1)


def correlation_function(configs: np.ndarray) -> np.ndarray:
    """G(r) = <S_i . S_{i+r}> for r = 0..L//2, averaged over sites, both axes and configurations."""
    S = np.asarray(configs, dtype=np.float64)
    L = S.shape[1]
    G = np.empty(L // 2 + 1)
    for r in range(L // 2 + 1):
        gx = np.mean(np.sum(S * np.roll(S, -r, axis=2), axis=-1))
        gy = np.mean(np.sum(S * np.roll(S, -r, axis=1), axis=-1))
        G[r] = 0.5 * (gx + gy)
    return G
