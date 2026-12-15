"""Random rotations of 3D spin configurations."""

from __future__ import annotations

import numpy as np


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """A uniformly random rotation matrix in SO(3) (Haar measure), via a random unit quaternion."""
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def random_rotations(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.stack([random_rotation(rng) for _ in range(n)])


def rotate_configs(configs: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Apply rotation R (3x3, or one per config (n, 3, 3)) to every spin: S_i -> R S_i."""
    if R.ndim == 2:
        return configs @ R.T
    return np.einsum("nab,n...b->n...a", R, configs)
