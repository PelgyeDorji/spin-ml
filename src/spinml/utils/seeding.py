"""Reproducible random seeding across Python, NumPy, Numba and (optionally) PyTorch.

Numba-compiled functions use their *own* internal random generator, separate from
NumPy's. Calling ``np.random.seed`` inside an ``@njit`` function is the documented
way to seed it, so we do that in :func:`seed_numba`.
"""

from __future__ import annotations

import random
import zlib

import numpy as np
from numba import njit


@njit(cache=True)
def seed_numba(seed: int) -> None:
    """Seed Numba's internal RNG (used by all ``@njit`` Monte Carlo kernels)."""
    np.random.seed(seed)


def derive_seed(base_seed: int, *keys: object) -> int:
    """Deterministically derive a child seed from a base seed and labels.

    Example: ``derive_seed(42, "L", 16, "T", 2.27)`` always gives the same integer, so
    each (L, T) chain gets its own independent but reproducible random stream, no matter
    in which order the chains are run.
    """
    text = "|".join([str(base_seed), *map(str, keys)])
    return zlib.crc32(text.encode("utf-8")) & 0x7FFFFFFF


def set_seed(seed: int) -> np.random.Generator:
    """Seed every RNG we use and return a fresh NumPy ``Generator``."""
    random.seed(seed)
    np.random.seed(seed)
    seed_numba(seed)
    try:  # torch is optional for Module A1
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)
