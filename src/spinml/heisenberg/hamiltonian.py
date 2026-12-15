"""Classical O(3) spin model on a periodic square lattice (Module B, the "expensive" target).

Spins are unit 3D vectors, stored as an array ``S`` of shape (Ly, Lx, 3). The Hamiltonian is

    H = - J1 sum_nn  S_i . S_j                    nearest neighbours (4 per site)
        - J2 sum_nnn S_i . S_j                    diagonal next-nearest neighbours (4 per site)
        - K  sum_nn  (S_i . S_j)^2                biquadratic: NOT linear in S_i . S_j
        - J4 sum_plaquettes [ (S1.S2)(S3.S4) + (S1.S4)(S2.S3) - (S1.S3)(S2.S4) ]
                                                  4-spin ring exchange on each square plaquette

Every term is built from dot products, so H is unchanged when all spins are rotated (or
reflected) by the same 3x3 orthogonal matrix: global O(3) symmetry. The biquadratic and 4-spin
terms are what a linear effective model  -sum_r J(r) S_i . S_{i+r}  cannot represent exactly.

Each Hamiltonian term is listed once: bonds to the right and down (nn), down-right and
down-left (nnn), and the plaquette whose top-left corner is the site.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class Couplings:
    J1: float = 1.0
    J2: float = 0.0
    K: float = 0.0
    J4: float = 0.0

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.J1, self.J2, self.K, self.J4)


@njit(cache=True)
def _dot(S, y1, x1, y2, x2):
    return S[y1, x1, 0] * S[y2, x2, 0] + S[y1, x1, 1] * S[y2, x2, 1] + S[y1, x1, 2] * S[y2, x2, 2]


@njit(cache=True)
def _plaquette(S, y, x, Ly, Lx):
    """Ring-exchange term of the plaquette with top-left corner (y, x)."""
    y1, x1 = y, x
    y2, x2 = y, (x + 1) % Lx
    y3, x3 = (y + 1) % Ly, (x + 1) % Lx
    y4, x4 = (y + 1) % Ly, x
    return (_dot(S, y1, x1, y2, x2) * _dot(S, y3, x3, y4, x4)
            + _dot(S, y1, x1, y4, x4) * _dot(S, y2, x2, y3, x3)
            - _dot(S, y1, x1, y3, x3) * _dot(S, y2, x2, y4, x4))


@njit(cache=True)
def _bond_nn(d, J1, K):
    return -J1 * d - K * d * d


@njit(cache=True)
def total_energy(S, J1, J2, K, J4):
    """Total energy of one configuration S (Ly, Lx, 3)."""
    Ly, Lx = S.shape[0], S.shape[1]
    E = 0.0
    for y in range(Ly):
        for x in range(Lx):
            yd, xr, xl = (y + 1) % Ly, (x + 1) % Lx, (x - 1 + Lx) % Lx
            E += _bond_nn(_dot(S, y, x, y, xr), J1, K) + _bond_nn(_dot(S, y, x, yd, x), J1, K)
            if J2 != 0.0:
                E -= J2 * (_dot(S, y, x, yd, xr) + _dot(S, y, x, yd, xl))
            if J4 != 0.0:
                E -= J4 * _plaquette(S, y, x, Ly, Lx)
    return E


@njit(cache=True)
def local_energy(S, y, x, J1, J2, K, J4):
    """Sum of every Hamiltonian term that contains site (y, x).

    The energy change of a single-spin update is local_energy(new) - local_energy(old).
    """
    Ly, Lx = S.shape[0], S.shape[1]
    yu, yd = (y - 1 + Ly) % Ly, (y + 1) % Ly
    xl, xr = (x - 1 + Lx) % Lx, (x + 1) % Lx
    e = (_bond_nn(_dot(S, y, x, y, xr), J1, K) + _bond_nn(_dot(S, y, x, y, xl), J1, K)
         + _bond_nn(_dot(S, y, x, yd, x), J1, K) + _bond_nn(_dot(S, y, x, yu, x), J1, K))
    if J2 != 0.0:
        e -= J2 * (_dot(S, y, x, yd, xr) + _dot(S, y, x, yd, xl) + _dot(S, y, x, yu, xr) + _dot(S, y, x, yu, xl))
    if J4 != 0.0:
        e -= J4 * (_plaquette(S, y, x, Ly, Lx) + _plaquette(S, y, xl, Ly, Lx)
                   + _plaquette(S, yu, x, Ly, Lx) + _plaquette(S, yu, xl, Ly, Lx))
    return e


def energies(configs: np.ndarray, c: Couplings) -> np.ndarray:
    """Total energy of each configuration in a batch (n, Ly, Lx, 3)."""
    return np.array([total_energy(np.ascontiguousarray(s, dtype=np.float64), *c.as_tuple()) for s in configs])


def random_configuration(Ly: int, Lx: int, rng: np.random.Generator) -> np.ndarray:
    """Independent uniformly random unit vectors."""
    v = rng.normal(size=(Ly, Lx, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)
