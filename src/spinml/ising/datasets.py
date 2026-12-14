"""Load the A1 Monte Carlo snapshots and build labelled ML datasets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spinml.utils.io import DATA_DIR, load_spin_configs


@dataclass
class IsingSnapshots:
    """Configurations ``configs[t, k]`` (int8, +-1) sampled at ``temperatures[t]``."""

    L: int
    temperatures: np.ndarray  # (n_T,)
    configs: np.ndarray  # (n_T, n_per_T, L, L)


def load_snapshots(L: int, mode: str = "full") -> IsingSnapshots:
    path = DATA_DIR / "ising" / mode / f"L{L}.npz"
    if not path.exists():
        flag = " --quick" if mode == "quick" else ""
        raise FileNotFoundError(
            f"{path} not found. Generate it first with: python scripts/a1_ising_mc.py{flag}"
        )
    configs, meta = load_spin_configs(path)
    return IsingSnapshots(L=L, temperatures=meta["temperatures"], configs=configs)


def split_indices(n: int, test_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic random split of range(n) into (train, test) index arrays."""
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(round(test_fraction * n))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


@dataclass
class PhaseDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray  # test split of the *labelled* temperatures
    y_test: np.ndarray
    T_test: np.ndarray
    X_eval: np.ndarray  # held-out configs at *every* temperature, for the P(ordered) curve
    T_eval: np.ndarray


def phase_dataset(
    snaps: IsingSnapshots,
    T_ordered_max: float,
    T_disordered_min: float,
    n_per_T: int | None,
    test_fraction: float,
    seed: int,
) -> PhaseDataset:
    """Label configs as ordered (1) if T <= T_ordered_max, disordered (0) if T >= T_disordered_min.

    Temperatures in between get **no labels**: the network never sees the transition region
    during training. For every temperature, a test split (never trained on) is kept for
    the P(ordered) vs T curve.
    """
    n_avail = snaps.configs.shape[1]
    n_use = n_avail if n_per_T is None else min(n_per_T, n_avail)
    tr_idx, te_idx = split_indices(n_use, test_fraction, seed)
    Xtr, ytr, Xte, yte, Tte, Xev, Tev = [], [], [], [], [], [], []
    for t, T in enumerate(snaps.temperatures):
        c = snaps.configs[t, :n_use]
        Xev.append(c[te_idx])
        Tev.append(np.full(len(te_idx), T))
        if T <= T_ordered_max or T >= T_disordered_min:
            label = 1.0 if T <= T_ordered_max else 0.0
            Xtr.append(c[tr_idx])
            ytr.append(np.full(len(tr_idx), label))
            Xte.append(c[te_idx])
            yte.append(np.full(len(te_idx), label))
            Tte.append(np.full(len(te_idx), T))
    return PhaseDataset(
        X_train=np.concatenate(Xtr),
        y_train=np.concatenate(ytr),
        X_test=np.concatenate(Xte),
        y_test=np.concatenate(yte),
        T_test=np.concatenate(Tte),
        X_eval=np.concatenate(Xev),
        T_eval=np.concatenate(Tev),
    )
