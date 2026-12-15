"""Module B1: Monte Carlo of classical O(3) spins with biquadratic and 4-spin terms.

1. Observables scan: energy and |m| per spin vs T for L = 6..12. By the Mermin-Wagner theorem a
   2D model with continuous symmetry has no long-range order at T > 0, so |m| must shrink as L
   grows at every temperature (slowly at low T, where the correlation length is huge).
2. Datasets at T_main, L_main for Module B2: independent chains, samples spaced by 2 tau_int.
3. A long plain-Metropolis reference run at T_main (energy, G(r), tau_int) for Module B3.

Usage:  python scripts/b1_heisenberg_mc.py [--quick] [--plot-only]
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spinml.heisenberg.hamiltonian import Couplings, energies, random_configuration  # noqa: E402
from spinml.heisenberg.mc import sample_chain, tune_step  # noqa: E402
from spinml.heisenberg.observables import correlation_function, magnetization_per_spin  # noqa: E402
from spinml.utils.io import CONFIGS_DIR, DATA_DIR, FIGURES_DIR, RESULTS_DIR, git_commit_hash, load_json, load_yaml, save_json  # noqa: E402
from spinml.utils.seeding import derive_seed, seed_numba  # noqa: E402
from spinml.utils.stats import integrated_autocorr_time, mean_and_error  # noqa: E402


def chain(L, T, c, n_sweeps, seed, save_every=0, n_burn=2000):
    seed_numba(seed)
    S = random_configuration(L, L, np.random.default_rng(seed))
    delta = tune_step(S, 1.0 / T, c.as_tuple(), n_sweeps=n_burn)
    t0 = time.perf_counter()
    E, X, acc = sample_chain(S, 1.0 / T, c.as_tuple(), delta, n_sweeps, save_every)
    return E, X, acc, delta, time.perf_counter() - t0


def run(cfg: dict, mode: str) -> dict:
    mc = cfg[mode]
    c = Couplings(**cfg["couplings"])
    seed, T0, L0 = cfg["seed"], cfg["T_main"], cfg["L_main"]
    out = {"mode": mode, "git_commit": git_commit_hash(), "config": cfg, "scan": {}}

    # 1. observables scan --------------------------------------------------------------------
    for L in cfg["scan_sizes"]:
        rows = []
        for T in cfg["scan_temperatures"]:
            E, X, acc, delta, _ = chain(L, T, c, mc["scan_sweeps"], derive_seed(seed, "scan", L, T), save_every=10)
            e = E / L**2
            tau = integrated_autocorr_time(e)
            em, ee = mean_and_error(e, tau)
            m = magnetization_per_spin(X)  # saved every 10 sweeps: correlated, so use tau of this series
            mm, me = mean_and_error(m, integrated_autocorr_time(m))
            rows.append({"T": T, "energy": em, "energy_err": ee, "abs_m": mm, "abs_m_err": me,
                         "tau_energy": tau, "acceptance": acc, "delta": delta})
        out["scan"][str(L)] = rows
        print(f"[B1] scan L={L}: " + " ".join(f"T={r['T']}:e={r['energy']:.3f},|m|={r['abs_m']:.3f}" for r in rows), flush=True)

    # 2. reference run at (L0, T0): tau, energy, G(r) -------------------------------------------
    E, X, acc, delta, secs = chain(L0, T0, c, mc["n_reference_sweeps"], derive_seed(seed, "reference"), save_every=10)
    e = E / L0**2
    tau = integrated_autocorr_time(e)
    em, ee = mean_and_error(e, tau)
    G = correlation_function(X)
    # G(r) error by blocking over the saved (correlated) configurations
    n_blocks = 50
    blocks = np.array_split(np.arange(len(X)), n_blocks)
    Gb = np.array([correlation_function(X[b]) for b in blocks])
    G_err = Gb.std(axis=0, ddof=1) / math.sqrt(n_blocks)
    out["reference"] = {"L": L0, "T": T0, "n_sweeps": len(E), "energy": em, "energy_err": ee, "tau_energy": tau,
                        "acceptance": acc, "delta": delta, "seconds_per_sweep": secs / len(E),
                        "G": G.tolist(), "G_err": G_err.tolist()}
    print(f"[B1] reference L={L0} T={T0}: e = {em:.5f} +- {ee:.5f}, tau_E = {tau:.1f} sweeps, acc {acc:.2f}, "
          f"{secs / len(E) * 1e6:.1f} us/sweep", flush=True)

    # 3. datasets: independent chains, spacing 2 tau --------------------------------------------
    spacing = max(1, math.ceil(2 * tau))
    n_total = mc["n_train_pool"] + mc["n_val"] + mc["n_test"]
    per_chain = math.ceil(n_total / mc["n_chains"])
    configs = []
    for k in range(mc["n_chains"]):
        _, X, _, _, _ = chain(L0, T0, c, per_chain * spacing, derive_seed(seed, "data", k), save_every=spacing)
        configs.append(X)
    # interleave chains so every split mixes all chains, then split
    X = np.stack(configs, axis=1).reshape(-1, L0, L0, 3)[:n_total]
    E_all = energies(X.astype(np.float64), c)
    a, b = mc["n_train_pool"], mc["n_train_pool"] + mc["n_val"]
    path = DATA_DIR / "heisenberg" / mode / f"L{L0}_T{T0}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X_train=X[:a], E_train=E_all[:a], X_val=X[a:b], E_val=E_all[a:b],
                        X_test=X[b:], E_test=E_all[b:], T=T0, couplings=np.array(c.as_tuple()), spacing=spacing)
    out["dataset"] = {"path": str(path.relative_to(DATA_DIR.parent)), "spacing_sweeps": spacing, "n_train_pool": a,
                      "n_val": b - a, "n_test": len(X) - b, "energy_per_spin_mean": float(E_all.mean() / L0**2),
                      "energy_per_spin_std": float(E_all.std() / L0**2)}
    print(f"[B1] dataset: {len(X)} configs (spacing {spacing} sweeps, {mc['n_chains']} chains) -> {path.name}")
    return out


def make_figures(r: dict, fig_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    from spinml.utils.plotting import INK_SECONDARY, apply_style, save, series_style

    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
    for i, (L, rows) in enumerate(r["scan"].items()):
        st = series_style(i)
        T = [x["T"] for x in rows]
        axes[0].errorbar(T, [x["energy"] for x in rows], [x["energy_err"] for x in rows], label=f"L = {L}", mfc="white", **st)
        axes[1].errorbar(T, [x["abs_m"] for x in rows], [x["abs_m_err"] for x in rows], label=f"L = {L}", mfc="white", **st)
    axes[0].set_xlabel("temperature T")
    axes[0].set_ylabel("energy per spin")
    axes[1].set_xlabel("temperature T")
    axes[1].set_ylabel("|m| per spin")
    axes[1].text(0.97, 0.95, "|m| falls as L grows:\nno true long-range order\n(Mermin–Wagner)", transform=axes[1].transAxes,
                 ha="right", va="top", fontsize=8, color=INK_SECONDARY)
    axes[0].legend()
    ref = r["reference"]
    rr = np.arange(len(ref["G"]))
    axes[2].errorbar(rr, ref["G"], ref["G_err"], **series_style(1))
    axes[2].set_xlabel("distance r")
    axes[2].set_ylabel("G(r) = ⟨S_i · S_i+r⟩")
    axes[2].set_title(f"L = {ref['L']}, T = {ref['T']}", fontsize=9)
    fig.suptitle("B1: classical O(3) spins with biquadratic and 4-spin terms (Metropolis)", x=0.01, ha="left")
    fig.tight_layout()
    return [save(fig, fig_dir / "b1_heisenberg_observables.png")]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--config", default=str(CONFIGS_DIR / "b_heisenberg.yaml"))
    args = p.parse_args()
    mode = "quick" if args.quick else "full"
    res_path = RESULTS_DIR / f"b1_heisenberg_{mode}.json"
    fig_dir = FIGURES_DIR / "quick" if args.quick else FIGURES_DIR
    if args.plot_only:
        r = load_json(res_path)
    else:
        t0 = time.perf_counter()
        r = run(load_yaml(args.config), mode)
        r["total_seconds"] = time.perf_counter() - t0
        save_json(r, res_path)
        print(f"[B1] saved {res_path.name} ({r['total_seconds']:.0f} s)")
    for path in make_figures(r, fig_dir):
        print(f"[B1] figure: {path.relative_to(FIGURES_DIR.parent)}")


if __name__ == "__main__":
    main()
