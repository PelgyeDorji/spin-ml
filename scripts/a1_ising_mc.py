"""Milestone A1: simulate the 2D Ising model, validate against exact results, make figures.

Usage
-----
    python scripts/a1_ising_mc.py --quick        # ~1-2 min: L = 8, 16
    python scripts/a1_ising_mc.py                # full:     L = 8, 16, 32
    python scripts/a1_ising_mc.py --plot-only    # redraw figures from saved results

Outputs
-------
    data/ising/{mode}/L{L}.npz            decorrelated configurations for A2/A3 (git-ignored)
    results/a1_ising_{mode}.json          every number behind every figure
    figures/[quick/]a1_*.png              figures
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spinml.ising import mc  # noqa: E402
from spinml.ising.exact import (  # noqa: E402
    T_C,
    exact_finite_energy,
    exact_finite_specific_heat,
    onsager_energy,
    yang_magnetization,
)
from spinml.ising.observables import binder_crossing, correlation_function  # noqa: E402
from spinml.ising.simulate import ChainSettings, run_temperature  # noqa: E402
from spinml.utils.io import (  # noqa: E402
    CONFIGS_DIR,
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    git_commit_hash,
    load_json,
    load_yaml,
    save_json,
    save_spin_configs,
)
from spinml.utils.seeding import derive_seed, seed_numba  # noqa: E402
from spinml.utils.stats import integrated_autocorr_time  # noqa: E402


# --------------------------------------------------------------------------- simulation
def simulate(cfg: dict, mode: str) -> dict:
    run = cfg[mode]
    temps = [float(t) for t in cfg["temperatures"]]
    settings = ChainSettings(
        n_burn=run["n_burn"],
        n_pilot=run["n_pilot"],
        n_measure=run["n_measure"],
        n_configs=run["n_configs"],
        algorithm="wolff",
    )
    results: dict = {
        "mode": mode,
        "seed": cfg["seed"],
        "git_commit": git_commit_hash(),
        "temperatures": temps,
        "T_c_exact": T_C,
        "sizes": run["sizes"],
        "settings": settings.__dict__,
        "observables": {},
        "correlation": {},
    }
    corr_T = [min(temps, key=lambda t: abs(t - tc)) for tc in cfg["correlation_temperatures"]]
    results["correlation_temperatures"] = corr_T

    for L in run["sizes"]:
        rows, all_configs = [], []
        t0 = time.perf_counter()
        for T in temps:
            res = run_temperature(L, T, settings, seed=derive_seed(cfg["seed"], "A1", L, T))
            o = dict(res.observables)
            o.update(T=T, spacing=res.spacing, tau_pilot=res.tau_pilot, seconds=res.seconds)
            o["energy_exact_finite"] = exact_finite_energy(L, T)
            o["specific_heat_exact_finite"] = exact_finite_specific_heat(L, T)
            rows.append(o)
            all_configs.append(res.configs)
            if T in corr_T:
                results["correlation"][f"L{L}_T{T}"] = correlation_function(res.configs).tolist()
        save_spin_configs(
            DATA_DIR / "ising" / mode / f"L{L}.npz",
            np.stack(all_configs),
            temperatures=np.array(temps),
        )
        results["observables"][str(L)] = rows
        print(f"  L={L:3d}: {len(temps)} temperatures in {time.perf_counter() - t0:6.1f} s")
    return results


def autocorrelation_comparison(cfg: dict, mode: str) -> dict:
    """tau_int of |m| and e for Metropolis vs Wolff, plus wall-clock cost per sweep."""
    run = cfg[mode]
    temps = [float(t) for t in cfg["temperatures"]]
    out: dict = {}
    for L in run["tau_sizes"]:
        N = L * L
        rows = []
        for T in temps:
            row = {"T": T}
            for name, n_sweeps in (("metropolis", run["tau_sweeps"]), ("wolff", run["tau_sweeps"] // 4)):
                seed = derive_seed(cfg["seed"], "A1-tau", L, T, name)
                rng = np.random.default_rng(seed)
                seed_numba(seed)
                spins = mc.random_configuration(L, rng)
                # Start every chain from an equilibrium state (Wolff burn-in is fast at all T),
                # so we measure *equilibrium* autocorrelation, not equilibration.
                mc.wolff_burn_in(spins, 1.0 / T, 500)
                algo = mc.ALGORITHMS[name]
                k = mc.equilibrate(spins, 1.0 / T, 1000, algo)
                t0 = time.perf_counter()
                E, M, _ = mc.sample_chain(spins, 1.0 / T, n_sweeps, algo, n_sweeps + 1, k)
                sec = (time.perf_counter() - t0) / n_sweeps
                tau_m = integrated_autocorr_time(np.abs(M) / N)
                tau_e = integrated_autocorr_time(E / N)
                row[name] = {
                    "tau_abs_m": tau_m,
                    "tau_energy": tau_e,
                    "seconds_per_sweep": sec,
                    "n_sweeps": n_sweeps,
                    # Rule of thumb: tau estimates are trustworthy if the run is >~ 100 tau.
                    "reliable": bool(n_sweeps > 100 * max(tau_m, tau_e)),
                }
            rows.append(row)
        out[str(L)] = rows
        print(f"  tau comparison L={L} done")
    return out


def summarize(results: dict) -> dict:
    """Headline validation numbers."""
    summary: dict = {"pulls_energy": {}, "pulls_specific_heat": {}}
    for L, rows in results["observables"].items():
        pe = [(r["energy"] - r["energy_exact_finite"]) / r["energy_err"] for r in rows]
        pc = [
            (r["specific_heat"] - r["specific_heat_exact_finite"]) / r["specific_heat_err"]
            for r in rows
        ]
        summary["pulls_energy"][L] = {
            "max_abs": float(np.max(np.abs(pe))),
            "mean": float(np.mean(pe)),
            "rms": float(np.sqrt(np.mean(np.square(pe)))),
        }
        summary["pulls_specific_heat"][L] = {
            "max_abs": float(np.max(np.abs(pc))),
            "rms": float(np.sqrt(np.mean(np.square(pc)))),
        }
        by_T = {r["T"]: r for r in rows}
        summary[f"abs_m_L{L}_T1.0"] = by_T[1.0]["abs_m"]
        summary[f"abs_m_L{L}_T3.5"] = by_T[3.5]["abs_m"]
    sizes = sorted(int(L) for L in results["observables"])
    temps = np.array(results["temperatures"])
    crossings = {}
    for a, b in zip(sizes[:-1], sizes[1:]):
        ra, rb = results["observables"][str(a)], results["observables"][str(b)]
        t, dt = binder_crossing(
            temps,
            np.array([r["binder"] for r in ra]),
            np.array([r["binder_err"] for r in ra]),
            np.array([r["binder"] for r in rb]),
            np.array([r["binder_err"] for r in rb]),
            seed=derive_seed(results["seed"], "crossing", a, b),
        )
        crossings[f"{a}-{b}"] = {"T_cross": t, "err": dt, "deviation_from_Tc": t - T_C}
    summary["binder_crossings"] = crossings
    return summary


# ------------------------------------------------------------------------------ figures
def make_figures(results: dict, fig_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    from spinml.utils.plotting import INK_SECONDARY, REFERENCE, apply_style, save, series_style

    apply_style()
    sizes = [int(L) for L in results["observables"]]
    paths = []
    Tfine = np.linspace(1.0, 3.5, 400)

    def col(L, key):
        return np.array([r[key] for r in results["observables"][str(L)]])

    # ---- Figure 1: observables vs T, with exact results --------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    ax = axes.ravel()
    panels = [
        ("energy", "Energy per spin  $e$", 0),
        ("abs_m", r"$\langle|m|\rangle$ per spin", 1),
        ("specific_heat", "Specific heat per spin  $c$", 2),
        ("susceptibility", r"Susceptibility per spin  $\chi$", 3),
        ("binder", r"Binder cumulant  $U$", 4),
    ]
    for key, label, i in panels:
        for j, L in enumerate(sizes):
            st = series_style(j)
            ax[i].errorbar(
                col(L, "T"), col(L, key), yerr=col(L, key + "_err"), ls="none",
                ms=4, mec=st["color"], mfc="white", mew=1.2, ecolor=st["color"],
                marker=st["marker"], label=f"MC, L = {L}",
            )
            if key in ("energy", "specific_heat"):
                fn = exact_finite_energy if key == "energy" else exact_finite_specific_heat
                ax[i].plot(Tfine, [fn(L, t) for t in Tfine], color=st["color"], lw=1.0,
                           alpha=0.8, label=f"exact, L = {L}")
        ax[i].axvline(T_C, color=INK_SECONDARY, lw=0.8, ls=":")
        ax[i].set_xlabel("Temperature  $T$")
        ax[i].set_title(label, loc="left")
    ax[0].plot(Tfine, onsager_energy(Tfine), color=REFERENCE, ls="--", lw=1.1,
               label=r"Onsager, $L=\infty$")
    ax[1].plot(Tfine, yang_magnetization(Tfine), color=REFERENCE, ls="--", lw=1.1,
               label=r"Yang, $L=\infty$")
    ax[0].legend(loc="upper left", fontsize=7.5)
    ax[1].legend(loc="lower left", fontsize=7.5)
    ax[4].text(T_C + 0.03, 0.05, r"$T_c$", color=INK_SECONDARY)

    # pull panel: (MC - exact) / error, should scatter within about +-2
    for j, L in enumerate(sizes):
        st = series_style(j)
        pull = (col(L, "energy") - col(L, "energy_exact_finite")) / col(L, "energy_err")
        ax[5].plot(col(L, "T"), pull, ls="none", marker=st["marker"], color=st["color"],
                   label=f"L = {L}")
    ax[5].axhspan(-2, 2, color="#e7e7e7", alpha=0.6, lw=0)
    ax[5].axhline(0, color=INK_SECONDARY, lw=0.8)
    ax[5].set_ylim(-4.5, 4.5)
    ax[5].set_xlabel("Temperature  $T$")
    ax[5].set_title(r"Energy check: (MC $-$ exact) / error", loc="left")
    ax[5].legend(loc="upper right", ncol=len(sizes))
    fig.suptitle("2D Ising model: Monte Carlo (Wolff) vs exact solutions", x=0.01, ha="left",
                 fontsize=11.5)
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "a1_observables.png"))

    # ---- Figure 2: Binder cumulant crossing (zoom) --------------------------------------
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for j, L in enumerate(sizes):
        st = series_style(j)
        T, U, dU = col(L, "T"), col(L, "binder"), col(L, "binder_err")
        sel = (T >= 2.05) & (T <= 2.5)
        ax.errorbar(T[sel], U[sel], yerr=dU[sel], color=st["color"], marker=st["marker"],
                    ms=4, lw=1.2, label=f"L = {L}")
    ax.axvline(T_C, color=REFERENCE, ls="--", lw=1.0)
    ax.text(T_C + 0.005, ax.get_ylim()[0] + 0.02, r"exact $T_c$ = 2.269", color=INK_SECONDARY,
            fontsize=8)
    ax.set_xlabel("Temperature  $T$")
    ax.set_ylabel(r"$U = 1 - \langle m^4\rangle / 3\langle m^2\rangle^2$")
    ax.set_title("Binder cumulants cross near the exact $T_c$", loc="left")
    ax.legend()
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "a1_binder_crossing.png"))

    # ---- Figure 3: correlation function G(r) ---------------------------------------------
    cT = results["correlation_temperatures"]
    fig, axes = plt.subplots(1, len(cT), figsize=(3.6 * len(cT), 3.3), sharey=True)
    regime = {0: "below $T_c$", 1: "near $T_c$", 2: "above $T_c$"}
    for i, T in enumerate(cT):
        for j, L in enumerate(sizes):
            key = f"L{L}_T{T}"
            if key not in results["correlation"]:
                continue
            G = np.array(results["correlation"][key])
            st = series_style(j)
            axes[i].plot(np.arange(len(G)), G, color=st["color"], marker=st["marker"], ms=4,
                         label=f"L = {L}")
        if T < T_C:
            m_inf = yang_magnetization(T)[0]
            axes[i].axhline(m_inf**2, color=REFERENCE, ls="--", lw=1.0,
                            label=r"$m_\infty^2$ (Yang)")
        axes[i].set_title(f"T = {T}  ({regime.get(i, '')})", loc="left")
        axes[i].set_xlabel("Distance  r  (lattice units)")
        axes[i].legend(fontsize=7.5)
    axes[0].set_ylabel(r"$G(r) = \langle s_i\, s_{i+r}\rangle$")
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "a1_correlation.png"))

    # ---- Figure 4: Metropolis vs Wolff autocorrelation ------------------------------------
    tau = results.get("autocorrelation")
    if tau:
        tau_sizes = [int(L) for L in tau]
        fig, axes = plt.subplots(2, len(tau_sizes), figsize=(4.6 * len(tau_sizes), 6.0),
                                 squeeze=False)
        algo_style = {"metropolis": ("#6a4ce2", "o"), "wolff": ("#008a17", "s")}
        for c, L in enumerate(tau_sizes):
            rows = tau[str(L)]
            T = np.array([r["T"] for r in rows])
            for name, (color, marker) in algo_style.items():
                t_m = np.array([r[name]["tau_abs_m"] for r in rows])
                sec = np.array([r[name]["seconds_per_sweep"] for r in rows])
                ok = np.array([r[name]["reliable"] for r in rows])
                axes[0, c].plot(T, t_m, color=color, marker=marker, ms=4, label=name.capitalize())
                if (~ok).any():
                    axes[0, c].plot(T[~ok], t_m[~ok], ls="none", marker="x", color=INK_SECONDARY,
                                    ms=7, label="run < 100 tau (lower bound)" if name == "metropolis" else None)
                # cost of one statistically independent sample = 2 tau sweeps x time per sweep
                axes[1, c].plot(T, 2 * t_m * sec * 1e6, color=color, marker=marker, ms=4,
                                label=name.capitalize())
            for r_ in (0, 1):
                axes[r_, c].set_yscale("log")
                axes[r_, c].axvline(T_C, color=INK_SECONDARY, ls=":", lw=0.8)
                axes[r_, c].set_xlabel("Temperature  $T$")
            axes[0, c].set_title(rf"$\tau_{{int}}$ of $|m|$ (sweeps), L = {L}", loc="left")
            axes[1, c].set_title(rf"CPU time per independent sample ($\mu$s), L = {L}", loc="left")
            axes[0, c].legend(fontsize=7.5)
        fig.suptitle("Critical slowing down: single-spin Metropolis vs Wolff clusters",
                     x=0.01, ha="left", fontsize=11.5)
        fig.tight_layout()
        paths.append(save(fig, fig_dir / "a1_autocorrelation.png"))
    return paths


# --------------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="small, fast run (< ~2 min)")
    p.add_argument("--plot-only", action="store_true", help="redraw figures from saved JSON")
    p.add_argument("--config", default=str(CONFIGS_DIR / "a1_ising.yaml"))
    args = p.parse_args()
    mode = "quick" if args.quick else "full"
    res_path = RESULTS_DIR / f"a1_ising_{mode}.json"
    fig_dir = FIGURES_DIR / "quick" if args.quick else FIGURES_DIR

    if args.plot_only:
        results = load_json(res_path)
    else:
        cfg = load_yaml(args.config)
        t0 = time.perf_counter()
        print(f"[A1] mode={mode}: production runs (Wolff)")
        results = simulate(cfg, mode)
        print("[A1] Metropolis vs Wolff autocorrelation")
        results["autocorrelation"] = autocorrelation_comparison(cfg, mode)
        results["summary"] = summarize(results)
        results["total_seconds"] = time.perf_counter() - t0
        save_json(results, res_path)
        print(f"[A1] saved {res_path.relative_to(RESULTS_DIR.parent)} "
              f"({results['total_seconds']:.0f} s)")

    for path in make_figures(results, fig_dir):
        print(f"[A1] figure: {path.relative_to(FIGURES_DIR.parent)}")
    s = results["summary"]
    print("[A1] Binder crossings:", {k: f"{v['T_cross']:.4f} +- {v['err']:.4f}"
                                     for k, v in s["binder_crossings"].items()},
          f"(exact T_c = {T_C:.4f})")
    print("[A1] energy pulls |max|:", {k: round(v["max_abs"], 2) for k, v in s["pulls_energy"].items()})


if __name__ == "__main__":
    main()
