"""Module B3: Self-Learning Monte Carlo with linear, plain-Transformer and equivariant effective models.

For each effective model (trained in B2) we run independent SLMC chains at (L_main, T_main):
  * acceptance rate of the exact-Hamiltonian accept/reject step;
  * integrated autocorrelation time of the energy, in SLMC steps;
  * cost per independent sample in units of exact-Hamiltonian evaluations, compared with plain
    Metropolis (which, when the Hamiltonian is expensive, needs one exact evaluation per
    single-spin update: N per sweep). This is the regime SLMC is designed for (e.g. the
    spin-fermion model of Nagai & Tomiya). In OUR classical model the exact energy is cheap,
    so we also report honest wall-clock numbers, where SLMC does not win;
  * acceptance vs number of equivariant layers 0..6 (0 = linear), a mini "scaling law";
  * correctness: SLMC energy and G(r) must agree with the long Metropolis reference run of B1.

Usage:  python scripts/b3_slmc.py [--quick] [--plot-only]     (needs B1 and B2 outputs)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from spinml.heisenberg.hamiltonian import Couplings  # noqa: E402
from spinml.heisenberg.observables import correlation_function  # noqa: E402
from spinml.models.linear_effective import LinearEffective  # noqa: E402
from spinml.models.transformer_equivariant import EquivariantTransformer  # noqa: E402
from spinml.models.transformer_plain import PlainTransformer  # noqa: E402
from spinml.slmc.slmc import run_slmc  # noqa: E402
from spinml.utils.io import CONFIGS_DIR, DATA_DIR, FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR, git_commit_hash, load_json, load_yaml, save_json  # noqa: E402
from spinml.utils.seeding import derive_seed  # noqa: E402
from spinml.utils.stats import integrated_autocorr_time_chains  # noqa: E402

B3 = {
    "full": {"n_chains": 32, "n_local": 64, "main_steps": 400, "layer_steps": 120, "burn": 20, "save_every": 4,
             "main_layers": 3, "layers": [1, 2, 3, 4, 5, 6], "long_local": 256, "long_steps": 150},
    "quick": {"n_chains": 16, "n_local": 64, "main_steps": 60, "layer_steps": 30, "burn": 5, "save_every": 2,
              "main_layers": 2, "layers": [1, 2], "long_local": 128, "long_steps": 30},
}


def load_model(kind: str, mode: str, L: int, n_layers: int = 0) -> torch.nn.Module:
    d = PROJECT_ROOT / "checkpoints" / "b2" / mode
    if kind == "linear":
        m, f = LinearEffective(), d / "linear.pt"
    elif kind == "plain":
        m, f = PlainTransformer(L), d / "plain.pt"
    elif kind == "equivariant":
        m, f = EquivariantTransformer(n_layers=n_layers), d / f"equivariant_L{n_layers}.pt"
        if not f.exists():
            f = d / "equivariant.pt"
    else:
        raise ValueError(kind)
    m.load_state_dict(torch.load(f))
    return m.eval()


def summarise_run(res, burn: int, N: int, tau_metro: float) -> dict:
    E = res.energies[burn:] / N
    chain_means = E.mean(axis=0)
    n_chains = E.shape[1]
    frozen = res.acceptance == 0.0
    # A chain that never accepts has an infinite autocorrelation time: report None, not a number
    tau = None if frozen else integrated_autocorr_time_chains(E)
    return {
        "acceptance": res.acceptance,
        "local_acceptance": res.local_acceptance,
        "frozen": frozen,
        "tau_steps": tau,
        "energy": float(chain_means.mean()),
        "energy_err": float(chain_means.std(ddof=1) / np.sqrt(n_chains)),
        "seconds_per_step_per_chain": res.seconds / (res.energies.shape[0] * n_chains),
        # cost per independent sample in exact-Hamiltonian evaluations: SLMC 2 tau * 1, Metropolis 2 tau * N
        "exact_evals_per_indep_sample": None if frozen else 2 * tau,
        "speedup_vs_metropolis_exact_evals": 0.0 if frozen else (2 * tau_metro * N) / (2 * tau),
    }


def annotate_reliability(r: dict) -> dict:
    """Mark tau estimates that the run cannot support.

    tau is pooled over independent chains. It is trusted only if (i) Sokal's window (~5 tau)
    fits inside one chain, n >= 5 tau, and (ii) the pooled data are long, n_chains * n >= 50 tau.
    Otherwise tau is only a lower bound and the speed-up in exact evaluations an upper bound.
    (E.g. with acceptance ~0.1%, a few hundred steps contain only a handful of accepted moves.)
    """
    burn, k = r["settings"]["burn"], r["settings"]["n_chains"]
    for group, steps_key in (("models", "main_steps"), ("proposal_length", "long_steps")):
        for s in r[group].values():
            n = r["settings"][steps_key] - burn
            s["n_measured_steps"] = n
            t = s["tau_steps"]
            s["tau_reliable"] = t is not None and n >= 5 * t and k * n >= 50 * t
    return r


def fmt_tau(s: dict) -> str:
    return "inf (chain never moved)" if s["tau_steps"] is None else f"{s['tau_steps']:.2f} steps"


def run(cfg: dict, mode: str) -> dict:
    b = B3[mode]
    c = Couplings(**cfg["couplings"])
    T, L = cfg["T_main"], cfg["L_main"]
    N = L * L
    seed = cfg["seed"]
    b1 = load_json(RESULTS_DIR / f"b1_heisenberg_{mode}.json")["reference"]
    b2 = load_json(RESULTS_DIR / f"b2_effective_models_{mode}.json")
    data = np.load(DATA_DIR / "heisenberg" / mode / f"L{L}_T{T}.npz")
    S0 = data["X_test"][: b["n_chains"]].astype(np.float32)  # equilibrated starting states
    tau_metro = b1["tau_energy"]
    out = {"mode": mode, "git_commit": git_commit_hash(), "settings": b, "metropolis": b1, "models": {}, "layers": {},
           "proposal_length": {}}
    torch.set_num_threads(4)  # small batched models: fewer threads is faster (less overhead)

    # main comparison --------------------------------------------------------------------------
    mains = [("linear", 0), ("plain", 0), ("equivariant", b["main_layers"])]
    for kind, nl in mains:
        model = load_model(kind, mode, L, nl)
        t0 = time.perf_counter()
        res = run_slmc(model, S0, c, T, b["main_steps"], b["n_local"], derive_seed(seed, "slmc", kind),
                       save_every=b["save_every"])
        s = summarise_run(res, b["burn"], N, tau_metro)
        keep = res.configs[(b["burn"] // b["save_every"]) * b["n_chains"]:]
        G = correlation_function(keep)
        # error of G from chain-to-chain spread (chains are independent)
        per_chain = keep.reshape(-1, b["n_chains"], L, L, 3)
        Gc = np.array([correlation_function(per_chain[:, k]) for k in range(b["n_chains"])])
        s.update({"G": G.tolist(), "G_err": (Gc.std(axis=0, ddof=1) / np.sqrt(b["n_chains"])).tolist(),
                  "test_rmse": b2["models"][kind]["test_rmse"], "n_layers": nl, "seconds": time.perf_counter() - t0})
        out["models"][kind] = s
        pull = (s["energy"] - b1["energy"]) / np.hypot(s["energy_err"], b1["energy_err"])
        if s["frozen"]:
            print(f"[B3] {kind:11s}: acceptance 0 -> every proposal rejected; chains never moved, so the energy "
                  f"below just repeats the starting states and is NOT a correctness check", flush=True)
        print(f"[B3] {kind:11s}: acceptance {s['acceptance']:.3f} | tau {fmt_tau(s)} | "
              f"e {s['energy']:.5f} +- {s['energy_err']:.5f} (Metropolis {b1['energy']:.5f}, pull {pull:+.2f}) | "
              f"speedup (exact evals) {s['speedup_vs_metropolis_exact_evals']:.1f}x | {s['seconds']:.0f} s", flush=True)

    # acceptance vs depth ------------------------------------------------------------------------
    out["layers"]["0"] = {"acceptance": out["models"]["linear"]["acceptance"], "test_rmse": b2["models"]["linear"]["test_rmse"]}
    for nl in b["layers"]:
        model = load_model("equivariant", mode, L, nl)
        res = run_slmc(model, S0, c, T, b["layer_steps"], b["n_local"], derive_seed(seed, "layers", nl))
        a = res.acceptance
        n_prop = res.energies.shape[0] * res.energies.shape[1]
        out["layers"][str(nl)] = {"acceptance": a, "acceptance_err": float(np.sqrt(a * (1 - a) / n_prop)),
                                  "test_rmse": b2["layers"][str(nl)]["test_rmse"], "seconds": res.seconds}
        print(f"[B3] equivariant {nl} layers: acceptance {a:.3f} (test RMSE {b2['layers'][str(nl)]['test_rmse']:.4f}, "
              f"{res.seconds:.0f} s)", flush=True)

    # longer proposals: fewer SLMC steps per independent sample, but lower acceptance ------------
    for kind, nl in [("linear", 0), ("equivariant", b["main_layers"])]:
        model = load_model(kind, mode, L, nl)
        res = run_slmc(model, S0, c, T, b["long_steps"], b["long_local"], derive_seed(seed, "long", kind))
        s = summarise_run(res, b["burn"], N, tau_metro)
        out["proposal_length"][kind] = {"n_local": b["long_local"], **s}
        print(f"[B3] {kind} with {b['long_local']} local updates per step: acceptance {s['acceptance']:.3f}, "
              f"tau {fmt_tau(s)}, speedup (exact evals) {s['speedup_vs_metropolis_exact_evals']:.1f}x", flush=True)
    return out


def make_figures(r: dict, fig_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    from spinml.utils.plotting import INK, SERIES_COLORS, apply_style, save

    apply_style()
    COL = {"linear": SERIES_COLORS[0], "plain": SERIES_COLORS[3], "equivariant": SERIES_COLORS[6]}
    LAB = {"linear": "linear", "plain": "plain Transformer", "equivariant": "equivariant Transformer"}
    paths = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    axes = axes.ravel()
    ax = axes[0]
    kinds = list(r["models"])
    acc = [r["models"][k]["acceptance"] for k in kinds]
    ax.bar(range(len(kinds)), acc, color=[COL[k] for k in kinds], width=0.6)
    for i, a in enumerate(acc):
        ax.text(i, a + 0.015, f"{a:.3f}" if a < 0.01 else f"{a:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(kinds)), [LAB[k].replace(" Transformer", "\nTransformer") for k in kinds], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("SLMC acceptance rate")
    ax.set_title(f"acceptance by effective model ({r['settings']['n_local']} local updates/step)", fontsize=9)
    ax = axes[1]
    lay = sorted(r["layers"], key=int)
    xs = [int(l) for l in lay]
    ys = [r["layers"][l]["acceptance"] for l in lay]
    es = [r["layers"][l].get("acceptance_err", 0.0) for l in lay]
    ax.errorbar(xs, ys, es, color=COL["equivariant"], marker="^")
    ax.plot([0], [ys[0]], marker="o", color=COL["linear"], ls="none", ms=7, label="0 layers = linear model")
    ax.set_xlabel("number of equivariant attention layers")
    ax.set_ylabel("SLMC acceptance rate")
    ax.set_title("acceptance vs depth", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower right")
    ax = axes[2]
    m = r["metropolis"]
    rr = np.arange(len(m["G"]))
    ax.errorbar(rr, m["G"], m["G_err"], color=INK, marker="o", mfc="white", label="plain Metropolis (reference)")
    for k in kinds:
        g = r["models"][k]
        if g.get("frozen") or not g.get("tau_reliable", True):
            continue  # (almost) never moved: its G(r) is just that of its MC starting states
        ax.errorbar(rr + 0.08 * (kinds.index(k) + 1), g["G"], g["G_err"], color=COL[k], marker="s", ls="none", ms=4,
                    label=f"SLMC, {LAB[k]}")
    ax.set_xlabel("distance r")
    ax.set_ylabel("G(r) = ⟨S_i · S_i+r⟩")
    ax.set_title("correctness: SLMC vs Metropolis", fontsize=9)
    ax.legend(fontsize=7)
    # cost per independent sample in exact-energy evaluations (lower is better), log scale
    ax = axes[3]
    met = r["metropolis"]
    N = met["L"] ** 2
    rows = [("plain\nMetropolis", 2 * met["tau_energy"] * N, INK, True)]  # one exact evaluation per update
    for k in ("linear", "equivariant"):
        for src, n_local in ((r["models"].get(k), r["settings"]["n_local"]), (r["proposal_length"].get(k), r["settings"]["long_local"])):
            if src and src.get("tau_steps") is not None:
                rows.append((f"{LAB[k].split()[0]}\n{n_local // N} sweep{'s' if n_local > N else ''} / step",
                             src["exact_evals_per_indep_sample"], COL[k], src.get("tau_reliable", True)))
    for i, (lab, v, col, ok) in enumerate(rows):
        ax.bar(i, v, color=col if ok else "none", edgecolor=col, hatch=None if ok else "//", width=0.6)
        ax.text(i, v * 1.12, f"{v:,.0f}" if ok else f"≥{v:,.0f}", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(top=max(v for _, v, _, _ in rows) * 4)
    ax.set_xticks(range(len(rows)), [x[0] for x in rows], fontsize=7.5)
    ax.set_ylabel("exact energies per independent sample")
    ax.set_title("SLMC cost: exact energies per independent sample\n(hatched = lower bound: run too short to pin down τ)", fontsize=9)
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "b3_slmc.png"))
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--config", default=str(CONFIGS_DIR / "b_heisenberg.yaml"))
    args = p.parse_args()
    mode = "quick" if args.quick else "full"
    res_path = RESULTS_DIR / f"b3_slmc_{mode}.json"
    fig_dir = FIGURES_DIR / "quick" if args.quick else FIGURES_DIR
    if args.plot_only:
        r = annotate_reliability(load_json(res_path))
        save_json(r, res_path)
    else:
        t0 = time.perf_counter()
        r = annotate_reliability(run(load_yaml(args.config), mode))
        r["total_seconds"] = time.perf_counter() - t0
        save_json(r, res_path)
        print(f"[B3] saved {res_path.name} ({r['total_seconds']:.0f} s)")
    for path in make_figures(r, fig_dir):
        print(f"[B3] figure: {path.relative_to(FIGURES_DIR.parent)}")


if __name__ == "__main__":
    main()
