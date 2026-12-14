"""Milestone A3: a temperature-conditioned generative model of the 2D Ising model, validated
statistically against Monte Carlo the way mock catalogues are validated against simulations.

What it does
------------
1. Trains a gated PixelCNN q(s | T) (exact likelihood) on A1 Monte Carlo configurations at all
   temperatures EXCEPT a held-out set (including the critical window 2.25-2.29).
2. Generates configurations at every temperature, held-out ones included.
3. Compares generated vs MC (MC configs never used in training):
     * energy and |m| distributions: Wasserstein-1 distance and KS test, with an MC-vs-MC
       "noise floor" (two independent MC sets of the same sizes);
     * <e>, <|m|>, specific heat C and susceptibility chi versus T;
     * spin-spin correlation G(r) below / near / above T_c;
     * EXACT KL divergences per spin, using Kaufman's exact free energy:
         KL(p || q) / N = <-log q(s)>_MC / N - S / N,   S = beta <E> + ln Z
         KL(q || p) / N = <log q(s) + beta E(s)>_q / N + ln Z / N
4. Neural Monte Carlo (stretch goal): independence Metropolis-Hastings with q as the proposal.
   This corrects the model's errors exactly; we report acceptance rate vs T and check the
   corrected energy against the exact finite-lattice value.

Usage
-----
    python scripts/a3_generative.py --quick       # L = 8, small model, ~1-2 min
    python scripts/a3_generative.py               # L = 16, ~30 min on a laptop CPU
    python scripts/a3_generative.py --plot-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from scipy.stats import ks_2samp, wasserstein_distance  # noqa: E402

from spinml.ising.datasets import load_snapshots  # noqa: E402
from spinml.ising.exact import T_C, exact_finite_energy, kaufman_log_z  # noqa: E402
from spinml.ising.observables import (  # noqa: E402
    config_abs_magnetization,
    config_energy_per_spin,
    correlation_function,
)
from spinml.models.generative import ConditionalPixelCNN  # noqa: E402
from spinml.models.generative_training import GenTrainSettings, nll_per_spin, train_generative  # noqa: E402
from spinml.utils.io import (  # noqa: E402
    CONFIGS_DIR,
    DATA_DIR,
    FIGURES_DIR,
    PROJECT_ROOT,
    RESULTS_DIR,
    git_commit_hash,
    load_json,
    load_yaml,
    save_json,
    save_spin_configs,
)
from spinml.utils.seeding import derive_seed, set_seed  # noqa: E402
from spinml.utils.stats import integrated_autocorr_time, mean_and_error  # noqa: E402

N_BOOT = 300


# ---------------------------------------------------------------------------------- stats
def bootstrap(x: np.ndarray, func, rng: np.random.Generator, n_boot: int = N_BOOT) -> tuple[float, float]:
    """Value and bootstrap standard error of func(x) for i.i.d. samples x."""
    vals = [func(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)]
    return float(func(x)), float(np.std(vals, ddof=1))


def thermo_from_configs(configs: np.ndarray, T: float, rng: np.random.Generator) -> dict:
    """<e>, <|m|>, C, chi (with bootstrap errors) from independent configurations."""
    L = configs.shape[-1]
    N = L * L
    e = config_energy_per_spin(configs)
    m = config_abs_magnetization(configs)
    out = {}
    for key, x, f in [
        ("energy", e, np.mean),
        ("abs_m", m, np.mean),
        ("specific_heat", e, lambda v: N * v.var() / T**2),
        ("susceptibility", m, lambda v: N * (np.mean(v**2) - np.mean(v) ** 2) / T),
    ]:
        out[key], out[key + "_err"] = bootstrap(x, f, rng)
    return out


def independence_mh(E_total: np.ndarray, log_q: np.ndarray, T: float, rng: np.random.Generator):
    """Independence Metropolis-Hastings over i.i.d. proposals with known log q (exact sampler of p).

    Acceptance: min(1, [p(y) q(x)] / [p(x) q(y)]) with p(s) proportional to exp(-E(s)/T).
    Returns (acceptance rate, chain energies).
    """
    log_w = -E_total / T - log_q  # importance log-weights; p's normalisation cancels
    cur = 0
    chain = np.empty(len(E_total))
    accepted = 0
    for k in range(len(E_total)):
        if k > 0 and np.log(rng.random()) < log_w[k] - log_w[cur]:
            cur = k
            accepted += 1
        chain[k] = E_total[cur]
    return accepted / max(1, len(E_total) - 1), chain


# ------------------------------------------------------------------------------------ run
def run(cfg: dict, mode: str) -> tuple[dict, ConditionalPixelCNN]:
    mc = cfg[mode]
    model_cfg = {**cfg["model"], **mc.get("model", {})}
    L = mc["L"]
    N = L * L
    seed = cfg["seed"]
    set_seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    snaps = load_snapshots(L, mc["data_mode"])
    temps = np.asarray(snaps.temperatures, dtype=np.float64)
    held = {round(float(t), 6) for t in cfg["held_out"]}
    is_held = np.array([round(float(t), 6) in held for t in temps])
    n_tr, n_ref = mc["n_train_per_T"], mc["n_ref_per_T"]
    n_avail = snaps.configs.shape[1]
    assert n_tr + n_ref <= n_avail, "train and reference sets would overlap"
    ref_slice = slice(n_avail - n_ref, n_avail)

    # ---- training data: training temperatures only ----------------------------------------
    X = np.concatenate([snaps.configs[t, :n_tr] for t in range(len(temps)) if not is_held[t]])
    TT = np.concatenate([np.full(n_tr, temps[t]) for t in range(len(temps)) if not is_held[t]])
    n_val = min(200, n_ref)
    Xv = np.concatenate([snaps.configs[t, ref_slice][:n_val] for t in range(len(temps)) if not is_held[t]])
    Tv = np.concatenate([np.full(n_val, temps[t]) for t in range(len(temps)) if not is_held[t]])
    print(f"[A3] L={L}: training on {len(X)} configs at {int((~is_held).sum())} temperatures; "
          f"held out {sorted(held)}", flush=True)

    torch.manual_seed(seed)
    model = ConditionalPixelCNN(**model_cfg)
    n_params = sum(p.numel() for p in model.parameters())
    settings = GenTrainSettings(epochs=mc["epochs"], batch_size=mc["batch_size"], lr=mc["lr"], seed=seed)
    t0 = time.perf_counter()
    hist = train_generative(model, X, TT, settings, Xv, Tv)
    train_seconds = time.perf_counter() - t0
    ckpt = PROJECT_ROOT / "checkpoints" / f"a3_pixelcnn_{mode}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "model_cfg": model_cfg, "L": L}, ckpt)

    # ---- generate and compare at every temperature ----------------------------------------
    per_T, generated, gallery_gen, gallery_mc = [], [], [], []
    corr = {}
    t0 = time.perf_counter()
    for t, T in enumerate(temps):
        rng = np.random.default_rng(derive_seed(seed, "stats", t))
        g = torch.Generator().manual_seed(derive_seed(seed, "sample", t))
        gen = model.sample(mc["n_generate"], L, float(T), generator=g).numpy()
        ref = snaps.configs[t, ref_slice]
        floor_set = snaps.configs[t, : len(gen)]  # independent MC set, same size as gen

        e_gen, e_ref, e_floor = (config_energy_per_spin(c) for c in (gen, ref, floor_set))
        m_gen, m_ref, m_floor = (config_abs_magnetization(c) for c in (gen, ref, floor_set))

        # exact references from Kaufman's solution
        e_exact = exact_finite_energy(L, float(T))
        lnZ = kaufman_log_z(L, float(T))
        s_exact = e_exact / T + lnZ / N  # entropy per spin
        nll_ref = nll_per_spin(model, ref, np.full(len(ref), T))
        nll_gen = nll_per_spin(model, gen, np.full(len(gen), T))
        kl_pq, kl_pq_err = mean_and_error(nll_ref - s_exact, 0.5)
        # KL(q||p)/N = < log q + beta E >_q / N + lnZ/N
        kl_qp_terms = -nll_gen + e_gen / T + lnZ / N
        kl_qp, kl_qp_err = mean_and_error(kl_qp_terms, 0.5)

        acc, chain = independence_mh(e_gen * N, -nll_gen * N, float(T), rng)
        tau = integrated_autocorr_time(chain / N) if chain.std() > 0 else float(len(chain))
        e_nmc, e_nmc_err = mean_and_error(chain / N, tau)

        row = {
            "T": float(T),
            "held_out": bool(is_held[t]),
            "mc": thermo_from_configs(ref, float(T), rng),
            "gen": thermo_from_configs(gen, float(T), rng),
            "energy_exact": e_exact,
            "w1_energy": wasserstein_distance(e_gen, e_ref),
            "w1_energy_floor": wasserstein_distance(e_floor, e_ref),
            "w1_abs_m": wasserstein_distance(m_gen, m_ref),
            "w1_abs_m_floor": wasserstein_distance(m_floor, m_ref),
            "ks_p_energy": float(ks_2samp(e_gen, e_ref).pvalue),
            "ks_p_abs_m": float(ks_2samp(m_gen, m_ref).pvalue),
            "ks_p_energy_floor": float(ks_2samp(e_floor, e_ref).pvalue),
            "nll_ref": float(nll_ref.mean()),
            "entropy_exact": s_exact,
            "kl_p_q": kl_pq, "kl_p_q_err": kl_pq_err,
            "kl_q_p": kl_qp, "kl_q_p_err": kl_qp_err,
            "nmc_acceptance": acc,
            "nmc_energy": e_nmc, "nmc_energy_err": e_nmc_err, "nmc_tau": tau,
            "hist": {
                "energy_bins": np.linspace(-2.0, 0.0, 41).tolist(),
                "energy_mc": np.histogram(e_ref, bins=40, range=(-2, 0), density=True)[0].tolist(),
                "energy_gen": np.histogram(e_gen, bins=40, range=(-2, 0), density=True)[0].tolist(),
                "abs_m_bins": np.linspace(0.0, 1.0, 26).tolist(),
                "abs_m_mc": np.histogram(m_ref, bins=25, range=(0, 1), density=True)[0].tolist(),
                "abs_m_gen": np.histogram(m_gen, bins=25, range=(0, 1), density=True)[0].tolist(),
            },
        }
        per_T.append(row)
        if any(abs(T - c) < 1e-9 for c in cfg["correlation_temperatures"]):
            corr[f"{T:g}"] = {"mc": correlation_function(ref).tolist(), "gen": correlation_function(gen).tolist()}
        generated.append(gen)
        gallery_gen.append(gen[:8])
        gallery_mc.append(ref[:8])
        tag = "held-out" if is_held[t] else "train   "
        print(f"[A3] T={T:.3f} {tag} e gen {row['gen']['energy']:+.4f} mc {row['mc']['energy']:+.4f} "
              f"exact {e_exact:+.4f} | W1(e) {row['w1_energy']:.4f} (floor {row['w1_energy_floor']:.4f}) "
              f"| KL(p||q)/N {kl_pq:.4f} | NMC acc {acc:.3f}", flush=True)
    gen_seconds = time.perf_counter() - t0

    out_dir = DATA_DIR / "a3" / mode
    save_spin_configs(out_dir / f"generated_L{L}.npz", np.stack(generated), temperatures=temps)

    results = {
        "mode": mode,
        "L": L,
        "git_commit": git_commit_hash(),
        "config": cfg,
        "n_params": n_params,
        "train_seconds": train_seconds,
        "generate_seconds": gen_seconds,
        "history": {"train_nll": hist.train_nll, "val_nll": hist.val_nll, "seconds": hist.seconds},
        "temperatures": temps.tolist(),
        "per_T": per_T,
        "correlation": corr,
        "gallery": {"gen": np.stack(gallery_gen).tolist(), "mc": np.stack(gallery_mc).tolist()},
    }
    results["summary"] = summarise(results)
    return results, model


def summarise(r: dict) -> dict:
    rows = r["per_T"]

    def agg(sel):
        sub = [x for x in rows if sel(x)]
        ratio = [x["w1_energy"] / max(x["w1_energy_floor"], 1e-12) for x in sub]
        return {
            "n_T": len(sub),
            "median_w1_energy_ratio": float(np.median(ratio)),
            "max_w1_energy_ratio": float(np.max(ratio)),
            "mean_kl_p_q": float(np.mean([x["kl_p_q"] for x in sub])),
            "max_kl_p_q": float(np.max([x["kl_p_q"] for x in sub])),
            "min_nmc_acceptance": float(np.min([x["nmc_acceptance"] for x in sub])),
            "worst_T_kl": float(sub[int(np.argmax([x["kl_p_q"] for x in sub]))]["T"]),
        }

    nmc_pulls = [(x["nmc_energy"] - x["energy_exact"]) / x["nmc_energy_err"] for x in rows if x["nmc_energy_err"] > 0]
    gen_pulls = [(x["gen"]["energy"] - x["energy_exact"]) / x["gen"]["energy_err"] for x in rows]
    return {
        "train": agg(lambda x: not x["held_out"]),
        "held_out": agg(lambda x: x["held_out"]),
        "critical_window": agg(lambda x: 2.2 <= x["T"] <= 2.35),
        "gen_energy_pull_rms": float(np.sqrt(np.mean(np.square(gen_pulls)))),
        "gen_energy_pull_max": float(np.max(np.abs(gen_pulls))),
        "nmc_energy_pull_rms": float(np.sqrt(np.mean(np.square(nmc_pulls)))),
        "nmc_energy_pull_max": float(np.max(np.abs(nmc_pulls))),
    }


# -------------------------------------------------------------------------------- figures
def make_figures(r: dict, fig_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    from spinml.utils.plotting import INK, INK_SECONDARY, SERIES_COLORS, apply_style, save

    apply_style()
    MC_C, GEN_C = SERIES_COLORS[0], SERIES_COLORS[1]
    rows = r["per_T"]
    T = np.array([x["T"] for x in rows])
    held = np.array([x["held_out"] for x in rows])
    L = r["L"]
    paths = []

    def shade_held(ax):
        for t in T[held]:
            ax.axvspan(t - 0.012, t + 0.012, color="#f3efe6", zorder=0, lw=0)
        ax.axvline(T_C, color=INK, ls=":", lw=0.9)

    # 1. thermodynamic curves
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    for ax, key, label in zip(axes.flat, ["energy", "abs_m", "specific_heat", "susceptibility"],
                              ["energy per spin", "|m| per spin", "specific heat C", "susceptibility χ"]):
        shade_held(ax)
        for src, color, mk, lab in [("mc", MC_C, "o", "Monte Carlo"), ("gen", GEN_C, "s", "generated")]:
            y = np.array([x[src][key] for x in rows])
            e = np.array([x[src][key + "_err"] for x in rows])
            ax.errorbar(T, y, e, color=color, marker=mk, ms=4, lw=1.2, label=lab,
                        mfc="white" if src == "mc" else color)
        if key == "energy":
            ax.plot(T, [x["energy_exact"] for x in rows], color=INK, lw=0.9, ls="--", label=f"exact, L = {L}")
        ax.set_xlabel("temperature T")
        ax.set_ylabel(label)
    axes[0, 0].legend(loc="upper left")
    axes[0, 1].text(0.98, 0.95, "shaded: held-out temperatures\n(never seen in training)",
                    transform=axes[0, 1].transAxes, ha="right", va="top", fontsize=8, color=INK_SECONDARY)
    fig.suptitle(f"A3: generated vs Monte Carlo thermodynamics (L = {L})", x=0.01, ha="left")
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "a3_thermodynamics.png"))

    # 2. distributions at four temperatures
    pick = [t for t in (1.75, 2.27, 2.5, 3.0) if np.any(np.isclose(T, t))]
    fig, axes = plt.subplots(2, len(pick), figsize=(2.6 * len(pick), 4.8))
    axes = np.atleast_2d(axes)
    for c, t in enumerate(pick):
        x = rows[int(np.argmin(np.abs(T - t)))]
        h = x["hist"]
        for row_i, (key, bins_key, xlabel) in enumerate([("energy", "energy_bins", "energy per spin"),
                                                         ("abs_m", "abs_m_bins", "|m|")]):
            ax = axes[row_i, c]
            b = np.array(h[bins_key])
            ax.stairs(h[f"{key}_mc"], b, color=MC_C, lw=1.6, label="Monte Carlo")
            ax.stairs(h[f"{key}_gen"], b, color=GEN_C, lw=1.6, ls="--", label="generated")
            ax.set_xlabel(xlabel)
            ax.set_yticks([])
            w = x[f"w1_{key}"]
            fl = x[f"w1_{key}_floor"]
            ax.set_title(f"T = {t}{' (held out)' if x['held_out'] else ''}" if row_i == 0 else "", fontsize=9)
            ax.text(0.03, 0.95, f"W1 = {w:.3f}\nMC noise {fl:.3f}", transform=ax.transAxes, va="top", fontsize=7.5,
                    color=INK_SECONDARY)
            if key == "energy":
                lo = min(np.nonzero(h["energy_mc"])[0].min(), np.nonzero(h["energy_gen"])[0].min())
                hi = max(np.nonzero(h["energy_mc"])[0].max(), np.nonzero(h["energy_gen"])[0].max())
                ax.set_xlim(b[max(lo - 2, 0)], b[min(hi + 3, len(b) - 1)])
    axes[0, -1].legend(loc="upper right", fontsize=7.5)
    fig.suptitle("A3: distributions of energy and |m|, generated vs Monte Carlo", x=0.01, ha="left")
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "a3_distributions.png"))

    # 3. exact KL, Wasserstein ratio, neural-MC acceptance
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
    ax = axes[0]
    shade_held(ax)
    ax.errorbar(T, [x["kl_p_q"] for x in rows], [x["kl_p_q_err"] for x in rows], color=SERIES_COLORS[6],
                marker="o", ms=4, label="KL(p‖q)/N  (on MC data)")
    ax.errorbar(T, [x["kl_q_p"] for x in rows], [x["kl_q_p_err"] for x in rows], color=SERIES_COLORS[2],
                marker="^", ms=4, label="KL(q‖p)/N  (on generated)")
    ax.set_yscale("log")
    ax.set_xlabel("temperature T")
    ax.set_ylabel("nats per spin (exact, via Kaufman)")
    ax.legend(fontsize=7.5)
    ax.set_title("exact KL divergence to Boltzmann")
    ax = axes[1]
    shade_held(ax)
    ratio = [x["w1_energy"] / max(x["w1_energy_floor"], 1e-12) for x in rows]
    ax.plot(T, ratio, color=GEN_C, marker="s", ms=4)
    ax.axhline(1, color=INK, lw=0.9, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("temperature T")
    ax.set_ylabel("W1(gen, MC) / W1(MC, MC)")
    ax.set_title("energy distribution distance vs MC noise")
    ax = axes[2]
    shade_held(ax)
    ax.plot(T, [x["nmc_acceptance"] for x in rows], color=SERIES_COLORS[5], marker="D", ms=4)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("temperature T")
    ax.set_ylabel("acceptance rate")
    ax.set_title("neural MC: model as proposal")
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "a3_kl_and_neural_mc.png"))

    # 4. correlation functions
    keys = list(r["correlation"])
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.1))
    for ax, k in zip(np.atleast_1d(axes), keys):
        d = r["correlation"][k]
        rr = np.arange(len(d["mc"]))
        ax.plot(rr, d["mc"], color=MC_C, marker="o", mfc="white", label="Monte Carlo")
        ax.plot(rr, d["gen"], color=GEN_C, marker="s", ls="--", label="generated")
        held_flag = any(np.isclose(float(k), T[held]))
        ax.set_title(f"T = {k}{' (held out)' if held_flag else ''}")
        ax.set_xlabel("distance r")
        ax.set_ylim(-0.02, 1.02)
    np.atleast_1d(axes)[0].set_ylabel("G(r)")
    np.atleast_1d(axes)[0].legend()
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "a3_correlation.png"))

    # 5. sample gallery
    show = [t for t in (1.5, 2.0, 2.27, 2.5, 3.0) if np.any(np.isclose(T, t))]
    fig, axes = plt.subplots(2, len(show), figsize=(1.9 * len(show), 4.0))
    cmap = plt.matplotlib.colors.ListedColormap(["#14213a", "#f6a35c"])
    for c, t in enumerate(show):
        i = int(np.argmin(np.abs(T - t)))
        for rr, src in enumerate(("mc", "gen")):
            ax = axes[rr, c]
            ax.imshow(np.array(r["gallery"][src][i][0]), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if rr == 0:
                ax.set_title(f"T = {t}{'*' if held[i] else ''}", fontsize=9)
        axes[0, 0].set_ylabel("Monte Carlo")
        axes[1, 0].set_ylabel("generated")
    fig.suptitle("A3: samples (* = held-out temperature)", x=0.01, ha="left")
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "a3_samples.png"))
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--config", default=str(CONFIGS_DIR / "a3_generative.yaml"))
    args = p.parse_args()
    mode = "quick" if args.quick else "full"
    res_path = RESULTS_DIR / f"a3_generative_{mode}.json"
    fig_dir = FIGURES_DIR / "quick" if args.quick else FIGURES_DIR
    if args.plot_only:
        results = load_json(res_path)
    else:
        t0 = time.perf_counter()
        results, _ = run(load_yaml(args.config), mode)
        results["total_seconds"] = time.perf_counter() - t0
        save_json(results, res_path)
        print(f"[A3] saved {res_path.name} ({results['total_seconds']:.0f} s)")
    for path in make_figures(results, fig_dir):
        print(f"[A3] figure: {path.relative_to(FIGURES_DIR.parent)}")
    s = results["summary"]
    for k in ("train", "held_out", "critical_window"):
        d = s[k]
        print(f"[A3] {k:15s}: median W1(e)/noise {d['median_w1_energy_ratio']:.2f} (max {d['max_w1_energy_ratio']:.2f})"
              f" | KL(p||q)/N mean {d['mean_kl_p_q']:.4f} max {d['max_kl_p_q']:.4f} at T={d['worst_T_kl']}"
              f" | min NMC acceptance {d['min_nmc_acceptance']:.3f}")
    print(f"[A3] generated energy vs exact: pull RMS {s['gen_energy_pull_rms']:.2f}, max {s['gen_energy_pull_max']:.2f}")
    print(f"[A3] neural-MC energy vs exact: pull RMS {s['nmc_energy_pull_rms']:.2f}, max {s['nmc_energy_pull_max']:.2f}")


if __name__ == "__main__":
    main()
