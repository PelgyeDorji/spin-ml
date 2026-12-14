"""Milestone A2: learn the Ising phase transition with a CNN, and test Z2 symmetry handling.

Experiments
-----------
1. Finite-size study: train the Z2-invariant CNN at each L on configurations far from
   T_c only, then find where P(ordered) crosses 0.5. Compare with exact T_c = 2.269, and with
   a 2-parameter logistic regression on |m| (does the CNN learn more than |m|?).
2. Symmetry treatments at L = compare_L: plain vs spin-flip-augmented vs invariant-by-
   construction. Metrics: test accuracy, T_c estimate, and Z2 violation |P(s) - P(-s)|.
3. Stress test: train every variant on configurations with POSITIVE magnetisation only,
   then test on the same test set with all spins flipped.
4. Robustness: retrain with different label windows. If the 0.5-crossing just tracks the
   midpoint of the unlabelled band, the "T_c estimate" reflects our labelling, not physics.

Usage
-----
    python scripts/a2_phase_classifier.py --quick       # ~1-2 min, L = 16, 1 seed
    python scripts/a2_phase_classifier.py               # full: L = 8, 16, 32, 3 seeds
    python scripts/a2_phase_classifier.py --plot-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from spinml.ising.datasets import load_snapshots, phase_dataset  # noqa: E402
from spinml.ising.exact import T_C  # noqa: E402
from spinml.models.cnn_classifier import (  # noqa: E402
    MagnetizationLogistic,
    build_classifier,
    count_parameters,
)
from spinml.models.training import TrainSettings, predict_proba, train_binary_classifier  # noqa: E402
from spinml.utils.io import (  # noqa: E402
    CONFIGS_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    git_commit_hash,
    load_json,
    load_yaml,
    save_json,
)
from spinml.utils.seeding import derive_seed, set_seed  # noqa: E402
from spinml.utils.stats import level_crossing  # noqa: E402

VARIANTS = ["plain", "augmented", "invariant"]


def probability_curve(p: np.ndarray, T_eval: np.ndarray, temps: np.ndarray) -> np.ndarray:
    """Mean P(ordered) over held-out configurations at each temperature."""
    return np.array([p[T_eval == T].mean() for T in temps])


def train_and_evaluate(model, ds, temps, settings: TrainSettings) -> dict:
    t0 = time.perf_counter()
    loss = train_binary_classifier(model, ds.X_train, ds.y_train, settings)
    p_eval = predict_proba(model, ds.X_eval)
    p_eval_flip = predict_proba(model, -ds.X_eval)
    p_test = predict_proba(model, ds.X_test)
    p_test_flip = predict_proba(model, -ds.X_test)
    curve = probability_curve(p_eval, ds.T_eval, temps)
    return {
        "loss_history": loss,
        "test_accuracy": float(np.mean((p_test > 0.5) == ds.y_test)),
        "test_accuracy_flipped": float(np.mean((p_test_flip > 0.5) == ds.y_test)),
        "z2_violation": float(np.mean(np.abs(p_eval - p_eval_flip))),
        "p_curve": curve,
        "T_cross": level_crossing(temps, curve, 0.5),
        "train_seconds": time.perf_counter() - t0,
        "n_params": count_parameters(model),
    }


def run(cfg: dict, mode: str) -> dict:
    run_cfg = cfg[mode]
    torch.set_num_threads(min(8, torch.get_num_threads()))
    results: dict = {
        "mode": mode,
        "seed": cfg["seed"],
        "git_commit": git_commit_hash(),
        "T_c_exact": T_C,
        "T_ordered_max": cfg["T_ordered_max"],
        "T_disordered_min": cfg["T_disordered_min"],
        "config": run_cfg,
        "finite_size": {},
        "variants": {},
        "positive_only": {},
    }

    def settings(seed: int, augment: bool, lr: float | None = None, epochs: int | None = None):
        return TrainSettings(
            epochs=epochs or run_cfg["epochs"],
            batch_size=run_cfg["batch_size"],
            lr=lr or run_cfg["lr"],
            augment_flip=augment,
            seed=seed,
        )

    def new_model(variant: str, seed: int):
        set_seed(seed)  # same seed -> same initial weights
        return build_classifier(variant, cfg["model"]["channels"], cfg["model"]["hidden"])

    for L in run_cfg["sizes"]:
        snaps = load_snapshots(L, run_cfg["data_mode"])
        temps = snaps.temperatures
        results["temperatures"] = temps
        per_L = {"cnn": [], "m_logistic": []}
        for seed in run_cfg["seeds"]:
            s = derive_seed(cfg["seed"], "A2", L, seed)
            ds = phase_dataset(snaps, cfg["T_ordered_max"], cfg["T_disordered_min"],
                               run_cfg["n_per_T"], cfg["test_fraction"], seed=s)
            # Experiment 1: invariant CNN at every L, and the |m| baseline
            per_L["cnn"].append(train_and_evaluate(new_model("invariant", s), ds, temps,
                                                   settings(s, augment=False)))
            set_seed(s)
            per_L["m_logistic"].append(train_and_evaluate(
                MagnetizationLogistic(), ds, temps, settings(s, augment=False, lr=0.05, epochs=30)))

            # Experiments 2 and 3 at the comparison size
            if L == run_cfg["compare_L"]:
                for v in VARIANTS:
                    r = (per_L["cnn"][-1] if v == "invariant" else
                         train_and_evaluate(new_model(v, s), ds, temps,
                                            settings(s, augment=(v == "augmented"))))
                    results["variants"].setdefault(v, []).append(r)

                # Train AND test on m > 0 only; "flipped" then means m < 0, a sign never seen.
                pos = ds.X_train.reshape(len(ds.X_train), -1).sum(axis=1) > 0
                pos_te = ds.X_test.reshape(len(ds.X_test), -1).sum(axis=1) > 0
                ds_pos = type(ds)(ds.X_train[pos], ds.y_train[pos], ds.X_test[pos_te],
                                  ds.y_test[pos_te], ds.T_test[pos_te], ds.X_eval, ds.T_eval)
                for v in VARIANTS:
                    r = train_and_evaluate(new_model(v, s), ds_pos, temps,
                                           settings(s, augment=(v == "augmented")))
                    results["positive_only"].setdefault(v, []).append(r)
            print(f"  L={L} seed={seed}: CNN T_cross={per_L['cnn'][-1]['T_cross']:.4f}  "
                  f"|m|-logistic T_cross={per_L['m_logistic'][-1]['T_cross']:.4f}")
        results["finite_size"][str(L)] = per_L

        # Experiment 4: label-window sensitivity (invariant CNN, first seed only)
        seed = run_cfg["seeds"][0]
        s = derive_seed(cfg["seed"], "A2", L, seed)
        win = {}
        for lo, hi in cfg["label_windows"]:
            ds = phase_dataset(snaps, lo, hi, run_cfg["n_per_T"], cfg["test_fraction"], seed=s)
            r = train_and_evaluate(new_model("invariant", s), ds, temps, settings(s, augment=False))
            win[f"{lo}-{hi}"] = {"T_ordered_max": lo, "T_disordered_min": hi,
                                 "midpoint": 0.5 * (lo + hi), "T_cross": r["T_cross"],
                                 "p_curve": r["p_curve"], "test_accuracy": r["test_accuracy"]}
        results.setdefault("label_windows", {})[str(L)] = win
        print(f"  L={L} label windows: " +
              ", ".join(f"mid {w['midpoint']:.3f} -> {w['T_cross']:.4f}" for w in win.values()))
    results["summary"] = summarize(results)
    return results


def _agg(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
            "n": int(len(v)), "values": v.tolist()}


def summarize(results: dict) -> dict:
    s: dict = {"finite_size": {}, "variants": {}, "positive_only": {}}
    for L, per_L in results["finite_size"].items():
        s["finite_size"][L] = {
            "cnn_T_cross": _agg([r["T_cross"] for r in per_L["cnn"]]),
            "m_logistic_T_cross": _agg([r["T_cross"] for r in per_L["m_logistic"]]),
            "cnn_test_accuracy": _agg([r["test_accuracy"] for r in per_L["cnn"]]),
            "m_logistic_test_accuracy": _agg([r["test_accuracy"] for r in per_L["m_logistic"]]),
        }
    s["label_window_slope"] = {}
    for L, win in results.get("label_windows", {}).items():
        mids = np.array([w["midpoint"] for w in win.values()])
        tx = np.array([w["T_cross"] for w in win.values()])
        ok = np.isfinite(tx)
        slope = float(np.polyfit(mids[ok], tx[ok], 1)[0]) if ok.sum() >= 2 else float("nan")
        # slope 1: the "T_c estimate" just follows our label choice; slope 0: set by the data
        s["label_window_slope"][L] = {"slope": slope, "T_cross_range": float(np.ptp(tx[ok])),
                                      "midpoint_range": float(np.ptp(mids[ok]))}
    for key in ("variants", "positive_only"):
        for v, rs in results[key].items():
            s[key][v] = {m: _agg([r[m] for r in rs]) for m in
                         ("test_accuracy", "test_accuracy_flipped", "z2_violation", "T_cross",
                          "train_seconds")}
    return s


# ------------------------------------------------------------------------------ figures
def make_figures(results: dict, fig_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    from spinml.utils.plotting import INK_SECONDARY, REFERENCE, apply_style, save, series_style

    apply_style()
    temps = np.asarray(results["temperatures"])
    Lc = str(results["config"]["compare_L"])
    sizes = list(results["finite_size"].keys())
    vstyle = {"plain": ("#d28e05", "o"), "augmented": ("#e24d8b", "s"), "invariant": ("#6a4ce2", "^")}
    paths = []

    def shade(ax):
        ax.axvspan(temps.min() - 0.1, results["T_ordered_max"], color="#e7e7e7", alpha=0.55, lw=0)
        ax.axvspan(results["T_disordered_min"], temps.max() + 0.1, color="#e7e7e7", alpha=0.55, lw=0)
        ax.axvline(T_C, color=REFERENCE, ls="--", lw=1.0)
        ax.axhline(0.5, color=INK_SECONDARY, lw=0.7, ls=":")
        ax.set_xlim(temps.min() - 0.05, temps.max() + 0.05)
        ax.set_xlabel("Temperature  $T$")

    # ---- Figure 1: P(ordered) vs T -------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    ax = axes[0]
    shade(ax)
    for v, (color, marker) in vstyle.items():
        curves = np.array([r["p_curve"] for r in results["variants"][v]])
        wide = dict(lw=3.4, ms=6, zorder=1) if v == "plain" else dict(zorder=2)  # plain sits under the others
        ax.plot(temps, curves.mean(0), color=color, marker=marker, label=f"CNN, {v}", **{"ms": 4, **wide})
    curves = np.array([r["p_curve"] for r in results["finite_size"][Lc]["m_logistic"]])
    ax.plot(temps, curves.mean(0), color=REFERENCE, lw=1.2, ls=(0, (4, 2)),
            label="logistic regression on |m|")
    ax.set_ylabel("Predicted P(ordered)")
    ax.set_title(f"Symmetry treatments, L = {Lc}", loc="left")
    ax.text(1.02, 0.42, "trained:\nordered", fontsize=7.5, color=INK_SECONDARY)
    ax.text(2.65, 0.80, "trained:\ndisordered", fontsize=7.5, color=INK_SECONDARY)
    ax.legend(loc="lower left", fontsize=7.5, bbox_to_anchor=(0.0, 0.12))

    ax = axes[1]
    shade(ax)
    for j, L in enumerate(sizes):
        st = series_style(j)
        curves = np.array([r["p_curve"] for r in results["finite_size"][L]["cnn"]])
        ax.plot(temps, curves.mean(0), color=st["color"], marker=st["marker"], ms=4, label=f"L = {L}")
    ax.text(T_C + 0.03, 0.93, r"exact $T_c$", fontsize=8, color=INK_SECONDARY)
    ax.set_title("Z2-invariant CNN at different lattice sizes", loc="left")
    ax.legend(loc="lower left", fontsize=7.5, bbox_to_anchor=(0.0, 0.12))
    fig.suptitle("CNN trained only on the shaded temperatures predicts the phase in between",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "a2_phase_probability.png"))

    # ---- Figure 2: symmetry stress test + T_c estimates -----------------------------------
    s = results["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    ax = axes[0]
    y = np.arange(len(VARIANTS))[::-1]
    dy = 0.14
    for i, v in enumerate(VARIANTS):
        color, marker = vstyle[v]
        a = s["positive_only"][v]["test_accuracy"]["mean"]
        b = s["positive_only"][v]["test_accuracy_flipped"]["mean"]
        ax.plot(a, y[i] + dy, marker=marker, color=color, ms=8, mfc=color, ls="none")
        ax.plot(b, y[i] - dy, marker=marker, color=color, ms=8, mfc="white", mew=1.6, ls="none")
        ax.text(a + 0.025, y[i] + dy, f"{a:.3f}  (m > 0, as trained)", va="center", fontsize=7.5)
        ax.text(b + 0.025, y[i] - dy, f"{b:.3f}  (m < 0, never seen)", va="center", fontsize=7.5)
    ax.set_yticks(y, VARIANTS)
    ax.set_ylim(-0.5, len(VARIANTS) - 0.5)
    ax.set_xlim(0.0, 1.55)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Test accuracy")
    ax.set_title("Trained only on configurations with m > 0", loc="left")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    Ls = np.array([int(L) for L in sizes])
    for key, label, color, marker in (("cnn_T_cross", "Z2-invariant CNN", "#6a4ce2", "^"),
                                      ("m_logistic_T_cross", "logistic on |m|", REFERENCE, "o")):
        mean = np.array([s["finite_size"][L][key]["mean"] for L in sizes])
        std = np.array([s["finite_size"][L][key]["std"] for L in sizes])
        ax.errorbar(1.0 / Ls, mean, yerr=np.nan_to_num(std), color=color, marker=marker, ms=6,
                    lw=1.2, mfc="white" if color == REFERENCE else color, label=label)
    ax.axhline(T_C, color=REFERENCE, ls="--", lw=1.0)
    ax.set_xticks(1.0 / Ls, [f"1/{L}" for L in Ls])
    ax.set_xlim(0, 1.0 / Ls.min() * 1.15)
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, T_C - 0.01), hi + 0.25 * (hi - lo))
    ax.text(1.0 / Ls.min() * 1.12, T_C + 0.002, r"exact $T_c$", fontsize=8, color=INK_SECONDARY,
            ha="right", va="bottom")
    ax.set_xlabel("1 / L")
    ax.set_ylabel("T where P(ordered) = 0.5")
    ax.set_title("Phase-boundary estimate vs lattice size", loc="left")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)

    # Label-window sensitivity: T_cross vs window midpoint, one line per L
    ax = axes[2]
    wins = results.get("label_windows", {})
    lim = (2.05, 2.5)
    ax.plot(lim, lim, color="#c2c2c2", lw=1.0, ls="--")
    ax.text(2.40, 2.43, "follows labels\n(slope 1)", fontsize=7.5, color=INK_SECONDARY, ha="right")
    ax.axhline(T_C, color=REFERENCE, ls="--", lw=1.0)
    for j, L in enumerate(sizes):
        if L not in wins:
            continue
        st = series_style(j)
        w = sorted(wins[L].values(), key=lambda d: d["midpoint"])
        slope = s["label_window_slope"][L]["slope"]
        ax.plot([d["midpoint"] for d in w], [d["T_cross"] for d in w], color=st["color"],
                marker=st["marker"], ms=5, label=f"L = {L} (slope {slope:.2f})")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("Midpoint of the unlabelled temperature band")
    ax.set_ylabel("T where P(ordered) = 0.5")
    ax.set_title("Does the estimate depend on where we put labels?", loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "a2_symmetry_and_tc.png"))
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--config", default=str(CONFIGS_DIR / "a2_cnn.yaml"))
    args = p.parse_args()
    mode = "quick" if args.quick else "full"
    res_path = RESULTS_DIR / f"a2_cnn_{mode}.json"
    fig_dir = FIGURES_DIR / "quick" if args.quick else FIGURES_DIR
    if args.plot_only:
        results = load_json(res_path)
    else:
        t0 = time.perf_counter()
        results = run(load_yaml(args.config), mode)
        results["total_seconds"] = time.perf_counter() - t0
        save_json(results, res_path)
        print(f"[A2] saved {res_path.name} ({results['total_seconds']:.0f} s)")
    for path in make_figures(results, fig_dir):
        print(f"[A2] figure: {path.relative_to(FIGURES_DIR.parent)}")
    s = results["summary"]
    for L, d in s["finite_size"].items():
        print(f"[A2] L={L}: CNN T_cross = {d['cnn_T_cross']['mean']:.4f} +- {d['cnn_T_cross']['std']:.4f}"
              f" | |m|-logistic {d['m_logistic_T_cross']['mean']:.4f}"
              f" | CNN test acc {d['cnn_test_accuracy']['mean']:.4f}")
    for L, d in s.get("label_window_slope", {}).items():
        print(f"[A2] L={L}: label-window slope {d['slope']:.3f} "
              f"(T_cross range {d['T_cross_range']:.3f} over midpoint range {d['midpoint_range']:.3f})")
    for key in ("variants", "positive_only"):
        for v, d in s[key].items():
            print(f"[A2] {key:13s} {v:9s}: acc {d['test_accuracy']['mean']:.4f} "
                  f"flipped {d['test_accuracy_flipped']['mean']:.4f} "
                  f"Z2-viol {d['z2_violation']['mean']:.4f} T_cross {d['T_cross']['mean']:.4f}")


if __name__ == "__main__":
    main()
