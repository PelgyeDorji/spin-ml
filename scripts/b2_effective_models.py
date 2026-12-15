"""Module B2: effective-energy models for classical O(3) spins.

Models (all predict the total energy of a configuration):
  * linear        - the standard SLMC model, -sum_r J(r) sum_i S_i . S_{i+r}, exact least squares
  * plain         - plain Transformer on raw (x, y, z) spins + positional embeddings
  * plain_rotaug  - the same, trained with random global rotations (symmetry by data augmentation)
  * equivariant   - O(3)-equivariant Transformer (symmetry by construction), n_layers 1..6

Experiments:
  1. accuracy on the test set (RMSE of energy per spin) for every model;
  2. rotation test: rotate every test configuration by a random SO(3) matrix and measure how much
     the prediction changes (the exact energy does not change at all);
  3. data efficiency: test error vs number of training configurations;
  4. layer scan: equivariant Transformer with 1..6 layers (checkpoints reused by B3).

Usage:  python scripts/b2_effective_models.py [--quick] [--plot-only]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from spinml.models.energy_training import EnergyTrainSettings, predict, rmse_per_spin, train_energy_model  # noqa: E402
from spinml.models.linear_effective import LinearEffective, count_parameters  # noqa: E402
from spinml.models.transformer_equivariant import EquivariantTransformer  # noqa: E402
from spinml.models.transformer_plain import PlainTransformer  # noqa: E402
from spinml.utils.io import CONFIGS_DIR, DATA_DIR, FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR, git_commit_hash, load_json, load_yaml, save_json  # noqa: E402
from spinml.utils.rotations import random_rotations, rotate_configs  # noqa: E402
from spinml.utils.seeding import derive_seed  # noqa: E402

# Learning rates chosen by a small validation-set sweep (see docs/notes/module_B.md):
# plain Transformer plateaus at the same error for lr 3e-4..1e-3 and d_model 32..64; the
# equivariant model trains faster with 1e-2.
LR = {"plain": 1e-3, "plain_rotaug": 1e-3, "equivariant": 1e-2}

B2 = {
    "full": {"steps": 3000, "sizes": [100, 300, 1000, 3000, 12000], "seeds": [0, 1], "layers": [1, 2, 3, 4, 5, 6],
             "main_layers": 3, "batch_size": 64},
    "quick": {"steps": 300, "sizes": [100, 1000], "seeds": [0], "layers": [1, 2], "main_layers": 2, "batch_size": 32},
}


def load_data(cfg: dict, mode: str) -> dict:
    p = DATA_DIR / "heisenberg" / mode / f"L{cfg['L_main']}_T{cfg['T_main']}.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/b1_heisenberg_mc.py{' --quick' if mode == 'quick' else ''}")
    d = np.load(p)
    t = lambda k: torch.as_tensor(d[k], dtype=torch.float32)  # noqa: E731
    return {k: t(k) for k in ("X_train", "E_train", "X_val", "E_val", "X_test", "E_test")}


def build(kind: str, L: int, n_layers: int) -> torch.nn.Module:
    if kind == "linear":
        return LinearEffective()
    if kind in ("plain", "plain_rotaug"):
        return PlainTransformer(L)
    return EquivariantTransformer(n_layers=n_layers)


def fit(kind: str, d: dict, n: int, seed: int, b: dict, L: int, n_layers: int, cache: Path | None = None):
    """Train one model on the first n training configs. Returns (model, info).

    With ``cache`` (a path without suffix), the trained weights and the info dict are saved as
    cache.pt / cache.json, and a later run with the same cache path loads them instead of
    retraining. This makes the long full run resumable after an interruption.
    """
    model = build(kind, L, n_layers)
    if cache is not None and cache.with_suffix(".pt").exists() and cache.with_suffix(".json").exists():
        model.load_state_dict(torch.load(cache.with_suffix(".pt")))
        return model.eval(), load_json(cache.with_suffix(".json"))
    torch.manual_seed(seed)
    X, E = d["X_train"][:n], d["E_train"][:n]
    t0 = time.perf_counter()
    if kind == "linear":
        model.fit(X.double(), E.double())
        info = {"seconds": time.perf_counter() - t0, "best_step": 0}
    else:
        if kind == "equivariant":
            model.init_from_linear(*(lambda m: (m.J.detach(), m.e0.detach()))(LinearEffective().fit(X.double(), E.double())))
        s = EnergyTrainSettings(steps=b["steps"], batch_size=b["batch_size"], lr=LR[kind], seed=seed,
                                augment_rotation=(kind == "plain_rotaug"))
        r = train_energy_model(model, X, E, d["X_val"], d["E_val"], s)
        info = {"seconds": r.seconds, "best_step": r.best_step, "history": r.history}
    info["test_rmse"] = rmse_per_spin(model, d["X_test"], d["E_test"])
    info["n_params"] = count_parameters(model)
    info.pop("history", None)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), cache.with_suffix(".pt"))
        save_json(info, cache.with_suffix(".json"))
    return model, info


HIST_LO, HIST_HI, HIST_BINS = -9.0, 1.0, 40


def rotation_test(model, d: dict, seed: int) -> dict:
    """|E_pred(R S) - E_pred(S)| / N with an independent random rotation per test configuration."""
    X = d["X_test"]
    R = random_rotations(len(X), np.random.default_rng(seed))
    XR = torch.as_tensor(rotate_configs(X.numpy().astype(np.float64), R), dtype=torch.float32)
    N = X.shape[1] * X.shape[2]
    diff = ((predict(model, XR) - predict(model, X)) / N).abs().numpy()
    rmse_rot = float(((predict(model, XR) - d["E_test"]) / N).pow(2).mean().sqrt())
    return {"median": float(np.median(diff)), "p95": float(np.quantile(diff, 0.95)), "max": float(diff.max()),
            "test_rmse_rotated": rmse_rot, "n_exact_zero": int((diff == 0).sum()), "n": int(len(diff)),
            # differences below 1e-9 (including exact zeros, when float32 rounding cancels) go into the first bin
            "hist_log10": np.histogram(np.log10(np.clip(diff, 10**HIST_LO, None)), bins=HIST_BINS,
                                       range=(HIST_LO, HIST_HI))[0].tolist(),
            "hist_edges": np.linspace(HIST_LO, HIST_HI, HIST_BINS + 1).tolist()}


def run(cfg: dict, mode: str) -> dict:
    b = B2[mode]
    d = load_data(cfg, mode)
    L = cfg["L_main"]
    N = L * L
    seed = cfg["seed"]
    ckpt_dir = PROJECT_ROOT / "checkpoints" / "b2" / mode
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out = {"mode": mode, "git_commit": git_commit_hash(), "config": cfg, "settings": b,
           "energy_std_per_spin": float((d["E_test"] / N).std()), "models": {}, "layers": {}, "data_efficiency": {}}
    n_full = len(d["X_train"])

    # 1+2. main models on the full training pool, rotation test --------------------------------
    for kind in ("linear", "plain", "plain_rotaug", "equivariant"):
        model, info = fit(kind, d, n_full, derive_seed(seed, kind), b, L, b["main_layers"], cache=ckpt_dir / kind)
        info["rotation"] = rotation_test(model, d, derive_seed(seed, "rot"))
        info.pop("history", None)
        out["models"][kind] = info
        print(f"[B2] {kind:13s}: test RMSE/spin {info['test_rmse']:.5f} | rotated {info['rotation']['test_rmse_rotated']:.5f}"
              f" | rotation change median {info['rotation']['median']:.2e} max {info['rotation']['max']:.2e}"
              f" | {info['n_params']} params, {info['seconds']:.0f} s", flush=True)

    # 4. layer scan (equivariant) ----------------------------------------------------------------
    out["layers"]["0"] = {"test_rmse": out["models"]["linear"]["test_rmse"], "n_params": out["models"]["linear"]["n_params"]}
    for nl in b["layers"]:
        model, info = fit("equivariant", d, n_full, derive_seed(seed, "layers", nl), b, L, nl, cache=ckpt_dir / f"equivariant_L{nl}")
        info.pop("history", None)
        out["layers"][str(nl)] = info
        print(f"[B2] equivariant {nl} layers: test RMSE/spin {info['test_rmse']:.5f} ({info['seconds']:.0f} s)", flush=True)

    # 3. data efficiency -----------------------------------------------------------------------
    for kind in ("linear", "plain", "equivariant"):
        rows = []
        for n in b["sizes"]:
            vals = []
            for sd in b["seeds"]:
                _, info = fit(kind, d, n, derive_seed(seed, "eff", kind, n, sd), b, L, b["main_layers"],
                              cache=ckpt_dir / "data_efficiency" / f"{kind}_n{n}_seed{sd}")
                vals.append(info["test_rmse"])
            rows.append({"n_train": n, "test_rmse_mean": float(np.mean(vals)), "test_rmse_all": vals})
            print(f"[B2] data efficiency {kind:11s} n={n:6d}: RMSE/spin {np.mean(vals):.5f}", flush=True)
        out["data_efficiency"][kind] = rows
    return out


def make_figures(r: dict, fig_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    from spinml.utils.plotting import INK, INK_SECONDARY, SERIES_COLORS, apply_style, save

    apply_style()
    COL = {"linear": SERIES_COLORS[0], "plain": SERIES_COLORS[3], "plain_rotaug": SERIES_COLORS[4], "equivariant": SERIES_COLORS[6]}
    MK = {"linear": "o", "plain": "s", "plain_rotaug": "D", "equivariant": "^"}
    LAB = {"linear": "linear (SLMC baseline)", "plain": "plain Transformer", "plain_rotaug": "plain + rotation augmentation",
           "equivariant": "equivariant Transformer"}
    paths = []

    # rotation test
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]
    edges = np.linspace(HIST_LO, HIST_HI, HIST_BINS + 1)
    for k, m in r["models"].items():
        h = np.array(m["rotation"]["hist_log10"], dtype=float)
        if h.sum() == 0:
            continue
        ax.stairs(h / h.sum(), edges, color=COL[k], lw=1.8, label=LAB[k])
    ax.set_xlabel("log10 |E(R·S) − E(S)| / N   (first bin: ≤ 1e−9, incl. exactly 0)")
    ax.set_ylabel("fraction of test configurations")
    ax.axvline(np.log10(r["energy_std_per_spin"]), color=INK, ls=":", lw=0.9)
    ax.text(np.log10(r["energy_std_per_spin"]) - 0.1, ax.get_ylim()[1] * 0.95, "spread of the\nenergies themselves",
            ha="right", va="top", fontsize=7.5, color=INK_SECONDARY)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("rotation test (the exact energy changes by 0)")
    ax = axes[1]
    kinds = list(r["models"])
    x = np.arange(len(kinds))
    ax.bar(x - 0.18, [r["models"][k]["test_rmse"] for k in kinds], 0.36, color=[COL[k] for k in kinds], label="test set")
    ax.bar(x + 0.18, [r["models"][k]["rotation"]["test_rmse_rotated"] for k in kinds], 0.36, color=[COL[k] for k in kinds],
           alpha=0.45, hatch="//", label="test set, randomly rotated")
    SHORT = {"linear": "linear", "plain": "plain\nTransformer", "plain_rotaug": "plain +\nrot. augment.",
             "equivariant": "equivariant\nTransformer"}
    ax.set_xticks(x, [SHORT[k] for k in kinds], fontsize=8)
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 3)  # headroom for the legend
    ax.set_ylabel("RMSE of energy per spin")
    ax.legend(fontsize=7.5, loc="upper center", ncol=2, frameon=False)
    ax.set_title("accuracy before and after rotating the inputs")
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "b2_rotation_test.png"))

    # data efficiency + layer scan
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    ax = axes[0]
    for k, rows in r["data_efficiency"].items():
        ax.plot([x["n_train"] for x in rows], [x["test_rmse_mean"] for x in rows], color=COL[k], marker=MK[k], label=LAB[k])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of training configurations")
    ax.set_ylabel("test RMSE of energy per spin")
    ax.legend(fontsize=7.5)
    ax.set_title("data efficiency")
    ax = axes[1]
    lay = sorted(r["layers"], key=int)
    xs = [int(l) for l in lay]
    ax.plot(xs, [r["layers"][l]["test_rmse"] for l in lay], color=COL["equivariant"], marker="^")
    ax.plot([0], [r["layers"]["0"]["test_rmse"]], color=COL["linear"], marker="o", ls="none", ms=7, label="0 layers = linear model")
    ax.set_xticks(xs)
    ax.legend(fontsize=7.5)
    ax.set_xlabel("number of equivariant attention layers (0 = linear model)")
    ax.set_ylabel("test RMSE of energy per spin")
    ax.set_yscale("log")
    ax.set_title("accuracy vs depth")
    fig.tight_layout()
    paths.append(save(fig, fig_dir / "b2_data_efficiency_and_depth.png"))
    return paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--redo-rotation", action="store_true",
                   help="recompute only the rotation test from the saved checkpoints, update the JSON, replot")
    p.add_argument("--config", default=str(CONFIGS_DIR / "b_heisenberg.yaml"))
    args = p.parse_args()
    mode = "quick" if args.quick else "full"
    res_path = RESULTS_DIR / f"b2_effective_models_{mode}.json"
    fig_dir = FIGURES_DIR / "quick" if args.quick else FIGURES_DIR
    if args.plot_only:
        r = load_json(res_path)
    elif args.redo_rotation:
        r = load_json(res_path)
        cfg = load_yaml(args.config)
        d = load_data(cfg, mode)
        ck = PROJECT_ROOT / "checkpoints" / "b2" / mode
        for kind in r["models"]:
            model = build(kind, cfg["L_main"], r["settings"]["main_layers"])
            model.load_state_dict(torch.load(ck / f"{kind}.pt"))
            r["models"][kind]["rotation"] = rotation_test(model.eval(), d, derive_seed(cfg["seed"], "rot"))
            print(f"[B2] {kind}: rotation change median {r['models'][kind]['rotation']['median']:.2e}, "
                  f"{r['models'][kind]['rotation']['n_exact_zero']} of {r['models'][kind]['rotation']['n']} exactly 0")
        save_json(r, res_path)
    else:
        t0 = time.perf_counter()
        r = run(load_yaml(args.config), mode)
        r["total_seconds"] = time.perf_counter() - t0
        save_json(r, res_path)
        print(f"[B2] saved {res_path.name} ({r['total_seconds']:.0f} s)")
    for path in make_figures(r, fig_dir):
        print(f"[B2] figure: {path.relative_to(FIGURES_DIR.parent)}")


if __name__ == "__main__":
    main()
