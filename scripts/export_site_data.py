"""Export compact JSON for the interactive project site (site/data/), and the browser CNNs.

Everything the site shows comes from here:
* ``a1.json``  -- Monte Carlo observables with error bars, exact curves, autocorrelation, G(r)
* ``a2.json``  -- P(ordered) curves, symmetry stress test, label-window study
* ``cnn_invariant.json`` / ``cnn_plain_positive.json`` -- weights of two L = 32 CNNs that run
  in the browser on the live simulation, plus PyTorch reference outputs so the JavaScript
  forward pass can be checked to float precision (``site/tests/validate.mjs``)
* ``validation.json`` -- exact Ising numbers used to validate the JavaScript simulator

Usage:  python scripts/export_site_data.py         (needs results/*_full.json and data/ising/full)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from spinml.ising.datasets import load_snapshots, phase_dataset  # noqa: E402
from spinml.ising.exact import (  # noqa: E402
    T_C,
    brute_force,
    exact_finite_energy,
    exact_finite_specific_heat,
    onsager_energy,
    yang_magnetization,
)
from spinml.models.cnn_classifier import build_classifier  # noqa: E402
from spinml.models.training import TrainSettings, predict_proba, train_binary_classifier  # noqa: E402
from spinml.utils.io import PROJECT_ROOT, RESULTS_DIR, load_json, load_spin_configs, load_yaml, save_json  # noqa: E402
from spinml.utils.seeding import set_seed  # noqa: E402

SITE_DATA = PROJECT_ROOT / "site" / "data"
CHECKPOINTS = PROJECT_ROOT / "checkpoints"


def r(x, nd=5):
    """Round floats (recursively) to keep the JSON small."""
    if isinstance(x, dict):
        return {k: r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, nd) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), nd)
    return x


def export_a1() -> dict:
    res = load_json(RESULTS_DIR / "a1_ising_full.json")
    Tfine = np.round(np.linspace(1.0, 3.5, 126), 4)
    out = {"T_c": T_C, "sizes": res["sizes"], "temperatures": res["temperatures"],
           "summary": res["summary"]["binder_crossings"], "series": {}, "exact": {},
           "autocorrelation": res["autocorrelation"], "correlation": res["correlation"],
           "correlation_temperatures": res["correlation_temperatures"]}
    keys = ["energy", "abs_m", "specific_heat", "susceptibility", "binder"]
    for L, rows in res["observables"].items():
        out["series"][L] = {k: [row[k] for row in rows] for k in keys}
        out["series"][L].update({k + "_err": [row[k + "_err"] for row in rows] for k in keys})
        out["series"][L]["energy_exact"] = [row["energy_exact_finite"] for row in rows]
        out["exact"][L] = {
            "energy": [exact_finite_energy(int(L), t) for t in Tfine],
            "specific_heat": [exact_finite_specific_heat(int(L), t) for t in Tfine],
        }
    out["exact"]["T"] = Tfine
    out["exact"]["onsager_energy"] = onsager_energy(Tfine)
    out["exact"]["yang_m"] = yang_magnetization(Tfine)
    return r(out)


def export_a2() -> dict:
    res = load_json(RESULTS_DIR / "a2_cnn_full.json")

    def curve_stats(runs):
        c = np.array([x["p_curve"] for x in runs])
        return {"mean": c.mean(0), "std": c.std(0, ddof=1) if len(c) > 1 else np.zeros(c.shape[1])}

    Lc = str(res["config"]["compare_L"])
    out = {
        "temperatures": res["temperatures"],
        "T_ordered_max": res["T_ordered_max"],
        "T_disordered_min": res["T_disordered_min"],
        "compare_L": int(Lc),
        "variants": {v: curve_stats(runs) for v, runs in res["variants"].items()},
        "m_logistic": curve_stats(res["finite_size"][Lc]["m_logistic"]),
        "sizes": {L: curve_stats(d["cnn"]) for L, d in res["finite_size"].items()},
        "summary": res["summary"],
        "label_windows": {L: [{k: w[k] for k in ("midpoint", "T_cross", "T_ordered_max",
                                                  "T_disordered_min")} for w in win.values()]
                          for L, win in res["label_windows"].items()},
    }
    return r(out)


def export_cnn(model: torch.nn.Module, name: str, meta: dict, ref_X: np.ndarray) -> None:
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    with torch.no_grad():
        ref_logits = model(torch.from_numpy(ref_X.astype(np.float32))).numpy()
    payload = {
        "meta": meta,
        "architecture": "conv3x3(1->16, circular) ReLU conv3x3(16->32, circular) ReLU "
                        "global-mean Linear(32,32) ReLU Linear(32,1)",
        "symmetrized": any(k.startswith("g.") for k in sd),
        "weights": {k.removeprefix("g."): {"shape": list(v.shape), "data": [float(x) for x in v.ravel()]}
                    for k, v in sd.items()},
        "reference": {"inputs": ref_X.astype(int).tolist(), "logits": ref_logits.tolist()},
    }
    save_json(payload, SITE_DATA / f"{name}.json")
    CHECKPOINTS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINTS / f"{name}.pt")


def train_browser_cnns() -> None:
    """Two L = 32 CNNs for the live demo: Z2-invariant (all data) and plain (m > 0 only)."""
    cfg = load_yaml(PROJECT_ROOT / "configs" / "a2_cnn.yaml")
    L, seed = 32, cfg["seed"] + 32
    snaps = load_snapshots(L, "full")
    ds = phase_dataset(snaps, cfg["T_ordered_max"], cfg["T_disordered_min"], 2000,
                       cfg["test_fraction"], seed=seed)
    settings = TrainSettings(epochs=8, batch_size=128, lr=1e-3, seed=seed)
    rng = np.random.default_rng(seed)
    ref_idx = rng.choice(len(ds.X_eval), size=6, replace=False)
    ref_X = ds.X_eval[ref_idx]

    for name, variant, positive_only in (("cnn_invariant", "invariant", False),
                                         ("cnn_plain_positive", "plain", True)):
        t0 = time.perf_counter()
        set_seed(seed)
        model = build_classifier(variant, cfg["model"]["channels"], cfg["model"]["hidden"])
        X, y = ds.X_train, ds.y_train
        if positive_only:
            keep = X.reshape(len(X), -1).sum(1) > 0
            X, y = X[keep], y[keep]
        train_binary_classifier(model, X, y, settings)
        p = predict_proba(model, ds.X_test)
        p_flip = predict_proba(model, -ds.X_test)
        pos = ds.X_test.reshape(len(ds.X_test), -1).sum(1) > 0
        meta = {
            "L": L, "variant": variant, "trained_on": "m > 0 only" if positive_only else "all",
            "T_ordered_max": cfg["T_ordered_max"], "T_disordered_min": cfg["T_disordered_min"],
            "test_accuracy": float(np.mean((p > 0.5) == ds.y_test)),
            "test_accuracy_m_pos": float(np.mean((p[pos] > 0.5) == ds.y_test[pos])),
            "test_accuracy_m_pos_flipped": float(np.mean((p_flip[pos] > 0.5) == ds.y_test[pos])),
            "seed": seed,
        }
        export_cnn(model, name, meta, ref_X)
        print(f"  {name}: {meta['test_accuracy']:.4f} acc, m>0 {meta['test_accuracy_m_pos']:.4f}, "
              f"flipped {meta['test_accuracy_m_pos_flipped']:.4f} ({time.perf_counter() - t0:.0f} s)")


def export_validation() -> dict:
    """Exact references for checking the JavaScript Monte Carlo."""
    pts = []
    for L, T in ((4, 1.8), (4, 3.0), (8, 2.0), (8, T_C), (8, 2.6)):
        e = brute_force(L, T)["energy"] if L == 4 else exact_finite_energy(L, T)
        pts.append({"L": L, "T": T, "energy": e})
    return r({"points": pts}, 8)


def _bits(configs: np.ndarray) -> list[str]:
    """Encode +-1 lattices compactly as strings of '0'/'1' (row-major)."""
    return ["".join("1" if v > 0 else "0" for v in np.asarray(c).ravel()) for c in configs]


def export_a3() -> dict:
    res = load_json(RESULTS_DIR / "a3_generative_full.json")
    gen, _ = load_spin_configs(PROJECT_ROOT / "data" / "a3" / "full" / f"generated_L{res['L']}.npz")
    snaps = load_snapshots(res["L"], "full")
    n_show = 24
    rows = []
    for t, x in enumerate(res["per_T"]):
        rows.append({k: x[k] for k in ("T", "held_out", "mc", "gen", "energy_exact", "w1_energy", "w1_energy_floor",
                                       "w1_abs_m", "w1_abs_m_floor", "ks_p_energy", "ks_p_abs_m", "kl_p_q", "kl_p_q_err",
                                       "kl_q_p", "kl_q_p_err", "nmc_acceptance", "nmc_energy", "nmc_energy_err", "hist")})
        rows[-1]["samples_gen"] = _bits(gen[t, :n_show])
        rows[-1]["samples_mc"] = _bits(snaps.configs[t, -n_show:])  # reference MC configs (never trained on)
    return r({"L": res["L"], "n_params": res["n_params"], "held_out": res["config"]["held_out"], "per_T": rows,
              "correlation": res["correlation"], "summary": res["summary"], "history": res["history"],
              "n_generate": res["config"]["full"]["n_generate"]}, 5)


def export_b() -> dict:
    b1 = load_json(RESULTS_DIR / "b1_heisenberg_full.json")
    b2 = load_json(RESULTS_DIR / "b2_effective_models_full.json")
    b3 = load_json(RESULTS_DIR / "b3_slmc_full.json")
    for m in b2["models"].values():
        m.pop("history", None)
    return r({"couplings": b1["config"]["couplings"], "T": b1["config"]["T_main"], "L": b1["config"]["L_main"],
              "scan": b1["scan"], "reference": b1["reference"], "dataset": b1["dataset"],
              "b2": {k: b2[k] for k in ("models", "layers", "data_efficiency", "energy_std_per_spin", "settings")},
              "b3": {k: b3[k] for k in ("metropolis", "models", "layers", "proposal_length", "settings")}}, 6)


def export_b_models() -> None:
    """Equivariant + plain Transformer weights for the browser, with PyTorch/Python reference outputs."""
    from spinml.heisenberg.hamiltonian import Couplings, energies
    from spinml.models.transformer_equivariant import EquivariantTransformer
    from spinml.models.transformer_plain import PlainTransformer

    cfg = load_yaml(PROJECT_ROOT / "configs" / "b_heisenberg.yaml")
    L, T = cfg["L_main"], cfg["T_main"]
    b2 = load_json(RESULTS_DIR / "b2_effective_models_full.json")
    n_layers = b2["settings"]["main_layers"]
    ck = CHECKPOINTS / "b2" / "full"
    d = np.load(PROJECT_ROOT / "data" / "heisenberg" / "full" / f"L{L}_T{T}.npz")
    # round first, so the reference outputs are computed from exactly the inputs stored in the JSON
    X = np.round(d["X_test"][:4].astype(np.float64), 7)
    starts = d["X_test"][100:116].astype(np.float32)  # equilibrated states for the 3D demo
    c = Couplings(**cfg["couplings"])
    for name, model, extra in (
        ("b_equivariant", EquivariantTransformer(n_layers=n_layers), {"n_layers": n_layers, "window": 2}),
        ("b_plain", PlainTransformer(L), {"n_layers": 2, "n_heads": 4, "L": L}),
    ):
        model.load_state_dict(torch.load(ck / ("equivariant.pt" if "equi" in name else "plain.pt")))
        model = model.double().eval()
        # Store weights with 9 significant digits (enough to recover each float32 weight exactly),
        # and compute the reference outputs with exactly those stored values in float64, as JS does.
        weights = {k: np.array([float(f"{x:.9g}") for x in np.ravel(v.detach().numpy())]).reshape(v.shape)
                   for k, v in model.state_dict().items()}
        model.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()})
        with torch.no_grad():
            pred = model(torch.as_tensor(X)).numpy()
        payload = {**extra, "weights": {k: {"shape": list(v.shape), "data": v.ravel().tolist()} for k, v in weights.items()},
                   "test_rmse_per_spin": b2["models"]["equivariant" if "equi" in name else "plain"]["test_rmse"],
                   "reference": {"inputs": X.tolist(), "energies": pred.tolist()}}
        save_json(payload, SITE_DATA / f"{name}.json")
    save_json(r({"couplings": cfg["couplings"], "T": T, "L": L, "starts": starts.tolist(),
                 "reference": {"inputs": X.tolist(), "energies": energies(X, c).tolist()}}, 7), SITE_DATA / "b_demo.json")


def main() -> None:
    torch.set_num_threads(8)
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    save_json(export_a1(), SITE_DATA / "a1.json")
    save_json(export_a2(), SITE_DATA / "a2.json")
    save_json(export_validation(), SITE_DATA / "validation.json")
    print("[export] a1.json, a2.json, validation.json")
    if (RESULTS_DIR / "a3_generative_full.json").exists():
        save_json(export_a3(), SITE_DATA / "a3.json")
        print("[export] a3.json")
    if (RESULTS_DIR / "b3_slmc_full.json").exists():
        save_json(export_b(), SITE_DATA / "b.json")
        export_b_models()
        print("[export] b.json, b_equivariant.json, b_plain.json, b_demo.json")
    if "--only-new" in sys.argv:
        return
    if "--skip-cnn" not in sys.argv:
        train_browser_cnns()
    for p in sorted(SITE_DATA.glob("*.json")):
        print(f"  {p.name}: {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
