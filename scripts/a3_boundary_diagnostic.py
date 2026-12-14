"""A3 diagnostic: is the generated energy bias caused by the periodic boundary?

The PixelCNN generates spins in reading order with zero padding, so it cannot condition on
the spins across the periodic boundary (the first row cannot see the last row). Hypothesis:
bonds that cross the boundary ("wrap" bonds) are less correlated in generated samples than in MC,
while interior bonds are fine. Measured per temperature as the mean <s_i s_j> over
  * interior horizontal/vertical bonds, and
  * wrap bonds (last column -> first column, last row -> first row).
The exact answer is translation invariant, so for MC both numbers agree within noise.

Usage:  python scripts/a3_boundary_diagnostic.py [--quick]     (needs the A3 outputs)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spinml.ising.datasets import load_snapshots  # noqa: E402
from spinml.utils.io import DATA_DIR, FIGURES_DIR, RESULTS_DIR, load_json, load_spin_configs, save_json  # noqa: E402


def bond_means(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-configuration mean bond correlation for interior and wrap-around bonds."""
    c = c.astype(np.float64)
    h_in = (c[:, :, :-1] * c[:, :, 1:]).mean(axis=(1, 2))
    v_in = (c[:, :-1, :] * c[:, 1:, :]).mean(axis=(1, 2))
    h_wr = (c[:, :, -1] * c[:, :, 0]).mean(axis=1)
    v_wr = (c[:, -1, :] * c[:, 0, :]).mean(axis=1)
    return 0.5 * (h_in + v_in), 0.5 * (h_wr + v_wr)


def mean_err(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    mode = "quick" if args.quick else "full"
    r = load_json(RESULTS_DIR / f"a3_generative_{mode}.json")
    cfg = r["config"][mode]
    L = r["L"]
    gen, _ = load_spin_configs(DATA_DIR / "a3" / mode / f"generated_L{L}.npz")
    snaps = load_snapshots(L, cfg["data_mode"])
    rows = []
    print(f"{'T':>6} {'set':>4} | {'interior bonds':>18} | {'wrap-around bonds':>18} | wrap - interior")
    for t, row in enumerate(r["per_T"]):
        ref = snaps.configs[t, -cfg["n_ref_per_T"]:]  # same MC reference set as A3 (never trained on)
        out = {"T": row["T"], "held_out": row["held_out"]}
        for name, c in (("mc", ref), ("gen", gen[t])):
            b_in, b_wr = bond_means(c)
            d = b_wr - b_in
            out[name] = {"interior": mean_err(b_in), "wrap": mean_err(b_wr), "wrap_minus_interior": mean_err(d)}
            print(f"{row['T']:6.3f} {name:>4} | {out[name]['interior'][0]:.4f} ± {out[name]['interior'][1]:.4f} | "
                  f"{out[name]['wrap'][0]:.4f} ± {out[name]['wrap'][1]:.4f} | "
                  f"{out[name]['wrap_minus_interior'][0]:+.4f} ± {out[name]['wrap_minus_interior'][1]:.4f}")
        rows.append(out)
    save_json({"mode": mode, "L": L, "per_T": rows}, RESULTS_DIR / f"a3_boundary_diagnostic_{mode}.json")
    make_figure(rows, L, FIGURES_DIR / "quick" if args.quick else FIGURES_DIR)


def make_figure(rows: list[dict], L: int, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt

    from spinml.ising.exact import T_C
    from spinml.utils.plotting import INK, SERIES_COLORS, apply_style, save

    apply_style()
    T = np.array([r["T"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, key, title in ((axes[0], "interior", "interior bonds"), (axes[1], "wrap", "bonds across the periodic boundary")):
        for name, col, mk, lab in (("mc", INK, "o", "Monte Carlo"), ("gen", SERIES_COLORS[0], "s", "generated (PixelCNN)")):
            ax.errorbar(T, [r[name][key][0] for r in rows], [r[name][key][1] for r in rows], color=col, marker=mk, ms=4,
                        mfc="white" if name == "mc" else col, label=lab, lw=1.2)
        ax.axvline(T_C, color=INK, ls=":", lw=0.8)
        ax.set_xlabel("temperature T")
        ax.set_ylabel("mean bond correlation ⟨s_i s_j⟩")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle(f"A3 diagnostic (L = {L}): the model cannot see across the periodic boundary, so those bonds come out too weak",
                 fontsize=9.5)
    fig.tight_layout()
    path = save(fig, fig_dir / "a3_boundary_diagnostic.png")
    print(f"figure: {path}")


if __name__ == "__main__":
    main()
