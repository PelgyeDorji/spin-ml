"""Consistent Matplotlib style for every figure in the project.

Colour is assigned by *identity* (which lattice size / which model), always in the
same fixed order, so "L = 16" is the same orange in every figure. Each series also gets
its own marker shape, so the figures stay readable in greyscale and for colour-blind
readers. Exact/theory curves are drawn in neutral ink (dashed), never in a series colour.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: scripts write PNGs, no window needed
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical palette (fixed order; checked for colour-blind separation).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
REFERENCE = "#191919"  # exact / theory curves


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 1.6,
            "lines.markersize": 4.5,
            "errorbar.capsize": 0,
        }
    )


def series_style(index: int) -> dict:
    """Colour + marker for the ``index``-th series (fixed order, never cycled by rank)."""
    return {
        "color": SERIES_COLORS[index % len(SERIES_COLORS)],
        "marker": MARKERS[index % len(MARKERS)],
    }


def save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
