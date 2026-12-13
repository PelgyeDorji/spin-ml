"""Small I/O helpers: project paths, YAML configs, JSON results."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIGS_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a plain dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_json(obj: Any, path: str | Path) -> None:
    """Save (nested) results to pretty-printed JSON, converting NumPy types."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, indent=2)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_spin_configs(path: str | Path, configs: np.ndarray, **metadata: Any) -> None:
    """Save +-1 Ising configurations compactly (1 bit per spin via ``np.packbits``).

    ``configs`` has shape (..., L, L) with values in {-1, +1}. Extra keyword arrays
    (e.g. ``temperatures``) are stored alongside.
    """
    configs = np.asarray(configs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = np.packbits(configs > 0, axis=-1)
    np.savez_compressed(path, packed=packed, shape=np.array(configs.shape), **metadata)


def load_spin_configs(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Inverse of :func:`save_spin_configs`. Returns (int8 configs in {-1,+1}, metadata)."""
    with np.load(path) as f:
        shape = tuple(int(x) for x in f["shape"])
        bits = np.unpackbits(f["packed"], axis=-1, count=shape[-1])
        configs = (2 * bits.astype(np.int8) - 1).reshape(shape)
        meta = {k: f[k] for k in f.files if k not in ("packed", "shape")}
    return configs, meta


def git_commit_hash() -> str:
    """Return the current git commit hash (or 'unknown'), stored with results for provenance."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"
