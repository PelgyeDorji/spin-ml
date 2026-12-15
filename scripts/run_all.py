"""Run the whole pipeline in order: A1 -> A2 -> A3 and B1 -> B2 -> B3.

Usage:
    python scripts/run_all.py --quick     # every milestone in quick mode (~4 min on a laptop CPU)
    python scripts/run_all.py             # full mode (several hours; see RESULTS.md for timings)
    python scripts/run_all.py --only b    # just Module B (or: --only a)

Each step is an ordinary script, so any of them can also be run on its own. Stops at the first
failure. Quick-mode figures go to figures/quick/, full-mode figures to figures/.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = {
    "a": ["a1_ising_mc.py", "a2_phase_classifier.py", "a3_generative.py", "a3_boundary_diagnostic.py"],
    "b": ["b1_heisenberg_mc.py", "b2_effective_models.py", "b3_slmc.py"],
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", choices=sorted(STEPS))
    args = p.parse_args()
    modules = [args.only] if args.only else sorted(STEPS)
    t_all = time.perf_counter()
    for m in modules:
        for script in STEPS[m]:
            cmd = [sys.executable, str(ROOT / "scripts" / script)] + (["--quick"] if args.quick else [])
            print(f"\n=== {script} {'--quick' if args.quick else '(full)'} ===", flush=True)
            t0 = time.perf_counter()
            if subprocess.run(cmd, cwd=ROOT).returncode != 0:
                sys.exit(f"{script} failed; stopping.")
            print(f"=== {script} done in {time.perf_counter() - t0:.0f} s ===", flush=True)
    print(f"\nAll done in {(time.perf_counter() - t_all) / 60:.1f} min.")


if __name__ == "__main__":
    main()
