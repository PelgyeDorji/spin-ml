# spin-ml: Symmetry-aware machine learning for lattice spin systems

> **Status (14 Dec 2026): Milestone A1 complete.** The Ising Monte Carlo simulator is validated against exact solutions. The ML milestones (A2, A3, B1–B3) are not started yet.

This project has two modules, linked by one theme: **physics simulations as data, and symmetry as an inductive bias for ML.**

| Module | Question | Status |
|---|---|---|
| **A** | Can a temperature-conditioned generative model learn the statistical physics of the 2D Ising model, validated like a mock catalogue against simulations? | A1 done (simulator + validation) |
| **B** | Does a rotation-equivariant Transformer make a better effective model for Self-Learning Monte Carlo of classical Heisenberg spins? (A simplified replication of Nagai & Tomiya 2024) | not started |

## Milestone A1: Ising Monte Carlo, validated against exact results

* Numba-compiled **Metropolis** and **Wolff cluster** samplers for the 2D Ising model (periodic L×L lattice).
* Burn-in, a pilot estimate of the **integrated autocorrelation time**, and decorrelated snapshots saved for the ML milestones.
* Validation against **three independent exact references**:
  * brute-force enumeration of all 65,536 states of a 4×4 lattice (the whole energy histogram),
  * Kaufman's (1949) exact partition function of the *finite* L×L lattice,
  * Onsager's (1944) infinite-lattice energy and Yang's (1952) spontaneous magnetisation.

![A1 observables](figures/a1_observables.png)

Key numbers are in [`RESULTS.md`](RESULTS.md). Plain-English explanations are in [`docs/notes/`](docs/notes/).

## Reproduce

```powershell
# one-time setup (project-local virtual environment)
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .

# tests: physics checks against exact results (~20 s)
.venv\Scripts\python -m pytest

# Milestone A1
.venv\Scripts\python scripts\a1_ising_mc.py --quick   # ~20 s, writes figures/quick/
.venv\Scripts\python scripts\a1_ising_mc.py           # full run (L = 8, 16, 32), writes figures/
```

All randomness is seeded from `configs/*.yaml`. Each (L, T) chain gets its own derived seed, so results don't depend on run order. Each script writes every number behind its figures to `results/*.json`.

## Layout

```
configs/          experiment settings (YAML)
src/spinml/       library code (ising/, heisenberg/, models/, slmc/, utils/)
scripts/          one script per experiment; each has --quick
tests/            pytest: exact-result physics checks, statistics checks
figures/          committed figures (figures/quick/ = quick-mode versions)
results/          JSON with all numbers behind the figures
docs/notes/       plain-English notes, one per milestone
data/             generated datasets (git-ignored; regenerate with scripts)
```

## References

See [`docs/references.md`](docs/references.md).
