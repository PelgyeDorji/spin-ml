# spin-ml: Symmetry-aware machine learning for lattice spin systems

**Project site:** https://pelgyedorji.github.io/spin-ml/ — live Ising simulator, interactive results, the A2 CNN running in the browser, and a 3D Heisenberg spin preview. Build it locally with `python scripts/build_site.py` and serve `_site/` (e.g. `python -m http.server --directory _site`); `node site/tests/validate.mjs` checks the browser code against exact results and PyTorch.

> **Status (15 Dec 2026): Milestones A1 and A2 complete.** The Ising simulator is validated against exact solutions; a CNN phase classifier and a Z2-symmetry study are done. Next: A3 (generative model), then Module B.

This project has two modules, linked by one theme: **physics simulations as data, and symmetry as an inductive bias for ML.**

| Module | Question | Status |
|---|---|---|
| **A** | Can a temperature-conditioned generative model learn the statistical physics of the 2D Ising model, validated like a mock catalogue against simulations? | A1, A2 done; A3 next |
| **B** | Does a rotation-equivariant Transformer make a better effective model for Self-Learning Monte Carlo of classical Heisenberg spins? (A simplified replication of Nagai & Tomiya 2024) | not started |

## Milestone A1: Ising Monte Carlo, validated against exact results

* Numba-compiled **Metropolis** and **Wolff cluster** samplers for the 2D Ising model (periodic L×L lattice).
* Burn-in, a pilot estimate of the **integrated autocorrelation time**, and decorrelated snapshots saved for the ML milestones.
* Validation against **three independent exact references**:
  * brute-force enumeration of all 65,536 states of a 4×4 lattice (the whole energy histogram),
  * Kaufman's (1949) exact partition function of the *finite* L×L lattice,
  * Onsager's (1944) infinite-lattice energy and Yang's (1952) spontaneous magnetisation.

![A1 observables](figures/a1_observables.png)

## Milestone A2: CNN phase classifier and Z2 symmetry

* A translation-invariant CNN, trained only far from T_c, puts the transition at 2.293 ± 0.004 (L = 32). That is close to T_c = 2.269, and close to what a 2-parameter logistic regression on |m| gives, so the network has essentially rediscovered the order parameter.
* An honesty check: the "learned T_c" depends on where the labels are put (slope 1.13 at L = 8, falling to 0.34 at L = 32).
* Trained only on m > 0, a plain CNN gets 47.6% on flipped configurations. Spin-flip augmentation or an invariant-by-construction model f(s) = ½[g(s) + g(−s)] keeps 99.7%.

![A2 symmetry](figures/a2_symmetry_and_tc.png)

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

# Milestone A2 (needs the A1 data and PyTorch; CPU is fine)
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python scripts\a2_phase_classifier.py --quick   # ~15 s
.venv\Scripts\python scripts\a2_phase_classifier.py           # full (~14 min)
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
