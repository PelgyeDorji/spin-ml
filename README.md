# spin-ml: Symmetry-aware machine learning for lattice spin systems

**Project site:** https://pelgyedorji.github.io/spin-ml/ — live simulators, every result as an interactive chart, and the trained CNN and Transformers running in your browser.

Physics simulations are used as training data, and the symmetries of the physics are built into the models. Every simulator is validated against exact results before any ML touches its data, and every model is compared with a simple baseline.

| Module | Question | Answer in one line |
|---|---|---|
| **A** · 2D Ising | Can a temperature-conditioned generative model reproduce the statistics of a magnet, validated like a mock catalogue? | Yes, to KL ≤ 0.006 nats/spin, including unseen temperatures. One specific flaw (periodic boundary) was found by the validation and explained. |
| **B** · 2D classical Heisenberg | Does an O(3)-equivariant Transformer make a better effective model for Self-Learning Monte Carlo? (simplified replication of Nagai & Tomiya 2024) | Yes for accuracy and SLMC acceptance: error 0.021 vs 0.049 (linear) vs 0.164 (plain Transformer); acceptance 65% vs 42% vs 0.1%. Two negatives: depth beyond one layer doesn't help here, and in wall-clock time plain Metropolis is faster for this cheap classical model. |

## The story in four figures

**1. A simulator you can trust (A1).** Metropolis and Wolff samplers for the 2D Ising model agree with Kaufman's exact finite-lattice solution at all 72 (L, T) points (pull RMS 0.85–0.97). Binder crossings give T_c = 2.2660 ± 0.0011 (exact 2.2692).

![A1](figures/a1_observables.png)

**2. Symmetry matters when the data don't show it (A2).** A CNN trained only far from T_c locates the transition at 2.293 ± 0.004 (L = 32), essentially by rediscovering |m|. Trained only on m > 0, a plain CNN scores 47.6% on flipped configurations; a Z2-invariant-by-construction CNN keeps 99.7%.

**3. A generative model, checked like a mock catalogue (A3).** A temperature-conditioned PixelCNN with an exactly Z2-symmetric likelihood is within KL(p‖q) ≤ 0.006 nats per spin of the true Boltzmann distribution (computed exactly via Kaufman's log Z), with no penalty on 5 held-out temperatures. Its energies are nevertheless biased by up to 13σ above T_c. A diagnostic traces this to the bonds across the periodic boundary, which a raster-order model cannot condition on. Used as a proposal inside Monte Carlo, the model gives exact energies (pull RMS 1.1).

![A3](figures/a3_boundary_diagnostic.png)

**4. Equivariance by construction, inside exact Monte Carlo (B).** A Transformer whose attention depends only on S_i·S_j cannot tell a rotated lattice from the original, so its prediction under a random rotation changes by at most 7e-7 (float rounding), while a plain Transformer's changes by ~0.03 per spin. With 1,122 parameters it beats a 20k-parameter plain Transformer by 8× in accuracy, and trained on 100 configurations it beats the linear model trained on 12,000. Inside Self-Learning Monte Carlo every model gives exact answers (energy and G(r) match plain Metropolis), but how often proposals are accepted depends on the model: 65% equivariant, 42% linear, 0.1% plain Transformer. With longer proposals the equivariant model needs about 130× fewer exact-energy evaluations per independent sample than Metropolis. Unlike Nagai & Tomiya, acceptance does not grow with depth after the first layer, and because this model's exact energy is cheap, plain Metropolis still wins in wall-clock time. Both are reported.

![B2](figures/b2_rotation_test.png)
![B3](figures/b3_slmc.png)

Full numbers, tables and limitations: [`RESULTS.md`](RESULTS.md). A 2-page write-up: [`docs/research_summary.md`](docs/research_summary.md). Plain-English notes on every method: [`docs/notes/`](docs/notes/).

## Limitations (short version)

* Small lattices (Ising L ≤ 32; Heisenberg L ≤ 12, Transformers at L = 8), chosen so everything runs on a laptop CPU.
* A3: one model, one seed, one size. The periodic-boundary flaw is architectural.
* B: a classical Hamiltonian, so the exact energy is cheap. SLMC's advantage is counted in exact-energy evaluations; in wall-clock time plain Metropolis is faster here. Models are trained at a single (L, T).
* These are replications and small studies, not new physics.

## Reproduce

```powershell
# one-time setup (project-local virtual environment; CPU-only PyTorch)
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .

.venv\Scripts\python -m pytest                       # physics and model tests (~1–2 min)
.venv\Scripts\python scripts\run_all.py --quick      # every milestone in quick mode (~4 min)
.venv\Scripts\python scripts\run_all.py              # full runs (several hours; timings in RESULTS.md)
```

On macOS/Linux, `make test`, `make quick` and `make full` do the same. Each script can also be run on its own (`scripts/a1_ising_mc.py`, `a2_phase_classifier.py`, `a3_generative.py`, `b1_heisenberg_mc.py`, `b2_effective_models.py`, `b3_slmc.py`), and each has `--quick` and `--plot-only`. All randomness is seeded from `configs/*.yaml`, and every number behind a figure is written to `results/*.json`.

The site: `python scripts/export_site_data.py` then `python scripts/build_site.py`, and serve `_site/`. `node site/tests/validate.mjs` checks the browser simulators and models against exact results and PyTorch, and the deploy workflow refuses to publish if it fails.

## Layout

```
configs/          experiment settings (YAML)
src/spinml/       library: ising/, heisenberg/, models/, slmc/, utils/
scripts/          one script per experiment (each with --quick), run_all.py
tests/            pytest: exact-result physics checks, symmetry and model checks
figures/          committed figures (figures/quick/ = quick-mode versions)
results/          JSON with every number behind the figures
docs/notes/       plain-English notes, one per milestone
site/             the interactive project site
data/, checkpoints/  generated (git-ignored; regenerate with the scripts)
```

## References

Verified citations: [`docs/references.md`](docs/references.md). Key ones: Onsager (1944); Kaufman (1949); Wolff (1989); Carrasquilla & Melko (2017); van den Oord et al. (2016); Liu, Qi, Meng & Fu (2017); Nagai & Tomiya, *J. Phys. Soc. Jpn.* 93, 114007 (2024); Tomiya & Nagai, arXiv:2310.13222.
