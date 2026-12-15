# Changelog

An honest, day-by-day log of what was done, including what went wrong.

## 2026-12-14: Milestone A1 (Ising Monte Carlo + validation)

- Environment: Windows 11, 16-thread AMD CPU, 16 GB RAM. Created a project-local `.venv` from Anaconda Python 3.14 (nothing installed system-wide). PyTorch is deferred to A2.
- Repository scaffold: `src/spinml` package, `configs/`, `scripts/`, `tests/`, `docs/notes/`, `results/`, `figures/`.
- Implemented Numba Metropolis and Wolff samplers (`src/spinml/ising/mc.py`).
- Implemented exact references (`src/spinml/ising/exact.py`): Onsager energy, Yang magnetisation, Kaufman's finite-lattice partition function, and brute-force enumeration. Kaufman agrees with enumeration to ~1e-15 for L = 2, 3, 4.
- Implemented autocorrelation-time and jackknife error analysis (`src/spinml/utils/stats.py`), tested on an AR(1) process with known τ.
- **Bug found by the validation tests:** the first Wolff "sweep" (flip clusters until ≥ N spins flipped) was biased (L = 8, T = 2.6: e = −1.231 vs exact −1.119). The cause was a state-dependent measurement time. Fixed by using a fixed number of clusters per sweep, set during burn-in. Diagnosis and explanation are in `docs/notes/A1_ising_monte_carlo.md` §5.
- First full run: specific-heat pulls vs exact were too wide (3 of 72 points ≥ 3σ, max 4.3σ). Independent-seed replicas showed no bias but noisy error bars. I changed the jackknife from 20 to 50 blocks, reran, and then froze the analysis. 2 points remain just over 3σ; this is reported as a caveat in `RESULTS.md`.
- Final full run: Binder crossings 2.2633 ± 0.0016 (8/16) and 2.2660 ± 0.0011 (16/32) vs exact 2.2692; energy pulls RMS 0.85–0.97; Metropolis/Wolff cost ratio at T_c of 26× (L = 16) and 73× (L = 32).
- 50 tests pass. `scripts/a1_ising_mc.py --quick` takes ~20 s and the full run ~9 min. Figures are in `figures/`, numbers in `results/a1_ising_full.json` and `RESULTS.md`.

## 2026-12-15: Milestone A2 (CNN phase classifier + Z2 symmetry) and project site

- Installed PyTorch 2.15 (CPU) into `.venv`.
- `src/spinml/models/cnn_classifier.py`: translation-invariant CNN (circular padding + global pooling), Z2-symmetrised wrapper, and a |m| logistic baseline. Tests check exact Z2 and translation invariance (58 tests pass).
- `scripts/a2_phase_classifier.py`: finite-size study (L = 8, 16, 32, 3 seeds), symmetry-treatment comparison, m > 0 stress test, and label-window robustness check.
- Found in the quick run: the CNN's "T_c" sat near the midpoint of my label boundaries. I added the label-window experiment to test this. Result: the dependence is strong at small L (slope 1.13 at L = 8) and shrinks to 0.34 at L = 32.
- Fixed a flaw in my first stress test: the test set already contained both signs of m, so flipping it was not "unseen". The test now compares m > 0 with the same configurations flipped to m < 0. I also fixed swapped value labels in the figure.
- Headline numbers: CNN 0.5-crossing 2.293 ± 0.004 at L = 32 (|m| baseline 2.309; exact 2.269). Plain CNN trained on m > 0 scores 99.8% and drops to 47.6% on flipped data; augmented and invariant CNNs keep 99.7%.
- Added a one-page project site (`site/`) and a GitHub Pages workflow (`.github/workflows/pages.yml`). Repository name chosen: `spin-ml`.

## 2026-12-15: Interactive project site

- Redesigned the site (`site/`): a live 128×128 Ising lattice as the hero, interactive D3 charts of every A1/A2 result (hover tooltips, legend toggles, observable/size/temperature switches), a playground, and a Module B preview.
- **Playground:** a JavaScript port of the Metropolis and Wolff samplers (`site/js/ising.js`, same fixed-clusters-per-sweep rule as the Python code) and a plain-JS forward pass of the A2 CNN (`site/js/cnn.js`). Two CNNs are trained for the browser by `scripts/export_site_data.py` at L = 32: the Z2-invariant one and a plain one trained on m > 0 only (held-out accuracy 100% on m > 0, 42% on flipped configurations). Flipping a cold lattice in the browser shows the failure live.
- **Module B preview:** classical Heisenberg spins in 3D (three.js) with Metropolis updates; a random global rotation leaves the exact energy unchanged to ~1e-14 (rounding). The Transformer comparison is marked "coming", nothing is pre-filled.
- **Checks before deploy:** `site/tests/validate.mjs` compares the JS samplers with exact energies (enumeration at L = 4, Kaufman at L = 8; all 10 within 2.4σ) and the JS CNN with PyTorch logits (max difference 1.7e-6, exact Z2 invariance). The Pages workflow runs it and refuses to deploy if it fails. `scripts/build_site.py` assembles `_site/` locally and in CI.
- `.gitignore`: anchored `/data/` and `/checkpoints/` to the repository root so `site/data/` (the exported results, ~600 KB) is tracked.

## 2026-12-15: Milestone A3 (temperature-conditioned generative model)

- `src/spinml/models/generative.py`: gated PixelCNN (vertical + horizontal stacks, no blind spot) with temperature conditioning, an exactly Z2-symmetric likelihood, and a row-by-row sampler. Tests check the autoregressive mask, exact normalisation (L = 3), Z2 invariance, the sampler against the full forward pass, and the entropy identity against brute-force enumeration (L = 4).
- `scripts/a3_generative.py`: trains on 19 temperatures and holds out 5 (1.5, 2.25, 2.27, 2.29, 3.0). It validates against unseen MC data with W1/KS and an MC-vs-MC noise floor, thermodynamics, G(r), exact KL divergences in both directions (via Kaufman's log Z), and independence-MH neural Monte Carlo.
- Full run (L = 16, 52 min): KL(p‖q)/N ≤ 0.006 everywhere; held-out temperatures as good as training ones. Neural-MC energies agree with exact (pull RMS 1.12).
- **Found in the full run:** generated energies are biased high above T_c (pull RMS 6.6). I added `scripts/a3_boundary_diagnostic.py` to test the hypothesis that the raster-order model can't represent the periodic boundary. Confirmed: interior bonds match MC; bonds across the boundary are too weak by up to 0.20, which explains the energy bias quantitatively. Reported as a finding and a limitation in `RESULTS.md`.

## 2026-12-15: Milestone B1 (classical Heisenberg model)

- `src/spinml/heisenberg/`: Hamiltonian with nearest- and next-nearest-neighbour exchange, biquadratic and 4-spin plaquette terms (Numba); a local energy for single-spin updates; Metropolis with symmetric proposals and burn-in-only step tuning; G(r) and magnetisation.
- Choice of couplings (J1 = 1, J2 = 0.3, K = 1, J4 = 0.5, T = 1.5) from a small exploration. At this point a linear effective model explains R² ≈ 0.98 of the energy variance, which leaves room for a better model without making the problem trivial.
- Tests: rotation/reflection invariance, local ΔE vs full recomputation, energy bookkeeping, and an exact 1D-chain check of detailed balance for three parameter sets.
- `scripts/b1_heisenberg_mc.py`: L = 6–12 scan (|m| shrinks with L at every T, consistent with Mermin–Wagner), a 400k-sweep reference at L = 8, T = 1.5, and a dataset of 15,000 configurations from independent chains spaced 2τ. Fixed two analysis bugs before the full run: a meaningless jackknife line for G(r), and an ad-hoc |m| error formula (now uses τ_int).

## 2026-12-15/16: Milestone B2 (effective models)

- Models: linear shells (least squares), plain Transformer (raw xyz + positional embeddings), and an O(3)-equivariant Transformer (invariant attention, spin-valued messages, normalised residual, linear read-out on effective spins). The equivariant model with 0 layers equals the linear model. Tests: exact rotation/reflection invariance, translation invariance, any L, and a control showing the plain Transformer is *not* invariant.
- Tuned learning rates on validation data before the full run: plain 1e-3 (plateaus at ~0.165 RMSE regardless of lr, width or depth), equivariant 1e-2 (better than 3e-3: 0.0249 vs 0.0292 validation RMSE).
- **Bug found:** the rotation-test histogram used log10(diff + 1e-12) on a range starting at −9, so exact zeros (≈60% of the linear/equivariant values) fell outside and were silently dropped. Fixed by putting values ≤ 1e-9 into the first bin; added `--redo-rotation`. Also fixed overlapping labels in the figure.
- The full run was interrupted by a session crash after the 4-layer model. Made the script resumable (each trained model is cached with its info JSON) and resumed; recovered test errors match the log exactly.
- Results: equivariant 0.0213 RMSE/spin vs linear 0.0485 vs plain 0.164; rotation change ≤ 7e-7 for equivariant/linear vs median 0.032 for plain; equivariant with 100 training configurations beats linear with 12,000; accuracy saturates after one layer.

## 2026-12-16: Milestone B3 (Self-Learning Monte Carlo)

- `src/spinml/slmc/slmc.py`: batched SLMC with the exact acceptance rule; tested with a deliberately wrong linear model against an exactly solvable 1D chain.
- `src/spinml/utils/stats.py`: `integrated_autocorr_time_chains` (autocovariance pooled over independent chains), tested on AR(1).
- `scripts/b3_slmc.py`: acceptance, τ, cost in exact evaluations and wall-clock time; correctness vs the Metropolis reference; acceptance vs depth (0–6 layers); 1- vs 4-sweep proposals.
- Added a frozen-chain guard and a τ-reliability rule (one chain must cover Sokal's window; pooled length ≥ 50τ) after the plain Transformer's SLMC run accepted 0.1% of proposals. Its first-pass "τ = 189, 6.9× speedup" was meaningless, so it is now reported as a bound and excluded from the correctness plot.
- Results: acceptance linear 0.42, equivariant 0.65, plain 0.001. Equivariant with 4-sweep proposals: 20 exact energies per independent sample, vs 2,625 for Metropolis and ≥ 64 for linear. Acceptance saturates after one layer (not the steady growth reported by Nagai & Tomiya). Plain Metropolis is faster in wall-clock time for this cheap classical Hamiltonian.

## 2026-12-16: Final polish and site

- `scripts/run_all.py` and a `Makefile`: one command reruns every milestone (quick mode: 3.3 min end to end on a laptop CPU, all steps exit 0). Re-running is deterministic (two B2 quick runs agree in every number); quick results refreshed, since the committed B2 quick file predated the learning-rate tuning.
- Site: new Generative (A3) and SLMC (B) result sections; a live 3D Heisenberg demo running the full Hamiltonian with the trained equivariant and plain Transformers in the browser (validated against PyTorch to ~1e-13, rotation invariance checked in JS). Fixed an export bug (Metropolis reference missing from b.json) and made the browser-vs-PyTorch check exact by computing the reference outputs from the stored weights.
- README rewritten as a one-page story; `docs/research_summary.md` (2-page summary) and `docs/talking_points.md` (bullets for interviews, not a script); references re-verified with DOIs.
