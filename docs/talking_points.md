# Talking points (bullets only, for interviews and to pick from when writing your own statements)

## The project in one breath
- Physics simulations as training data; symmetries of the physics built into the models.
- Two modules: Ising model → generative model with statistical validation (Module A); classical Heisenberg spins → equivariant Transformer inside Self-Learning Monte Carlo (Module B).
- Everything validated against exact results first; every ML model compared with a simple baseline; every number from a script with fixed seeds.

## Things that went wrong and what they taught
- A1: first Wolff "sweep" definition (flip clusters until N spins flipped) was biased — a state-dependent measurement time. Found by exact-solution tests, not by eye.
- A2: the CNN's "learned T_c" followed my label boundaries (slope 1.13 at L = 8). Added a label-window experiment rather than reporting one number.
- A3: tiny KL per spin, yet energies off by up to 13σ. Traced to the periodic boundary: a raster-order model cannot condition the first row on the last. Interior bonds were fine.
- B2: a histogram in my own rotation-test figure silently dropped exact zeros (most of the equivariant model's values). Caught while checking the numbers behind the figure; fixed, and the rotation test recomputed.
- B2: tuned the plain Transformer baseline on validation data before concluding it is worse, so the comparison is fair.

## Module A key points (Yoshida-lab relevance: simulation → generative model → statistical validation)
- Simulator agrees with Kaufman's exact finite-lattice energies at 72 points (pull RMS ≈ 0.9).
- Generative model: exact KL to the Boltzmann distribution via the exact partition function — a rare case where the "true" distribution is known.
- Validation the way mock catalogues are checked: multiple statistics (distributions, moments, correlations), always against an MC-vs-MC noise floor.
- Held-out temperatures (incl. the critical window) are as good as training ones.
- Lesson: one summary statistic can hide a structured error; the boundary flaw only showed up in the energy test and a targeted diagnostic.
- Neural MC (model as proposal in Metropolis–Hastings) turns an approximate model into an exact sampler; acceptance 98% → 29% across T.

## Module B key points (Nagai-lab relevance: equivariant Transformer + SLMC)
- O(3) invariance by construction: attention weights from S_i·S_j only, values are spins, normalised residual update → effective spins rotate with the input; dot-product read-out → invariant energy. Three-line proof; tested to float precision.
- With zero layers the model is exactly the linear SLMC model, so it can only add to the baseline.
- SLMC is exact whatever the effective model (detailed balance) — tested with a deliberately wrong model.
- Accuracy: equivariant 0.021 per spin vs linear 0.049 vs plain Transformer 0.164 (energies vary by 0.33). 1,122 vs 20,419 parameters.
- Rotation test: equivariant ≤ 7e-7 (float rounding) vs plain median 0.032; rotation augmentation only gets plain to 0.020.
- Data efficiency: equivariant with 100 configurations beats linear with 12,000.
- SLMC acceptance: 65% / 42% / 0.1%. The plain model's chain almost never moves, so I report its τ as a bound, not a number.
- With 4-sweep proposals: equivariant needs 20 exact energies per independent sample vs 2,625 for Metropolis (~130×); the linear model's acceptance halves.
- Didn't reproduce: acceptance rising with depth (flat after 1 layer). My guess: the non-linear terms are short-range. Test: longer-range target or smaller window.
- Wall-clock: Metropolis wins here (exact energy is cheap). SLMC pays off when the exact energy is expensive, e.g. a fermion diagonalisation; that's the natural next step.

## Honest limitations to volunteer
- Small lattices, single training temperature in Module B, one seed for A3.
- Classical exact Hamiltonian → SLMC wins only in exact-energy evaluations, not wall-clock.
- A simplified replication of Nagai & Tomiya, not a reproduction (no fermions, smaller models, supervised training).

## Questions I'd like to ask a supervisor
- How does acceptance scale with system size for equivariant-Transformer SLMC, and does attention range need to grow with L?
- For generative surrogates in cosmology, which statistics are considered decisive when validating against simulations?
- Is retraining inside the SLMC loop necessary in practice, or is supervised pre-training enough?
