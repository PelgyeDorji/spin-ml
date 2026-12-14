# Results

Honest summary of findings. Every number comes from `results/*.json`, produced by the scripts in `scripts/`. Nothing here is hand-edited.

## Module A1: 2D Ising Monte Carlo, validated against exact results

**Setup.** Wolff cluster Monte Carlo; L = 8, 16, 32; 24 temperatures in [1.0, 3.5], denser near T_c. Per (L, T): 2,000 burn-in sweeps, a 10,000-sweep pilot to estimate τ_int, then 100,000 measured sweeps. 5,000 snapshots per (L, T), spaced 2τ_int apart, are saved for A2/A3. Full run: 9 minutes on a laptop CPU. Source: `results/a1_ising_full.json` (`python scripts/a1_ising_mc.py`).

### Key findings

1. **The sampler reproduces exact finite-lattice energies within statistical error.** Comparing with Kaufman's exact L×L solution at all 72 (L, T) points, the pulls (MC − exact)/σ have RMS 0.97 / 0.94 / 0.85 for L = 8 / 16 / 32, and the largest is 2.0σ. A correct sampler with correct error bars should give RMS ≈ 1. The full 4×4 energy histogram also matches exact enumeration of all 65,536 states (`tests/`).

2. **Binder cumulants locate the transition close to the exact T_c = 2.2692.**

   | Lattice pair | Crossing T | Deviation from exact T_c |
   |---|---|---|
   | L = 8 vs 16 | 2.2633 ± 0.0016 | −0.0059 (−0.26%) |
   | L = 16 vs 32 | 2.2660 ± 0.0011 | −0.0032 (−0.14%) |

   The crossings sit slightly (and statistically significantly) below T_c, but move towards it as L grows. This is the expected finite-size correction to the Binder crossing, not a bug. Larger lattices would shrink it further.

3. **Critical slowing down is real and large, and Wolff removes it.** τ_int of |m| at T = 2.27:

   | L | Metropolis (sweeps) | Wolff (sweeps) | CPU cost per independent sample, Metropolis / Wolff |
   |---|---|---|---|
   | 16 | 43.3 | 1.15 | 26× |
   | 32 | 172.5 | 1.53 | 73× |

   Metropolis' τ grows by ×4.0 when L doubles. That is consistent with the known dynamic exponent z ≈ 2.17 (2^2.17 ≈ 4.5), though two sizes are too few to fit z. Away from T_c the advantage shrinks to ×2–9. All τ estimates come from runs longer than 100τ.

4. **Physical limits hold.** ⟨|m|⟩ = 0.9993 at T = 1.0 for all L, matching Yang's exact 0.99928. At T = 3.5, ⟨|m|⟩ = 0.25 / 0.12 / 0.062 for L = 8 / 16 / 32, which halves each time L doubles, i.e. ∝ 1/√N, as expected for a disordered phase.

5. **Spin correlations show the three regimes the ML milestones must reproduce.** G(r) plateaus at m² below T_c, decays slowly near T_c (still ≈ 0.55 at r = 8 for L = 16), and decays fast above T_c (`figures/a1_correlation.png`).

### Figures
| | |
|---|---|
| ![](figures/a1_observables.png) | ![](figures/a1_binder_crossing.png) |
| ![](figures/a1_autocorrelation.png) | ![](figures/a1_correlation.png) |

### Limitations and caveats
* **Specific-heat error bars are slightly imperfect at L = 8.** Pulls against the exact specific heat have RMS 1.33 / 0.98 / 1.20 (L = 8 / 16 / 32). Two of 72 points are just over 3σ (3.3σ and 3.1σ, both L = 8), where chance predicts about 0.2. I reran those temperatures with 16 independent seeds: the replica mean agrees with the exact value (e.g. 1.1275 ± 0.0019 vs 1.1252), so there is **no bias**. The individual runs are about 2.5σ fluctuations once the true replica spread is used. The jackknife error bar for c may be about 15% too small at L = 8 near T_c, which is within the noise of that comparison. The analysis was changed once (20 → 50 jackknife blocks; see notes) and then frozen.
* Small lattices (L ≤ 32): T_c estimates carry visible finite-size shifts. The purpose here is validated training data, not a precision T_c measurement.
* The bias found and fixed during development (Wolff sweep definition) is documented in `docs/notes/A1_ising_monte_carlo.md` §5 and `CHANGELOG.md`.

## Module A2: CNN phase classifier and Z2 symmetry

**Setup.** Small CNN (5,889 parameters; circular padding + global average pooling, so exactly translation-invariant). Labels only for T ≤ 2.0 ("ordered") and T ≥ 2.6 ("disordered"); temperatures in between are never labelled. 2,000 A1 snapshots per T (80/20 split), 8 epochs of Adam, 3 seeds. Source: `results/a2_cnn_full.json` (`python scripts/a2_phase_classifier.py`). Method after Carrasquilla & Melko (2017).

### Key findings

1. **The CNN locates the transition close to, but not at, T_c.** P(ordered) crosses 0.5 at 2.294 ± 0.014, 2.279 ± 0.007 and 2.293 ± 0.004 for L = 8, 16 and 32 (seed std; exact 2.2692). The estimate does not move steadily towards T_c with L.
2. **It has essentially learned |m|.** A 2-parameter logistic regression on |m| gives 2.302, 2.303 and 2.309, with test accuracy within 0.5 points of the CNN at every L. The CNN's crossing is consistently 0.008–0.024 closer to T_c, which is a small effect.
3. **The "learned T_c" depends on where the labels are, and less so for larger L.** Over four label windows, the slope of the estimate against the window midpoint is 1.13 / 0.78 / 0.34 for L = 8 / 16 / 32 (range 0.33 / 0.25 / 0.11). The labelling systematic (~0.1 at L = 32) dwarfs the seed-to-seed error (0.004).
4. **Symmetry handling matters when the data do not show the symmetry.** Trained only on m > 0, the plain CNN scores 99.8% on m > 0 and **47.6%** on the same configurations flipped. Augmented and Z2-invariant CNNs score 99.7% on both. With normal (symmetric) data all three reach 99.7–99.8%. The per-configuration Z2 violation is 0.066 (plain), 0.022 (augmented) and exactly 0 (invariant), the last at 2× inference cost.

| | |
|---|---|
| ![](figures/a2_phase_probability.png) | ![](figures/a2_symmetry_and_tc.png) |

### Limitations
* The label-window study uses one seed per window.
* The T_c estimate carries a labelling systematic of ~0.1 at L ≤ 32. It is a qualitative locator, not a precision method; A1's Binder crossing is far more precise (±0.001).
* Small lattices only; no claim that the CNN finds anything beyond the order parameter.

## Module A3: Temperature-conditioned generative model

**Setup.** Gated PixelCNN (5 layers, 32 channels, 265k parameters) with temperature conditioning and an exactly Z2-symmetric likelihood, q_sym(s) = ½[q(s) + q(−s)]. Trained on L = 16 A1 snapshots: 2,500 per temperature at 19 temperatures, 12 epochs, 30 min on the CPU. **Five temperatures are never seen in training:** T = 1.5, 2.25, 2.27, 2.29 and 3.0. At each of the 24 temperatures, 2,500 generated configurations are compared with 2,500 MC configurations that were never used in training. Source: `results/a3_generative_full.json` (`python scripts/a3_generative.py`) and `results/a3_boundary_diagnostic_full.json` (`python scripts/a3_boundary_diagnostic.py`).

### Key findings

1. **The model is close to the true Boltzmann distribution, measured exactly.** Using Kaufman's exact log Z, KL(p‖q) per spin is 0.0027 on average over the training temperatures and at most 0.006 (T = 2.5). Up to T = 2.0 it is consistent with 0 (within 2σ). KL(q‖p) is similar (≤ 0.005). For a whole 256-spin lattice this is at most about 1.5 nats.
2. **No generalisation penalty on held-out temperatures, including the critical window.** Held-out KL(p‖q)/N averages 0.0023, the largest being 0.0046 ± 0.0016 at T = 2.25. That is within noise of the neighbouring training temperatures (2.225: 0.0027; 2.31: 0.0040). The correlation function G(r) at the held-out T = 2.27 and 3.0 matches MC at every distance (`figures/a3_correlation.png`).
3. **But the samples are statistically distinguishable from MC, and the cause is found.** Generated energies are biased high, increasingly so above T_c: pulls against the exact energy have RMS 6.6 (max 13 at T = 3.25), and W1(energy) is 1–10× the MC-vs-MC noise floor. **Diagnosis:** the autoregressive model cannot condition across the periodic boundary (spin 1 cannot see spin N). Bonds inside the lattice match MC within noise at every temperature. Bonds that cross the boundary are too weak, by up to 0.20 (T = 2.75). Those bonds are 1/L of all bonds, which accounts for the energy bias almost exactly (T = 3.0: predicted +0.030 per spin, observed +0.031). |m| distributions (W1 within 0.6–2.5× noise) and χ are much less affected (`figures/a3_boundary_diagnostic.png`).
4. **Used inside Monte Carlo, the model gives exact results.** With q as the proposal for independence Metropolis–Hastings, acceptance is 98% at T = 1.0, falls through T_c, and bottoms out at 29% at T = 2.5. The corrected energies agree with the exact values (pull RMS 1.12, max 2.25 over 24 temperatures). The model's errors cost efficiency, not correctness.

| T | held out? | KL(p‖q)/N | W1(e) / MC noise | NMC acceptance |
|---|---|---|---|---|
| 1.50 | yes | 0.0003 ± 0.0006 | 4.1 | 0.88 |
| 2.00 | | 0.0009 ± 0.0011 | 2.0 | 0.73 |
| 2.25 | yes | 0.0046 ± 0.0016 | 1.8 | 0.49 |
| 2.27 | yes | 0.0024 ± 0.0016 | 2.2 | 0.46 |
| 2.29 | yes | 0.0014 ± 0.0016 | 2.7 | 0.46 |
| 2.50 | | 0.0058 ± 0.0013 | 4.9 | 0.29 |
| 3.00 | yes | 0.0026 ± 0.0008 | 5.0 | 0.35 |

| | |
|---|---|
| ![](figures/a3_thermodynamics.png) | ![](figures/a3_kl_and_neural_mc.png) |
| ![](figures/a3_boundary_diagnostic.png) | ![](figures/a3_samples.png) |

### Limitations
* **Periodic boundaries are not representable** by a raster-order autoregressive model with zero padding. This is the main source of error, and it is a property of the architecture, not of training. Possible fixes (not tried): conditioning the last row on the first, or generating a larger open lattice and comparing with open-boundary MC.
* One model, one seed, one lattice size (L = 16). Sampling is sequential (256 network evaluations per batch), so larger L becomes slow.
* KL estimates carry MC noise of ±0.001 per spin, so small negative values appear. The KS test rejects at the 5% level at most temperatures with 2,500 samples, consistent with finding 3.
* The specific-heat peak is slightly overestimated near T_c (1.65 ± 0.04 vs 1.50 ± 0.04 at T = 2.27).
