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
