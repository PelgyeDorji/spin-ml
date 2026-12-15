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

## Module B1: classical Heisenberg model with biquadratic and 4-spin terms

**Setup.** Unit 3D spins on L×L periodic lattices, H = −J1 Σ_nn S·S − J2 Σ_nnn S·S − K Σ_nn (S·S)² − J4 Σ_plaquettes [(S1·S2)(S3·S4) + (S1·S4)(S2·S3) − (S1·S3)(S2·S4)], with J1 = 1, J2 = 0.3, K = 1, J4 = 0.5. Numba Metropolis with symmetric proposals normalise(S + δg), δ tuned in burn-in only. Scan: L = 6, 8, 10, 12 × 9 temperatures × 40,000 sweeps. Reference: L = 8, T = 1.5, 400,000 sweeps. Dataset: 15,000 configurations from 20 independent chains, spaced 42 sweeps (≈ 2τ). Full run: 83 s. Source: `results/b1_heisenberg_full.json` (`python scripts/b1_heisenberg_mc.py`).

### Key findings
1. **Tests pass at float precision.** The energy is invariant under random rotations and reflections (1e-12), and the local energy change agrees with full recomputation. The sampler reproduces the exact mean energy of a 1D chain with J1 and K terms, where the bond distribution is known exactly, for three parameter sets including an antiferromagnet (`tests/test_heisenberg.py`).
2. **Mermin–Wagner is visible.** ⟨|m|⟩ decreases with L at every temperature, e.g. at T = 1.5: 0.720 / 0.655 / 0.605 / 0.575 for L = 6 / 8 / 10 / 12. A finite lattice looks magnetised, but there is no long-range order in the limit L → ∞, as the theorem requires for a 2D model with a continuous symmetry.
3. **Reference point for B2/B3** (L = 8, T = 1.5): e = −2.9151 ± 0.0033, τ_int(E) = 20.5 sweeps, acceptance 0.37, 24 µs per sweep.

*Caveat:* for T ≥ 2.0 the tuned step reaches its cap (δ = 4, nearly a random new direction), and acceptance rises to 0.50–0.70, above the 30–50% target. A larger step can't lower it further. This does not affect correctness.

![B1](figures/b1_heisenberg_observables.png)

## Module B2: effective models (linear vs plain Transformer vs equivariant Transformer)

**Setup.** Training pool 12,000, validation 1,000, test 2,000 configurations (L = 8, T = 1.5). The energy per spin has standard deviation 0.33. 3,000 Adam steps, batch 64, best-validation checkpoint. Learning rates were chosen on validation data: plain 1e-3 (it plateaus at the same error for 3e-4–3e-3, width 32–64, 2–4 layers), equivariant 1e-2. Source: `results/b2_effective_models_full.json` (`python scripts/b2_effective_models.py`; about 1.5 h of CPU in total).

### Key findings
1. **The equivariant Transformer is the most accurate, with few parameters.**

   | Model | Parameters | Test RMSE / spin | After random rotation |
   |---|---|---|---|
   | linear (5 distance shells) | 6 | 0.0485 | 0.0485 |
   | plain Transformer | 20,419 | 0.164 | 0.165 |
   | plain + rotation augmentation | 20,419 | 0.162 | 0.163 |
   | **equivariant Transformer** (3 layers) | 1,122 | **0.0213** | **0.0213** |

   The equivariant model more than halves the linear model's error. The plain Transformer is 3× *worse* than the 6-parameter linear model, despite tuning.
2. **The rotation test.** Under a random global rotation (exact change: 0), the linear and equivariant predictions change by at most 7e-7 per spin, and 60–65% of them by exactly 0 (float32 rounding). The plain Transformer's predictions change by a median of 0.032 per spin (max 0.22). Rotation augmentation reduces this only to 0.020 (max 0.11) and doesn't improve accuracy.
3. **Data efficiency.** With 100 training configurations, the equivariant model (0.035) already beats the linear model trained on 12,000 (0.049). The plain Transformer needs all 12,000 to reach 0.166. Equivariant error saturates at ≈ 0.0227 from 3,000 configurations on (2 seeds per point).
4. **Depth helps once, then saturates.** Test RMSE: 0 layers (linear) 0.0485 → 1 layer 0.0227 → 2–6 layers 0.0221–0.0231. Two separately seeded 3-layer models gave 0.0213 and 0.0225, so the spread across depths 1–6 is within seed noise.

| | |
|---|---|
| ![](figures/b2_rotation_test.png) | ![](figures/b2_data_efficiency_and_depth.png) |

### Limitations
* One (L, T) point for training and testing. The equivariant model works on any lattice size by construction, but its accuracy elsewhere was not tested.
* The plain Transformer's failure may partly reflect its small data/parameter ratio. The point stands that, at equal data, the symmetry-respecting models are far better.
* Two seeds for data efficiency, one per depth; differences below ~0.001 are not meaningful.
* During the run the session crashed after the 4-layer model. The script was made resumable (each trained model is cached with its info), and the run continued from the saved checkpoints. All recovered test errors reproduce the logged values exactly.

## Module B3: Self-Learning Monte Carlo

**Setup.** SLMC at L = 8, T = 1.5 with the B2 models. Each step makes n_local cheap single-spin Metropolis updates under H_eff, then one accept/reject with the exact energy, A = min(1, exp(−β[ΔE − ΔE_eff])). There are 32 independent chains started from equilibrated test configurations: 400 steps (20 burn-in) for the main comparison, 120 per depth for the depth scan, and 150 for the proposal-length check. τ_int of the energy is pooled over chains and trusted only if one chain covers Sokal's window (n ≥ 5τ) and the pooled data are long (32 n ≥ 50τ); otherwise it is reported as a bound. Cost is counted in exact-energy evaluations: SLMC needs 1 per step, while plain Metropolis needs 1 per single-spin update (N per sweep). That is the regime where the exact energy is expensive. Source: `results/b3_slmc_full.json` (`python scripts/b3_slmc.py`; 45 min).

### Key findings
1. **SLMC is exact with every model.** Energies agree with the 400k-sweep Metropolis reference (−2.9151 ± 0.0033): linear −2.915 ± 0.025, equivariant −2.922 ± 0.022 (4-sweep proposals: −2.909 ± 0.022). G(r) agrees at every distance within errors.
2. **Acceptance follows accuracy, except for the plain Transformer.**

   | Effective model | Test RMSE / spin | SLMC acceptance (1 sweep per step) |
   |---|---|---|
   | linear | 0.049 | 0.42 |
   | plain Transformer | 0.164 | **0.001**: in effect, the chain never moves |
   | equivariant Transformer | 0.021 | **0.65** |

   The plain Transformer's ~13 accepted moves in 12,800 proposals make its τ unmeasurable, so it is reported only as a bound. Its symmetry-breaking errors (B2) are fatal inside an exact sampler.
3. **The gain shows up when proposals get longer.** With 4 sweeps of cheap updates per step, the linear model's acceptance halves (0.21) and τ does not improve. The equivariant model keeps 0.52 acceptance, and τ drops from 31 to 10 steps. Cost per independent sample in exact energies: plain Metropolis 2,625; linear 71 (≥ 64 with 4-sweep proposals); **equivariant 20, i.e. ~130× fewer than Metropolis (τ is uncertain by 10–20%) and ~3× fewer than the best linear setting.**
4. **Acceptance vs depth saturates after one layer.** 0 layers (linear) 0.42 → 1 layer 0.67 → 2–6 layers 0.65–0.67 (binomial errors ±0.008). Nagai & Tomiya report acceptance rising steadily with depth for their spin-fermion model. **We do not reproduce that trend here.** A plausible reason is that our target's non-linear terms are short-range (biquadratic and 4-spin plaquette), so one attention layer over a 5×5 window already captures most of what can be learned. Accuracy (B2) saturates in the same way.
5. **In wall-clock time, plain Metropolis wins in this model.** Our exact energy is cheap (24 µs per full sweep in Numba), while a Transformer pass is not. Wall-clock time per independent sample: Metropolis 1.0 ms; SLMC linear 0.19 s; SLMC equivariant (4 sweeps per step) 3.2 s per chain. The exact-evaluation counts above are what matter when each exact energy costs, e.g., a fermion diagonalisation.

![B3](figures/b3_slmc.png)

### Limitations
* Short chains: 380 measured steps × 32 chains, so τ estimates carry ~10–20% uncertainty. The linear 4-sweep τ is only a bound.
* The Metropolis cost assumes one exact evaluation per single-spin update. With a cheap local ΔE (as here) Metropolis needs no full evaluations, which is why it wins in wall-clock time.
* One (L, T); no retraining inside the SLMC loop; the depth trend is measured at a single proposal length.
