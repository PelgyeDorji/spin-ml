# Symmetry-Aware Machine Learning for Lattice Spin Systems

*Pelgye Dorji · research summary · December 2026 · code and data: github.com/PelgyeDorji/spin-ml*

## Abstract

Two small, fully reproducible studies use physics simulations as training data and test whether building a physical symmetry into a model makes it better. **(A)** For the 2D Ising model, a Monte Carlo simulator validated against exact solutions feeds a CNN phase classifier and a temperature-conditioned autoregressive generative model. The generative model is within 0.006 nats per spin of the true Boltzmann distribution, a distance computed exactly via Kaufman's partition function, including at five temperatures never seen in training. Multi-statistic validation exposes a structured flaw: bonds across the periodic boundary are too weak, which biases the energy by up to 13σ. Using the model as a proposal inside Monte Carlo removes the bias. **(B)** For a classical 2D Heisenberg model with biquadratic and four-spin terms, an O(3)-equivariant Transformer (after Nagai & Tomiya, 2024) is compared with a linear model and a plain Transformer, as an energy surrogate and inside Self-Learning Monte Carlo (SLMC). The equivariant model (1,122 parameters) has test error 0.021 per spin, against 0.049 for the linear model and 0.164 for a 20k-parameter plain Transformer. It is invariant to float precision, where the plain model's predictions change by ~0.03 per spin under rotation, and it beats the linear model with 120× less training data. In SLMC all models give exact results; acceptance is 65% (equivariant), 42% (linear) and 0.1% (plain). With 4-sweep proposals the equivariant model needs about 130× fewer exact-energy evaluations per independent sample than Metropolis. Two results differ from the original study: acceptance saturates after one attention layer, and plain Metropolis is faster in wall-clock time because this model's exact energy is cheap.

## Methods

**Simulation and validation (A1, B1).** Numba Metropolis and Wolff samplers for the Ising model, with integrated-autocorrelation-time error analysis (Sokal windowing). They were checked against brute-force enumeration (4×4), Kaufman's exact finite-lattice solution (72 (L, T) points, pull RMS 0.85–0.97), Onsager and Yang. For unit 3D spins: single-spin Metropolis with a symmetric proposal, step size tuned in burn-in only. Tests check O(3) invariance to 1e-12, local ΔE against full recomputation, and detailed balance against an exactly solvable 1D chain. The 2D model behaves as the Mermin–Wagner theorem requires (|m| decreases with L at every T).

**CNN classifier (A2).** A translation-invariant CNN is trained only on T ≤ 2.0 and T ≥ 2.6, with plain, augmented and exactly Z2-invariant variants, f(s) = ½[g(s) + g(−s)], and compared with a |m|-only logistic baseline.

**Generative model (A3).** A gated PixelCNN (265k parameters) conditioned on T, with a Z2-symmetrised likelihood q_sym(s) = ½[q(s) + q(−s)], trained on L = 16 at 19 temperatures, with 5 held out (1.5, 2.25, 2.27, 2.29, 3.0). Validation against unseen MC: Wasserstein-1 and KS on energy and |m| (with an MC-vs-MC noise floor), C and χ, G(r), exact KL(p‖q) and KL(q‖p) per spin from Kaufman's log Z, and independence Metropolis–Hastings with the model as proposal.

**Effective models (B2).** Data: 15,000 equilibrium configurations of an 8×8 lattice at T = 1.5 with J1 = 1, J2 = 0.3, K = 1, J4 = 0.5 (independent chains, spaced 2τ). Models: (i) linear Heisenberg shells, fit by least squares (6 parameters); (ii) a plain Transformer on raw spin components with positional embeddings (20k parameters; learning rate and width tuned on validation data), with and without rotation augmentation; (iii) an equivariant Transformer: attention scores from an MLP of S_i·S_j, (S_i·S_j)² and an offset embedding, softmax over a 5×5 window, values w(r)S_j, update S ← normalise(S + h), and the linear read-out applied to the effective spins (~1k parameters). Its invariance is proved in the notes and tested for proper and improper rotations.

**SLMC (B3).** Proposals are n_local cheap Metropolis updates under H_eff, accepted with A = min(1, exp(−β[ΔE − ΔE_eff])), which satisfies detailed balance for any H_eff (tested with a deliberately wrong model). Measured: acceptance, τ_int of the energy pooled over 32 chains, cost per independent sample in exact-energy evaluations vs plain Metropolis, wall-clock time, acceptance vs number of layers (0–6), and agreement of energy and G(r) with a 400,000-sweep Metropolis reference.

## Results

**A1 (simulator).** Energies agree with Kaufman's exact finite-lattice values at all 72 (L, T) points (pull RMS 0.97 / 0.94 / 0.85 for L = 8 / 16 / 32). Wolff removes critical slowing down.

**A2 (classifier).** P(ordered) crosses 0.5 at 2.293 ± 0.004 for L = 32 (exact 2.2692), but a 2-parameter logistic regression on |m| is within 0.5 accuracy points and 0.02 in T_c. The label-window systematic (~0.1) exceeds the seed error (0.004). Trained only on m > 0, the plain CNN scores 47.6% on flipped configurations; the Z2-invariant CNN scores 99.7%.

**A3 (generative model, L = 16).**

| T | held out? | KL(p‖q)/N | W1(e) / MC noise | NMC acceptance |
|---|---|---|---|---|
| 1.50 | yes | 0.0003 ± 0.0006 | 4.1 | 0.88 |
| 2.25 | yes | 0.0046 ± 0.0016 | 1.8 | 0.49 |
| 2.27 | yes | 0.0024 ± 0.0016 | 2.2 | 0.46 |
| 2.50 | | 0.0058 ± 0.0013 | 4.9 | 0.29 |
| 3.00 | yes | 0.0026 ± 0.0008 | 5.0 | 0.35 |

Energy bias of generated samples: pull RMS 6.6 (max 13), explained by wrap-around bonds (T = 3.0: predicted +0.030 per spin, observed +0.031). With neural MC: pull RMS 1.12.

**B2 + B3 (Heisenberg, L = 8, T = 1.5; energy std 0.33 per spin).**

| Model | Parameters | Test RMSE / spin | Change under rotation | SLMC acceptance (1 sweep) | Exact energies per independent sample |
|---|---|---|---|---|---|
| plain Metropolis | – | – | – | – | 2,625 |
| linear | 6 | 0.0485 | ≤ 7e-7 | 0.42 | 71 (4 sweeps: ≥ 64) |
| plain Transformer | 20,419 | 0.164 | median 0.032 | 0.001 | not measurable (≥ 378) |
| equivariant, 3 layers | 1,122 | **0.0213** | ≤ 7e-7 | **0.65** | 62 (4 sweeps: **20**) |

Acceptance vs depth: 0.42 (0 layers) → 0.67 (1) → 0.65–0.67 (2–6). Wall-clock per independent sample: Metropolis 1.0 ms vs SLMC-equivariant 3.2 s.

## Limitations

* Small systems throughout (Ising L ≤ 32; Heisenberg L ≤ 12; Transformers at L = 8 and one temperature).
* A3: one model and seed. The periodic-boundary flaw is a property of raster-order autoregression, not of training.
* B: the exact Hamiltonian is classical and cheap, so SLMC's advantage appears only when cost is counted in exact-energy evaluations. In wall-clock time, plain Metropolis is faster here. Nagai & Tomiya's setting (a spin-fermion model, where every exact energy needs a diagonalisation) is where the exact-evaluation count is the relevant cost. Our models are smaller and trained by supervised regression rather than SLMC-in-the-loop.

## Future work

* A3: boundary-aware autoregression (condition the last row on the first) or a non-raster order; larger L; quantifying how acceptance in neural MC scales with L.
* B: a Hamiltonian with a genuinely expensive exact energy (e.g. a double-exchange model with exact diagonalisation), so that the wall-clock advantage can be measured; retraining inside the SLMC loop; transfer across L and T; larger lattices where long-range attention may matter.

## References

Onsager, *Phys. Rev.* 65, 117 (1944) · Kaufman, *Phys. Rev.* 76, 1232 (1949) · Yang, *Phys. Rev.* 85, 808 (1952) · Metropolis et al., *J. Chem. Phys.* 21, 1087 (1953) · Mermin & Wagner, *PRL* 17, 1133 (1966) · Wolff, *PRL* 62, 361 (1989) · van den Oord et al., *NeurIPS* 29 (2016) · Carrasquilla & Melko, *Nat. Phys.* 13, 431 (2017) · Liu, Qi, Meng & Fu, *PRB* 95, 041101(R) (2017) · Wu, Wang & Zhang, *PRL* 122, 080602 (2019) · Nagai & Tomiya, *JPSJ* 93, 114007 (2024) · Tomiya & Nagai, *PoS* LATTICE2023, 001 (2024). All verified; see `docs/references.md`.
