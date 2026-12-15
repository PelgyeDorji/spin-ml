# Module B: 3D spins, rotation symmetry, equivariant Transformers and SLMC (plain-English notes)

*Goal:* the Nagai-lab question in miniature. Can a neural network that **respects a continuous symmetry by construction** learn an energy function well enough to **speed up an exact Monte Carlo simulation**, and does it beat a network that has to learn the symmetry from data?

Numbers are in `RESULTS.md` (Module B section) and `results/b*_full.json`. This note explains *what* and *why*.

---

## 1. The physical model (B1)

Each lattice site holds a **unit 3D vector** S_i (an arrow of length 1 that can point anywhere on a sphere). This is the classical "O(3)" or "Heisenberg" spin. Our Hamiltonian on an L×L periodic square lattice is

```
H = − J1 Σ_<ij>  S_i·S_j        nearest neighbours (4 per site)
    − J2 Σ_<<ij>> S_i·S_j       diagonal (next-nearest) neighbours
    − K  Σ_<ij> (S_i·S_j)²      "biquadratic" term: favours parallel OR antiparallel
    − J4 Σ_plaquettes [(S1·S2)(S3·S4) + (S1·S4)(S2·S3) − (S1·S3)(S2·S4)]   4-spin ring exchange
```

with J1 = 1, J2 = 0.3, K = 1, J4 = 0.5 (`configs/b_heisenberg.yaml`).

**Why this particular model?** Its effective-model problem has a known shape. The two-spin terms (J1, J2) are exactly what a "linear" effective model can represent. The K and J4 terms are **not**: they contain products of two dot products. So a linear model must be imperfect, and there is room for a better model to help. That is the situation in Nagai & Tomiya's paper, where the true Hamiltonian contains fermions and a linear spin model is only an approximation.

**The symmetry.** Every term is built from dot products S_i·S_j. A dot product doesn't change if you rotate both vectors by the same rotation R (or reflect them). So rotating *every* spin by the same R leaves the energy unchanged: E(RS) = E(S). This is a **continuous** symmetry with infinitely many elements, unlike the two-element Z₂ of the Ising model. The group of all rotations and reflections in 3D is called O(3).

**Mermin–Wagner theorem (1966).** In 2D, a model with a continuous symmetry and short-range interactions **cannot** have long-range order at any T > 0. The reason in one sentence: twisting the spins slowly over a long distance costs almost no energy, so at any non-zero temperature such long-wavelength "spin waves" are always excited, and they destroy order at large distances. Consequence for us: there is no sharp phase transition like the Ising T_c. The magnetisation |m| of a finite lattice is non-zero but **shrinks as L grows** at every temperature. Our B1 scan shows exactly this (`figures/b1_heisenberg_observables.png`). It is a physics check that the simulator behaves as theory demands. (The correlation length can still be very long at low T, so small lattices look nearly ordered.)

### The Metropolis sampler and its tests

One update: pick a site, propose S' = normalise(S + δ·g) with g a 3D Gaussian, accept with probability min(1, e^{−βΔE}). The proposal is **symmetric**: the probability of proposing S' from S equals that of proposing S from S'. That symmetry is what makes the plain Metropolis rule correct. δ is tuned during burn-in only, to give ~40% acceptance, and then frozen, because changing it during measurement would break detailed balance (the same lesson as the A1 Wolff bug).

Tests in `tests/test_heisenberg.py`:
* **Rotation invariance:** energy unchanged under random rotations and reflections, to 1e-12.
* **Local ΔE = full recomputation:** the fast local formula for one spin's energy change (4 bonds, 4 diagonals, 4 plaquettes) agrees with recomputing the whole lattice. This catches missing or double-counted terms.
* **Detailed balance, checked against an exact answer:** on a 1D ring with only J1 and K, every bond is independent, and the distribution of x = S_i·S_{i+1} is ∝ exp(β(J1·x + K·x²)) on [−1, 1]. This can be integrated numerically, so the sampler's mean energy is compared with an exact number, for three parameter sets (including antiferromagnetic J1 < 0).

## 2. Three effective models (B2)

An **effective model** E_eff(S) is a cheap function trained to imitate the true energy E(S). We train on 12,000 equilibrium configurations at L = 8, T = 1.5 from B1 (independent chains, spaced 2τ apart), validate on 1,000, test on 2,000.

### (a) Linear model (6 parameters)
E_eff = e0·N − Σ_r J(r) Σ_i S_i·S_{i+r}, over 5 distance shells r = 1, √2, 2, √5, √8. It is fitted exactly by least squares. It is invariant by construction (only dot products), but it cannot represent the K or J4 terms. This is the classic SLMC model of Liu et al. (2017).

### (b) Plain Transformer (≈20k parameters)
Each site becomes a token: its raw (x, y, z) components, linearly embedded, plus a learned position embedding. A standard Transformer encoder (2 layers, 4 heads, d = 32) processes all 64 tokens, and a per-site MLP read-out is summed into the energy. It is **not** rotation-invariant: the raw x, y, z components change under a rotation, so the network has to learn the symmetry from data. We also train a version with **rotation augmentation** (a random global rotation per training configuration each step), the continuous analogue of the A2 flip augmentation.

*Fairness check:* I tuned this baseline on the validation set (learning rate 3e-4 to 3e-3, width 32 to 64, 2 or 4 layers). Every setting plateaued at the same error, so its poor result is not a tuning accident.

### (c) Equivariant Transformer (≈1k parameters)
For each site i, attend to the 24 sites j in a 5×5 window around it:

```
d_ij    = S_i · S_j                                   a number that ignores rotations
score   = MLP( d_ij, d_ij², embedding(r_ij) )          r_ij = the lattice offset from i to j
a_ij    = softmax over j of score                     (4 heads)
h_i     = Σ_heads Σ_j  a_ij · w(r_ij) · S_j           a weighted sum of neighbour VECTORS
S_i    ← normalise(S_i + h_i)                         an "effective spin"
```

After the last layer, the linear model's read-out is applied to the *effective spins* instead of the raw ones. With 0 layers this **is** the linear model, so the linear model is a special case. The read-out is initialised at the linear fit, so training starts from the baseline and can only improve on it.

**Why it is exactly invariant (the proof is three lines):** rotate every spin, S_j → R S_j.
1. Every d_ij = S_i·S_j is unchanged (rotations preserve dot products), so every score, every attention weight a_ij and every w(r) is unchanged.
2. h_i = Σ (same numbers) × R S_j = R h_i. The update S_i + h_i becomes R(S_i + h_i), and normalising keeps the R because rotations don't change lengths. So each effective spin rotates *with* the input: this is **equivariance**.
3. The read-out uses only dot products of effective spins: (R a)·(R b) = a·b. So the energy is unchanged: **invariance**.

Nothing in this argument depends on the weights, so it holds before, during and after training, and for reflections too (any orthogonal R). It also holds for translations (all weights depend only on offsets), and the same network runs on any lattice size. `tests/test_effective_models.py` checks all of this numerically.

**Attention, in plain words.** "Attention" here means each spin decides *how much to listen to each neighbour*, based on how aligned they are (d_ij) and where the neighbour sits (r_ij). Then it nudges itself towards a weighted average of the neighbours. Two spins that are nearly parallel vs nearly antiparallel can get very different weights, which is the kind of non-linear information the K and J4 terms need and the linear model cannot express.

### The rotation test (the key figure)
Take each test configuration, apply a random global rotation, and compare the predicted energies. Exact physics says the difference must be 0. Equivariant and linear models give ≈1e-7 (float32 rounding). The plain Transformer gives differences of order 0.03 per spin, comparable to its whole error budget. Augmentation shrinks this, but does not remove it.

## 3. Self-Learning Monte Carlo (B3)

**The problem SLMC solves.** In real research, computing E(S) exactly can be very expensive (in Nagai & Tomiya's model it requires diagonalising a fermion matrix). Plain Metropolis needs one exact energy *per single-spin update*, so N per sweep.

**The SLMC recipe** (Liu, Qi, Meng & Fu 2017):
1. From the current configuration S, run n_local cheap Metropolis updates using E_eff only. This gives a proposal S'.
2. Compute the exact energy **once** and accept S' with

   A = min(1, exp(−β[(E(S') − E(S)) − (E_eff(S') − E_eff(S))]))

**Why the samples are still exact (detailed balance).** Step 1 is itself a Markov chain that is reversible with respect to exp(−βE_eff). A fixed number of updates of a reversible chain is still reversible. Reversibility means the probability ratio of proposing S → S' vs S' → S is exactly exp(−β[E_eff(S') − E_eff(S)]). Put that ratio into the general Metropolis–Hastings rule, min(1, p(S')T(S'→S) / p(S)T(S→S')) with p ∝ e^{−βE}, and the formula above falls out. Consequences:
* If E_eff = E + constant (a perfect model), A = 1: every proposal is accepted.
* If E_eff is poor, A is small, but the **samples stay exactly correct**. A bad model costs time, never correctness.

We test this with a deliberately **wrong** effective model (`tests/test_slmc.py`): a linear model with the wrong coupling still reproduces the exact 1D-ring energy. In B3 we also check that SLMC energies and G(r) agree with the long plain-Metropolis reference run.

**What we measure.**
* *Acceptance rate:* how often step 2 accepts.
* *τ_int of the energy, in SLMC steps:* how many steps until the chain "forgets" where it was. It is estimated by pooling the autocorrelation function over 32 independent chains (`integrated_autocorr_time_chains`, tested on an AR(1) process with known τ).
* *Cost per independent sample in exact-energy evaluations:* SLMC costs 2τ_SLMC × 1. Metropolis costs 2τ_Metro × N. Their ratio is the **speedup in the expensive-Hamiltonian regime**.
* *Honest wall-clock:* in OUR model the exact energy is cheap (≈24 µs for a full Metropolis sweep in Numba), while a Transformer forward pass is not. So in wall-clock time SLMC is **slower** here. The speedup number only means something when exact evaluations dominate the cost, as in the fermion problems SLMC was invented for. We report both.

**Acceptance vs depth.** Nagai & Tomiya report that acceptance increases steadily with the number of attention layers, which they compare to the scaling laws of large language models. We repeat this measurement for 0 (linear) to 6 layers on our model.

## 4. A frozen chain is not a correctness check

If an effective model is bad enough, every proposal is rejected and the chain never moves. Its "average energy" is then just the average of its starting configurations. Those came from correct MC, so the average looks right, but it tests nothing. `scripts/b3_slmc.py` flags such chains (`frozen: true`, τ = ∞, speedup 0) and leaves them out of the correctness plot.

## 5. Glossary

* **Equivariant:** the output transforms in the same way as the input (rotate in, rotated out).
* **Invariant:** the output does not change at all.
* **Effective model / surrogate:** a cheap approximation of an expensive function.
* **τ_int (integrated autocorrelation time):** roughly, the number of steps between effectively independent samples.
* **Detailed balance:** p(S)·P(S→S') = p(S')·P(S'→S). It guarantees that the chain samples p.
* **Mermin–Wagner:** no spontaneous breaking of a continuous symmetry in 2D at T > 0 with short-range interactions.

## 6. Simplifications compared with Nagai & Tomiya (2024)

1. **The exact Hamiltonian is classical** (spins only, with a 4-spin term), not a spin-fermion double-exchange model. Our "expensive" energy is cheap, so wall-clock speedups don't carry over. Only the exact-evaluation counts do.
2. **One temperature and one size for training (L = 8, T = 1.5).** In SLMC practice, the model is retrained or checked at each (L, T) of interest.
3. **Local attention window (5×5)**, a fixed choice. Their attention and read-out details differ (e.g. how the effective spins enter the effective Hamiltonian).
4. **Training by supervised regression on MC samples**, not by SLMC-in-the-loop retraining.
5. **Small models and short runs** (≈1k parameters; hundreds of SLMC steps × 32 chains), to fit a laptop CPU.

## 7. What we found

* **B1:** all symmetry and detailed-balance tests pass; |m| shrinks with L at every temperature (Mermin–Wagner).
* **B2:** the equivariant Transformer (1,122 parameters) has test error 0.021 per spin, vs 0.049 for the linear model and 0.164 for a tuned 20k-parameter plain Transformer. Its predictions don't change under rotation (≤ 7e-7, float rounding), while the plain model's change by ~0.03 per spin. Trained on only 100 configurations, it already beats the linear model trained on 12,000.
* **B3:** SLMC reproduces the Metropolis energy and G(r) with every working model. Acceptance: linear 0.42, equivariant 0.65, plain Transformer 0.001 (it never really moves). The equivariant model keeps its acceptance with longer proposals, so it needs 20 exact energies per independent sample: ~130× fewer than Metropolis, ~3× fewer than linear.
* **Two results that differ from what one might expect.** (i) Acceptance does *not* keep rising with depth here: it jumps from 0.42 to 0.67 with one layer and then stays flat. That is unlike Nagai & Tomiya's scaling, plausibly because our non-linear terms are short-range. (ii) In wall-clock time plain Metropolis is far faster, because our exact energy is cheap. Both are reported, not hidden.

**Why τ barely improved with 1-sweep proposals.** One SLMC step = one sweep of cheap updates. Even if every proposal were accepted, the chain could not decorrelate faster than the cheap dynamics themselves (τ ≈ 20 sweeps). Better acceptance pays off only when proposals are long, which is what the 4-sweep check shows.

## 8. Three questions a professor might ask

1. *"Your acceptance saturates after one layer, but Nagai & Tomiya see steady growth. Why?"* Our Hamiltonian's non-linear parts are short-range (biquadratic on bonds, 4-spin on plaquettes), and the window covers 5×5, so one layer can already see everything that matters. In a spin-fermion model the effective interaction is long-range and many-body, so more layers can keep adding information. A test: make the target longer-range, or shrink the window, and see whether depth starts to matter.
2. *"Is SLMC useful for your model at all, given the wall-clock numbers?"* Not for this classical model: its exact energy is cheap. The point of the experiment is the exact-evaluation count, which is the cost that matters when the exact energy needs, e.g., an exact diagonalisation per configuration. The next step would be exactly such a Hamiltonian.
3. *"Why does the plain Transformer fail so badly inside SLMC when its error is 'only' 3× the linear one?"* Acceptance depends on the error of the energy *difference* between two configurations, scaled by β and summed over a whole proposal. The plain model's errors are not smooth: they change when spins are merely rotated (B2), so the error in ΔE_eff is large and random, and almost every proposal is rejected.
