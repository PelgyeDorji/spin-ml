# A3: A temperature-conditioned generative model of the Ising model (plain-English notes)

*Goal:* train a model that can **produce new Ising configurations at any temperature**, then check it with the same statistical care used for the Monte Carlo itself. The model is a "mock catalogue generator". The questions are the ones an astronomer asks of a mock catalogue: do its histograms, averages and correlations match the simulation, at the temperatures it was trained on **and** at ones it never saw?

Numbers are in `RESULTS.md` (A3 section) and `results/a3_generative_full.json`.

---

## 1. Why an *autoregressive* model

A generative model defines a probability q(s | T) for every configuration s. There are 2²⁵⁶ configurations of a 16×16 lattice, so q can't be stored as a table. An **autoregressive** model writes it as a product of simple conditional probabilities, one spin at a time in reading order:

q(s) = q(s₁) · q(s₂ | s₁) · q(s₃ | s₁, s₂) · … · q(s_N | s₁ … s_{N−1})

Each factor is just a number between 0 and 1 from a neural network (a sigmoid output). This gives two things other generative models (GANs, VAEs, diffusion) don't:

1. **Exact likelihood.** log q(s) is a sum of N terms. That allows *exact* comparisons with the true Boltzmann distribution (§3).
2. **Exact sampling.** Draw spin 1, then spin 2 given spin 1, and so on. Every sample is an independent draw from q, with no Markov chain and no autocorrelation.

The price: sampling is sequential (N network evaluations per lattice), so it is slow for large L.

## 2. The network: a gated PixelCNN

The **PixelCNN** (van den Oord et al., 2016) turns a convolutional network into an autoregressive model by **masking**: the output at site i may only look at sites that come *before* i in reading order. We use the gated version with two stacks:

* a **vertical stack** that sees all rows strictly above the current row;
* a **horizontal stack** that sees the sites to the left in the current row.

Together they cover everything before site i with no "blind spot" (the original single-stack design misses a wedge of the past). `tests/test_generative.py` checks this directly: changing spin j changes the prediction for site i **only if** j comes before i, and every earlier spin does influence it.

**Periodic boundaries.** The lattice is a torus, but an autoregressive order can't wrap around (the first spin can't depend on the last). So the model sees a lattice with zero padding at the edges and must *learn* the wrap-around correlations. This is a real limitation near T_c, where correlations reach across the whole lattice.

**Temperature conditioning.** T enters through two features, (T − T_c) and (1/T − 1/T_c). A small MLP turns them into a bias added to every layer. One network covers all temperatures, so it can be asked about temperatures it never saw.

**Z₂ symmetry.** The physics doesn't change if every spin flips. We use the trick from A2 in probability form:

q_sym(s) = ½ [q(s) + q(−s)]

This is exactly symmetric for any weights. To *sample* q_sym: sample from q, then flip the whole lattice with probability ½. Training uses the symmetrised likelihood, plus random flips of the training data.

## 3. How we validate it (the important part)

The MC reference set used for each check is a set of A1 configurations **never used in training**.

**(a) Distributions of energy and |m|.** Compare the histograms of generated vs MC with the **Wasserstein-1 distance** ("how far you'd have to move probability mass to turn one histogram into the other") and the **Kolmogorov–Smirnov test**. These distances are never exactly 0, even between two MC sets. So we always also compute an **MC-vs-MC noise floor** (two independent MC sets of the same size) and report the ratio W1(gen, MC) / W1(MC, MC). A ratio near 1 means "indistinguishable at this sample size".

**(b) Thermodynamics vs T.** The averages ⟨e⟩, ⟨|m|⟩, specific heat C and susceptibility χ, with bootstrap errors. The energy can also be compared with Kaufman's exact finite-lattice value.

**(c) Correlations.** G(r) = ⟨s_i s_{i+r}⟩ below, near and above T_c. This checks the *spatial structure* that a single number like ⟨e⟩ can't see.

**(d) An exact distance to the truth.** Because q has an exact likelihood, and Kaufman gives the exact log Z of the finite lattice, we can compute the **KL divergence** between the true Boltzmann distribution p and the model q *exactly* (up to MC noise in an average):

KL(p‖q) / N = ⟨−log q(s)⟩_MC / N − S / N,  with the exact entropy S = β⟨E⟩ + ln Z

KL(q‖p) / N = ⟨log q(s) + βE(s)⟩_q / N + ln Z / N

KL is 0 only if q = p. Per spin, it measures "how many nats of information per spin the model gets wrong". The two directions punish different mistakes. KL(p‖q) is large if the model misses configurations the physics produces (mode dropping). KL(q‖p) is large if the model produces configurations the physics wouldn't. Small negative values can appear and are MC noise around 0. The test `tests/test_generative.py` checks the entropy identity against brute-force enumeration of all 2¹⁶ states of a 4×4 lattice.

**(e) Neural Monte Carlo** (the stretch goal). Use q as the proposal in **independence Metropolis–Hastings**: propose a whole new lattice s' ~ q, and accept with probability

min(1, [p(s') q(s)] / [p(s) q(s')])

where p ∝ e^{−βE}, so the unknown Z cancels. This chain samples p **exactly**, whatever q is. The model's errors only lower the acceptance rate. So the acceptance is an honest, practical quality score: it tells you how useful the model is as a sampler. We also check that the energy from this corrected chain matches the exact value.

## 4. Held-out temperatures

Five temperatures are never seen in training: 1.5 (deep in the ordered phase), 2.25, 2.27 and 2.29 (the critical window, the hardest place) and 3.0 (disordered). Interpolating to T = 1.5 or 3.0 between nearby training temperatures is easy. The critical window is not, because the distribution changes fastest there and the correlations are longest.

## 5. Glossary

* **Autoregressive:** a model of a joint distribution as a chain of one-variable conditional distributions.
* **Likelihood / NLL:** q(s) for a given s; NLL = −log q(s). Training minimises the average NLL of the MC data.
* **KL divergence:** a non-negative "distance" between distributions; 0 only if they are equal.
* **Wasserstein-1:** the earth-mover's distance between two 1D histograms.
* **Independence MH:** Metropolis–Hastings where every proposal is drawn fresh from a fixed distribution q.

## 6. What we found (full run, L = 16)

* **Close to the truth, measured exactly.** KL(p‖q) per spin is at most ~0.006, and consistent with 0 up to T = 2.0.
* **Held-out temperatures are as good as training ones**, even in the critical window. Conditioning on T interpolates well.
* **A real, explained flaw: the periodic boundary.** Generated energies are a little too high, increasingly so above T_c, and statistically significant (up to 13σ). `scripts/a3_boundary_diagnostic.py` splits the bonds into "interior" and "across the boundary". Interior bonds match MC; boundary bonds are much too weak. The reason is §2: spin 1 is generated before spin N, so the model can never make them agree on purpose, even though they are neighbours on the torus. The numbers explain the bias almost exactly. *Lesson:* a model can have a tiny KL per spin and still be wrong in a specific, structured way. Checking several statistics, not one, is what catches it. This is the mock-catalogue lesson.
* **Neural MC fixes it.** As the proposal in independence MH, the model gives energies that agree with the exact ones (pull RMS 1.1). Acceptance runs from 98% (cold) down to 29% (just above T_c).

## 7. Three questions a professor might ask

1. *"Your KL is tiny but your energies are 10σ off. Which do you believe?"* Both. KL per spin averages over all 256 spins, and only 1/16 of the bonds are wrong. The energy test is sensitive to exactly those bonds. The diagnostic shows where the error lives.
2. *"How would you fix the boundary problem?"* Options: give the last row explicit access to the first row (a second pass or a "boundary-conditioned" stack); use a model with a different factorisation (e.g. a Transformer over sites with a learned order); or simply use the model as a proposal (neural MC), which removes the bias exactly at the cost of acceptance.
3. *"Why does neural-MC acceptance drop at T_c and stay low above it, when KL is small there?"* Acceptance depends on the whole-lattice log-ratio log q − log p, whose spread grows with N × KL. Near and above T_c, the per-configuration KL is 1–1.5 nats, which is enough to reject most proposals. The boundary error contributes too.
