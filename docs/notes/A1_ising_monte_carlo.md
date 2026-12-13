# A1: Monte Carlo simulation of the 2D Ising model (plain-English notes)

*Goal of this milestone:* build a simulator whose output I can **trust**, because the ML milestones (A2, A3) will be trained and judged on its data. If the simulator is wrong, everything downstream is wrong.

---

## 1. The model in one paragraph

Picture a chessboard of L × L little magnets ("spins"). Each one points up (s = +1) or down (s = −1). Neighbouring spins "like" to agree, and the energy says how unhappy the board is:

  **H = −J Σ⟨ij⟩ sᵢ sⱼ**  (sum over every pair of nearest neighbours, J = 1)

An aligned pair contributes −1 and an anti-aligned pair contributes +1. The edges wrap around (**periodic boundary conditions**), so the board is really a torus and has no special edge spins. A board of N = L² spins has 2N bonds, so the lowest possible energy is −2N, or −2 per spin.

**Temperature** decides how much the system cares about energy. Statistical physics says that in equilibrium, a configuration *s* appears with the **Boltzmann probability**

  **P(s) = exp(−H(s)/T) / Z**,  where Z = Σ over all configurations of exp(−H/T)

(units where the Boltzmann constant k_B = 1). At low T, low-energy (aligned) boards dominate, giving the **ordered/ferromagnetic phase**. At high T, all 2^N boards are nearly equally likely, which looks like random noise: the **disordered/paramagnetic phase**. In between, at the exact **critical temperature T_c = 2/ln(1+√2) ≈ 2.269**, there is a **phase transition**. Onsager solved this model exactly in 1944, which is why it is the perfect test bed. We *know* the right answers.

**Why simulate if it's solved?** For L = 16 there are 2²⁵⁶ ≈ 10⁷⁷ configurations, so we can't sum over them. We also need *samples* of configurations (training data for A2/A3), not just averages. Most physics models, including the Heisenberg model in Module B, have no exact solution, so a validated sampler is the general tool.

## 2. Markov chain Monte Carlo (MCMC)

We can't sample P(s) directly, because Z is unknown. Instead we build a **Markov chain**: a random walk through configurations, where each step depends only on the current configuration. We design the step so the chain's long-run distribution is exactly P(s).

**Detailed balance** is the design rule. For any two configurations a and b:

  **P(a) · W(a→b) = P(b) · W(b→a)**

In words: in equilibrium, the probability flow from a to b equals the flow back. If this holds, and the chain can reach every configuration (**ergodicity**), then P is the stationary distribution of the chain. The nice part is that only the *ratio* P(b)/P(a) = exp(−(H_b − H_a)/T) is ever needed, so Z cancels.

### Metropolis algorithm (1953)
1. Pick a random spin.
2. Compute the energy change ΔE if it flipped. It depends only on its 4 neighbours: ΔE = 2 sᵢ Σ_neighbours sⱼ.
3. If ΔE ≤ 0, flip it. Otherwise flip with probability exp(−ΔE/T).

You can check detailed balance by hand: W(a→b)/W(b→a) = exp(−ΔE/T) = P(b)/P(a). One **sweep** = N attempted flips, so on average each spin gets one chance.

### Wolff cluster algorithm (1989)
Near T_c, the system forms huge aligned domains. Metropolis flips one spin at a time, so it can only nibble at domain edges. To change a domain of size ξ (the **correlation length**) it needs roughly ξ² sweeps. This is **critical slowing down**.

Wolff's idea is to flip a whole domain at once:
1. Pick a random seed spin.
2. Look at its aligned neighbours. Add each one to the cluster with probability **p_add = 1 − exp(−2J/T)**. Repeat from every new member.
3. Flip the whole cluster.

The magic is that this particular p_add makes the move satisfy detailed balance with **no rejection step at all**. The intuition: the bonds at the cluster boundary that were *not* added are exactly what make the forward and backward moves' probabilities differ by the Boltzmann ratio. Near T_c the clusters naturally have the size of the domains, so the algorithm moves exactly the structures that Metropolis struggles with.

## 3. Burn-in and autocorrelation (why samples aren't free)

* **Burn-in (equilibration).** We start from random spins, which is an "infinite-temperature" configuration. The chain needs time to forget this start, so we throw away the first `n_burn` sweeps.
* **Autocorrelation.** Successive configurations are similar, so 10,000 sweeps are *not* 10,000 independent samples. The **autocorrelation function** ρ(t) measures how similar an observable (say energy) is to itself t sweeps later. ρ(0) = 1, and it decays towards 0.
* **Integrated autocorrelation time** τ_int = ½ + Σ_{t≥1} ρ(t). Rule of thumb: a run of n sweeps contains about **n / (2τ_int) independent samples**. The honest error bar of a mean is therefore √(2τ_int) times bigger than the naive std/√n. Summing ρ(t) all the way out is pure noise, so we stop at the first window W ≥ 5·τ_int (Sokal's automatic window). This is checked in `tests/test_stats.py` on a toy process (AR(1)) whose τ_int is known exactly.
* **What we do with it.** A *pilot run* estimates τ_int. We then save one snapshot every **2τ_int sweeps**, so the saved dataset for the ML milestones is effectively independent samples.
* **Non-linear observables** (specific heat, susceptibility, Binder cumulant) are variances or ratios, so their errors come from a **jackknife**: split the chain into 20 long blocks, recompute the quantity 20 times leaving one block out each time, and use the spread.

## 4. What we measure

| Observable | Formula (per spin) | What it tells you |
|---|---|---|
| energy e | ⟨H⟩/N | how aligned the board is on average |
| \|m\| | ⟨\|Σ s\|⟩/N | order parameter: ~1 ordered, ~0 disordered |
| specific heat c | N(⟨e²⟩−⟨e⟩²)/T² | energy fluctuations; peaks at the transition |
| susceptibility χ | N(⟨m²⟩−⟨\|m\|⟩²)/T | magnetisation fluctuations; peaks at the transition |
| Binder cumulant U | 1 − ⟨m⁴⟩/(3⟨m²⟩²) | 2/3 ordered, 0 disordered; L-independent at T_c |
| correlation G(r) | ⟨sᵢ sᵢ₊ᵣ⟩ | how far "influence" reaches |

*Why |m| and not m?* On a finite lattice, the whole board occasionally flips between mostly-up and mostly-down (and Wolff does this on purpose). By symmetry ⟨m⟩ = 0 at every temperature, so we use |m|.

*Why the Binder crossing?* A finite lattice has no sharp transition. Everything is smoothed out over a window that shrinks as L grows (**finite-size effects**). The Binder cumulant at T_c, though, approaches a universal number independent of L. So the curves U(T) for different L all **cross near T_c**. This is a standard, nearly model-independent way to locate a transition from small simulations.

## 5. How we know the simulator is right (the validation)

| Check | Reference | Where |
|---|---|---|
| Local ΔE equals full recomputation, for every site | direct computation | `test_local_energy_change_matches_full_recomputation` |
| Wolff flips one connected, aligned cluster | flood fill | `test_wolff_cluster_is_connected_and_aligned` |
| **Entire energy histogram** of a 4×4 lattice | enumeration of all 65,536 states | `test_energy_histogram_matches_enumeration_L4` |
| Energy and specific heat at L = 8, within 4σ | **Kaufman's exact finite-lattice solution** | `test_energy_and_specific_heat_match_kaufman_L8` |
| The Kaufman code itself | enumeration (L = 2, 3, 4), and Onsager as L→∞ | `tests/test_ising_exact.py` |
| \|m\| → 1 at T = 1, → 0 at T = 3.5 | physics limits | `test_low_and_high_temperature_limits` |
| U(16) > U(8) below T_c, < above | finite-size scaling | `test_binder_cumulant_ordering_around_tc` |
| Same seed gives identical output | reproducibility | `test_run_temperature_is_reproducible` |

**Why compare with the *finite*-L exact result, not Onsager?** Onsager's formula is for an infinite lattice. A 16×16 lattice genuinely has a different energy near T_c, which is a real physical finite-size effect, not an error. If I compared only with Onsager, I couldn't tell a bug from a finite-size effect. Kaufman (1949) solved the finite periodic lattice exactly, so we can demand agreement **within statistical error** at the same L. The bottom-right panel of `figures/a1_observables.png` shows exactly this: (MC − exact)/error, which should scatter like a standard normal (mostly within ±2).

### A bug the tests caught (worth telling in an interview)
My first Wolff implementation defined a "sweep" as *flip clusters until at least N spins have been flipped*. It passed the simple tests, but failed the exact-solution tests badly. At L = 8, T = 2.6 it gave e = −1.231 against the exact −1.119, which is about 100σ off.

**Why it's wrong:** every single cluster flip is a valid move. But *when* I measured depended on the state. Ordered states produce big clusters, so a sweep that reaches an ordered state hits the N-spins threshold sooner and gets measured there more often. Measuring at a state-dependent stopping time does not sample the Boltzmann distribution, so the measurements were biased towards order.

**Fix:** choose a *fixed* number of clusters per sweep during burn-in (≈ N / average cluster size), then never change it. A fixed sequence of valid moves is always valid. I confirmed the diagnosis first: single-cluster steps gave −1.121, matching exact. The general lesson: adapting the algorithm using the current state can silently break detailed balance. Only adapt during burn-in, and then freeze the settings.

### A second look: suspicious specific-heat error bars
In the first full run, the energy agreed beautifully with Kaufman at all 72 (L, T) points (RMS pull ≈ 0.9). The specific heat did not quite: 3 of 72 points were ≥ 3σ away (max 4.3σ at L = 8, T = 2.25), where chance predicts about 0.2. That was too many to ignore.

**Investigation:** I reran three of the bad points with 16 (or 8) independent seeds each.
- *No bias:* the average over replicas matched the exact value within about 1.2σ (L = 8, T = 2.25: 1.1275 ± 0.0019 vs exact 1.1252).
- *Error bars roughly right on average:* replica spread 0.0076 vs typical reported error 0.0065.
- *The outlier's own error bar was unusually small* (0.0043). An error bar is itself a noisy estimate. With 20 jackknife blocks, its relative uncertainty is about 1/√(2·19) ≈ 16%, and occasionally much more.

**Change:** use 50 jackknife blocks (error-of-error about 10%). Each block is still ≥ 200 sweeps, far longer than τ_int, so the blocks stay independent.

**After the change** (same data, new error bars): 2 of 72 points are still just over 3σ (3.3σ and 3.1σ, both L = 8). I did **not** keep tweaking the analysis until they vanished, because that would be tuning the error bars to the answer. The replica test is the real evidence: no bias, and these two runs are about 2.5σ fluctuations relative to the true spread. That is unremarkable among 72 points. The honest remaining caveat is that the jackknife error for c may be about 15% too small at L = 8 near T_c.

Lesson: when checking against exact answers, a "pull" can fail because the *error bar* is wrong, not the value. Independent replicas are the cleanest way to tell which.

## 6. What the figures show

*(Numbers are from the full run: L = 8, 16, 32 and 24 temperatures. See `RESULTS.md` and `results/a1_ising_full.json`.)*

* **`a1_observables.png`.** All six panels behave as theory predicts. Energy follows the exact finite-L curves and approaches Onsager as L grows. |m| drops near T_c, more sharply for larger L. Away from T_c, the curve tends towards Yang's exact (infinite-lattice) result. c and χ peak near T_c, and the peaks grow with L: in an infinite system c diverges logarithmically and χ like a power law. The pull panel shows MC agreeing with the exact energy within statistical error at every temperature.
* **`a1_binder_crossing.png`.** U(T) curves for different L cross close to the exact T_c. The remaining small offset of the crossing points is the expected finite-size correction, which shrinks as the pair of sizes grows.
* **`a1_correlation.png`.** Below T_c, G(r) flattens at m² (long-range order: distant spins agree). Near T_c it decays slowly, like a power law, and is still large at the largest distance. Above T_c it decays fast (exponentially, with a short correlation length). This "long-range correlations near T_c" picture is exactly why generative models (A3) should find T_c hardest.
* **`a1_autocorrelation.png`.** Metropolis' τ_int(|m|) peaks sharply at T_c, and the peak grows with L (critical slowing down, τ ~ L^z with z ≈ 2.17). Wolff's τ stays around one sweep. The bottom row compares the real cost: CPU time per independent sample.

## 7. Design choices I should be able to defend

* **Numba**: the Monte Carlo inner loop is a tight Python loop over spins. Numba compiles it to machine code, which is about 100× faster than plain Python with almost no change to the code.
* **int8 spins, 1-bit storage**: spins are ±1, so datasets are stored with `np.packbits`, 8 spins per byte.
* **Per-(L, T) derived seeds**: each chain gets `seed = hash(base_seed, L, T)`, so any single point can be reproduced on its own, in any order.
* **Random-site Metropolis** (rather than a sequential sweep): random selection satisfies detailed balance exactly for each step, which makes the proof one line.
* **Hot start + Wolff burn-in**: Metropolis from a hot start at low T can get stuck in striped states (two domains spanning the torus) for a very long time. Wolff burn-in avoids this.

## 8. Limitations
* Lattice sizes are small (L ≤ 32), so T_c estimates carry visible finite-size shifts. That is fine for our purpose, which is validated *training data*, not a precision measurement of T_c.
* τ_int estimates are themselves noisy, especially for Metropolis near T_c. The full run uses ≥ 100τ, and the script marks any point where it doesn't.
