# A2: Learning the phase transition with a CNN (plain-English notes)

*Goal:* replicate the idea of Carrasquilla & Melko (Nature Physics 2017). A neural network trained only on configurations that are *obviously* ordered or *obviously* disordered can locate the phase transition in between. Then use it to study one question that matters for the rest of the project: **how should a model respect a symmetry of the physics?**

---

## 1. The task

* **Data:** the A1 snapshots: L×L arrays of ±1, 2,000 per temperature (full mode), each tagged with the temperature it came from.
* **Labels:** "ordered" (1) if T ≤ 2.0, "disordered" (0) if T ≥ 2.6. Temperatures in between (2.05 … 2.5) are **never labelled and never trained on**. 20% of the configurations at *every* temperature are held out.
* **Test:** for each temperature, average the network's P(ordered) over held-out configurations. The temperature where this curve crosses 0.5 is the network's estimate of the transition, which we compare with the exact T_c = 2.269.

This is binary image classification, just like cats vs dogs. The scientific twist is that we only label the easy cases and ask the model to *interpolate* into the hard region.

## 2. The network, and the symmetries it respects

```
spins (L×L) → conv 3×3 (16 ch, circular padding) → ReLU → conv 3×3 (32 ch, circular) → ReLU
            → global average pool → MLP (32 → 32 → 1) → logit of P(ordered)
```
5,889 parameters, so it is deliberately small.

A **symmetry** is a transformation of the input that should not change the answer. The Ising model has two important ones.

**Translation (shifting the lattice).** On a torus, shifting every spin by one site changes nothing physical. *Circular padding* makes each convolution treat the lattice as a torus, so a shifted input gives exactly shifted feature maps. This property is called **equivariance**: the output transforms *along with* the input. *Global average pooling* then averages over all positions, so the final output doesn't change at all. That property is called **invariance**: the output ignores the transformation. Both are checked in `tests/test_cnn_classifier.py` to 1e-5. Bonus: the same network works for any L.

**Z₂ spin flip (s → −s).** Flipping every spin leaves the energy unchanged, so it can't change the phase. (Z₂ is the name of the two-element group {do nothing, flip all}.) A generic CNN does **not** know this: −s is just a different image. We compare three treatments:

| Variant | How | Guarantee |
|---|---|---|
| plain | nothing | none; it may learn the symmetry if the data happen to show both signs |
| augmented | each training batch, flip a random half of the configurations | approximate, learned from data |
| invariant | f(s) = ½ [g(s) + g(−s)] | **exact**, for every possible weight setting |

*Why the invariant model is exact:* f(−s) = ½[g(−s) + g(s)] = f(s). This is one line of algebra, independent of what g is. This trick is called **group averaging** (or symmetrisation): average a function over every element of the symmetry group. It is the simplest example of the "symmetry by construction" idea that Module B pushes further. There, the group is all 3D rotations (infinitely many), so averaging is impossible and we design *equivariant layers* instead.

## 3. The honest baseline

The order parameter |m| (absolute magnetisation) already separates the phases. So the crucial control is a **2-parameter logistic regression on |m|**: P(ordered) = sigmoid(a·|m| + b). If the CNN's answer matches this, the CNN has essentially learned |m|. That is still useful to know (the network *discovered* the order parameter without being told), but it isn't "AI finding new physics".

## 4. Why the 0.5 crossing isn't automatically T_c (the robustness check)

On a *finite* lattice, configurations change smoothly from ordered to disordered over a temperature window of width ~1/L around T_c. Within that window, the 0.5 point of any classifier depends on how the classifier was trained. In particular, it depends on *where the labelled regions are*: train on {T ≤ 2.0} vs {T ≥ 2.6}, and the decision boundary tends to settle near the middle of the gap, 2.3.

So I retrained with four different label windows (midpoints 2.125, 2.25, 2.30, 2.425) and measured the **slope** of "estimated T_c" against "window midpoint":
* slope ≈ 1: the estimate just reflects my labelling choice (bad);
* slope ≈ 0: the estimate is set by the data (good).

As L → ∞ the transition becomes sharp, every reasonable window should give the same answer, and the slope should fall towards 0. This experiment tests that.

## 5. Results (full run: L = 8, 16, 32; 3 seeds; 2,000 configs per T; 14 min on CPU)

**(a) Where P(ordered) crosses 0.5** (mean ± std over 3 training seeds; exact T_c = 2.2692):

| L | Z2-invariant CNN | logistic on \|m\| | CNN test acc. | \|m\| test acc. |
|---|---|---|---|---|
| 8 | 2.294 ± 0.014 | 2.302 ± 0.019 | 96.0% | 95.5% |
| 16 | 2.279 ± 0.007 | 2.303 ± 0.012 | 99.8% | 99.6% |
| 32 | 2.293 ± 0.004 | 2.309 ± 0.004 | 100.0% | 100.0% |

The CNN lands 0.01–0.025 above T_c, and it does **not** move steadily closer to T_c as L grows. It beats the |m| baseline only slightly: its crossing is 0.008–0.024 lower at every L, and its accuracy is ≤ 0.5 points higher. **Honest reading:** the CNN has essentially rediscovered the order parameter.

**(b) How much the answer depends on my labelling** (one seed per window):

| L | slope of T_cross vs window midpoint | spread of T_cross over the 4 windows |
|---|---|---|
| 8 | 1.13 | 0.33 |
| 16 | 0.78 | 0.25 |
| 32 | 0.34 | 0.11 |

At L = 8 the "estimated T_c" simply follows where I put the labels. At L = 32 it depends on them three times less. This is the expected trend: the transition region narrows like 1/L, so for larger lattices the data, not my choice of labels, increasingly decide the answer. **Consequence:** the ±0.004 seed-to-seed error at L = 32 badly underestimates the true uncertainty. The systematic error from the labelling choice is about 0.1. I'd quote the CNN's T_c as "≈ 2.29, consistent with T_c to within the labelling systematics", not as a precision measurement.

**(c) Symmetry treatments, L = 16** (normal training data, both signs of m present):

| variant | test acc. | Z2 violation mean \|P(s) − P(−s)\| | training time |
|---|---|---|---|
| plain | 99.8% | 0.066 ± 0.046 | 9 s |
| augmented | 99.7% | 0.022 ± 0.017 | 10 s |
| invariant | 99.8% | **0 (exactly)** | 18 s |

With symmetric data, all three classify equally well. The plain network violates the symmetry noticeably on individual configurations, augmentation reduces this by 3×, and the invariant model removes it exactly. The cost is 2× compute, because each prediction runs the network on s and on −s.

**(d) Stress test, trained on m > 0 only:**

| variant | m > 0 (as trained) | m < 0 (never seen) |
|---|---|---|
| plain | 99.8% | **47.6%** (worse than a coin flip) |
| augmented | 99.7% | 99.7% |
| invariant | 99.7% | 99.7% |

When the data don't show the symmetry, the plain CNN learns "ordered = mostly *up* spins" and fails completely on mostly-down configurations, even though they are physically identical. Building the symmetry into the model (or into training) makes it generalise to data it never saw.

**A mistake I fixed along the way:** my first version of this test flipped the *whole* test set. But the test set already contained both signs of m, so "flipped" was not actually unseen, and the effect was hidden (plain: 70% vs 75%). The fix was to test on m > 0 configurations versus the same configurations flipped to m < 0.

**Take-home for Module B:** Z2 has two elements, so averaging over the group is trivial. For 3D spin rotations there are infinitely many group elements, so we cannot average over them. Instead we must design layers that are equivariant by construction. That is what the equivariant Transformer does.

## 6. Things I'd be asked
* *"Isn't the network just learning the magnetisation?"* Mostly, yes, and the |m| baseline shows it quantitatively. That is the honest answer. The interesting part is that it was never told |m| exists.
* *"Why does the plain CNN respect the symmetry in the normal experiment?"* Because Wolff sampling produces both signs of m equally often, so the data already "teach" the symmetry. The stress test removes that crutch.
* *"Why not always augment?"* Augmentation only makes the symmetry approximate, and it costs training time. An invariant architecture gives it exactly and for free at test time. For continuous symmetries (Module B: all rotations), you cannot even list all the transformations, so architecture is the only exact option.
