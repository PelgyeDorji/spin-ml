# References

Every entry below was checked online on 2026-12-15 against the publisher's DOI record, arXiv, or NASA ADS. **Status:** *verified* means the authors, title, journal, volume, page and year match a primary record. *Partially verified* means part of the citation could not be confirmed, and the note says which part.

## Exact results and Monte Carlo methods (Modules A1, B1)

| # | Citation | Used for | Status |
|---|---|---|---|
| 1 | L. Onsager, "Crystal Statistics. I. A Two-Dimensional Model with an Order-Disorder Transition", *Phys. Rev.* **65**, 117 (1944). doi:10.1103/PhysRev.65.117 | exact T_c, infinite-lattice energy | verified |
| 2 | B. Kaufman, "Crystal Statistics. II. Partition Function Evaluated by Spinor Analysis", *Phys. Rev.* **76**, 1232 (1949). doi:10.1103/PhysRev.76.1232 | exact finite L×L partition function (A1, A3 KL divergences) | verified |
| 3 | P. D. Beale, "Exact Distribution of Energies in the Two-Dimensional Ising Model", *Phys. Rev. Lett.* **76**, 78 (1996). doi:10.1103/PhysRevLett.76.78 | the form of Kaufman's formula we implement | verified |
| 4 | C. N. Yang, "The Spontaneous Magnetization of a Two-Dimensional Ising Model", *Phys. Rev.* **85**, 808 (1952). doi:10.1103/PhysRev.85.808 | exact spontaneous magnetisation | verified |
| 5 | N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller, E. Teller, "Equation of State Calculations by Fast Computing Machines", *J. Chem. Phys.* **21**, 1087 (1953). doi:10.1063/1.1699114 | Metropolis algorithm | verified |
| 6 | U. Wolff, "Collective Monte Carlo Updating for Spin Systems", *Phys. Rev. Lett.* **62**, 361 (1989). doi:10.1103/PhysRevLett.62.361 | Wolff cluster algorithm | verified |
| 7 | K. Binder, "Finite size scaling analysis of Ising model block distribution functions", *Z. Phys. B* **43**, 119 (1981). doi:10.1007/BF01293604 | Binder cumulant | verified |
| 8 | A. D. Sokal, "Monte Carlo Methods in Statistical Mechanics: Foundations and New Algorithms", in *Functional Integration: Basics and Applications* (Cargèse 1996), Springer (1997). | integrated autocorrelation time, automatic windowing | partially verified: the title and the 1997 Springer chapter are confirmed; the book title and editors were not checked against Springer |
| 9 | N. D. Mermin & H. Wagner, "Absence of Ferromagnetism or Antiferromagnetism in One- or Two-Dimensional Isotropic Heisenberg Models", *Phys. Rev. Lett.* **17**, 1133 (1966); erratum *ibid.* 1307. doi:10.1103/PhysRevLett.17.1133 | no long-range order in 2D O(3) model (B1) | verified |

## Machine learning (Modules A2, A3, B2, B3)

| # | Citation | Used for | Status |
|---|---|---|---|
| 10 | J. Carrasquilla & R. G. Melko, "Machine learning phases of matter", *Nature Physics* **13**, 431 (2017). doi:10.1038/nphys4035, arXiv:1605.01735 | A2 phase classifier | verified |
| 11 | A. van den Oord, N. Kalchbrenner, L. Espeholt, O. Vinyals, A. Graves, K. Kavukcuoglu, "Conditional Image Generation with PixelCNN Decoders", *NeurIPS* 29 (2016), arXiv:1606.05328 | gated PixelCNN with vertical/horizontal stacks (A3) | verified |
| 12 | D. Wu, L. Wang, P. Zhang, "Solving Statistical Mechanics Using Variational Autoregressive Networks", *Phys. Rev. Lett.* **122**, 080602 (2019). doi:10.1103/PhysRevLett.122.080602, arXiv:1809.10606 | autoregressive models for Ising, exact likelihood (A3 context) | verified |
| 13 | J. Liu, Y. Qi, Z. Y. Meng, L. Fu, "Self-learning Monte Carlo method", *Phys. Rev. B* **95**, 041101(R) (2017). doi:10.1103/PhysRevB.95.041101, arXiv:1610.03137 | SLMC (B3) | verified |
| 14 | Y. Nagai & A. Tomiya, "Self-learning Monte Carlo with equivariant Transformer", *J. Phys. Soc. Jpn.* **93**, 114007 (2024). doi:10.7566/JPSJ.93.114007, arXiv:2306.11527 | equivariant attention + SLMC (B2, B3) | verified |
| 15 | A. Tomiya & Y. Nagai, "Equivariant Transformer is all you need", *PoS* LATTICE2023, 001 (2024), arXiv:2310.13222 | proceedings version of #14; acceptance scaling with layers | verified |

## How this project relates to #14 and #15

Our Module B follows the *idea* of Nagai & Tomiya: attention scores built only from rotation-invariant quantities, values that are spins, and effective spins fed into a linear effective Hamiltonian, all inside SLMC. It does **not** reproduce their paper. Their exact Hamiltonian is a spin-fermion (double-exchange) model, where each exact energy needs a fermion diagonalisation and SLMC therefore pays off in wall-clock time. Ours is a purely classical spin model with a 4-spin term, chosen so that everything runs on a laptop. See `docs/notes/module_B.md` §6 for the full list of simplifications.
