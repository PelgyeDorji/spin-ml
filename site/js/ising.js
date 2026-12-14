// 2D Ising model Monte Carlo in the browser: the same algorithms as src/spinml/ising/mc.py.
// H = -sum_<ij> s_i s_j (J = 1), periodic L x L lattice. Validated by site/tests/validate.mjs
// against exact enumeration (L = 4) and Kaufman's exact finite-lattice energy (L = 8).

/** Small, fast, seedable PRNG (mulberry32). Returns floats in [0, 1). */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const T_C = 2 / Math.log(1 + Math.SQRT2);

export class Ising {
  constructor(L, rng = Math.random) {
    this.L = L;
    this.N = L * L;
    this.s = new Int8Array(this.N);
    this.stack = new Int32Array(this.N);
    this.rng = rng;
    // neighbour tables: right, left, down, up
    this.nb = new Int32Array(4 * this.N);
    for (let i = 0; i < L; i++) {
      for (let j = 0; j < L; j++) {
        const k = i * L + j;
        this.nb[4 * k] = i * L + ((j + 1) % L);
        this.nb[4 * k + 1] = i * L + ((j + L - 1) % L);
        this.nb[4 * k + 2] = ((i + 1) % L) * L + j;
        this.nb[4 * k + 3] = ((i + L - 1) % L) * L + j;
      }
    }
    this.nClusters = 1;
    this.setTemperature(T_C);
    this.randomize();
  }

  setTemperature(T) {
    this.T = T;
    const b = 1 / T;
    this.w4 = Math.exp(-4 * b);
    this.w8 = Math.exp(-8 * b);
    this.pAdd = 1 - Math.exp(-2 * b);
  }

  randomize() {
    for (let k = 0; k < this.N; k++) this.s[k] = this.rng() < 0.5 ? 1 : -1;
  }

  order(sign = 1) {
    this.s.fill(sign);
  }

  flipAll() {
    for (let k = 0; k < this.N; k++) this.s[k] = -this.s[k];
  }

  /** One sweep = N random single-spin Metropolis attempts. Returns acceptance fraction. */
  metropolisSweep() {
    const { s, nb, N, rng } = this;
    let acc = 0;
    for (let n = 0; n < N; n++) {
      const k = (rng() * N) | 0;
      const h = s[nb[4 * k]] + s[nb[4 * k + 1]] + s[nb[4 * k + 2]] + s[nb[4 * k + 3]];
      const dE = 2 * s[k] * h;
      if (dE <= 0 || (dE === 4 ? rng() < this.w4 : rng() < this.w8)) {
        s[k] = -s[k];
        acc++;
      }
    }
    return acc / N;
  }

  /** Grow and flip one Wolff cluster. Returns its size. */
  wolffCluster() {
    const { s, nb, stack, N, rng, pAdd } = this;
    const seed = (rng() * N) | 0;
    const s0 = s[seed];
    s[seed] = -s0;
    stack[0] = seed;
    let top = 1;
    let size = 1;
    while (top > 0) {
      const k = stack[--top];
      for (let d = 0; d < 4; d++) {
        const q = nb[4 * k + d];
        if (s[q] === s0 && rng() < pAdd) {
          s[q] = -s0;
          stack[top++] = q;
          size++;
        }
      }
    }
    return size;
  }

  /**
   * Choose a FIXED number of clusters per Wolff sweep (~N spins flipped on average), from a
   * short calibration run. Flipping "until N spins have flipped" would bias measurements
   * (see docs/notes/A1_ising_monte_carlo.md, section 5), so the count is frozen afterwards.
   */
  calibrateWolff(nTrial = 200) {
    let total = 0;
    for (let c = 0; c < nTrial; c++) total += this.wolffCluster();
    this.nClusters = Math.max(1, Math.round(this.N / (total / nTrial)));
    this.lastMeanCluster = total / nTrial;
    return this.nClusters;
  }

  wolffSweep() {
    let flipped = 0;
    for (let c = 0; c < this.nClusters; c++) flipped += this.wolffCluster();
    return flipped;
  }

  energy() {
    const { s, nb, N } = this;
    let e = 0;
    for (let k = 0; k < N; k++) e -= s[k] * (s[nb[4 * k]] + s[nb[4 * k + 2]]);
    return e;
  }

  magnetization() {
    let m = 0;
    for (let k = 0; k < this.N; k++) m += this.s[k];
    return m;
  }
}
