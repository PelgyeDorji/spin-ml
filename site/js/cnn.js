// Forward pass of the A2 phase-classifier CNN in plain JavaScript (no ML library).
// Mirrors src/spinml/models/cnn_classifier.py exactly:
//   conv3x3(1->C1, circular pad) -> ReLU -> conv3x3(C1->C2, circular) -> ReLU
//   -> mean over the lattice -> Linear(C2, H) -> ReLU -> Linear(H, 1) -> logit
// For the Z2-invariant model: logit(s) = 1/2 [g(s) + g(-s)].
// PyTorch's Conv2d is a cross-correlation: out[c,i,j] = b[c] + sum w[c,ci,di,dj] x[ci, i+di-1, j+dj-1].

export class BrowserCNN {
  constructor(spec) {
    const w = spec.weights;
    const get = (k) => ({ shape: w[k].shape, data: Float32Array.from(w[k].data) });
    this.c1 = get("features.0.weight");
    this.b1 = get("features.0.bias");
    this.c2 = get("features.2.weight");
    this.b2 = get("features.2.bias");
    this.l1 = get("head.0.weight");
    this.lb1 = get("head.0.bias");
    this.l2 = get("head.2.weight");
    this.lb2 = get("head.2.bias");
    this.symmetrized = spec.symmetrized;
    this.meta = spec.meta;
    this._L = -1;
  }

  _prepare(L) {
    if (this._L === L) return;
    this._L = L;
    const N = L * L;
    // idx[9*k + t]: site index of the t-th 3x3 neighbour (t = 3*di + dj) of site k, periodic
    this.idx = new Int32Array(9 * N);
    for (let i = 0; i < L; i++)
      for (let j = 0; j < L; j++)
        for (let di = 0; di < 3; di++)
          for (let dj = 0; dj < 3; dj++)
            this.idx[9 * (i * L + j) + 3 * di + dj] = ((i + di - 1 + L) % L) * L + ((j + dj - 1 + L) % L);
    this.h1 = new Float32Array(this.c1.shape[0] * N);
  }

  /** Logit of the un-symmetrised network g(sign * s). */
  _g(s, L, sign) {
    this._prepare(L);
    const N = L * L;
    const { idx, h1 } = this;
    const [C1] = this.c1.shape;
    const [C2] = this.c2.shape;
    const w1 = this.c1.data, b1 = this.b1.data, w2 = this.c2.data, b2 = this.b2.data;

    // layer 1: 1 -> C1 channels
    for (let c = 0; c < C1; c++) {
      const base = c * N, wb = c * 9;
      for (let k = 0; k < N; k++) {
        let a = b1[c];
        const ib = 9 * k;
        for (let t = 0; t < 9; t++) a += w1[wb + t] * s[idx[ib + t]];
        // conv is affine in s, so conv(-s) = -(conv(s) - b) + b: g(-s) needs no copy of s
        const v = sign * (a - b1[c]) + b1[c];
        h1[base + k] = v > 0 ? v : 0;
      }
    }
    // layer 2: C1 -> C2 channels, ReLU, then global mean
    const pooled = new Float32Array(C2);
    for (let c = 0; c < C2; c++) {
      let sum = 0;
      const wc = c * C1 * 9;
      for (let k = 0; k < N; k++) {
        let a = b2[c];
        const ib = 9 * k;
        for (let ci = 0; ci < C1; ci++) {
          const hb = ci * N, wb = wc + ci * 9;
          for (let t = 0; t < 9; t++) a += w2[wb + t] * h1[hb + idx[ib + t]];
        }
        if (a > 0) sum += a;
      }
      pooled[c] = sum / N;
    }
    // MLP head
    const [H, Din] = this.l1.shape;
    let out = this.lb2.data[0];
    for (let h = 0; h < H; h++) {
      let a = this.lb1.data[h];
      for (let d = 0; d < Din; d++) a += this.l1.data[h * Din + d] * pooled[d];
      if (a > 0) out += this.l2.data[h] * a;
    }
    return out;
  }

  /** Logit of P(ordered) for spins s (Int8Array of +-1, length L*L). */
  logit(s, L) {
    if (!this.symmetrized) return this._g(s, L, 1);
    return 0.5 * (this._g(s, L, 1) + this._g(s, L, -1));
  }

  prob(s, L) {
    return 1 / (1 + Math.exp(-this.logit(s, L)));
  }
}
