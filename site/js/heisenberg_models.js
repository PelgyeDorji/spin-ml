// Module B in the browser: the exact Hamiltonian and the trained effective-energy models,
// mirroring src/spinml/heisenberg/hamiltonian.py, models/transformer_equivariant.py and
// models/transformer_plain.py. Checked against Python/PyTorch by site/tests/validate.mjs.
// Spins: Float64Array of length 3*L*L, site k = y*L + x, components at 3k..3k+2.

const dotAt = (S, a, b) => S[3 * a] * S[3 * b] + S[3 * a + 1] * S[3 * b + 1] + S[3 * a + 2] * S[3 * b + 2];

/** Exact total energy: -J1 nn S.S - J2 nnn S.S - K nn (S.S)^2 - J4 plaquette ring exchange. */
export function exactEnergy(S, L, { J1, J2, K, J4 }) {
  let E = 0;
  const id = (y, x) => ((y + L) % L) * L + ((x + L) % L);
  for (let y = 0; y < L; y++) {
    for (let x = 0; x < L; x++) {
      const i = id(y, x);
      for (const j of [id(y, x + 1), id(y + 1, x)]) { const d = dotAt(S, i, j); E += -J1 * d - K * d * d; }
      E -= J2 * (dotAt(S, i, id(y + 1, x + 1)) + dotAt(S, i, id(y + 1, x - 1)));
      const p1 = i, p2 = id(y, x + 1), p3 = id(y + 1, x + 1), p4 = id(y + 1, x);
      E -= J4 * (dotAt(S, p1, p2) * dotAt(S, p3, p4) + dotAt(S, p1, p4) * dotAt(S, p2, p3) - dotAt(S, p1, p3) * dotAt(S, p2, p4));
    }
  }
  return E;
}

/** Sum of every Hamiltonian term containing site k (energy change of a single-spin update). */
export function localEnergy(S, L, k, { J1, J2, K, J4 }) {
  const y = Math.floor(k / L), x = k % L;
  const id = (yy, xx) => ((yy + L) % L) * L + ((xx + L) % L);
  let e = 0;
  for (const j of [id(y, x + 1), id(y, x - 1), id(y + 1, x), id(y - 1, x)]) { const d = dotAt(S, k, j); e += -J1 * d - K * d * d; }
  for (const j of [id(y + 1, x + 1), id(y + 1, x - 1), id(y - 1, x + 1), id(y - 1, x - 1)]) e -= J2 * dotAt(S, k, j);
  const plaq = (yy, xx) => {
    const p1 = id(yy, xx), p2 = id(yy, xx + 1), p3 = id(yy + 1, xx + 1), p4 = id(yy + 1, xx);
    return dotAt(S, p1, p2) * dotAt(S, p3, p4) + dotAt(S, p1, p4) * dotAt(S, p2, p3) - dotAt(S, p1, p3) * dotAt(S, p2, p4);
  };
  e -= J4 * (plaq(y, x) + plaq(y, x - 1) + plaq(y - 1, x) + plaq(y - 1, x - 1));
  return e;
}

const SHELLS = [[[0, 1], [1, 0]], [[1, 1], [1, -1]], [[0, 2], [2, 0]], [[1, 2], [2, 1], [2, -1], [1, -2]], [[2, 2], [2, -2]]];

function shellFeatures(S, L, nShells) {
  const f = new Float64Array(nShells);
  for (let s = 0; s < nShells; s++) {
    for (const [dy, dx] of SHELLS[s]) {
      for (let y = 0; y < L; y++) for (let x = 0; x < L; x++) {
        f[s] += dotAt(S, y * L + x, ((y + dy + L) % L) * L + ((x + dx + L) % L));
      }
    }
  }
  return f;
}

const arr = (w, k) => Float64Array.from(w[k].data);
const shape = (w, k) => w[k].shape;
const silu = (v) => v / (1 + Math.exp(-v));

/** O(3)-equivariant Transformer (window attention producing effective spins + linear read-out). */
export class EquivariantModel {
  constructor(spec) {
    const w = spec.weights;
    this.R = spec.window;
    this.offsets = [];
    for (let dy = -this.R; dy <= this.R; dy++) for (let dx = -this.R; dx <= this.R; dx++) if (dy || dx) this.offsets.push([dy, dx]);
    this.layers = [];
    for (let l = 0; l < spec.n_layers; l++) {
      const p = `layers.${l}.`;
      this.layers.push({
        emb: arr(w, p + "emb"), embDim: shape(w, p + "emb")[1],
        W1: arr(w, p + "score.0.weight"), b1: arr(w, p + "score.0.bias"), hidden: shape(w, p + "score.0.weight")[0],
        W2: arr(w, p + "score.2.weight"), b2: arr(w, p + "score.2.bias"), heads: shape(w, p + "score.2.weight")[0],
        wv: arr(w, p + "w"),
      });
    }
    this.J = arr(w, "J");
    this.e0 = w.e0.data[0];
  }

  effectiveSpins(S0, L) {
    const N = L * L, W = this.offsets.length;
    const nb = new Int32Array(N * W);
    for (let y = 0; y < L; y++) for (let x = 0; x < L; x++)
      this.offsets.forEach(([dy, dx], o) => { nb[(y * L + x) * W + o] = ((y + dy + L) % L) * L + ((x + dx + L) % L); });
    let S = Float64Array.from(S0);
    for (const ly of this.layers) {
      const { emb, embDim, W1, b1, hidden, W2, b2, heads, wv } = ly;
      // offset part of the first linear layer: emb(r) W1[:, 2:]^T + b1, once per offset
      const off = new Float64Array(W * hidden);
      for (let o = 0; o < W; o++) for (let h = 0; h < hidden; h++) {
        let a = b1[h];
        for (let e = 0; e < embDim; e++) a += emb[o * embDim + e] * W1[h * (2 + embDim) + 2 + e];
        off[o * hidden + h] = a;
      }
      const out = new Float64Array(3 * N);
      const scores = new Float64Array(W * heads);
      const hid = new Float64Array(hidden);
      for (let i = 0; i < N; i++) {
        for (let o = 0; o < W; o++) {
          const d = dotAt(S, i, nb[i * W + o]);
          for (let h = 0; h < hidden; h++) hid[h] = silu(d * W1[h * (2 + embDim)] + d * d * W1[h * (2 + embDim) + 1] + off[o * hidden + h]);
          for (let k = 0; k < heads; k++) {
            let a = b2[k];
            for (let h = 0; h < hidden; h++) a += W2[k * hidden + h] * hid[h];
            scores[o * heads + k] = a;
          }
        }
        // softmax over neighbours, per head; then coef_o = sum_k a_ok w_k(o)
        const coef = new Float64Array(W);
        for (let k = 0; k < heads; k++) {
          let mx = -Infinity;
          for (let o = 0; o < W; o++) mx = Math.max(mx, scores[o * heads + k]);
          let z = 0;
          for (let o = 0; o < W; o++) z += Math.exp(scores[o * heads + k] - mx);
          for (let o = 0; o < W; o++) coef[o] += (Math.exp(scores[o * heads + k] - mx) / z) * wv[k * W + o];
        }
        let hx = S[3 * i], hy = S[3 * i + 1], hz = S[3 * i + 2];
        for (let o = 0; o < W; o++) { const j = nb[i * W + o]; hx += coef[o] * S[3 * j]; hy += coef[o] * S[3 * j + 1]; hz += coef[o] * S[3 * j + 2]; }
        const n = Math.max(Math.hypot(hx, hy, hz), 1e-8);
        out[3 * i] = hx / n; out[3 * i + 1] = hy / n; out[3 * i + 2] = hz / n;
      }
      S = out;
    }
    return S;
  }

  energy(S, L) {
    const f = shellFeatures(this.effectiveSpins(S, L), L, this.J.length);
    let E = this.e0 * L * L;
    for (let s = 0; s < f.length; s++) E -= this.J[s] * f[s];
    return E;
  }
}

function layerNorm(x, n, g, b) {
  let m = 0, v = 0;
  for (let i = 0; i < n; i++) m += x[i];
  m /= n;
  for (let i = 0; i < n; i++) v += (x[i] - m) ** 2;
  const s = 1 / Math.sqrt(v / n + 1e-5);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) y[i] = (x[i] - m) * s * g[i] + b[i];
  return y;
}

function linear(x, W, b, nOut, nIn) {
  const y = new Float64Array(nOut);
  for (let o = 0; o < nOut; o++) { let a = b ? b[o] : 0; for (let i = 0; i < nIn; i++) a += W[o * nIn + i] * x[i]; y[o] = a; }
  return y;
}

/** Plain Transformer (pre-norm encoder, ReLU feed-forward) on raw spins + positional embeddings. */
export class PlainTransformerModel {
  constructor(spec) {
    const w = spec.weights;
    this.L = spec.L; this.d = shape(w, "embed.weight")[0]; this.heads = spec.n_heads;
    this.embW = arr(w, "embed.weight"); this.embB = arr(w, "embed.bias"); this.pos = arr(w, "pos");
    this.layers = [];
    for (let l = 0; l < spec.n_layers; l++) {
      const p = `encoder.layers.${l}.`;
      this.layers.push({
        inW: arr(w, p + "self_attn.in_proj_weight"), inB: arr(w, p + "self_attn.in_proj_bias"),
        outW: arr(w, p + "self_attn.out_proj.weight"), outB: arr(w, p + "self_attn.out_proj.bias"),
        l1W: arr(w, p + "linear1.weight"), l1B: arr(w, p + "linear1.bias"), ff: shape(w, p + "linear1.weight")[0],
        l2W: arr(w, p + "linear2.weight"), l2B: arr(w, p + "linear2.bias"),
        n1g: arr(w, p + "norm1.weight"), n1b: arr(w, p + "norm1.bias"), n2g: arr(w, p + "norm2.weight"), n2b: arr(w, p + "norm2.bias"),
      });
    }
    this.roG = arr(w, "readout.0.weight"); this.roB = arr(w, "readout.0.bias");
    this.ro1W = arr(w, "readout.1.weight"); this.ro1B = arr(w, "readout.1.bias");
    this.ro2W = arr(w, "readout.3.weight"); this.ro2B = arr(w, "readout.3.bias");
    this.scale = w.scale.data[0]; this.shift = w.shift.data[0];
  }

  energy(S, L) {
    if (L !== this.L) throw new Error("plain Transformer is tied to its training lattice size");
    const N = L * L, d = this.d, H = this.heads, dh = d / H;
    let x = [];
    for (let i = 0; i < N; i++) {
      const t = linear([S[3 * i], S[3 * i + 1], S[3 * i + 2]], this.embW, this.embB, d, 3);
      for (let c = 0; c < d; c++) t[c] += this.pos[i * d + c];
      x.push(t);
    }
    for (const ly of this.layers) {
      const qkv = x.map((t) => linear(layerNorm(t, d, ly.n1g, ly.n1b), ly.inW, ly.inB, 3 * d, d));
      const attnOut = [];
      for (let i = 0; i < N; i++) {
        const o = new Float64Array(d);
        for (let h = 0; h < H; h++) {
          const sc = new Float64Array(N);
          let mx = -Infinity;
          for (let j = 0; j < N; j++) {
            let a = 0;
            for (let c = 0; c < dh; c++) a += qkv[i][h * dh + c] * qkv[j][d + h * dh + c];
            sc[j] = a / Math.sqrt(dh);
            mx = Math.max(mx, sc[j]);
          }
          let z = 0;
          for (let j = 0; j < N; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
          for (let j = 0; j < N; j++) for (let c = 0; c < dh; c++) o[h * dh + c] += (sc[j] / z) * qkv[j][2 * d + h * dh + c];
        }
        attnOut.push(linear(o, ly.outW, ly.outB, d, d));
      }
      x = x.map((t, i) => t.map((v, c) => v + attnOut[i][c]));
      x = x.map((t) => {
        const hdn = linear(layerNorm(t, d, ly.n2g, ly.n2b), ly.l1W, ly.l1B, ly.ff, d).map((v) => Math.max(0, v));
        const f = linear(hdn, ly.l2W, ly.l2B, d, ly.ff);
        return t.map((v, c) => v + f[c]);
      });
    }
    let E = 0;
    for (const t of x) {
      const h = linear(layerNorm(t, d, this.roG, this.roB), this.ro1W, this.ro1B, d, d).map(silu);
      E += linear(h, this.ro2W, this.ro2B, 1, d)[0] * this.scale + this.shift;
    }
    return E;
  }
}
