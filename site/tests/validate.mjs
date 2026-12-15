// Validates the browser code before the site is deployed:
//  1. JavaScript Monte Carlo (Metropolis and Wolff) vs exact Ising energies
//     (enumeration for L = 4, Kaufman's exact solution for L = 8), within 4 standard errors.
//  2. JavaScript CNN forward pass vs PyTorch reference logits (float32 tolerance).
// Run:  node site/tests/validate.mjs        (exits with code 1 on any failure)
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { Ising, mulberry32 } from "../js/ising.js";
import { BrowserCNN } from "../js/cnn.js";

const here = dirname(fileURLToPath(import.meta.url));
const load = (f) => JSON.parse(readFileSync(join(here, "..", "data", f), "utf8"));
let failures = 0;
const check = (ok, msg) => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${msg}`);
  if (!ok) failures++;
};

// Error of a correlated mean via binning (bins much longer than the autocorrelation time).
function meanAndError(x, nBins = 50) {
  const n = x.length, b = Math.floor(n / nBins);
  const means = [];
  for (let k = 0; k < nBins; k++) {
    let s = 0;
    for (let i = k * b; i < (k + 1) * b; i++) s += x[i];
    means.push(s / b);
  }
  const m = means.reduce((a, c) => a + c, 0) / nBins;
  const v = means.reduce((a, c) => a + (c - m) ** 2, 0) / (nBins - 1);
  return [m, Math.sqrt(v / nBins)];
}

// ---- 1. Monte Carlo vs exact ------------------------------------------------------------
const val = load("validation.json");
let seed = 1;
for (const p of val.points) {
  for (const algo of ["metropolis", "wolff"]) {
    const sim = new Ising(p.L, mulberry32(seed++));
    sim.setTemperature(p.T);
    for (let t = 0; t < 2000; t++) sim.metropolisSweep(); // burn-in
    if (algo === "wolff") sim.calibrateWolff(500);
    const n = algo === "wolff" ? 40000 : 100000;
    const e = new Float64Array(n);
    for (let t = 0; t < n; t++) {
      if (algo === "wolff") sim.wolffSweep();
      else sim.metropolisSweep();
      e[t] = sim.energy() / sim.N;
    }
    const [m, err] = meanAndError(e);
    const pull = (m - p.energy) / err;
    check(Math.abs(pull) < 4,
      `${algo.padEnd(10)} L=${p.L} T=${p.T.toFixed(4)}  e=${m.toFixed(5)} ± ${err.toFixed(5)}  exact ${p.energy.toFixed(5)}  (${pull.toFixed(2)}σ)`);
  }
}

// ---- 2. CNN forward pass vs PyTorch ------------------------------------------------------
for (const name of ["cnn_invariant", "cnn_plain_positive"]) {
  const spec = load(`${name}.json`);
  const cnn = new BrowserCNN(spec);
  const L = spec.meta.L;
  let maxErr = 0;
  spec.reference.inputs.forEach((cfg, i) => {
    const s = Int8Array.from(cfg.flat());
    maxErr = Math.max(maxErr, Math.abs(cnn.logit(s, L) - spec.reference.logits[i]));
  });
  check(maxErr < 1e-3, `${name} JS logits match PyTorch (max |diff| = ${maxErr.toExponential(2)})`);
  if (spec.symmetrized) {
    const s = Int8Array.from(spec.reference.inputs[0].flat());
    const flipped = s.map((v) => -v);
    const d = Math.abs(cnn.logit(s, L) - cnn.logit(flipped, L));
    check(d < 1e-5, `${name} is Z2-invariant in JS (|f(s) - f(-s)| = ${d.toExponential(2)})`);
  }
}

// ---- 3. Module B: exact Hamiltonian and effective models vs Python / PyTorch ------------------
import { existsSync } from "node:fs";
if (existsSync(join(here, "..", "data", "b_demo.json"))) {
  const { exactEnergy, EquivariantModel, PlainTransformerModel } = await import("../js/heisenberg_models.js");
  const demo = load("b_demo.json");
  const L = demo.L;
  const flat = (cfg) => Float64Array.from(cfg.flat(2));
  let maxE = 0;
  demo.reference.inputs.forEach((cfg, i) => { maxE = Math.max(maxE, Math.abs(exactEnergy(flat(cfg), L, demo.couplings) - demo.reference.energies[i])); });
  check(maxE < 1e-6, `Heisenberg exact energy in JS matches Python (max |diff| = ${maxE.toExponential(2)})`);
  {
    const { localEnergy } = await import("../js/heisenberg_models.js");
    const S = flat(demo.reference.inputs[1]);
    const r = mulberry32(5);
    let worst = 0;
    for (let t = 0; t < 50; t++) {
      const k = Math.floor(r() * L * L);
      const E0 = exactEnergy(S, L, demo.couplings), l0 = localEnergy(S, L, k, demo.couplings);
      const v = [r() - 0.5, r() - 0.5, r() - 0.5], nv = Math.hypot(...v);
      for (let a = 0; a < 3; a++) S[3 * k + a] = v[a] / nv;
      worst = Math.max(worst, Math.abs((exactEnergy(S, L, demo.couplings) - E0) - (localEnergy(S, L, k, demo.couplings) - l0)));
    }
    check(worst < 1e-10, `Heisenberg local energy difference matches full recomputation in JS (${worst.toExponential(2)})`);
  }

  for (const [name, Cls] of [["b_equivariant", EquivariantModel], ["b_plain", PlainTransformerModel]]) {
    const spec = load(`${name}.json`);
    const m = new Cls(spec);
    let maxD = 0;
    spec.reference.inputs.forEach((cfg, i) => { maxD = Math.max(maxD, Math.abs(m.energy(flat(cfg), L) - spec.reference.energies[i])); });
    check(maxD < 1e-9, `${name} JS energies match PyTorch (max |diff| = ${maxD.toExponential(2)})`);
  }
  // equivariance in JS: rotate every spin by the same random rotation
  const eq = new EquivariantModel(load("b_equivariant.json"));
  const S = flat(demo.reference.inputs[0]);
  const rng = mulberry32(99);
  const q = [rng() - 0.5, rng() - 0.5, rng() - 0.5, rng() - 0.5];
  const n = Math.hypot(...q); const [w, x, y, z] = q.map((v) => v / n);
  const R = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
  const RS = new Float64Array(S.length);
  for (let k = 0; k < S.length / 3; k++) for (let a = 0; a < 3; a++) RS[3 * k + a] = R[3 * a] * S[3 * k] + R[3 * a + 1] * S[3 * k + 1] + R[3 * a + 2] * S[3 * k + 2];
  const dEq = Math.abs(eq.energy(RS, L) - eq.energy(S, L));
  check(dEq < 1e-9, `equivariant model is rotation-invariant in JS (|E(RS) - E(S)| = ${dEq.toExponential(2)})`);
}

console.log(failures === 0 ? "\nAll browser checks passed." : `\n${failures} check(s) FAILED.`);
process.exit(failures === 0 ? 0 : 1);
