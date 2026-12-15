// Wires the page: hero lattice, A1 charts, playground (simulator + CNNs), A2 charts, Module B 3D.
import { Ising, T_C } from "./ising.js";
import { BrowserCNN } from "./cnn.js";
import { XYChart, Trace } from "./charts.js";

const L_COLORS = { 8: "#257de0", 16: "#f47230", 32: "#00b894" };
const L_MARKERS = { 8: "circle", 16: "square", 32: "triangle" };
const VARIANT = {
  plain: { color: "#d28e05", marker: "circle", label: "Plain CNN" },
  augmented: { color: "#e24d8b", marker: "square", label: "Augmented CNN" },
  invariant: { color: "#6a4ce2", marker: "triangle", label: "Z2-invariant CNN" },
};
const INK = "#14161b";
const UP = [246, 163, 92], DOWN = [20, 33, 58];
const T_MIN = 1.0, T_MAX = 3.5;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = (sel) => document.querySelector(sel);
const fmt = (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : "–");
const loadJSON = (f) => fetch(`data/${f}`).then((r) => { if (!r.ok) throw new Error(f); return r.json(); });

// T_c tick position on every temperature slider
document.querySelectorAll(".tslider").forEach((el) => {
  const input = el.querySelector("input");
  const lo = +input.min, hi = +input.max;
  el.style.setProperty("--tc", `calc(${((T_C - lo) / (hi - lo)) * 100}% + ${10 - 20 * ((T_C - lo) / (hi - lo))}px)`);
});

/** Paint an Ising lattice into a canvas whose pixel size equals L (CSS scales it up crisply). */
function makePainter(canvas, L) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(L, L);
  return (s) => {
    const d = img.data;
    for (let k = 0; k < s.length; k++) {
      const c = s[k] > 0 ? UP : DOWN, o = 4 * k;
      d[o] = c[0]; d[o + 1] = c[1]; d[o + 2] = c[2]; d[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  };
}

/** Run fn on animation frames only while el is on screen. */
function animateWhileVisible(el, fn) {
  let visible = false, raf = 0;
  const loop = () => { fn(); raf = visible ? requestAnimationFrame(loop) : 0; };
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    if (visible && !raf) raf = requestAnimationFrame(loop);
  }, { threshold: 0.05 }).observe(el);
}

function phaseName(T) {
  if (T < 2.15) return "ordered: big aligned domains";
  if (T <= 2.4) return "near the critical point: domains of every size";
  return "disordered: spins point every which way";
}

// ------------------------------------------------------------------------------- hero
(function hero() {
  const canvas = $("#hero-canvas");
  const sim = new Ising(128);
  const paint = makePainter(canvas, 128);
  const slider = $("#hero-T");
  const setT = () => {
    const T = +slider.value;
    sim.setTemperature(T);
    $("#hero-T-val").textContent = T.toFixed(2);
    $("#hero-phase").textContent = phaseName(T);
  };
  slider.addEventListener("input", setT);
  setT();
  // Start from an equilibrated critical state: Wolff clusters reach it in a moment, whereas
  // Metropolis would need ~L^2 sweeps at T_c. The visible dynamics afterwards are Metropolis.
  sim.calibrateWolff(100);
  for (let i = 0; i < 60; i++) sim.wolffSweep();
  paint(sim.s);
  let frame = 0;
  animateWhileVisible(canvas, () => {
    if (reduceMotion && frame++ % 6) return;
    sim.metropolisSweep();
    sim.metropolisSweep();
    paint(sim.s);
    if (frame++ % 10 === 0) $("#hero-m").textContent = `|m| = ${fmt(Math.abs(sim.magnetization()) / sim.N, 2)}`;
  });
})();

// ------------------------------------------------------------------------------ playground
async function playground() {
  const L = 32;
  const sim = new Ising(L);
  const paint = makePainter($("#pg-canvas"), L);
  const traceM = new Trace($("#trace-m"), { color: "#f6a35c", min: 0, max: 1 });
  const traceE = new Trace($("#trace-e"), { color: "#7cb3ff", min: -2, max: 0 });
  let algo = "metropolis", speed = 2, paused = false, sweeps = 0, lastCNN = 0;

  const setT = (T) => {
    $("#pg-T").value = T;
    sim.setTemperature(+T);
    $("#pg-T-val").textContent = (+T).toFixed(3);
    if (algo === "wolff") sim.calibrateWolff();
  };
  $("#pg-T").addEventListener("input", (e) => setT(e.target.value));
  document.querySelectorAll(".presets button").forEach((b) => b.addEventListener("click", () => setT(b.dataset.temp)));
  document.querySelectorAll("#pg-algo button").forEach((b) => b.addEventListener("click", () => {
    algo = b.dataset.algo;
    document.querySelectorAll("#pg-algo button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    if (algo === "wolff") sim.calibrateWolff();
  }));
  $("#pg-speed").addEventListener("input", (e) => { speed = +e.target.value; $("#pg-speed-val").textContent = speed; });
  $("#pg-random").addEventListener("click", () => { sim.randomize(); traceM.clear(); traceE.clear(); });
  $("#pg-up").addEventListener("click", () => { sim.order(1); traceM.clear(); traceE.clear(); });
  $("#pg-flip").addEventListener("click", () => { sim.flipAll(); lastCNN = 0; });
  $("#pg-pause").addEventListener("click", (e) => {
    paused = !paused;
    e.target.setAttribute("aria-pressed", String(paused));
    e.target.textContent = paused ? "Resume" : "Pause";
  });
  setT(2.27);

  // CNNs (loaded lazily; the simulator works without them)
  let cnnInv = null, cnnPlain = null;
  Promise.all([loadJSON("cnn_invariant.json"), loadJSON("cnn_plain_positive.json")])
    .then(([a, b]) => { cnnInv = new BrowserCNN(a); cnnPlain = new BrowserCNN(b); lastCNN = 0; })
    .catch(() => { document.querySelectorAll(".meter b").forEach((b) => (b.textContent = "n/a")); });
  const setMeter = (id, p) => {
    const el = document.getElementById(id);
    el.querySelector("b").textContent = `${(100 * p).toFixed(1)}%`;
    el.querySelector(".meter-fill").style.width = `${100 * p}%`;
  };

  animateWhileVisible($("#pg-canvas"), () => {
    if (!paused) {
      for (let i = 0; i < speed; i++) (algo === "wolff" ? sim.wolffSweep() : sim.metropolisSweep());
      sweeps += speed;
    }
    paint(sim.s);
    const e = sim.energy() / sim.N, m = Math.abs(sim.magnetization()) / sim.N;
    if (!paused) { traceM.push(m); traceE.push(e); }
    traceM.draw(); traceE.draw();
    $("#pg-e").textContent = fmt(e, 3);
    $("#pg-m").textContent = fmt(m, 3);
    $("#pg-sweeps").textContent = sweeps.toLocaleString();
    const now = performance.now();
    if (cnnInv && now - lastCNN > 220) {
      lastCNN = now;
      setMeter("meter-inv", cnnInv.prob(sim.s, L));
      setMeter("meter-plain", cnnPlain.prob(sim.s, L));
    }
  });
}

// ---------------------------------------------------------------------------- A1 charts
function a1Charts(a1) {
  const T = a1.temperatures, sizes = a1.sizes.map(String);
  const fine = a1.exact.T;
  const subs = {
    energy: ["Energy per spin", "Monte Carlo (points) vs Kaufman's exact solution at the same L (lines) and Onsager's infinite lattice (dashed)."],
    abs_m: ["Absolute magnetisation per spin", "The order parameter: ~1 when ordered, ~0 when disordered. Dashed: Yang's exact infinite-lattice result."],
    specific_heat: ["Specific heat per spin", "Energy fluctuations peak near T_c and the peak grows with L. Lines: exact finite-L solution."],
    susceptibility: ["Magnetic susceptibility per spin", "Magnetisation fluctuations: the peak grows steeply with L (roughly as L^(7/4))."],
    binder: ["Binder cumulant", `Curves for different L cross near T_c: 2.2633 ± 0.0016 (8/16), 2.2660 ± 0.0011 (16/32).`],
    pull: ["Check against the exact solution", "(MC − exact) / error bar for the energy at every point. Correct values and correct error bars scatter within about ±2."],
  };
  const chart = new XYChart($("#obs-chart"), { xLabel: "Temperature T", height: 380, ariaLabel: "Ising observables versus temperature" });
  const show = (key) => {
    $("#obs-title").textContent = subs[key][0];
    $("#obs-sub").textContent = subs[key][1];
    const series = [];
    if (key === "pull") {
      for (const L of sizes) {
        const s = a1.series[L];
        series.push({ id: `L${L}`, label: `L = ${L}`, color: L_COLORS[L], marker: L_MARKERS[L],
          points: T.map((t, i) => ({ x: t, y: (s.energy[i] - s.energy_exact[i]) / s.energy_err[i] })) });
      }
      chart.opt.yDomain = [-4.5, 4.5];
      chart.opt.bands = [];
      chart.opt.refLines = [{ y: 2, label: "+2σ" }, { y: -2, label: "−2σ" }, { x: T_C, label: "Tc" }];
      chart.opt.yLabel = "(MC − exact) / σ";
      chart.opt.yFormat = (v) => v.toFixed(2);
    } else {
      for (const L of sizes) {
        const s = a1.series[L];
        series.push({ id: `L${L}`, label: `MC, L = ${L}`, color: L_COLORS[L], marker: L_MARKERS[L], hollow: true,
          points: T.map((t, i) => ({ x: t, y: s[key][i], err: s[key + "_err"][i] })) });
        if (a1.exact[L] && a1.exact[L][key]) {
          series.push({ id: `ex${L}`, label: `exact, L = ${L}`, color: L_COLORS[L], width: 1.4,
            curve: fine.map((t, i) => ({ x: t, y: a1.exact[L][key][i] })) });
        }
      }
      if (key === "energy") series.push({ id: "ons", label: "Onsager, L = ∞", color: INK, dashed: true, width: 1.4, curve: fine.map((t, i) => ({ x: t, y: a1.exact.onsager_energy[i] })) });
      if (key === "abs_m") series.push({ id: "yang", label: "Yang, L = ∞", color: INK, dashed: true, width: 1.4, curve: fine.map((t, i) => ({ x: t, y: a1.exact.yang_m[i] })) });
      chart.opt.yDomain = key === "binder" ? [-0.02, 0.7] : undefined;
      chart.opt.refLines = [{ x: T_C, label: "Tc = 2.269" }];
      chart.opt.yLabel = subs[key][0];
      chart.opt.yFormat = (v) => (Math.abs(v) >= 10 ? v.toFixed(2) : v.toFixed(4));
    }
    chart.setSeries(series);
  };
  document.querySelectorAll("#obs-tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("#obs-tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    show(b.dataset.obs);
  }));
  show("energy");

  // autocorrelation: Metropolis vs Wolff
  const tau = new XYChart($("#tau-chart"), { xLabel: "Temperature T", yLabel: "τ_int of |m| (sweeps)", yLog: true, height: 300,
    refLines: [{ x: T_C, label: "Tc" }], yFormat: (v) => v.toFixed(2) });
  const tauSizes = Object.keys(a1.autocorrelation);
  const showTau = (L) => {
    const rows = a1.autocorrelation[L];
    tau.setSeries([
      { id: "metro", label: "Metropolis (single spin)", color: "#6a4ce2", marker: "circle", connect: true, points: rows.map((r) => ({ x: r.T, y: r.metropolis.tau_abs_m })) },
      { id: "wolff", label: "Wolff (clusters)", color: "#008a17", marker: "square", connect: true, points: rows.map((r) => ({ x: r.T, y: r.wolff.tau_abs_m })) },
    ]);
  };
  makeTabs($("#tau-tabs"), tauSizes.map((L) => [L, `L = ${L}`]), showTau, tauSizes[tauSizes.length - 1]);

  // correlation function G(r)
  const corr = new XYChart($("#corr-chart"), { xLabel: "distance r (lattice spacings)", yLabel: "G(r)", height: 300, xName: "r",
    xFormat: (v) => v.toFixed(0), yFormat: (v) => v.toFixed(4), yDomain: [-0.02, 1.02] });
  const showCorr = (Tc) => {
    const t = +Tc, series = [];
    for (const L of sizes) {
      const key = Object.keys(a1.correlation).find((k) => k.startsWith(`L${L}_T`) && Math.abs(parseFloat(k.split("_T")[1]) - t) < 1e-9);
      const G = key && a1.correlation[key];
      if (G) series.push({ id: `L${L}`, label: `L = ${L}`, color: L_COLORS[L], marker: L_MARKERS[L], connect: true, points: G.map((g, r) => ({ x: r, y: g })) });
    }
    corr.opt.refLines = t < T_C ? [{ y: Math.pow(1 - Math.pow(Math.sinh(2 / t), -4), 0.25), label: "m∞² (Yang)" }] : [];
    corr.setSeries(series);
  };
  const labels = { 1.75: "below Tc", 2.27: "near Tc", 3: "above Tc" };
  makeTabs($("#corr-tabs"), a1.correlation_temperatures.map((t) => [String(t), `T = ${t} · ${labels[t] || ""}`]), showCorr, String(a1.correlation_temperatures[1]));
}

function makeTabs(container, items, onSelect, initial) {
  container.replaceChildren();
  for (const [value, label] of items) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.dataset.value = value;
    b.addEventListener("click", () => {
      container.querySelectorAll("button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
      onSelect(value);
    });
    container.appendChild(b);
  }
  container.querySelector(`[data-value="${initial}"]`)?.click();
}

// ---------------------------------------------------------------------------- A2 charts
function a2Charts(a2) {
  const T = a2.temperatures;
  const band = (c) => T.map((t, i) => ({ x: t, lo: c.mean[i] - c.std[i], hi: c.mean[i] + c.std[i] }));
  const p = new XYChart($("#p-chart"), {
    xLabel: "Temperature T", yLabel: "Predicted P(ordered)", height: 360, yDomain: [-0.03, 1.03],
    bands: [{ x0: 0.9, x1: a2.T_ordered_max, label: "labelled: ordered" }, { x0: a2.T_disordered_min, x1: 3.6, label: "labelled: disordered" }],
    refLines: [{ x: T_C, label: "exact Tc" }, { y: 0.5 }], yFormat: (v) => v.toFixed(3), xDomain: [1, 3.5],
  });
  const views = {
    variants: () => [
      ...Object.entries(VARIANT).map(([v, st]) => ({ id: v, label: st.label, color: st.color, marker: st.marker, connect: true,
        markerSize: 30, curveBand: band(a2.variants[v]), points: T.map((t, i) => ({ x: t, y: a2.variants[v].mean[i] })) })),
      { id: "mlog", label: "Logistic regression on |m| only", color: INK, dashed: true, width: 1.5,
        curve: T.map((t, i) => ({ x: t, y: a2.m_logistic.mean[i] })), points: undefined },
    ],
    sizes: () => Object.entries(a2.sizes).map(([L, c]) => ({ id: `L${L}`, label: `Invariant CNN, L = ${L}`, color: L_COLORS[L],
      marker: L_MARKERS[L], connect: true, markerSize: 30, curveBand: band(c), points: T.map((t, i) => ({ x: t, y: c.mean[i] })) })),
  };
  document.querySelectorAll("#p-tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("#p-tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    p.setSeries(views[b.dataset.view]());
  }));
  p.setSeries(views.variants());

  // stress test bars
  const stress = $("#stress");
  for (const [v, st] of Object.entries(VARIANT)) {
    const s = a2.summary.positive_only[v];
    const row = document.createElement("div");
    row.className = "stress-row";
    const h = document.createElement("h4");
    h.textContent = st.label;
    row.appendChild(h);
    for (const [label, val, hollow] of [["m > 0, like training", s.test_accuracy.mean, false], ["flipped, never seen", s.test_accuracy_flipped.mean, true]]) {
      const bar = document.createElement("div");
      bar.className = "bar";
      const lab = document.createElement("span"); lab.textContent = label;
      const track = document.createElement("div"); track.className = "bar-track";
      const fill = document.createElement("div"); fill.className = `bar-fill ${hollow ? "hollow" : ""}`; fill.style.setProperty("--c", st.color); fill.style.width = "0%";
      const chance = document.createElement("span"); chance.className = "chance"; chance.title = "50% = coin flip";
      track.append(fill, chance);
      const num = document.createElement("span"); num.className = "mono"; num.textContent = `${(100 * val).toFixed(1)}%`;
      bar.append(lab, track, num);
      row.appendChild(bar);
      new IntersectionObserver(([e], obs) => { if (e.isIntersecting) { fill.style.width = `${100 * val}%`; obs.disconnect(); } }).observe(track);
    }
    stress.appendChild(row);
  }

  // label-window sensitivity
  const win = new XYChart($("#win-chart"), { xLabel: "midpoint of the unlabelled band", yLabel: "T where P(ordered) = 0.5", height: 300,
    xName: "midpoint", xDomain: [2.08, 2.47], yDomain: [2.05, 2.47], refLines: [{ y: T_C, label: "exact Tc" }], yFormat: (v) => v.toFixed(4) });
  const slopes = a2.summary.label_window_slope;
  win.setSeries([
    { id: "diag", label: "slope 1: follows the labels", color: "#a9a49a", dashed: true, width: 1.2, curve: [{ x: 2.0, y: 2.0 }, { x: 2.5, y: 2.5 }] },
    ...Object.entries(a2.label_windows).map(([L, rows]) => {
      const pts = rows.map((r) => ({ x: r.midpoint, y: r.T_cross })).sort((a, b) => a.x - b.x);
      return { id: `L${L}`, label: `L = ${L} (slope ${slopes[L].slope.toFixed(2)})`, color: L_COLORS[L], marker: L_MARKERS[L], connect: true, points: pts };
    }),
  ]);
}

// ---------------------------------------------------------------------------- A3 charts
const GEN = "#257de0", MC = INK, HELD = "#f47230";

function a3Charts(a3) {
  const rows = a3.per_T;
  const held = rows.filter((r) => r.held_out), train = rows.filter((r) => !r.held_out);
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

  // headline numbers, computed from the JSON
  const worst = held.reduce((a, b) => (b.kl_p_q > a.kl_p_q ? b : a));
  $("#a3-s1").textContent = mean(held.map((r) => r.kl_p_q)).toFixed(4);
  $("#a3-s1k").textContent = `mean KL(p‖q) per spin on the ${held.length} held-out temperatures (training temperatures: ${mean(train.map((r) => r.kl_p_q)).toFixed(4)})`;
  $("#a3-s2").innerHTML = `${worst.kl_p_q.toFixed(4)} <small>at T = ${worst.T}</small>`;
  const nb = train.filter((r) => Math.abs(r.T - worst.T) < 0.07).map((r) => `${r.kl_p_q.toFixed(4)} at ${r.T}`).join(", ");
  $("#a3-s2k").textContent = `largest held-out KL per spin; neighbouring training temperatures: ${nb}. No sign of a held-out penalty.`;
  const accs = rows.map((r) => r.nmc_acceptance);
  $("#a3-s3").innerHTML = `${(100 * Math.min(...accs)).toFixed(0)}–${(100 * Math.max(...accs)).toFixed(0)}<small>%</small>`;
  $("#a3-s3k").textContent = `acceptance when the model proposes whole lattices inside exact Monte Carlo (lowest at T = ${rows.reduce((a, b) => (b.nmc_acceptance < a.nmc_acceptance ? b : a)).T}, just above Tc)`;

  // thermodynamics with tabs
  const LABELS = { energy: "energy per spin", specific_heat: "specific heat per spin", abs_m: "⟨|m|⟩", susceptibility: "susceptibility per spin" };
  const thermo = new XYChart($("#a3-thermo"), { xLabel: "temperature T", yLabel: "energy per spin", refLines: [{ x: T_C, label: "Tc" }] });
  const pts = (list, side, k) => list.map((r) => ({ x: r.T, y: r[side][k], err: r[side][k + "_err"] }));
  const showThermo = (k) => {
    thermo.opt.yLabel = LABELS[k];
    const series = [
      { id: "mc", label: "Monte Carlo (reference set)", color: MC, marker: "circle", hollow: true, points: pts(rows, "mc", k) },
      { id: "gen", label: "generated, training T", color: GEN, marker: "square", points: pts(train, "gen", k) },
      { id: "held", label: "generated, held-out T", color: HELD, marker: "triangle", hollow: true, markerSize: 60, points: pts(held, "gen", k) },
    ];
    if (k === "energy") series.unshift({ id: "exact", label: "exact (Kaufman, L = 16)", color: "#a9a49a", dashed: true, width: 1.4, curve: rows.map((r) => ({ x: r.T, y: r.energy_exact })) });
    thermo.setSeries(series);
  };
  makeTabs($("#a3-tabs"), [["energy", "Energy"], ["specific_heat", "Specific heat"], ["abs_m", "|m|"], ["susceptibility", "Susceptibility"]], showThermo, "energy");

  const kl = new XYChart($("#a3-kl"), { xLabel: "temperature T", yLabel: "KL(p‖q) per spin", height: 300, refLines: [{ x: T_C, label: "Tc" }, { y: 0 }], yFormat: (v) => v.toFixed(4) });
  kl.setSeries([
    { id: "tr", label: "training T", color: GEN, marker: "square", points: train.map((r) => ({ x: r.T, y: r.kl_p_q, err: r.kl_p_q_err })) },
    { id: "ho", label: "held-out T", color: HELD, marker: "triangle", hollow: true, markerSize: 60, points: held.map((r) => ({ x: r.T, y: r.kl_p_q, err: r.kl_p_q_err })) },
  ]);
  const nmc = new XYChart($("#a3-nmc"), { xLabel: "temperature T", yLabel: "acceptance rate", height: 300, yDomain: [0, 1], refLines: [{ x: T_C, label: "Tc" }], yFormat: (v) => v.toFixed(3) });
  nmc.setSeries([
    { id: "tr", label: "training T", color: GEN, marker: "square", points: train.map((r) => ({ x: r.T, y: r.nmc_acceptance })) },
    { id: "ho", label: "held-out T", color: HELD, marker: "triangle", hollow: true, markerSize: 60, points: held.map((r) => ({ x: r.T, y: r.nmc_acceptance })) },
  ]);

  // gallery
  const L = a3.L, nShow = 8;
  const mk = (host) => Array.from({ length: nShow }, () => {
    const c = document.createElement("canvas");
    c.width = L; c.height = L;
    host.appendChild(c);
    return makePainter(c, L);
  });
  const pg = mk($("#a3-gal-gen")), pm = mk($("#a3-gal-mc"));
  const slider = $("#a3-T");
  slider.max = String(rows.length - 1);
  let offset = 0;
  const decode = (str) => Int8Array.from(str, (ch) => (ch === "1" ? 1 : -1));
  const draw = () => {
    const r = rows[+slider.value];
    $("#a3-T-val").textContent = r.T.toFixed(3);
    const tag = $("#a3-T-tag");
    tag.textContent = r.held_out ? "never seen in training" : "training temperature";
    tag.classList.toggle("held", r.held_out);
    for (let i = 0; i < nShow; i++) {
      pg[i](decode(r.samples_gen[(offset + i) % r.samples_gen.length]));
      pm[i](decode(r.samples_mc[(offset + i) % r.samples_mc.length]));
    }
  };
  slider.value = String(rows.findIndex((r) => r.T === 2.27) >= 0 ? rows.findIndex((r) => r.T === 2.27) : 12);
  slider.addEventListener("input", draw);
  $("#a3-shuffle").addEventListener("click", () => { offset = (offset + nShow) % rows[0].samples_gen.length; draw(); });
  draw();
}

// ------------------------------------------------------------------- Module B result charts
const MODEL = {
  linear: { color: "#257de0", marker: "circle", label: "linear" },
  plain: { color: "#d28e05", marker: "square", label: "plain Transformer" },
  plain_rotaug: { color: "#e24d8b", marker: "diamond", label: "plain + rotation augmentation" },
  equivariant: { color: "#6a4ce2", marker: "triangle", label: "equivariant Transformer" },
};

function bCharts(b) {
  const m = b.b2.models, s3 = b.b3;
  const eq = m.equivariant, li = m.linear, pl = m.plain;
  $("#b-s1").innerHTML = `${eq.test_rmse.toFixed(3)} <small>vs ${li.test_rmse.toFixed(3)} / ${pl.test_rmse.toFixed(3)}</small>`;
  $("#b-s1k").textContent = `test error (energy per spin): equivariant (${eq.n_params.toLocaleString()} params) vs linear (${li.n_params}) / plain Transformer (${pl.n_params.toLocaleString()}); energies vary by ${b.b2.energy_std_per_spin.toFixed(2)}`;
  $("#b-s2").innerHTML = `${eq.rotation.max.toExponential(0)} <small>vs ${pl.rotation.median.toExponential(0)}</small>`;
  $("#b-s2k").textContent = "change in predicted energy per spin after a random rotation: equivariant (largest) vs plain Transformer (typical). Exact answer: 0";
  const sl = s3.models;
  $("#b-s3").innerHTML = `${(100 * sl.equivariant.acceptance).toFixed(0)}% <small>vs ${(100 * sl.linear.acceptance).toFixed(0)}% / ${(100 * sl.plain.acceptance).toFixed(1)}%</small>`;
  $("#b-s3k").textContent = `SLMC acceptance (${s3.settings.n_local} local updates per proposal): equivariant vs linear / plain Transformer`;

  // rotation histogram
  const edges = m.linear.rotation.hist_edges;
  const centres = edges.slice(0, -1).map((e, i) => (e + edges[i + 1]) / 2);
  const rot = new XYChart($("#b-rot"), { xLabel: "log10 of |change in energy per spin|", yLabel: "fraction of test configurations", height: 300, xName: "log10 change", xFormat: (v) => v.toFixed(2), yFormat: (v) => v.toFixed(3) });
  rot.setSeries(Object.entries(m).map(([k, v]) => {
    const tot = v.rotation.hist_log10.reduce((a, c) => a + c, 0);
    return { id: k, label: MODEL[k].label, color: MODEL[k].color, connect: true, markerSize: 14, points: v.rotation.hist_log10.map((c, i) => ({ x: centres[i], y: c / tot })) };
  }));

  // data efficiency
  const eff = new XYChart($("#b-eff"), { xLabel: "training configurations", yLabel: "test RMSE per spin", height: 300, xLog: true, yLog: true, xName: "n", xFormat: (v) => String(v),
    refLines: [{ y: b.b2.energy_std_per_spin, label: "spread of the energies" }], yFormat: (v) => v.toFixed(4) });
  eff.setSeries(Object.entries(b.b2.data_efficiency).map(([k, rows]) => ({ id: k, label: MODEL[k].label, color: MODEL[k].color, marker: MODEL[k].marker, connect: true,
    points: rows.map((r) => ({ x: r.n_train, y: r.test_rmse_mean })) })));

  // acceptance vs layers
  const lay = Object.entries(s3.layers).map(([n, v]) => ({ x: +n, y: v.acceptance, err: v.acceptance_err || 0 })).sort((a, c) => a.x - c.x);
  const lc = new XYChart($("#b-layers"), { xLabel: "number of equivariant attention layers", yLabel: "SLMC acceptance rate", height: 300, xName: "layers", xFormat: (v) => String(v), yFormat: (v) => v.toFixed(3) });
  lc.setSeries([
    { id: "eq", label: "equivariant Transformer", color: MODEL.equivariant.color, marker: "triangle", connect: true, points: lay.filter((p) => p.x > 0) },
    { id: "lin", label: "linear model (0 layers)", color: MODEL.linear.color, marker: "circle", markerSize: 70, points: lay.filter((p) => p.x === 0) },
  ]);

  // SLMC table
  const met = s3.metropolis, N = met.L * met.L;
  const metCost = 2 * met.tau_energy * N, metWall = 2 * met.tau_energy * met.seconds_per_sweep;
  const tbl = $("#b-slmc-table");
  tbl.replaceChildren();
  const head = tbl.createTHead().insertRow();
  for (const h of ["sampler", "acceptance", "τ (steps)", "exact energies per independent sample", "speed-up in exact energies", "wall-clock per independent sample", "energy per spin"]) {
    const th = document.createElement("th"); th.textContent = h; head.appendChild(th);
  }
  const body = tbl.createTBody();
  const add = (cells, muted) => { const tr = body.insertRow(); if (muted) tr.className = "muted"; cells.forEach((c) => { tr.insertCell().textContent = c; }); };
  const ms = (sec) => (sec < 1e-3 ? `${(sec * 1e6).toFixed(0)} µs` : sec < 1 ? `${(sec * 1e3).toFixed(1)} ms` : `${sec.toFixed(1)} s`);
  add(["plain Metropolis", fmt(met.acceptance, 2), `${met.tau_energy.toFixed(1)} sweeps`, Math.round(metCost).toLocaleString(), "1×", ms(metWall), `${met.energy.toFixed(4)} ± ${met.energy_err.toFixed(4)}`]);
  const sweeps = (n) => `${n / N} sweep${n > N ? "s" : ""}`;
  const rows = [["linear", sl.linear, s3.settings.n_local], ["plain", sl.plain, s3.settings.n_local], ["equivariant", sl.equivariant, s3.settings.n_local]];
  for (const k of ["linear", "equivariant"]) if (s3.proposal_length[k]) rows.push([k, s3.proposal_length[k], s3.settings.long_local]);
  for (const [k, r, nl] of rows) {
    const name = `SLMC + ${MODEL[k].label} (${sweeps(nl)} / proposal)`;
    if (r.frozen) { add([name, "0.00", "∞", "∞", "–", "–", "chain never moved"], true); continue; }
    if (!r.tau_reliable) { // run too short to measure tau: report bounds only
      add([name, fmt(r.acceptance, r.acceptance < 0.01 ? 3 : 2), `≥ ${r.tau_steps.toFixed(0)}`, `≥ ${Math.round(r.exact_evals_per_indep_sample).toLocaleString()}`,
        `≤ ${r.speedup_vs_metropolis_exact_evals.toFixed(0)}×`, "–", r.acceptance < 0.01 ? "almost never moved" : `${r.energy.toFixed(4)} ± ${r.energy_err.toFixed(4)}`], true);
      continue;
    }
    add([name, fmt(r.acceptance, 2), r.tau_steps.toFixed(1), Math.round(r.exact_evals_per_indep_sample).toLocaleString(),
      `${r.speedup_vs_metropolis_exact_evals.toFixed(0)}×`, ms(2 * r.tau_steps * r.seconds_per_step_per_chain), `${r.energy.toFixed(4)} ± ${r.energy_err.toFixed(4)}`]);
  }
  $("#b-slmc-sub").textContent = `L = ${met.L}, T = ${met.T}; ${s3.settings.n_chains} independent chains, one sweep = ${N} cheap local updates. Greyed rows: run too short to pin down τ, so only bounds are shown.`;
  $("#b-slmc-note").textContent = "Exact-energy counts matter when the true Hamiltonian is expensive (the fermion models SLMC was built for); there SLMC wins. In this classical model the exact energy is cheap, so plain Metropolis is faster in wall-clock time, and the table shows that too.";
}

// ---------------------------------------------------------------- Module B: live 3D + models
function moduleB() {
  const host = $("#b-view");
  let started = false;
  new IntersectionObserver(async ([e]) => {
    if (!e.isIntersecting || started) return;
    started = true;
    let mod, hm;
    try {
      [mod, hm] = await Promise.all([import("./spins3d.js"), import("./heisenberg_models.js")]);
    } catch {
      host.textContent = "3D view unavailable (could not load three.js).";
      return;
    }
    const { Heisenberg, SpinView, randomRotation, rotationAt } = mod;
    const [demo, eqSpec, plSpec] = await Promise.all([loadJSON("b_demo.json"), loadJSON("b_equivariant.json"), loadJSON("b_plain.json")]).catch(() => [null, null, null]);
    const couplings = demo ? demo.couplings : { J1: 1, J2: 0.3, K: 1, J4: 0.5 };
    const model = new Heisenberg(8, couplings);
    const starts = demo ? demo.starts.map((c) => Float64Array.from(c.flat(2))) : [];
    if (starts.length) model.load(starts[Math.floor(Math.random() * starts.length)]);
    const eqModel = eqSpec ? new hm.EquivariantModel(eqSpec) : null;
    const plModel = plSpec ? new hm.PlainTransformerModel(plSpec) : null;
    let view;
    try { view = new SpinView(host, model); } catch { host.textContent = "3D view needs WebGL, which this browser has disabled."; return; }
    const tSlider = $("#b-T");
    model.T = +tSlider.value;
    for (let i = 0; i < 50; i++) model.sweep();
    let paused = false, anim = null, lastPred = 0;
    const setT = () => { model.T = +tSlider.value; $("#b-T-val").textContent = (+tSlider.value).toFixed(2); };
    tSlider.addEventListener("input", setT); setT();
    const predict = () => ({
      E: model.energy() / model.N,
      eq: eqModel ? eqModel.energy(model.S, 8) / model.N : NaN,
      pl: plModel ? plModel.energy(model.S, 8) / model.N : NaN,
    });
    const showPred = (p) => { $("#b-E").textContent = fmt(p.E, 5); $("#b-Eq").textContent = fmt(p.eq, 5); $("#b-Pl").textContent = fmt(p.pl, 5); };
    const setPaused = (v) => { paused = v; const b = $("#b-pause"); b.setAttribute("aria-pressed", String(v)); b.textContent = v ? "Resume" : "Pause"; };
    $("#b-random").addEventListener("click", () => model.randomize());
    $("#b-pause").addEventListener("click", () => setPaused(!paused));
    $("#b-rotate").addEventListener("click", () => {
      if (anim) return;
      setPaused(true); // freeze thermal updates so the change is due to the rotation alone
      const { quat } = randomRotation();
      anim = { q: quat, S0: Float64Array.from(model.S), before: predict(), t0: performance.now() };
      for (const id of ["#b-dE", "#b-dEq", "#b-dPl"]) $(id).textContent = "rotating…";
    });
    const loop = (now) => {
      if (anim) {
        const t = reduceMotion ? 1 : Math.min(1, (now - anim.t0) / 1400);
        const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
        const R = rotationAt(anim.q, ease);
        for (let k = 0; k < model.N; k++) {
          const x = anim.S0[3 * k], y = anim.S0[3 * k + 1], z = anim.S0[3 * k + 2];
          model.S[3 * k] = R[0] * x + R[1] * y + R[2] * z;
          model.S[3 * k + 1] = R[3] * x + R[4] * y + R[5] * z;
          model.S[3 * k + 2] = R[6] * x + R[7] * y + R[8] * z;
        }
        if (t >= 1) {
          const after = predict();
          showPred(after);
          const d = (a, b) => Math.abs(a - b).toExponential(1);
          $("#b-dE").textContent = `${d(after.E, anim.before.E)}`;
          $("#b-dEq").textContent = `${d(after.eq, anim.before.eq)}`;
          $("#b-dPl").textContent = `${d(after.pl, anim.before.pl)}`;
          anim = null;
        }
      } else if (!paused) {
        model.sweep();
        if (now - lastPred > 250) { showPred(predict()); lastPred = now; }
      }
      view.update();
      view.render();
      requestAnimationFrame(loop);
    };
    showPred(predict());
    requestAnimationFrame(loop);
  }, { rootMargin: "200px" }).observe(host);
}

// ------------------------------------------------------------------------------------ boot
playground();
moduleB();
Promise.all([loadJSON("a1.json"), loadJSON("a2.json")])
  .then(([a1, a2]) => { a1Charts(a1); a2Charts(a2); })
  .catch((err) => console.error("Could not load results data", err));
loadJSON("a3.json").then(a3Charts).catch((err) => console.error("Could not load A3 data", err));
loadJSON("b.json").then(bCharts).catch((err) => console.error("Could not load Module B data", err));
