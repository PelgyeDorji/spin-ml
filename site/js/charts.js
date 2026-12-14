// Interactive SVG charts (D3). One component, XYChart, draws Monte Carlo points with error bars,
// exact/theory curves, shaded bands and reference lines; a crosshair snaps to the nearest
// measured x and one tooltip lists every visible series there. Labels are set with textContent.
import * as d3 from "https://cdn.jsdelivr.net/npm/d3@7/+esm";

const SYMBOLS = { circle: d3.symbolCircle, square: d3.symbolSquare, triangle: d3.symbolTriangle, diamond: d3.symbolDiamond };
let tooltipEl = null;

function tooltip() {
  if (!tooltipEl) {
    tooltipEl = document.createElement("div");
    tooltipEl.className = "chart-tooltip";
    tooltipEl.setAttribute("role", "status");
    document.body.appendChild(tooltipEl);
  }
  return tooltipEl;
}

export class XYChart {
  /**
   * @param {HTMLElement} el container
   * @param {object} opt  { xLabel, yLabel, yLog, xDomain, yDomain, height, xFormat, yFormat,
   *                        refLines:[{x|y, label}], bands:[{x0, x1, label}], legend: true }
   */
  constructor(el, opt) {
    this.el = el;
    this.opt = { height: 340, xFormat: d3.format(".3~f"), yFormat: d3.format(".4~f"), legend: true, ...opt };
    this.series = [];
    this.hidden = new Set(opt.hidden || []);
    this.svg = d3.select(el).append("svg").attr("class", "xychart").attr("role", "img");
    if (opt.ariaLabel) this.svg.attr("aria-label", opt.ariaLabel);
    if (this.opt.legend) this.legend = d3.select(el).append("div").attr("class", "chart-legend");
    new ResizeObserver(() => this.render()).observe(el);
  }

  setSeries(series) {
    this.series = series;
    this.render();
    this.renderLegend();
  }

  renderLegend() {
    if (!this.legend) return;
    const toggleable = this.series.filter((s) => !s.noLegend);
    const items = this.legend.selectAll("button").data(toggleable, (d) => d.id);
    items.exit().remove();
    const enter = items.enter().append("button").attr("type", "button").attr("class", "legend-item");
    enter.append("span").attr("class", "legend-key");
    enter.append("span").attr("class", "legend-label");
    const all = enter.merge(items);
    all.attr("aria-pressed", (d) => !this.hidden.has(d.id))
      .classed("off", (d) => this.hidden.has(d.id))
      .on("click", (_, d) => {
        if (this.hidden.has(d.id)) this.hidden.delete(d.id);
        else this.hidden.add(d.id);
        this.render();
        this.renderLegend();
      });
    all.select(".legend-key")
      .attr("class", (d) => `legend-key ${d.points ? "dot" : "line"} ${d.dashed ? "dashed" : ""}`)
      .style("--c", (d) => d.color);
    all.select(".legend-label").text((d) => d.label);
  }

  render() {
    const { el, opt } = this;
    const W = Math.max(280, el.clientWidth);
    const H = opt.height;
    const m = { top: 14, right: 16, bottom: 44, left: 58 };
    const iw = W - m.left - m.right, ih = H - m.top - m.bottom;
    const svg = this.svg.attr("viewBox", `0 0 ${W} ${H}`).attr("width", W).attr("height", H);
    svg.selectAll("*").remove();
    const vis = this.series.filter((s) => !this.hidden.has(s.id));

    const allX = [], allY = [];
    for (const s of vis) {
      for (const p of s.points || []) { allX.push(p.x); allY.push(p.y - (p.err || 0), p.y + (p.err || 0)); }
      for (const p of s.curve || []) { allX.push(p.x); allY.push(p.y); }
    }
    let xDom = opt.xDomain;
    if (!xDom) {
      const [a, b] = d3.extent(allX);
      xDom = opt.xLog ? [a, b] : [a - 0.02 * (b - a), b + 0.02 * (b - a)];
    }
    let yDom = opt.yDomain;
    if (!yDom) {
      const [lo, hi] = d3.extent(allY.filter((v) => Number.isFinite(v) && (!opt.yLog || v > 0)));
      const pad = opt.yLog ? 1 : 0.06 * (hi - lo || 1);
      yDom = opt.yLog ? [lo / 1.4, hi * 1.4] : [lo - pad, hi + pad];
    }
    const x = (opt.xLog ? d3.scaleLog() : d3.scaleLinear()).domain(xDom).range([0, iw]);
    const y = (opt.yLog ? d3.scaleLog() : d3.scaleLinear()).domain(yDom).range([ih, 0]).nice();
    this.x = x; this.y = y;
    const g = svg.append("g").attr("transform", `translate(${m.left},${m.top})`);

    // grid + bands + reference lines (recessive)
    g.append("g").attr("class", "grid")
      .call(d3.axisLeft(y).ticks(opt.yLog ? 5 : 6, opt.yLog ? "~g" : undefined).tickSize(-iw).tickFormat(""));
    for (const b of opt.bands || []) {
      const x0 = Math.max(0, x(b.x0)), x1 = Math.min(iw, x(b.x1));
      g.append("rect").attr("class", "band").attr("x", x0).attr("y", 0).attr("width", Math.max(0, x1 - x0)).attr("height", ih);
      if (b.label && x1 - x0 > 7 * b.label.length + 12) g.append("text").attr("class", "band-label").attr("x", x0 + 6).attr("y", 14).text(b.label);
    }
    for (const r of opt.refLines || []) {
      if (r.x !== undefined) {
        g.append("line").attr("class", "refline").attr("x1", x(r.x)).attr("x2", x(r.x)).attr("y1", 0).attr("y2", ih);
        if (r.label) g.append("text").attr("class", "ref-label").attr("x", x(r.x) + 5).attr("y", ih - 8).text(r.label);
      } else {
        g.append("line").attr("class", "refline").attr("x1", 0).attr("x2", iw).attr("y1", y(r.y)).attr("y2", y(r.y));
        if (r.label) g.append("text").attr("class", "ref-label").attr("x", iw - 4).attr("y", y(r.y) - 6).attr("text-anchor", "end").text(r.label);
      }
    }

    // axes
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${ih})`)
      .call(d3.axisBottom(x).ticks(Math.min(8, Math.floor(iw / 70)), opt.xLog ? "~g" : undefined).tickSizeOuter(0));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(opt.yLog ? 5 : 6, opt.yLog ? "~g" : undefined).tickSizeOuter(0));
    g.append("text").attr("class", "axis-label").attr("x", iw).attr("y", ih + 36).attr("text-anchor", "end").text(opt.xLabel || "");
    g.append("text").attr("class", "axis-label").attr("transform", "rotate(-90)").attr("x", 0).attr("y", -44).attr("text-anchor", "end").text(opt.yLabel || "");

    const clip = `clip-${Math.random().toString(36).slice(2)}`;
    svg.append("clipPath").attr("id", clip).append("rect").attr("width", iw).attr("height", ih);
    const plot = g.append("g").attr("clip-path", `url(#${clip})`);

    // uncertainty bands for curves (e.g. seed spread), then curves, then points
    for (const s of vis) {
      if (s.curveBand) {
        plot.append("path").attr("class", "curve-band").attr("fill", s.color)
          .attr("d", d3.area().x((p) => x(p.x)).y0((p) => y(p.lo)).y1((p) => y(p.hi))(s.curveBand));
      }
    }
    for (const s of vis) {
      if (!s.curve) continue;
      const line = d3.line().defined((p) => Number.isFinite(p.y) && (!opt.yLog || p.y > 0)).x((p) => x(p.x)).y((p) => y(p.y));
      plot.append("path").attr("class", `curve ${s.dashed ? "dashed" : ""}`).attr("stroke", s.color)
        .attr("stroke-width", s.width || 2).attr("d", line(s.curve));
    }
    for (const s of vis) {
      if (!s.points) continue;
      const pts = s.points.filter((p) => Number.isFinite(p.y) && (!opt.yLog || p.y > 0));
      if (s.connect) {
        plot.append("path").attr("class", "curve").attr("stroke", s.color).attr("stroke-width", 1.6)
          .attr("d", d3.line().x((p) => x(p.x)).y((p) => y(p.y))(pts));
      }
      const gs = plot.append("g").attr("class", "series").attr("data-id", s.id);
      gs.selectAll("line.err").data(pts.filter((p) => p.err > 0)).join("line").attr("class", "err")
        .attr("stroke", s.color).attr("x1", (p) => x(p.x)).attr("x2", (p) => x(p.x))
        .attr("y1", (p) => y(p.y - p.err)).attr("y2", (p) => y(p.y + p.err));
      gs.selectAll("path.pt").data(pts).join("path").attr("class", "pt")
        .attr("transform", (p) => `translate(${x(p.x)},${y(p.y)})`)
        .attr("d", d3.symbol(SYMBOLS[s.marker || "circle"], s.markerSize || 42))
        .attr("fill", s.hollow ? "var(--surface)" : s.color).attr("stroke", s.color).attr("stroke-width", 1.6);
    }

    // crosshair + tooltip
    const xs = Array.from(new Set(vis.flatMap((s) => (s.points || []).map((p) => p.x)))).sort((a, b) => a - b);
    if (!xs.length) return;
    const cross = g.append("line").attr("class", "crosshair").attr("y1", 0).attr("y2", ih).style("opacity", 0);
    const tip = tooltip();
    const fmtX = opt.xFormat, fmtY = opt.yFormat;
    const show = (event) => {
      const [mx] = d3.pointer(event, g.node());
      const xv = x.invert(Math.max(0, Math.min(iw, mx)));
      const nearest = xs.reduce((a, b) => (Math.abs(b - xv) < Math.abs(a - xv) ? b : a));
      cross.attr("x1", x(nearest)).attr("x2", x(nearest)).style("opacity", 1);
      plot.selectAll("path.pt").classed("hot", (p) => p.x === nearest);
      tip.replaceChildren();
      const head = document.createElement("div");
      head.className = "tt-head";
      head.textContent = `${opt.xName || "T"} = ${fmtX(nearest)}`;
      tip.appendChild(head);
      for (const s of vis) {
        const p = (s.points || []).find((q) => q.x === nearest);
        if (!p) continue;
        const row = document.createElement("div");
        row.className = "tt-row";
        const key = document.createElement("span");
        key.className = "tt-key";
        key.style.background = s.color;
        const val = document.createElement("b");
        val.textContent = fmtY(p.y) + (p.err > 0 ? ` ± ${fmtY(p.err)}` : "");
        const lab = document.createElement("span");
        lab.className = "tt-label";
        lab.textContent = s.label;
        row.append(key, val, lab);
        tip.appendChild(row);
      }
      const box = el.getBoundingClientRect();
      const px = box.left + m.left + x(nearest) + window.scrollX;
      tip.style.left = `${Math.min(px + 14, window.scrollX + document.documentElement.clientWidth - 260)}px`;
      tip.style.top = `${box.top + window.scrollY + m.top + 8}px`;
      tip.classList.add("on");
    };
    const hide = () => {
      cross.style("opacity", 0);
      plot.selectAll("path.pt").classed("hot", false);
      tip.classList.remove("on");
    };
    g.append("rect").attr("class", "hit").attr("width", iw).attr("height", ih).attr("tabindex", 0)
      .on("pointermove", show).on("pointerleave", hide).on("focus", (e) => show({ ...e, clientX: 0 })).on("blur", hide);
  }
}

/** Rolling time-series sparkline on a canvas (for live simulation traces). */
export class Trace {
  constructor(canvas, { color = "#7cc4ff", min = 0, max = 1, length = 400 } = {}) {
    this.c = canvas; this.ctx = canvas.getContext("2d");
    this.color = color; this.min = min; this.max = max; this.length = length; this.data = [];
  }
  push(v) { this.data.push(v); if (this.data.length > this.length) this.data.shift(); }
  clear() { this.data = []; }
  draw() {
    const { c, ctx } = this;
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight;
    if (c.width !== w * dpr) { c.width = w * dpr; c.height = h * dpr; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (this.data.length < 2) return;
    ctx.strokeStyle = this.color; ctx.lineWidth = 1.6; ctx.beginPath();
    this.data.forEach((v, i) => {
      const px = (i / (this.length - 1)) * w;
      const py = h - ((v - this.min) / (this.max - this.min)) * (h - 4) - 2;
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    });
    ctx.stroke();
  }
}
