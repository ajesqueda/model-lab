// model-lab front end: plain JavaScript, charts drawn as SVG, no outside libraries.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { x: null, y: null, truth: null, xName: "x", yName: "y", parsed: null,
                specs: [], result: null, focus: null };

// ---------------------------------------------------------------- helpers
async function api(path, body, form) {
  const res = await fetch(path, form ? { method: "POST", body: form }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    throw new Error(Array.isArray(d) ? d.map((e) => e.msg).join("; ") : d || res.statusText);
  }
  return data;
}
function showError(id, err) { const el = $(id); el.textContent = err ? String(err.message || err) : ""; el.hidden = !err; }
const fmt = (v, digits = 3) => (v === null || v === undefined || !isFinite(v)) ? "—"
  : Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(2) : v.toFixed(digits);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function reveal(...ids) { ids.forEach((id) => { $(id).hidden = false; }); }

// ---------------------------------------------------------------- charts
const SVG = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}
function niceTicks(lo, hi, count = 5) {
  const step0 = (hi - lo) / count || 1;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-12; t += step) out.push(+t.toFixed(10));
  return out;
}
// 1, 2, 5 × 10^k ticks between two log10 values.
function logTicks(lo, hi) {
  const out = [];
  for (let p = Math.floor(lo); p <= Math.ceil(hi); p++) {
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** p;
      if (Math.log10(v) >= lo - 1e-9 && Math.log10(v) <= hi + 1e-9) out.push(v);
    }
  }
  return out;
}
// A plot area with axes. Returns scale functions and the group to draw in.
function frame(svg, xDomain, yDomain, { xLabel = "", yLabel = "", logY = false } = {}) {
  svg.innerHTML = "";
  const [W, H] = svg.viewBox.baseVal ? [svg.viewBox.baseVal.width, svg.viewBox.baseVal.height] : [760, 340];
  const m = { l: 58, r: 16, t: 14, b: 40 };
  const ty = (v) => (logY ? Math.log10(Math.max(v, 1e-12)) : v);
  const [y0, y1] = [ty(yDomain[0]), ty(yDomain[1])];
  const sx = (v) => m.l + ((v - xDomain[0]) / (xDomain[1] - xDomain[0] || 1)) * (W - m.l - m.r);
  const sy = (v) => H - m.b - ((ty(v) - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  const g = el("g", {}, svg);
  const clipId = `clip-${svg.id}`;
  el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b },
     el("clipPath", { id: clipId }, el("defs", {}, svg)));
  el("line", { class: "axis", x1: m.l, y1: H - m.b, x2: W - m.r, y2: H - m.b }, g);
  el("line", { class: "axis", x1: m.l, y1: m.t, x2: m.l, y2: H - m.b }, g);
  for (const t of niceTicks(xDomain[0], xDomain[1])) {
    el("text", { x: sx(t), y: H - m.b + 16, "text-anchor": "middle" }, g).textContent = +t.toPrecision(4);
  }
  const yt = logY ? logTicks(y0, y1) : niceTicks(yDomain[0], yDomain[1]);
  for (const t of yt) {
    el("line", { x1: m.l, x2: W - m.r, y1: sy(t), y2: sy(t), stroke: "#f0f0f3" }, g);
    el("text", { x: m.l - 6, y: sy(t) + 4, "text-anchor": "end" }, g).textContent = logY ? fmt(t, 2) : +t.toPrecision(4);
  }
  el("text", { x: (W + m.l) / 2, y: H - 6, "text-anchor": "middle" }, g).textContent = xLabel;
  el("text", { x: 14, y: (H - m.b) / 2, transform: `rotate(-90 14 ${(H - m.b) / 2})`, "text-anchor": "middle" }, g).textContent = yLabel;
  // what's drawn next goes in a group clipped to the plot area, so a curve that
  // shoots off the chart leaves through its edge instead of being flattened
  return { sx, sy, g: el("g", { "clip-path": `url(#${clipId})` }, svg), W, H, m };
}
function line(f, xs, ys, attrs) {
  const pts = xs.map((x, i) => [x, ys[i]]).filter(([, y]) => y !== null && isFinite(y));
  if (pts.length < 2) return;
  el("path", { d: pts.map(([x, y], i) => `${i ? "L" : "M"}${f.sx(x)},${f.sy(y)}`).join(""), fill: "none", ...attrs }, f.g);
}
function extent(values) {
  const v = values.filter((a) => a !== null && isFinite(a));
  return [Math.min(...v), Math.max(...v)];
}
function pad([a, b], frac = 0.06) { const d = (b - a) || 1; return [a - d * frac, b + d * frac]; }

// ---------------------------------------------------------------- 1. data
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach((o) => o.setAttribute("aria-selected", o === b));
  $("tab-sample").hidden = b.dataset.tab !== "sample";
  $("tab-csv").hidden = b.dataset.tab !== "csv";
}));

(async function loadSamples() {
  const res = await fetch("/api/samples");
  const kinds = await res.json();
  $("sample-kind").innerHTML = Object.entries(kinds)
    .map(([k, t]) => `<option value="${k}"${k === "curve" ? " selected" : ""}>${esc(t)}</option>`).join("");
})();

$("make-sample").addEventListener("click", async () => {
  try {
    showError("data-error");
    const s = await api("/api/sample", { kind: $("sample-kind").value, n: +$("sample-n").value,
      noise: +$("sample-noise").value, seed: +$("sample-seed").value });
    await useData(s.x, s.y, s.truth, s.x_name, s.y_name);
  } catch (e) { showError("data-error", e); }
});

$("csv-file").addEventListener("change", async (ev) => {
  const file = ev.target.files[0];
  if (file) { $("csv-text").value = await file.text(); $("parse-csv").click(); }
});
$("parse-csv").addEventListener("click", async () => {
  try {
    showError("data-error");
    state.parsed = await api("/api/parse-csv", { text: $("csv-text").value });
    const opts = state.parsed.columns.map((c, i) => `<option value="${i}">${esc(c)}</option>`).join("");
    $("col-x").innerHTML = opts; $("col-y").innerHTML = opts;
    $("col-y").value = String(Math.min(1, state.parsed.columns.length - 1));
    ["col-x", "col-y", "use-columns"].forEach((id) => { $(id).disabled = false; });
  } catch (e) { showError("data-error", e); }
});
$("use-columns").addEventListener("click", async () => {
  const cols = state.parsed.columns;
  const xi = +$("col-x").value, yi = +$("col-y").value;
  if (xi === yi) { showError("data-error", "choose two different columns"); return; }
  try {
    showError("data-error");
    await useData(state.parsed.data[cols[xi]], state.parsed.data[cols[yi]], null, cols[xi], cols[yi]);
  } catch (e) { showError("data-error", e); }
});

async function useData(x, y, truth, xName, yName) {
  const s = await api("/api/summary", { x, y });
  Object.assign(state, { x, y, truth, xName, yName, result: null, focus: null });
  renderSummary(s);
  reveal("summary", "models");
  ["results", "insight", "upload"].forEach((id) => { $(id).hidden = true; });
  $("summary").scrollIntoView({ behavior: "smooth" });
}

// ---------------------------------------------------------------- 2. summary
function renderSummary(s) {
  const card = (k, v, sub = "") => `<div class="card"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${sub}</div></div>`;
  const col = (name, d) => card(esc(name), fmt(d.mean, 2), `median ${fmt(d.median, 2)} · sd ${fmt(d.std, 2)}<br>range ${fmt(d.min, 2)} to ${fmt(d.max, 2)}`);
  $("summary-cards").innerHTML =
    card("Rows", s.n, s.dropped ? `${s.dropped} incomplete row${s.dropped === 1 ? "" : "s"} dropped` : "all complete") +
    col(`${state.xName} (input)`, s.x) + col(`${state.yName} (target)`, s.y) +
    card("Correlation", fmt(s.correlation, 2), Math.abs(s.correlation) > 0.7 ? "strong straight-line link"
      : Math.abs(s.correlation) > 0.3 ? "moderate" : "weak or not straight") +
    card("Noise estimate (σ²)", fmt(s.noise_variance_estimate), "from neighbouring points, no model");
  const xs = state.x.map(Number), ys = state.y.map(Number);
  const pairs = xs.map((x, i) => [x, ys[i]]).filter(([a, b]) => isFinite(a) && isFinite(b));
  const f = frame($("scatter"), pad(extent(pairs.map((p) => p[0]))), pad(extent(pairs.map((p) => p[1]))),
    { xLabel: state.xName, yLabel: state.yName });
  for (const [a, b] of pairs) el("circle", { cx: f.sx(a), cy: f.sy(b), r: 3, fill: "#1d1d1f", opacity: 0.55 }, f.g);
}

// ---------------------------------------------------------------- 3. models + 4. results
function chosenSpecs() {
  const specs = [];
  document.querySelectorAll(".model").forEach((row) => {
    const box = row.querySelector("input[type=checkbox]");
    if (!box.checked) return;
    const spec = { kind: box.dataset.kind };
    row.querySelectorAll("input[data-param]").forEach((p) => { spec[p.dataset.param] = +p.value; });
    specs.push(spec);
  });
  return specs;
}
$("analyze").addEventListener("click", () => runAnalysis(null));

async function runAnalysis(focus) {
  try {
    showError("model-error");
    const specs = focus === null ? chosenSpecs() : state.specs;
    if (!specs.length) throw new Error("pick at least one model");
    $("analyze").disabled = true;
    const r = await api("/api/analyze", { x: state.x, y: state.y, models: specs,
      seed: +$("split-seed").value, focus, truth: state.truth });
    Object.assign(state, { specs, result: r, focus: r.focus });
    renderResults(r); renderInsight(r);
    reveal("results", "insight", "upload");
    if (focus === null) $("results").scrollIntoView({ behavior: "smooth" });
  } catch (e) { showError("model-error", e); }
  finally { $("analyze").disabled = false; }
}

function renderResults(r) {
  $("results-table").querySelector("tbody").innerHTML = r.results.map((row) => `
    <tr class="${row.index === r.winner ? "winner" : ""}">
      <td>${esc(row.label)}</td><td>${fmt(row.train)}</td><td>${fmt(row.val)}</td>
      <td class="${row.test === null ? "hidden" : ""}" title="${row.test === null ? "Not looked at: the test set is checked once, for the chosen model only" : ""}">${row.test === null ? "hidden" : fmt(row.test)}</td>
      <td>${fmt(row.val - row.train)}</td>
      <td><input type="radio" name="focus" value="${row.index}" ${row.index === r.focus ? "checked" : ""} aria-label="Inspect ${esc(row.label)}"></td>
    </tr>`).join("");
  document.querySelectorAll("input[name=focus]").forEach((b) =>
    b.addEventListener("change", () => runAnalysis(+b.value)));
  const w = r.results[r.winner];
  $("results-note").innerHTML = `Split: ${r.split.train} training, ${r.split.validation} validation, ${r.split.test} test rows.
    <b>${esc(w.label)}</b> has the lowest validation loss, so it's chosen, and only its test loss is shown:
    choosing by test loss would turn the test set into a second validation set and make the reported number optimistic.
    Noise floor σ² ≈ ${fmt(r.noise_floor)} (${esc(r.noise_floor_source)}).`;

  const s = r.sweep;
  // a log axis is padded by multiplying, not adding (adding can go below zero)
  const [lo, hi] = extent([...s.train, ...s.val]);
  const f = frame($("sweep"), [0, Math.max(...s.degrees)], [Math.max(lo / 1.6, 1e-12), hi * 1.6],
    { xLabel: "polynomial degree (more flexible →)", yLabel: "MSE (log scale)", logY: true });
  line(f, s.degrees, s.train, { stroke: "var(--train)", "stroke-width": 2.5 });
  line(f, s.degrees, s.val, { stroke: "var(--val)", "stroke-width": 2.5 });
  s.degrees.forEach((d, i) => {
    el("circle", { cx: f.sx(d), cy: f.sy(s.train[i]), r: 3.5, fill: "var(--train)" }, f.g);
    el("circle", { cx: f.sx(d), cy: f.sy(s.val[i]), r: 3.5, fill: "var(--val)" }, f.g);
  });
  const bx = f.sx(s.chosen_by_validation);
  el("line", { x1: bx, x2: bx, y1: f.m.t, y2: f.H - f.m.b, stroke: "var(--val)", "stroke-dasharray": "4 4" }, f.g);
  el("text", { x: bx + 5, y: f.m.t + 12 }, f.g).textContent = `validation picks ${s.chosen_by_validation}`;
  el("text", { x: f.W - f.m.r - 4, y: f.m.t + 12, "text-anchor": "end", fill: "var(--train)" }, f.g).textContent = "— training";
  el("text", { x: f.W - f.m.r - 4, y: f.m.t + 28, "text-anchor": "end", fill: "var(--val)" }, f.g).textContent = "— validation";
  $("sweep-note").textContent = `Training loss keeps falling as the degree grows (it would pick degree ${s.chosen_by_training}). `
    + `Validation loss falls, then rises once the curve starts fitting noise, and picks degree ${s.chosen_by_validation}. `
    + `(The sweep tries every degree on its own; the table above compares only the models you ticked.)`;
}

// ---------------------------------------------------------------- 5. insight
function renderInsight(r) {
  const ins = r.insight, d = ins.diagnosis;
  $("insight-title").textContent = ins.label;
  const cls = d.verdict.startsWith("bias") ? "bias" : d.verdict.startsWith("variance") ? "variance"
    : d.verdict.startsWith("near") ? "floor" : "ok";
  const row = r.results[r.focus];
  $("diagnosis").className = `callout ${cls}`;
  $("diagnosis").innerHTML = `<b>Diagnosis: ${esc(d.verdict)}</b>${esc(d.advice)}
    <div class="hint">training ${fmt(row.train)} · validation ${fmt(row.val)} · gap ${fmt(d.gap)} · noise floor ${fmt(r.noise_floor)}</div>`;
  drawFit(r);

  const b = ins.bootstrap;
  if (ins.decomposition) {
    const dc = ins.decomposition, total = dc.expected;
    const bar = (name, v, color) => `<div class="bar"><span>${name}</span><div style="width:${Math.max(1, 100 * v / total)}%;background:${color}"></div><span>${fmt(v)}</span></div>`;
    $("decomposition").innerHTML = `<h3>Where the error comes from (${b.runs} retrainings on ${esc(b.method)})</h3>
      <div class="bars">${bar("bias²", dc.bias2, "var(--warn)")}${bar("variance", dc.variance, "var(--bad)")}${bar("noise σ²", dc.noise, "#a1a1a6")}</div>
      <p class="hint">Expected squared error on new data ≈ bias² + variance + σ² = ${fmt(total)}.
      Bias² is how far the <i>average</i> of the retrained fits sits from the true curve; variance is how much the fits disagree with each other.</p>`;
  } else {
    $("decomposition").innerHTML = `<h3>How much the fit wobbles (${b.runs} retrainings on ${esc(b.method)})</h3>
      <p>Average variance of the fitted curve across the training range: <b>${fmt(b.variance)}</b>.</p>
      <p class="hint">Bias needs the true curve, which real data doesn't come with, so it isn't measured here:
      the training/validation pattern above is the evidence. Generate a sample to see bias² measured exactly.</p>`;
  }

  const c = ins.coefficients;
  if (!c) { $("coefficients").innerHTML = ""; return; }
  const rows = c.names.map((n, i) => `<tr><td>${n}</td><td>${fmt(c.coef[i], 4)}</td><td>${fmt(c.se[i], 4)}</td></tr>`).join("");
  const matrix = c.cov.map((r2, i) => `<tr><th>${c.names[i]}</th>${r2.map((v) => `<td>${fmt(v, 4)}</td>`).join("")}</tr>`).join("");
  $("coefficients").innerHTML = `<h3>Coefficients and how much they'd wobble</h3>
    <table><thead><tr><th>Term</th><th>Estimate</th><th>Standard error</th></tr></thead><tbody>${rows}</tbody></table>
    ${c.warning ? `<p class="warn">${esc(c.warning)} (condition number ${fmt(c.condition_number, 0)})</p>` : ""}
    <details><summary>Covariance matrix σ̂²(XᵀX)⁻¹</summary>
      <table class="matrix"><thead><tr><th></th>${c.names.map((n) => `<th>${n}</th>`).join("")}</tr></thead><tbody>${matrix}</tbody></table>
      <p class="hint">Row and column <i>i</i> belong to coefficient <i>i</i>: the intercept first, then x, x², ….
      The diagonal holds each coefficient's variance (its square root is the standard error).
      Off the diagonal are covariances between two coefficients, not variances.
      σ̂² = ${fmt(c.sigma2)} is the training residuals' variance.</p>
    </details>
    <p class="hint">The shaded band on the chart is ±2 standard errors of the fitted curve, √(x₀ᵀ C x₀) at each new x₀.
    It's narrowest near the middle of the training x's and widens fast outside the training range: extrapolating is risky.</p>`;
}

function drawFit(r, custom) {
  const ins = r.insight, xs = r.x, ys = r.y, grid = ins.grid;
  // the y-range follows the data (not the curve, which can shoot off outside the training range)
  const [ylo, yhi] = pad(extent(ys), 0.25);
  const f = frame($("fit"), [grid[0], grid[grid.length - 1]], [ylo, yhi],
    { xLabel: state.xName, yLabel: state.yName });
  const [a, b] = ins.train_range;
  el("rect", { x: f.sx(a), y: f.m.t, width: f.sx(b) - f.sx(a), height: f.H - f.m.t - f.m.b, fill: "#f5f5f7" }, f.g);
  el("text", { x: f.sx(a) + 4, y: f.m.t + 12 }, f.g).textContent = "training range";
  if (ins.band) {
    const up = grid.map((g, i) => `${f.sx(g)},${f.sy(ins.curve[i] + 2 * ins.band[i])}`);
    const dn = grid.map((g, i) => `${f.sx(g)},${f.sy(ins.curve[i] - 2 * ins.band[i])}`).reverse();
    el("polygon", { points: [...up, ...dn].join(" "), fill: "var(--blue)", opacity: 0.13 }, f.g);
  }
  const split = r.points;
  const colors = { train: "var(--train)", validation: "var(--val)", test: "var(--test)" };
  for (const [part, idx] of Object.entries(split)) {
    for (const i of idx) el("circle", { cx: f.sx(xs[i]), cy: f.sy(ys[i]), r: 3, fill: colors[part], opacity: 0.6 }, f.g);
  }
  if (ins.truth_curve) line(f, grid, ins.truth_curve, { stroke: "var(--truth)", "stroke-width": 2, "stroke-dasharray": "6 5" });
  line(f, grid, ins.curve, { stroke: "var(--ink)", "stroke-width": 2.5 });
  if (custom) line(f, custom.grid, custom.curve, { stroke: "var(--test)", "stroke-width": 2.5, "stroke-dasharray": "2 4" });
  $("fit-legend").innerHTML = [
    ["var(--train)", "training rows"], ["var(--val)", "validation rows"], ["var(--test)", "test rows"],
    ["var(--ink)", "fitted curve"], ...(ins.band ? [["rgba(0,113,227,.25)", "±2 standard errors"]] : []),
    ...(ins.truth_curve ? [["var(--truth)", "true curve (dashed)"]] : []),
    ...(custom ? [["var(--test)", "your model (dotted)"]] : []),
  ].map(([c2, t]) => `<span><i style="background:${c2}"></i>${t}</span>`).join("");
}

// ---------------------------------------------------------------- 6. upload
$("model-file").addEventListener("change", () => { $("score-upload").disabled = !$("model-file").files.length; });
$("score-upload").addEventListener("click", async () => {
  try {
    showError("upload-error");
    const form = new FormData();
    form.append("file", $("model-file").files[0]);
    form.append("payload", JSON.stringify({ x: state.result.x, y: state.result.y, models: state.specs, seed: +$("split-seed").value }));
    const u = await api("/api/score-upload", null, form);
    $("upload-result").innerHTML = `<p><b>${esc(u.description)}</b></p>
      <table><thead><tr><th>Your model</th><th>Training rows MSE</th><th>Validation MSE</th><th>Test MSE</th></tr></thead>
      <tbody><tr><td>${u.wins ? "beats every model above on validation" : "doesn't beat the best model above"}</td>
      <td>${fmt(u.train)}</td><td>${fmt(u.val)}</td><td class="${u.test === null ? "hidden" : ""}">${u.test === null ? "hidden" : fmt(u.test)}</td></tr></tbody></table>
      <p class="hint">Best built-in validation MSE: ${fmt(u.best_builtin_val)}. The test loss is shown only if your model wins on validation.
      Your model was trained elsewhere, so "training rows" is just its loss on this split's training part.</p>`;
    drawFit(state.result, u);
  } catch (e) { showError("upload-error", e); }
});

// ---------------------------------------------------------------- demo mode
// Open /?demo to run the whole flow on a generated sample, for a first look.
if (new URLSearchParams(location.search).has("demo")) {
  window.addEventListener("load", async () => {
    await new Promise((r) => setTimeout(r, 300));
    $("make-sample").click();
    await new Promise((r) => setTimeout(r, 900));
    document.querySelector("[data-kind=ridge]").checked = true;
    document.querySelector("[data-kind=knn]").checked = true;
    runAnalysis(null);
  });
}
