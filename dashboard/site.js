/* Green Building Assistant: a Building view and one tab per model (M1–M4), sharing one building and one meter picker.
   Every number comes from the API (src/green_building/api/site.py, app.py, /api/v1); nothing is hardcoded. */
"use strict";

// ------------------------------------------------------------------ formatting
const isNum = v => v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v));
function nf(v, d = 1) {
  if (!isNum(v)) return "—";
  let x = Number(v);
  if (Math.abs(x) < 0.5 * Math.pow(10, -d)) x = 0;          // never "-0"
  return x.toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: 0 });
}
const nfix = (v, d = 2) => { if (!isNum(v)) return "—"; let x = Number(v); if (Math.abs(x) < 0.5 * Math.pow(10, -d)) x = 0; return x.toFixed(d); };
const pct = (v, d = 0) => isNum(v) ? `${nfix(Number(v) * 100, d)}%` : "—";
function ordinal(v) {
  if (!isNum(v)) return "—";
  const n = Math.round(Number(v)), m100 = n % 100, m10 = n % 10;
  const suf = (m100 >= 11 && m100 <= 13) ? "th" : m10 === 1 ? "st" : m10 === 2 ? "nd" : m10 === 3 ? "rd" : "th";
  return `${n}${suf}`;
}
const plural = (n, one, many = one + "s") => `${nf(n, 0)} ${Number(n) === 1 ? one : many}`;
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s;
const alpha = (hex, a) => hex.startsWith("#") && hex.length === 7 ? hex + Math.round(a * 255).toString(16).padStart(2, "0") : hex;
async function api(p, opts) {
  let r;
  try { r = await fetch(p, opts); } catch (e) { throw new Error("The API could not be reached"); }
  let body = null;
  try { body = await r.json(); } catch (e) { /* non-JSON */ }
  if (!r.ok) {
    if (r.status === 401 && opts?.headers?.["X-API-Key"] === inferenceApiKey) inferenceApiKey = "";
    const d = body && body.detail;
    const msg = Array.isArray(d) ? d.map(x => x.msg || JSON.stringify(x)).join("; ") : (d || r.statusText || `HTTP ${r.status}`);
    const err = new Error(msg); err.status = r.status; throw err;
  }
  return body;
}
// Keep inference credentials in memory only; never persist or log them.
let inferenceApiKey = "";
const post = body => {
  if (!inferenceApiKey) {
    const entered = window.prompt("Enter your Green Building Assistant API key:");
    if (!entered || !entered.trim()) throw new Error("An API key is required to run inference");
    inferenceApiKey = entered.trim();
  }
  return { method: "POST", headers: { "Content-Type": "application/json", "X-API-Key": inferenceApiKey }, body: JSON.stringify(body) };
};

const METERS = ["electricity", "chilledwater", "steam", "hotwater", "gas", "water", "irrigation", "solar"];
const METER_COLOR = Object.fromEntries(METERS.map((m, i) => [m, `--s${i + 1}`]));   // fixed slot per meter, never by rank
const BAND_LABEL = { efficient: "efficient", typical: "typical", inefficient: "inefficient", uncertain: "uncertain", check_data: "check data" };
const unitPerM2 = u => u === "kWh" ? "kWh/m²/yr" : "native units/m²/yr";
const UNIT_NOTE = "Chilled and hot water are kWh at the checked sites and native units elsewhere; steam, gas, water and irrigation are in native units.";

// ------------------------------------------------------------------ plain-language tooltips (every metric)
const TIPS = {
  buildings: "Buildings in the Building Data Genome 2 dataset.",
  meters: "Kinds of meter (electricity, chilled water, steam, …); different meters are never added together.",
  recs: "Actions suggested by the assistant, each backed by evidence from one or more of the four models.",
  checkdata: "Meters Model 1 does not rank: use per m² more than 5 times the peers' median (more likely a metering or floor-area error than a real difference), or no valid readings in 2016 (dead all year or zero use; left out of the peer groups).",
  percentile: "The share of similar buildings that use more energy per m² than this one: higher is better.",
  band: "Efficient = top third of its peers, typical = middle third, inefficient = bottom third.",
  intensity: "Energy used in 2016 divided by floor area.",
  mae: "How far off the forecast is on average, in the meter's own unit, ignoring whether it is too high or too low.",
  nmae: "The average forecast error divided by the building's normal use: 5% means off by 5% of normal use.",
  persistence: "The simplest forecast: use will be the same as the last reading.",
  share: "Of a year of typical weather, the part of modelled use that goes to heating, to cooling, and to everything else.",
  kpi: "Compared with the 75th percentile of similar buildings: 3 in 4 of them are at or below that value.",
  priority: "How strongly the assistant suggests the action: an expert score for the action mixed with how strong the evidence is. Not a savings estimate.",
  bandagree: "The share of buildings that are in the same band (efficient, typical, inefficient) in 2017 as in 2016.",
  energystar: "How well the efficiency ranking agrees with ENERGY STAR scores, which were never used to build it (rank correlation, 1 = same order).",
  ablation: "The same model trained with and without the building's other meters, extra weather and building details; the difference is what those inputs bring.",
  caught: "The share of anomalies planted into real readings that the detector noticed (at least one flagged hour).",
  falarm: "The share of normal hours the detector flags anyway. Lower is better.",
  cvrmse: "The model's typical daily error divided by average daily use; big misses count more. Lower is better.",
  reliable: "Buildings whose temperature model is off by at most 30% on days it was not fitted on (2017 H1).",
  balance: "The outdoor temperature at which heating (below it) or cooling (above it) switches on in the model.",
  episodes: "A run of hours where use departs from what was expected, with its type (spike, drop, level shift, …).",
};
const tip = (text, key) => `<span class="term" tabindex="0" data-tip="${esc(TIPS[key])}">${text}</span>`;

// ------------------------------------------------------------------ state + routing (#<view>/<building>/<meter>)
// Tabs and views are registered by the modules in dashboard/js/ (models.js, live.js, pipeline.js, mlops.js); this core
// file and js/boot.js never list them, so two people can add tabs without touching the same file.
const TABS = [];   // [top-level key, label, href, order]
const VIEW = {};   // view key (the #hash) -> { fn(el, ctx), top, picker }
function registerTab(key, label, order, href = `#${key}`) { TABS.push([key, label, href, order]); TABS.sort((a, b) => a[3] - b[3]); }
function registerView(key, fn, { top = key, picker = true } = {}) { VIEW[key] = { fn, top, picker }; }
const topTab = v => (VIEW[v] || {}).top || v;
const state = { view: "building", building: null, meter: "electricity", horizon: 1, start: null, inject: "level_shift", pickSite: "", pickUsage: "", cache: {} };
function readHash() {
  const [v, b, m] = location.hash.replace(/^#/, "").split("/").map(decodeURIComponent);
  state.view = VIEW[v] ? v : "building";
  if (b) state.building = b;
  if (m && METERS.includes(m)) state.meter = m;
}
function writeHash() {
  const h = state.building && (VIEW[state.view] || {}).picker !== false ? `#${state.view}/${encodeURIComponent(state.building)}/${state.meter}` : `#${state.view}`;
  if (location.hash !== h) history.replaceState(null, "", h);
}
const once = (k, f) => state.cache[k] || (state.cache[k] = f().catch(e => { delete state.cache[k]; throw e; }));
const portfolio = () => once("portfolio", () => api("/api/site/portfolio?meter=electricity"));
const modelTab = k => once(`model:${k}`, () => api(`/api/site/model/${k}`));
const buildingList = () => once("buildings", () => api("/api/buildings"));
// Buildings with all four model outputs on at least one meter, and what each other meter lacks
// (reports/platform/building_coverage.json). null when the file is missing: then nothing is filtered.
const coverage = () => once("coverage", () => api("/api/v1/platform/coverage").catch(() => null));
const COVER_TEXT = { m1: "no efficiency band", m2: "no test-period forecasts", m3: "no anomaly detector", m4: "no performance model" };
const bundle = id => once(`b:${id}`, () => api(`/api/site/building/${encodeURIComponent(id)}`));

// ------------------------------------------------------------------ charts
const charts = {};
function chart(id, cfg) {
  if (charts[id]) charts[id].destroy();
  const el = document.getElementById(id);
  if (!el) return null;
  charts[id] = new Chart(el, cfg);
  return charts[id];
}
function chartDefaults() {
  Chart.defaults.font.family = "Inter, ui-sans-serif, system-ui, sans-serif";
  Chart.defaults.font.size = 12;
  Chart.defaults.color = css("--ink-2");
  Chart.defaults.borderColor = css("--grid");
  Chart.defaults.animation = false;
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.plugins.legend.display = false;   // legends are HTML above each chart
}
const COLOR = () => ({ model: css("--accent"), guess: css("--guess"), ink: css("--ink") });
const legendHtml = items => `<div class="legend">${items.map(([label, color, kind]) =>
  `<span><i class="${kind || "box"}" style="${kind === "line" || kind === "dash" ? `color:${color}` : `background:${color}`}"></i>${esc(label)}</span>`).join("")}</div>`;
const hourKey = ts => String(ts).slice(0, 13).replace("T", " ") + ":00";
const hourLabel = s => { const d = new Date(String(s).replace(" ", "T")); return isNaN(d) ? s : d.toLocaleString("en-GB", { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }); };
const tickHours = labels => ({ maxRotation: 0, autoSkip: false, callback(v) { const l = labels[v] || ""; return l.endsWith(" 00:00") ? new Date(l.slice(0, 10) + "T12:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric" }) : null; } });

// shaded, labelled spans on an hourly line chart: items [{start, end, label, color}]
const spanPlugin = {
  id: "spans",
  beforeDatasetsDraw(c, args, o) {
    const items = (o && o.items) || [];
    if (!items.length) return;
    const { ctx, chartArea: a, scales: { x } } = c, labels = c.data.labels, step = x.getPixelForValue(1) - x.getPixelForValue(0);
    ctx.save();
    let lastRight = -1e9, row = 0;
    items.forEach(e => {
      let i0 = labels.indexOf(e.start), i1 = labels.indexOf(e.end);
      if (i0 < 0) i0 = e.start < labels[0] ? 0 : -1;
      if (i1 < 0) i1 = e.end > labels[labels.length - 1] ? labels.length - 1 : -1;
      if (i0 < 0 || i1 < 0) return;
      const x0 = x.getPixelForValue(i0) - step / 2, x1 = x.getPixelForValue(i1) + step / 2;
      ctx.fillStyle = e.color; ctx.fillRect(x0, a.top, Math.max(3, x1 - x0), a.bottom - a.top);
      if (e.label) {
        ctx.font = "600 11px Inter, system-ui, sans-serif";
        const w = ctx.measureText(e.label).width;
        row = x0 < lastRight + 4 ? (row + 1) % 3 : 0;          // stagger labels that would overlap
        ctx.fillStyle = css("--ink"); ctx.textAlign = "left";
        ctx.fillText(e.label, Math.min(x0 + 2, a.right - w), a.top + 11 + row * 13);
        lastRight = Math.max(lastRight, x0 + w);
      }
    });
    ctx.restore();
  }
};
const episodeSpans = (eps, withLabel) => eps.map(e => ({ start: hourKey(e.start), end: hourKey(e.end), label: withLabel ? String(e.type).replace(/_/g, " ") : "",
  color: alpha(COLOR().model, e.severity === "high" ? .32 : e.severity === "medium" ? .22 : .14) }));

// Horizontal bars across all meters: model in the accent colour, the simple guess in grey; weak meters labelled "weak".
function hbar(id, { labels, sets, fmt = v => nfix(v, 2), axis, max, weak = [], weakText = "weak" }) {
  const C = COLOR(), el = document.getElementById(id);
  if (!el) return;
  el.parentElement.style.height = `${Math.max(110, labels.length * (12 * sets.length + 14) + 56)}px`;
  chart(id, {
    type: "bar",
    data: { labels: labels.map((l, i) => weak[i] ? `${l} · ${weakText}` : l),
            datasets: sets.map(s => ({ label: s.label, data: s.data, backgroundColor: C[s.kind || "model"], borderRadius: 3, barPercentage: .92, categoryPercentage: .78 })) },
    options: { indexAxis: "y",
      plugins: { tooltip: { callbacks: { label: c => `${c.dataset.label}: ${isNum(c.raw) ? fmt(c.raw) : "not available"}` } } },
      scales: { x: { beginAtZero: true, max, title: { display: true, text: axis }, ticks: { maxTicksLimit: 6, callback: v => fmt(v) } },
                y: { grid: { display: false }, ticks: { autoSkip: false, color: c => weak[c.index] ? css("--critical") : css("--ink-2") } } } }
  });
}

// ------------------------------------------------------------------ shared picker (building + meter), above every tab
async function loadContext() {
  if (!state.building) state.building = state.view === "mlops" ? ((await driftOptions()).default.building_id || (await portfolio()).default_building)
    : (await portfolio()).default_building;
  const cov = await coverage();
  if (cov && !cov.buildings[state.building]) state.building = (await portfolio()).default_building;   // not enough data: open the default instead
  let b;
  try { b = await bundle(state.building); }
  catch (e) { state.building = (await portfolio()).default_building; b = await bundle(state.building); }   // unknown id in the URL
  const meters = b.meters.map(m => m.meter);
  const complete = (cov && cov.buildings[b.building_id] || {}).complete || [];
  // only move off the current meter when it has no data or lacks a model output
  if (!meters.includes(state.meter) || (complete.length && !complete.includes(state.meter)))
    state.meter = complete.includes("electricity") ? "electricity" : complete[0] || (meters.includes("electricity") ? "electricity" : meters[0]);
  return { b, cov, mi: b.meters.find(m => m.meter === state.meter) || {} };
}
function renderPicker({ b, cov }) {
  const el = document.getElementById("gpick");
  const has = Object.fromEntries(b.meters.map(m => [m.meter, m]));
  const covB = cov && cov.buildings[b.building_id], lacks = name => covB && (covB.missing || {})[name];
  const chip = name => !has[name]   // every meter has a tab: no meter, or a meter without all four model outputs, is disabled
    ? `<button class="chip" disabled aria-pressed="false" title="${esc(b.building_id)} has no ${esc(name)} meter in BDG2, so there is no data to show">
        <span class="dot" style="background:var(${METER_COLOR[name]})"></span>${esc(name)}<span class="u">no meter</span></button>`
    : lacks(name)
    ? `<button class="chip" disabled aria-pressed="false" title="${esc(b.building_id)}'s ${esc(name)} meter does not have enough data: ${esc(lacks(name).map(k => COVER_TEXT[k] || k).join(", "))}">
        <span class="dot" style="background:var(${METER_COLOR[name]})"></span>${esc(name)}<span class="u">not enough data</span></button>`
    : `<button class="chip" aria-pressed="${name === state.meter}" data-meter="${esc(name)}">
        <span class="dot" style="background:var(${METER_COLOR[name]})"></span>${esc(name)}<span class="u">${esc(has[name].unit)}</span></button>`;
  el.innerHTML = `<div class="gpick-in">
      <label class="fsel"><span>Site</span><select id="g-site" aria-label="Filter buildings by site"><option value="">All sites</option></select></label>
      <label class="fsel"><span>Usage</span><select id="g-usage" aria-label="Filter buildings by usage"><option value="">All usages</option></select></label>
      <label class="bsel"><span>Building</span><select id="g-select" aria-label="Building"><option value="${esc(b.building_id)}">${esc(b.building_id)}</option></select></label>
      <input type="search" id="g-search" list="g-list" placeholder="…or type an id" aria-label="Search a building" autocomplete="off">
      <datalist id="g-list"></datalist>
      <div class="chips" role="group" aria-label="Meter">${METERS.map(chip).join("")}</div>
      <span class="muted small" id="g-msg"></span></div>`;
  const siteSel = document.getElementById("g-site"), useSel = document.getElementById("g-usage"), bSel = document.getElementById("g-select");
  const usageOf = x => x.usage ?? "Usage not recorded";
  // Building dropdown: filtered by the Site / Usage dropdowns, grouped by usage, each entry with its meters
  const fill = bl => {
    const rows = bl.filter(x => (!state.pickSite || x.site_id === state.pickSite) && (!state.pickUsage || usageOf(x) === state.pickUsage));
    const groups = {};
    rows.forEach(x => (groups[usageOf(x)] ||= []).push(x));
    const cur = rows.some(x => x.building_id === state.building) ? "" : `<option value="${esc(state.building)}">${esc(state.building)} (not in this filter)</option>`;
    bSel.innerHTML = cur + (rows.length ? Object.keys(groups).sort().map(g => `<optgroup label="${esc(g)} (${groups[g].length})">${groups[g].map(x =>
      `<option value="${esc(x.building_id)}">${esc(x.building_id)} · ${esc(((cov && cov.buildings[x.building_id] || {}).complete || x.meters || []).join(", "))}</option>`).join("")}</optgroup>`).join("")
      : `<option value="" disabled>No building matches these filters</option>`);
    bSel.value = state.building;
  };
  buildingList().then(all => {
    const bl = cov ? all.filter(x => cov.buildings[x.building_id]) : all;   // only buildings with enough data for every model
    state.cache.ids = new Set(bl.map(x => x.building_id));
    document.getElementById("g-list").innerHTML = bl.map(x => `<option value="${esc(x.building_id)}">${esc(x.site_id)} · ${esc(x.usage ?? "")}</option>`).join("");
    const uniq = f => [...new Set(bl.map(f))].sort();
    siteSel.innerHTML += uniq(x => x.site_id).map(v => `<option>${esc(v)}</option>`).join("");
    useSel.innerHTML += uniq(usageOf).map(v => `<option>${esc(v)}</option>`).join("");
    siteSel.value = state.pickSite || ""; useSel.value = state.pickUsage || "";
    fill(bl);
    siteSel.addEventListener("change", () => { state.pickSite = siteSel.value; fill(bl); });
    useSel.addEventListener("change", () => { state.pickUsage = useSel.value; fill(bl); });
  }).catch(() => {});
  bSel.addEventListener("change", () => { if (bSel.value && bSel.value !== state.building) selectBuilding(bSel.value); });
  const input = document.getElementById("g-search");
  const go = () => {
    const v = input.value.trim();
    if (!v || v === state.building) return;
    const known = state.cache.ids && state.cache.ids.has(v);
    document.getElementById("g-msg").textContent = known ? "" : cov && cov.not_listed.includes(v)
      ? "That building is not listed: none of its meters has an output from every model." : "No building with that id.";
    if (known) selectBuilding(v);
  };
  input.addEventListener("change", go);
  input.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
  el.querySelectorAll(".chip[data-meter]:not([disabled])").forEach(c => c.addEventListener("click", () => { state.meter = c.dataset.meter; state.start = null; show(); }));
}
function selectBuilding(id, meter) {
  state.building = id; state.start = null;
  if (meter) state.meter = meter;
  show();
  window.scrollTo({ top: 0, behavior: "smooth" });
}
window.gbaSelect = selectBuilding;

// ------------------------------------------------------------------ model tab layout (tabs 2–5)
// 1 What it does · 2 Input → model → output · 3 See it working · 4 How good is it (2 numbers) · 5 Weak spots · Technical details
const TAB = {};
function diagram(boxes) {
  const w = 190, gap = 30, h = 46, W = boxes.length * w + (boxes.length - 1) * gap;
  return `<svg class="diagram" viewBox="0 0 ${W} ${h + 4}" role="img" aria-label="${esc(boxes.join(" → "))}">
    <defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path class="ahead" d="M0,0 L8,4 L0,8 z"/></marker></defs>
    ${boxes.map((b, i) => { const x = i * (w + gap);
      return `<rect class="box ${i === 1 ? "hl" : ""}" x="${x + 1}" y="2" width="${w - 2}" height="${h - 2}" rx="8"/><text x="${x + w / 2}" y="${h / 2 + 6}" text-anchor="middle">${esc(b)}</text>`
        + (i < boxes.length - 1 ? `<path class="arrow" d="M${x + w + 2},${h / 2 + 2} L${x + w + gap - 4},${h / 2 + 2}"/>` : ""); }).join("")}
  </svg>`;
}
function headline(id, sentence, legend) {
  return `<div class="card hl"><p class="hl-s">${sentence}</p>${legend || ""}<div class="chart bars-c"><canvas id="${id}" role="img"></canvas></div></div>`;
}
function technical(t) {
  const g = t.gates || [], f = t.features || { used: [], not_used: [] };
  return `<details class="card tech-d"><summary><h2>Technical details</h2></summary>
    <h3>Quality gates</h3>
    ${g.length ? `<ul class="gates">${g.map(x => `<li><span>${esc(x.label || "Quality check")}</span>${x.known_exception ? `<span class="pill exception">known exception</span>` : x.passed ? `<span class="pill pass">pass</span>` : `<span class="pill fail">fail</span>`}</li>`).join("")}</ul>` : `<p class="sub">No quality gates for this model.</p>`}
    <h3>Features used</h3>
    <ul class="feat">${f.used.map(x => `<li><code>${esc(x.column)}</code><br><span class="small muted">${esc(x.as)}</span></li>`).join("")}</ul>
    <h3>Columns not used, and why</h3>
    ${f.not_used.length ? `<ul class="feat">${f.not_used.map(x => `<li><code>${esc(x.column)}</code><br><span class="small muted">${esc(x.why)}</span></li>`).join("")}</ul>` : `<p class="sub">Every available column is used.</p>`}
    <p class="small"><a href="${esc(t.model_card)}" target="_blank" rel="noopener">Model card</a></p>
  </details>`;
}
