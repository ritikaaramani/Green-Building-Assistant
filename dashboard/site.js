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
const TABS = [["building", "Building"], ["m1", "Efficiency"], ["m2", "Prediction"], ["m3", "Anomalies"], ["m4", "Performance"], ["mlops", "MLOps"], ["phase1", "Phase 1"]];
// MLOps sub-pages (formerly the separate React dashboard in frontend/). "mlops" itself is Drift, so older #mlops links still work.
const MLOPS_SUBS = [["mlops-pipeline", "Pipeline"], ["mlops-lifecycle", "Lifecycle"], ["mlops", "Drift"], ["mlops-versioning", "Versioning"],
  ["mlops-scores", "Model scores"], ["mlops-governance", "Governance"], ["mlops-system", "System"], ["mlops-grafana", "Grafana"]];
const VIEWS = [...TABS.map(([k]) => k), ...MLOPS_SUBS.map(([k]) => k)];
const NO_PICKER = new Set([...MLOPS_SUBS.map(([k]) => k).filter(k => k !== "mlops"), "phase1"]);   // pages not about one building
const topTab = v => v.startsWith("mlops") ? "mlops" : v;
const state = { view: "building", building: null, meter: "electricity", horizon: 1, start: null, inject: "level_shift", pickSite: "", pickUsage: "", cache: {} };
function readHash() {
  const [v, b, m] = location.hash.replace(/^#/, "").split("/").map(decodeURIComponent);
  state.view = VIEWS.includes(v) ? v : "building";
  if (b) state.building = b;
  if (m && METERS.includes(m)) state.meter = m;
}
function writeHash() {
  const h = state.building && !NO_PICKER.has(state.view) ? `#${state.view}/${encodeURIComponent(state.building)}/${state.meter}` : `#${state.view}`;
  if (location.hash !== h) history.replaceState(null, "", h);
}
const once = (k, f) => state.cache[k] || (state.cache[k] = f().catch(e => { delete state.cache[k]; throw e; }));
const portfolio = () => once("portfolio", () => api("/api/site/portfolio?meter=electricity"));
const modelTab = k => once(`model:${k}`, () => api(`/api/site/model/${k}`));
const buildingList = () => once("buildings", () => api("/api/buildings"));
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
  let b;
  try { b = await bundle(state.building); }
  catch (e) { state.building = (await portfolio()).default_building; b = await bundle(state.building); }   // unknown id in the URL
  const meters = b.meters.map(m => m.meter);
  if (!meters.includes(state.meter)) state.meter = meters.includes("electricity") ? "electricity" : meters[0];
  return { b, mi: b.meters.find(m => m.meter === state.meter) || {} };
}
function renderPicker({ b }) {
  const el = document.getElementById("gpick");
  const has = Object.fromEntries(b.meters.map(m => [m.meter, m]));
  el.innerHTML = `<div class="gpick-in">
      <label class="fsel"><span>Site</span><select id="g-site" aria-label="Filter buildings by site"><option value="">All sites</option></select></label>
      <label class="fsel"><span>Usage</span><select id="g-usage" aria-label="Filter buildings by usage"><option value="">All usages</option></select></label>
      <label class="bsel"><span>Building</span><select id="g-select" aria-label="Building"><option value="${esc(b.building_id)}">${esc(b.building_id)}</option></select></label>
      <input type="search" id="g-search" list="g-list" placeholder="…or type an id" aria-label="Search a building" autocomplete="off">
      <datalist id="g-list"></datalist>
      <div class="chips" role="group" aria-label="Meter">${METERS.map(name => has[name]  // every meter has a tab; ones this building lacks are disabled
        ? `<button class="chip" aria-pressed="${name === state.meter}" data-meter="${esc(name)}">
        <span class="dot" style="background:var(${METER_COLOR[name]})"></span>${esc(name)}<span class="u">${esc(has[name].unit)}</span></button>`
        : `<button class="chip" disabled aria-pressed="false" title="${esc(b.building_id)} has no ${esc(name)} meter in BDG2, so there is no data to show">
        <span class="dot" style="background:var(${METER_COLOR[name]})"></span>${esc(name)}<span class="u">no meter</span></button>`).join("")}</div>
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
      `<option value="${esc(x.building_id)}">${esc(x.building_id)} · ${esc((x.meters || []).join(", "))}</option>`).join("")}</optgroup>`).join("")
      : `<option value="" disabled>No building matches these filters</option>`);
    bSel.value = state.building;
  };
  buildingList().then(bl => {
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
    document.getElementById("g-msg").textContent = known ? "" : "No building with that id.";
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
async function viewModel(el, key, ctx) {
  const T = TAB[key];
  if (!T) { el.innerHTML = `<div class="card"><p class="sub">This tab is being rebuilt.</p></div>`; return; }
  const t = await modelTab(key);
  el.innerHTML = `<div class="card intro"><span class="tag">${esc(T.tag)}</span><h1>${esc(T.title)}</h1>
      <h2 class="part-s">What it does</h2>${T.intro.map(p => `<p class="lead">${p}</p>`).join("")}
      <h2 class="part-s">Input → model → output</h2>${diagram(T.boxes)}</div>
    <h2 class="part">See it working <span class="muted small">· ${esc(ctx.b.building_id)} · ${esc(state.meter)}</span></h2>
    <div class="stack-v" id="${key}-see"><div class="card"><p class="muted">Loading…</p></div></div>
    <h2 class="part">How good is it</h2>
    <div class="stack-v" id="${key}-good"></div>
    <div class="card weak-line" id="${key}-weak"></div>
    ${technical(t)}`;
  try {
    const weak = T.good(document.getElementById(`${key}-good`), t);
    document.getElementById(`${key}-weak`).innerHTML = `<b>Weak spots:</b> ${weak}`;
  } catch (e) { console.warn(e); document.getElementById(`${key}-good`).innerHTML = `<div class="card"><p class="sub">Accuracy summary not available (${esc(e.message)}).</p></div>`; }
  const see = document.getElementById(`${key}-see`);
  await T.see(see, ctx, t).catch(e => { console.warn(e); see.innerHTML = `<div class="card"><p class="sub">${esc(e.message)}.</p></div>`; });
}
const weakList = (ms, flags, what) => { const w = ms.filter((m, i) => flags[i]); return w.length ? `${w.map(esc).join(", ")} ${w.length === 1 ? "does" : "do"} not beat ${what}.` : `every meter beats ${what}.`; };

// ================================================================== TAB 1: BUILDING
const LAST_2_WEEKS = "2017-12-18";   // the last 14 days of the data (to 2017-12-31 23:00)
const firstSentence = s => { const m = String(s || "").match(/^.*?[.!?](\s|$)/); return (m ? m[0] : String(s || "")).trim(); };

async function viewBuilding(el, ctx) {
  const { b, mi } = ctx, p = await portfolio(), s = p.strip;
  const tile = (k, key, v) => `<div class="tile"><div class="k">${tip(k, key)}</div><div class="v">${nf(v, 0)}</div></div>`;
  el.innerHTML = `
    <div class="strip4">${tile("Buildings", "buildings", s.buildings)}${tile("Meters", "meters", s.meters)}${tile("Recommendations", "recs", s.recommendations)}${tile("Check data", "checkdata", s.check_data)}</div>
    <div class="card"><h2>Suggested buildings</h2><p class="sub small">The highest-priority recommendations, one per action. Click one to open it.</p>
      <ol class="sugg">${p.suggested.map(x => `<li><button class="item${x.building_id === b.building_id ? " on" : ""}" onclick="gbaSelect('${esc(x.building_id)}')">
        <span class="id">${esc(x.building_id)}</span><span class="act">${esc(x.action)}</span><span class="why">${esc(firstSentence(x.reason))}</span></button></li>`).join("")}</ol></div>
    <h2 class="part">${esc(b.building_id)} <span class="muted small">· ${esc(b.metadata.usage || "")} · site ${esc(b.metadata.site_id)} · ${esc(state.meter)}</span></h2>
    <div class="stack-v">
      <div class="card" id="b-eff"></div>
      <div class="card" id="b-fc"><h3>Use vs forecast, last 2 weeks</h3><p class="muted">Loading…</p></div>
      <div class="card" id="b-wx"></div>
      <div class="card" id="b-rec"></div>
    </div>`;
  bEfficiency(b, mi);
  bWeather(b, mi);
  bRecs(b);
  await bForecast(b, mi).catch(e => { document.getElementById("b-fc").innerHTML = `<h3>Use vs forecast, last 2 weeks</h3><p class="sub">${esc(e.message)}.</p>`; });
}

function bEfficiency(b, mi) {
  const e = b.efficiency.find(r => r.meter_type === state.meter), u = unitPerM2(mi.unit);
  let line;
  if (!e) line = `Not assessed for ${esc(state.meter)}: fewer than half of the 2016 days have a valid daily total, or there are fewer than 10 similar buildings.`;
  else if (e.efficiency_band === "check_data" && e.check_data_reason === "no_valid_readings") line = `<span class="pill check_data">check data</span> Its ${esc(state.meter)} meter sent no valid readings in 2016 (dead all year or zero use), so it is not ranked and not used as a peer.`;
  else if (e.efficiency_band === "check_data") line = `<span class="pill check_data">check data</span> Its ${esc(state.meter)} ${tip("use per m²", "intensity")} is ${nf(e.intensity_vs_peer_median, 1)}× the median of its ${nf(e.peer_n, 0)} peers (${esc(e.peer_group)}): more likely a metering or floor-area error than a real difference.`;
  else line = `<span class="pill ${esc(e.efficiency_band)}">${esc(BAND_LABEL[e.efficiency_band])}</span> ${tip(`${ordinal(e.efficiency_percentile)} percentile`, "percentile")}: ${nf(e.efficiency_percentile, 0)}% of its ${nf(e.peer_n, 0)} peers (${esc(e.peer_group)}) use more ${esc(state.meter)} per m² (${nf(e.intensity_per_sqm_yr, 1)} vs a peer median of ${nf(e.peer_median_intensity, 1)} ${u})${e.efficiency_band === "uncertain" ? "; the band is uncertain because it changes when the 2016 days are resampled" : ""}.`;
  document.getElementById("b-eff").innerHTML = `<h3>${tip("Efficiency", "band")}</h3><p class="hl-s">${line}</p>`;
}

async function bForecast(b, mi) {
  const el = document.getElementById("b-fc"), u = mi.unit || "native units", C = COLOR();
  const s = await api(`/api/site/series/${encodeURIComponent(b.building_id)}?${new URLSearchParams({ meter: state.meter, horizon: 1, days: 14, start: LAST_2_WEEKS })}`);
  const a = (b.accuracy[state.meter] || {}).m2_h1, has = s.prediction_available && s.rows.some(r => isNum(r.xgboost));
  let acc = "";
  if (!has) acc = `No Model 2 forecast for ${esc(state.meter)} here.`;
  else if (a && mi.kwh_confirmed) acc = `Over 2017 H2 the 1-hour-ahead forecast for this building is off by ${tip(`${nf(a.xgboost_mae, 1)} kWh`, "mae")} an hour on average; ${tip("repeating the last hour", "persistence")} is off by ${nf(a.persistence_mae, 1)} kWh.`;
  else if (a) acc = `Over 2017 H2 the 1-hour-ahead forecast for this building is off by ${tip(pct(a.xgboost_nmae, 1), "nmae")} of its normal use; ${tip("repeating the last hour", "persistence")} is off by ${pct(a.persistence_nmae, 1)}.`;
  el.innerHTML = `<h3>Use vs forecast, last 2 weeks</h3>
    ${legendHtml([[`Actual (${u})`, C.ink, "line"], ["Model 2 forecast, 1 hour ahead", C.model, "line"], [`Anomaly episode (Model 3)`, alpha(C.model, .25)]])}
    <div class="chart"><canvas id="c-b-fc" role="img" aria-label="Hourly use and forecast over the last two weeks, anomaly episodes shaded"></canvas></div>
    <p class="hl-s" style="margin-top:8px">${acc}</p>`;
  const labels = s.rows.map(r => r.timestamp);
  chart("c-b-fc", { type: "line", plugins: [spanPlugin],
    data: { labels, datasets: [
      { label: "Actual", data: s.rows.map(r => r.actual), borderColor: C.ink, borderWidth: 1.5, pointRadius: 0 },
      ...(has ? [{ label: "Forecast", data: s.rows.map(r => r.xgboost), borderColor: C.model, borderWidth: 1.8, pointRadius: 0 }] : [])] },
    options: { interaction: { mode: "index", intersect: false },
      plugins: { spans: { items: episodeSpans(s.episodes, false) }, tooltip: { callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${nf(c.raw, 1)} ${u}` } } },
      scales: { x: { ticks: tickHours(labels), grid: { display: false } }, y: { beginAtZero: true, title: { display: true, text: `${state.meter} per hour (${u})` } } } } });
}

function bWeather(b) {
  const el = document.getElementById("b-wx"), p = b.performance.find(r => r.meter_type === state.meter);
  if (!p) { el.innerHTML = `<h3>Weather</h3><p class="sub">No weather model for ${esc(state.meter)} in this building: it needs at least 180 valid days in 2016${state.meter === "solar" ? ", and solar is generation" : ""}.</p>`; return; }
  const heat = isNum(p.heating_share) ? p.heating_share : 0, cool = isNum(p.cooling_share) ? p.cooling_share : 0, rest = Math.max(0, 1 - heat - cool);
  const peers = v => `similar buildings ${tip(`≤ ${pct(v, 0)}`, "kpi")}`;
  const kpis = [
    p.flag_weekend_operation && `Weekend use is ${pct(p.weekend_to_weekday_ratio, 0)} of weekdays; ${peers(p.weekend_to_weekday_ratio_peer_p75)}.`,
    p.flag_high_after_hours && `Night-time use is ${pct(p.night_to_day_ratio, 0)} of daytime use; ${peers(p.night_to_day_ratio_peer_p75)}.`,
    p.flag_high_baseload && `Always-on use is ${pct(p.baseload_ratio, 0)} of average use; ${peers(p.baseload_ratio_peer_p75)}.`,
    p.flag_weather_sensitive && `Heating and cooling are ${pct(p.weather_share, 0)} of modelled use: strongly weather-driven.`].filter(Boolean);
  el.innerHTML = `<h3>${tip("Weather", "share")}</h3>
    <div class="stack" role="img" aria-label="Baseload ${pct(rest, 0)}, heating ${pct(heat, 0)}, cooling ${pct(cool, 0)}">
      ${[[rest, "--ink-3"], [heat, "--s2"], [cool, "--s1"]].filter(x => x[0] > 0.004).map(([v, c]) => `<div style="width:${(100 * v).toFixed(1)}%;background:var(${c})">${v >= .12 ? pct(v, 0) : ""}</div>`).join("")}</div>
    ${legendHtml([[`Baseload (not weather-driven) ${pct(rest, 0)}`, css("--ink-3")], [`Heating ${pct(heat, 0)}`, css("--s2")], [`Cooling ${pct(cool, 0)}`, css("--s1")]])}
    ${kpis.length ? `<ul class="kpi-list">${kpis.map(k => `<li>${k}</li>`).join("")}</ul>` : `<p class="sub">No operating habit stands out against similar buildings.</p>`}
    ${p.model_reliable ? "" : `<p class="caveat">The temperature model is not reliable for this building and meter (off by more than 30% on 2017 H1), so it is not used for recommendations.</p>`}`;
}

function bRecs(b) {
  const el = document.getElementById("b-rec"), recs = b.recommendations.slice(0, 3);
  el.innerHTML = `<h3>Top recommendations</h3>` + (recs.length ? recs.map(r => {
    const trig = r.triggered_by || [];
    return `<div class="rec"><div class="head"><b>${esc(r.action)}</b>${tip(`<span class="pill">priority ${nfix(r.priority_score, 2)}</span>`, "priority")}</div>
      <p class="small" style="margin:6px 0 0">${esc(r.reason)}</p>
      <ul>${(r.evidence || []).map((ev, i) => `<li><span class="ev">${esc((trig[i] || {}).model || "Evidence")}</span><span>${esc(ev)}</span></li>`).join("")}</ul></div>`;
  }).join("") + `<p class="caveat">Priority mixes an expert score for the action with the strength of the evidence; no energy savings are claimed.</p>`
    : `<p class="sub">No recommendation: none of the four models raised a condition for this building.</p>`);
}

// ================================================================== TAB 2: EFFICIENCY (Model 1)
TAB.m1 = {
  tag: "Model 1", title: "Efficiency",
  intro: ["It compares how much energy a building used per square metre in 2016 with similar buildings: the same type of use, and the same site when a meter's unit is not confirmed across sites.",
          "Each building gets a percentile (the share of peers that use more) and a band: efficient, typical or inefficient; use above 5× the peer median is flagged “check data” instead."],
  boxes: ["2016 use ÷ floor area", "Compare with peers", "Percentile + band"],
  async see(el, { b }) {
    const d = await once(`m1:${b.building_id}:${state.meter}`, () => api(`/api/site/m1/${encodeURIComponent(b.building_id)}?meter=${state.meter}`));
    const unit = unitPerM2(d.unit), e = d.building, C = COLOR();
    el.innerHTML = `<div class="card"><h3>Where this building sits among its peers</h3>
        ${e && e.check_data_reason === "no_valid_readings" ? `<p class="sub">${esc(b.building_id)} is not ranked for ${esc(state.meter)}: the meter sent no valid readings in 2016 (dead all year or zero use), so it is marked "check data" and left out of the peer groups.</p>`
          : e ? `<p class="sub">${nf(e.peer_n, 0)} peers: ${esc(e.peer_group)}.</p>${legendHtml([["Peer buildings", C.guess], ["This building", C.model, "line"]])}
          <div class="chart"><canvas id="c-m1-hist" role="img" aria-label="Histogram of peer energy use per square metre, this building marked"></canvas></div>`
          : `<p class="sub">${esc(b.building_id)} is not assessed for ${esc(state.meter)}: fewer than half of the 2016 days have a valid daily total, or there are fewer than 10 similar buildings.</p>`}
        <h3 style="margin-top:16px">${tip("Check data", "checkdata")}: ${plural(d.check_data_total, `${state.meter} building`)}</h3>
        ${d.check_data.length ? `<ol class="chk">${d.check_data.map(x => `<li><button class="link" onclick="gbaSelect('${esc(x.building_id)}')">${esc(x.building_id)}</button> <span class="muted">${x.reason === "no_valid_readings" ? "no valid readings (no data)" : `too high: ${nf(x.ratio, 1)}× the peer median`}</span></li>`).join("")}</ol>` : `<p class="sub">None.</p>`}</div>`;
    if (!e || !d.peers.length) return;
    const vals = d.peers.map(p => p.intensity).filter(isNum).sort((x, y) => x - y);
    const q97 = vals[Math.floor(0.97 * (vals.length - 1))];
    const hi = Math.max(q97, Math.min(e.intensity_per_sqm_yr, vals[vals.length - 1]));
    const nb = 20, w = hi / nb, cnt = Array(nb).fill(0);
    d.peers.forEach(p => { if (isNum(p.intensity)) cnt[Math.min(nb - 1, Math.floor(p.intensity / w))]++; });
    const labels = cnt.map((_, i) => i === nb - 1 ? `≥ ${nf(i * w, 0)}` : `${nf(i * w, 0)}–${nf((i + 1) * w, 0)}`);
    const mark = { id: "mark", afterDatasetsDraw(c) {
      const { ctx, chartArea: a, scales: { x } } = c, step = x.getPixelForValue(1) - x.getPixelForValue(0);
      const v = Math.min(e.intensity_per_sqm_yr, hi * 0.999), px = x.getPixelForValue(0) + (v / w - 0.5) * step;
      ctx.save(); ctx.strokeStyle = C.model; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(px, a.top + 14); ctx.lineTo(px, a.bottom); ctx.stroke();
      ctx.fillStyle = css("--ink"); ctx.font = "600 11px Inter, system-ui, sans-serif"; ctx.textAlign = px > a.right - 120 ? "right" : "left";
      ctx.fillText(`this building: ${nf(e.intensity_per_sqm_yr, 0)}${e.intensity_per_sqm_yr > hi ? " (off the scale) →" : ""}`, px + (ctx.textAlign === "right" ? -5 : 5), a.top + 10); ctx.restore(); } };
    chart("c-m1-hist", { type: "bar", plugins: [mark],
      data: { labels, datasets: [{ label: "Peers", data: cnt, backgroundColor: C.guess, barPercentage: 1, categoryPercentage: .94 }] },
      options: { plugins: { tooltip: { callbacks: { title: c => `${c[0].label} ${unit}`, label: c => plural(c.raw, "peer building") } } },
        scales: { x: { title: { display: true, text: `${state.meter} use per m² in 2016 (${unit})` }, grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 6 } },
                  y: { beginAtZero: true, title: { display: true, text: "Peer buildings" }, ticks: { precision: 0 } } } } });
  },
  good(el, t) {
    const M = t.metrics.meters || {}, ext = t.metrics.external_validity_electricity || {}, C = COLOR();
    const ms = METERS.filter(m => M[m] && isNum(M[m].band_agreement_2017));
    const sel = ms.includes(state.meter) ? state.meter : "electricity", es = ext.energystar_score_hog, lr = ext.rating_letter_uk_ie;
    el.innerHTML = headline("c-m1-g1", `${tip(`<b>${pct((M[sel] || {}).band_agreement_2017, 0)}</b> of ${esc(sel)} buildings`, "bandagree")} are in the same band (efficient, typical or inefficient) in 2017 as in 2016.`,
        legendHtml([["Model 1", C.model]]))
      + (es ? headline("c-m1-g2", `On ${nf(es.n, 0)} buildings with an ENERGY STAR score (electricity, one site), the peer ranking ${tip(`agrees with the score at <b>${nfix(es.spearman_peer_percentile, 2)}</b>`, "energystar")}, against ${nfix(es.spearman_global_baseline, 2)} for one ranking of all buildings without peers.`,
        legendHtml([["Model 1: compared with peers", C.model], ["Simple guess: one ranking without peers", C.guess]])) : "");
    hbar("c-m1-g1", { labels: ms, sets: [{ label: "Same band in 2017", data: ms.map(m => M[m].band_agreement_2017) }], fmt: v => pct(v, 0), axis: "Buildings in the same band in 2017", max: 1 });
    if (es) hbar("c-m1-g2", { labels: ["ENERGY STAR score"], sets: [{ label: "Compared with peers", data: [es.spearman_peer_percentile] }, { label: "Without peers", data: [es.spearman_global_baseline], kind: "guess" }],
      axis: "Agreement with ENERGY STAR (rank correlation)", max: 1, weak: [!(es.spearman_peer_percentile > es.spearman_global_baseline)] });
    const letterWeak = lr && !(-lr.spearman_peer_percentile > -lr.spearman_global_baseline);
    return `band agreement has no simple guess to compare with, so no meter is marked weak there.${letterWeak ? " On UK/IE letter ratings (electricity) the peer ranking does not beat ranking without peers (a documented known exception)." : ""}`;
  },
};

// ================================================================== TAB 3: PREDICTION (Model 2)
const DEMO_WEEK = "2017-10-09";   // a Monday in the 2017 H2 test period
TAB.m2 = {
  tag: "Model 2", title: "Prediction",
  intro: ["It forecasts how much each meter will use in the next hour and at the same hour tomorrow, from the building's recent readings, its other meters, the weather and the calendar.",
          "Every forecast is compared with the simplest guess, “use will be the same as the last reading”, which a useful model has to beat."],
  boxes: ["Readings, weather, calendar", "XGBoost per meter", "Forecast, t+1 h / t+24 h"],
  async see(el, { b, mi }) {
    const u = mi.unit || "native units", C = COLOR(), h = state.horizon, start = state.start || DEMO_WEEK;
    el.innerHTML = `<div class="card">
      <div class="controls">
        <div><div class="muted small">Forecast made</div><div class="seg" role="group" aria-label="Horizon">
          <button data-h="1" aria-pressed="${h === 1}">t+1 h</button><button data-h="24" aria-pressed="${h === 24}">t+24 h</button></div></div>
        <label>Week starting<input type="date" id="m2-start" min="2016-01-08" max="2017-12-25" value="${esc(start.slice(0, 10))}"></label>
        <button class="act" id="m2-go">Show week</button></div>
      ${legendHtml([[`Actual (${u})`, C.ink, "line"], [`Model 2 forecast, t+${h} h`, C.model, "line"], [h === 1 ? "Repeat last hour" : "Repeat the reading 24 h earlier", C.guess, "dash"]])}
      <div class="chart"><canvas id="c-m2-week" role="img" aria-label="Hourly actual use, forecast and repeat-last-hour guess for one week"></canvas></div>
      <div class="controls" style="margin-top:12px"><label>Hour to forecast<input type="datetime-local" id="m2-t" step="3600"></label><button class="act" id="m2-run">Run live forecast</button></div>
      <div class="result" id="m2-out"></div>
      <p class="caveat">Forecasts use the weather observed at the target hour, so they are a little more accurate than with a real weather forecast.</p></div>`;
    el.querySelectorAll(".seg button").forEach(x => x.addEventListener("click", () => { state.horizon = Number(x.dataset.h); show(); }));
    document.getElementById("m2-go").onclick = () => { state.start = document.getElementById("m2-start").value || null; TAB.m2.see(el, { b, mi }); };
    const s = await api(`/api/site/series/${encodeURIComponent(b.building_id)}?${new URLSearchParams({ meter: state.meter, horizon: h, days: 7, start })}`);
    const labels = s.rows.map(r => r.timestamp), has = s.prediction_available && s.rows.some(r => isNum(r.xgboost));
    chart("c-m2-week", { type: "line",
      data: { labels, datasets: [
        { label: "Actual", data: s.rows.map(r => r.actual), borderColor: C.ink, borderWidth: 1.6, pointRadius: 0 },
        ...(has ? [{ label: "Forecast", data: s.rows.map(r => r.xgboost), borderColor: C.model, borderWidth: 2.2, pointRadius: 0 },
                   { label: "Repeat last hour", data: s.rows.map(r => r.persistence), borderColor: C.guess, borderWidth: 1.4, borderDash: [5, 4], pointRadius: 0 }] : [])] },
      options: { interaction: { mode: "index", intersect: false },
        plugins: { tooltip: { callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${nf(c.raw, 1)} ${u}` } } },
        scales: { x: { ticks: tickHours(labels), grid: { display: false } }, y: { beginAtZero: true, title: { display: true, text: `${state.meter} per hour (${u})` } } } } });
    const t0 = new Date(s.start.slice(0, 10) + "T13:00"); t0.setDate(t0.getDate() + 2);
    const pad = n => String(n).padStart(2, "0");
    const tIn = document.getElementById("m2-t"), out = document.getElementById("m2-out"), btn = document.getElementById("m2-run");
    tIn.value = `${t0.getFullYear()}-${pad(t0.getMonth() + 1)}-${pad(t0.getDate())}T13:00`;
    if (state.meter !== "electricity") { btn.disabled = true; out.innerHTML = `<p class="notice">The live forecast here runs the electricity model; pick electricity in the meter picker.</p>`; return; }
    btn.onclick = async () => {
      const t = tIn.value.replace("T", " ");
      btn.disabled = true; out.innerHTML = `<span class="muted">Running…</span>`;
      try {
        const fi = await api(`/api/site/forecast-input/${encodeURIComponent(b.building_id)}?target=${encodeURIComponent(t)}&horizon=${h}`);
        const r = await api("/api/v1/predict/energy", post(fi.predict));
        const st = fi.stored, diff = st ? Math.abs(r.prediction_kwh - st.prediction_kwh) : null;
        out.innerHTML = `<p class="hl-s" style="margin:0">${esc(hourLabel(t))}, t+${h} h: live forecast <b>${nf(r.prediction_kwh, 1)} kWh</b> · stored forecast ${st ? `<b>${nf(st.prediction_kwh, 1)} kWh</b> (${diff < 0.05 ? "the same" : `${nf(diff, 2)} kWh apart`})` : "not available for that hour"}.</p>`;
      } catch (e) { out.innerHTML = `<p class="notice err">The live service could not answer (${esc(e.message)}).</p>`; }
      finally { btn.disabled = false; }
    };
  },
  good(el, t) {
    const h = String(state.horizon), C = COLOR(), M = t.metrics, A = t.ablation || {};
    const ms = METERS.filter(m => M[m] && M[m][h] && M[m][h].test);
    const nm = (m, k) => (((M[m][h].test.per_building || {}).median_nmae) || {})[k];
    const weak = ms.map(m => !(nm(m, "xgboost") < nm(m, "persistence")));
    const sel = ms.includes(state.meter) ? state.meter : "electricity", T = M[sel][h].test;
    const kwh = sel === "electricity" ? T : (T.kwh_confirmed && T.kwh_confirmed.xgboost ? T.kwh_confirmed : null);
    const s1 = kwh
      ? `${cap(esc(sel))} forecasts t+${h} h are off by ${tip(`<b>${nf(kwh.xgboost.mae, 1)} kWh</b>`, "mae")} an hour on average${sel === "electricity" ? "" : ` (the ${nf(kwh.series, 0)} series at the sites checked as kWh)`}; ${tip("repeating the last hour", "persistence")} is off by ${nf(kwh.persistence.mae, 1)} kWh. Across meters, as a share of normal use:`
      : `${cap(esc(sel))} forecasts t+${h} h are off by ${tip(`<b>${pct(nm(sel, "xgboost"), 1)}</b> of normal use`, "nmae")} for a typical building; ${tip("repeating the last hour", "persistence")} is off by ${pct(nm(sel, "persistence"), 1)}.`;
    const abm = METERS.filter(m => A[m] && A[m][h] && isNum(A[m][h].test_median_nmae_base));
    const gain = abm.map(m => A[m][h].relative_change < 0), asel = abm.includes(state.meter) ? state.meter : "electricity", a = (A[asel] || {})[h];
    el.innerHTML = headline("c-m2-g1", s1, legendHtml([["Model 2", C.model], ["Simple guess: repeat last hour", C.guess]]))
      + (abm.length ? headline("c-m2-g2", `${tip("Adding the building's other meters, more weather and building details", "ablation")} ${a ? `changed the ${esc(asel)} error from ${pct(a.test_median_nmae_base, 2)} to <b>${pct(a.test_median_nmae_full, 2)}</b> of normal use` : "changed the error"}; it helped for ${gain.filter(Boolean).length} of ${abm.length} meters.`,
        legendHtml([["With all meters, weather and metadata", C.model], ["Without them", C.guess]])) : "")
      + `<p class="caveat">${UNIT_NOTE} Bars are % of each building's normal use (nMAE) so the meters can be compared.</p>`;
    hbar("c-m2-g1", { labels: ms, sets: [{ label: "Model 2", data: ms.map(m => nm(m, "xgboost")) }, { label: "Repeat last hour", data: ms.map(m => nm(m, "persistence")), kind: "guess" }],
      fmt: v => pct(v, 0), axis: "Typical error, % of normal use (lower is better)", weak });
    if (abm.length) hbar("c-m2-g2", { labels: abm.map(m => m === "electricity" && A[m].sample_buildings ? `electricity (${A[m].sample_buildings} bldgs)` : m),
      sets: [{ label: "With them", data: abm.map(m => A[m][h].test_median_nmae_full) }, { label: "Without them", data: abm.map(m => A[m][h].test_median_nmae_base), kind: "guess" }],
      fmt: v => pct(v, 0), axis: "Typical error, % of normal use (lower is better)", weak: gain.map(g => !g) });
    const noGain = abm.filter((m, i) => !gain[i]);
    return `${weakList(ms, weak, "repeating the last hour")}${noGain.length ? ` The extra inputs did not help for ${noGain.map(esc).join(", ")}.` : ""}`;
  },
};

// ================================================================== TAB 4: ANOMALIES (Model 3)
const INJECT = {   // what models/anomaly/train.py inject() plants (scale = the building's 2016 mean hourly use)
  spike: ["Spike", "use raised by 1.5 × the 2016 average hour for 2 hours"],
  level_shift: ["Level shift", "use multiplied by 1.4 for 3 days"],
  elevated_baseload: ["Night baseload", "0.6 × the 2016 average hour added to every night hour (00–06) for 5 nights"],
  weekend_operation: ["Weekend operation", "Saturday 08:00–18:00 replaced by Friday's daytime use"],
};
const M3 = "iforest_residual (Model 3)", RULES = [["time_of_week (baseline)", "unusual for this hour of the week"], ["zscore_raw (baseline)", "unusually high or low reading"]];

TAB.m3 = {
  tag: "Model 3", title: "Anomalies",
  intro: ["It flags hours where a meter's use departs from what Model 2 expected and groups them into episodes such as a spike, a drop, a level shift or weekend operation.",
          "The dataset has no labelled anomalies, so it is tested by planting known anomalies into real readings and checking which ones it finds."],
  boxes: ["Actual − Model 2 forecast", "Isolation Forest + z-score", "Episodes with a type"],
  async see(el, { b, mi }) {
    const u = mi.unit || "native units", C = COLOR();
    el.innerHTML = `<div class="card"><h3>${tip("Episodes", "episodes")} found on this building</h3>
        <div class="controls"><label>Week starting<input type="date" id="m3-start" min="2016-01-08" max="2017-12-25"></label><button class="act" id="m3-go">Show week</button>
          <button class="act" id="m3-run">Run live check</button></div>
        ${legendHtml([[`Actual (${u})`, C.ink, "line"], ["Episode found by Model 3", alpha(C.model, .28)], ["Live check: flagged hour", C.model]])}
        <div class="chart"><canvas id="c-m3-week" role="img" aria-label="Hourly use with anomaly episodes shaded and labelled"></canvas></div>
        <div class="result" id="m3-out"></div></div>
      <div class="card"><h3>Example: a planted anomaly</h3>
        <div class="seg typesel" role="group" aria-label="Anomaly type">${Object.entries(INJECT).map(([k, [l]]) => `<button data-k="${k}" aria-pressed="${k === state.inject}">${l}</button>`).join("")}</div>
        <p class="hl-s" id="m3-inj-sum">Planting…</p>
        ${legendHtml([["Real reading", C.guess, "line"], ["With the planted anomaly", C.ink, "line"], ["Planted hours", alpha(css("--warning"), .3)], ["Flagged by Model 3", C.model]])}
        <div class="chart"><canvas id="c-m3-inj" role="img" aria-label="Readings before and after planting an anomaly, with the hours Model 3 flagged"></canvas></div></div>
      <p class="caveat">Genuine anomalies already in the readings count as false alarms in these tests, so the measured precision is a lower bound.</p>`;
    const q = new URLSearchParams({ meter: state.meter, horizon: 1, days: 7 });
    if (state.start) q.set("start", state.start);
    const s = await api(`/api/site/series/${encodeURIComponent(b.building_id)}?${q}`);
    document.getElementById("m3-start").value = s.start.slice(0, 10);
    document.getElementById("m3-go").onclick = () => { state.start = document.getElementById("m3-start").value || null; TAB.m3.see(el, { b, mi }); };
    const labels = s.rows.map(r => r.timestamp), live = Array(labels.length).fill(null);
    const draw = () => chart("c-m3-week", { type: "line", plugins: [spanPlugin],
      data: { labels, datasets: [
        { label: "Actual", data: s.rows.map(r => r.actual), borderColor: C.ink, borderWidth: 1.6, pointRadius: 0 },
        { label: "Live check: flagged", data: live, backgroundColor: C.model, borderColor: css("--panel"), pointRadius: live.map(v => isNum(v) ? 4.5 : 0), showLine: false }] },
      options: { interaction: { mode: "index", intersect: false }, layout: { padding: { top: 30 } },
        plugins: { spans: { items: episodeSpans(s.episodes, true) }, tooltip: { filter: c => isNum(c.raw), callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${nf(c.raw, 1)} ${u}` } } },
        scales: { x: { ticks: tickHours(labels), grid: { display: false } }, y: { beginAtZero: true, title: { display: true, text: `${state.meter} per hour (${u})` } } } } });
    draw();
    const run = document.getElementById("m3-run"), out = document.getElementById("m3-out");
    if (!s.episodes_total && !mi.anomaly) out.innerHTML = `<p class="sub">No Model 3 detector for ${esc(state.meter)} in this building.</p>`;
    if (state.meter !== "electricity") { run.disabled = true; out.innerHTML += `<p class="notice">The live check here runs the electricity detector; pick electricity in the meter picker.</p>`; }
    else run.onclick = async () => {
      run.disabled = true; out.innerHTML = `<span class="muted">Scoring ${labels.length} hours…</span>`;
      try {
        const fi = await api(`/api/site/forecast-input/${encodeURIComponent(b.building_id)}?target=${encodeURIComponent(labels[labels.length - 1])}&horizon=1&window_hours=${labels.length}`);
        const r = await api("/api/v1/score/anomaly", post(fi.anomaly));
        live.fill(null);
        r.hours.forEach(x => { const i = labels.indexOf(hourKey(x.timestamp)); if (i >= 0 && x.is_anomaly) live[i] = x.actual_kwh; });
        draw();
        const key = e => `${hourKey(e.start)}|${hourKey(e.end)}|${e.type}`, stored = new Set(s.episodes.map(key));
        const same = r.episodes.filter(e => stored.has(key(e))).length;
        out.innerHTML = `<p class="hl-s" style="margin:0">Live check: ${plural(r.flagged_hours, "flagged hour")} in ${plural(r.episodes.length, "episode")}; ${same} of ${r.episodes.length} identical to the stored episodes.</p>`;
      } catch (e) { out.innerHTML = `<p class="notice err">The live service could not answer (${esc(e.message)}).</p>`; }
      finally { run.disabled = false; }
    };
    const showInj = async kind => {
      state.inject = kind;
      el.querySelectorAll(".typesel button").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.k === kind)));
      const sum = document.getElementById("m3-inj-sum");
      sum.textContent = "Planting and scoring…";
      let d;
      try { d = await once(`inj:${b.building_id}:${state.meter}:${kind}`, () => api(`/api/site/m3/injection/${encodeURIComponent(b.building_id)}?meter=${state.meter}&type=${kind}`)); }
      catch (e) { sum.innerHTML = `${esc(e.message)}.`; chart("c-m3-inj", { type: "line", data: { labels: [], datasets: [] } }); return; }
      const L = d.rows.map(r => r.timestamp), fa = new Set(d.after.hours.filter(x => x.flag).map(x => x.timestamp));
      sum.innerHTML = `Planted: ${esc(INJECT[kind][0].toLowerCase())}, ${esc(INJECT[kind][1])}. Model 3 flagged <b>${d.caught_hours} of the ${d.planted_hours} planted hours</b>.`;
      const runs = []; let r0 = null;
      L.forEach((x, i) => { const p = d.rows[i].planted; if (p && r0 === null) r0 = x; if ((!p || i === L.length - 1) && r0 !== null) { runs.push({ start: r0, end: p ? x : L[i - 1], color: alpha(css("--warning"), .18) }); r0 = null; } });
      chart("c-m3-inj", { type: "line", plugins: [spanPlugin],
        data: { labels: L, datasets: [
          { label: "Real reading", data: d.rows.map(r => r.original), borderColor: C.guess, borderWidth: 1.4, pointRadius: 0 },
          { label: "With the planted anomaly", data: d.rows.map(r => r.injected), borderColor: C.ink, borderWidth: 1.6, pointRadius: 0 },
          { label: "Flagged by Model 3", data: d.rows.map(r => fa.has(r.timestamp) ? r.injected : null), backgroundColor: C.model, borderColor: css("--panel"), pointRadius: 4.5, showLine: false }] },
        options: { interaction: { mode: "index", intersect: false },
          plugins: { spans: { items: runs }, tooltip: { filter: c => isNum(c.raw), callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${nf(c.raw, 1)} ${d.unit}` } } },
          scales: { x: { ticks: tickHours(L), grid: { display: false } }, y: { beginAtZero: true, title: { display: true, text: `${state.meter} per hour (${d.unit})` } } } } });
    };
    el.querySelectorAll(".typesel button").forEach(x => x.addEventListener("click", () => showInj(x.dataset.k)));
    showInj(state.inject);
  },
  good(el, t) {
    const M = t.metrics, C = COLOR();
    const ms = METERS.filter(m => M[m] && M[m].injection && M[m].injection.window_detection_rate);
    // share of planted windows caught = the per-type rates weighted by the number of windows of each type
    const caught = (m, d) => { const inj = M[m].injection, r = inj.window_detection_rate[d] || {}, n = inj.windows_by_type || {};
      let num = 0, den = 0; Object.keys(INJECT).forEach(k => { if (isNum(r[k])) { const w = isNum(n[k]) ? n[k] : 1; num += r[k] * w; den += w; } }); return den ? num / den : null; };
    const fa = (m, d) => ((M[m].injection.hour_level || {})[d] || {}).flag_rate_clean_hours;
    const best = m => RULES.reduce((a, r) => (caught(m, r[0]) ?? -1) > (caught(m, a[0]) ?? -1) ? r : a);   // the simple rule that catches most
    const sel = ms.includes(state.meter) ? state.meter : "electricity", br = best(sel);
    const w1 = ms.map(m => !(caught(m, M3) > caught(m, best(m)[0]))), w2 = ms.map(m => !(fa(m, M3) < fa(m, best(m)[0])));
    el.innerHTML = headline("c-m3-g1", `Of the anomalies planted into ${esc(sel)} readings, Model 3 ${tip(`caught <b>${pct(caught(sel, M3), 0)}</b>`, "caught")}; the best simple rule (${esc(br[1])}) caught ${pct(caught(sel, br[0]), 0)}.`,
        legendHtml([["Model 3", C.model], ["Best simple rule for that meter", C.guess]]))
      + headline("c-m3-g2", `On normal ${esc(sel)} hours Model 3 raises a ${tip(`false alarm on <b>${pct(fa(sel, M3), 1)}</b> of hours`, "falarm")}; the same simple rule does on ${pct(fa(sel, br[0]), 1)}.`,
        legendHtml([["Model 3", C.model], ["Best simple rule for that meter", C.guess]]));
    hbar("c-m3-g1", { labels: ms, sets: [{ label: "Model 3", data: ms.map(m => caught(m, M3)) }, { label: "Best simple rule", data: ms.map(m => caught(m, best(m)[0])), kind: "guess" }],
      fmt: v => pct(v, 0), axis: "Planted anomalies caught", max: 1, weak: w1 });
    hbar("c-m3-g2", { labels: ms, sets: [{ label: "Model 3", data: ms.map(m => fa(m, M3)) }, { label: "Best simple rule", data: ms.map(m => fa(m, best(m)[0])), kind: "guess" }],
      fmt: v => pct(v, 1), axis: "Normal hours flagged (lower is better)", weak: w2 });
    const a = ms.filter((m, i) => w1[i]), b2 = ms.filter((m, i) => w2[i]);
    return `${a.length ? `${a.map(esc).join(", ")} ${a.length === 1 ? "does" : "do"} not catch more planted anomalies than the best simple rule` : "every meter catches more planted anomalies than the best simple rule"}${b2.length ? `; ${b2.map(esc).join(", ")} ${b2.length === 1 ? "raises" : "raise"} more false alarms than it` : ""}.`;
  },
};

// ================================================================== TAB 5: PERFORMANCE (Model 4)
TAB.m4 = {
  tag: "Model 4", title: "Performance",
  intro: ["It learns how each meter's daily use depends on the outdoor temperature: a flat part that is always there (baseload), plus heating below a switch-on temperature and cooling above one.",
          "That separates weather-driven use from everything else, so night, weekend and baseload habits can be compared fairly with similar buildings."],
  boxes: ["Daily use + outdoor °C", "Change-point fit", "Baseload, heating, cooling"],
  async see(el, { b, mi }) {
    const p = b.performance.find(r => r.meter_type === state.meter), u = mi.unit || "native units", C = COLOR();
    if (!p) { el.innerHTML = `<div class="card"><p class="sub">No temperature model for ${esc(state.meter)} in this building: it needs at least 180 valid days in 2016${state.meter === "solar" ? ", and solar is generation" : ""}.</p></div>`; return; }
    el.innerHTML = `<div class="card"><h3>Daily use against outdoor temperature</h3>
      ${legendHtml([[`One day (${u}/day)`, C.guess], ["Model 4, weekdays", C.model, "line"], ...(p.weekend_offset_daily ? [["Model 4, weekends", C.model, "dash"]] : []), ["Switch-on temperature", C.ink, "dash"]])}
      <div class="chart"><canvas id="c-m4-cp" role="img" aria-label="Daily use against daily mean outdoor temperature with the fitted change-point line"></canvas></div>
      ${p.model_reliable ? "" : `<p class="caveat">This model is not reliable for this building and meter (off by more than 30% on 2017 H1), so it is not used for recommendations.</p>`}</div>`;
    const d = await once(`daily:${b.building_id}`, () => api(`/api/building/${encodeURIComponent(b.building_id)}/daily`));
    const col = `${state.meter}_total`, rows = d.rows.filter(r => isNum(r[col]) && isNum(r.temp_mean_c));
    const Ts = rows.map(r => r.temp_mean_c), t0 = Math.floor(Math.min(...Ts)), t1 = Math.ceil(Math.max(...Ts));
    const line = wk => { const out = []; for (let T = t0; T <= t1; T += 0.5) {
      let y = p.baseload_daily + (wk ? p.weekend_offset_daily || 0 : 0);
      if (isNum(p.heating_balance_c)) y += p.heating_slope_per_c_day * Math.max(0, p.heating_balance_c - T);
      if (isNum(p.cooling_balance_c)) y += p.cooling_slope_per_c_day * Math.max(0, T - p.cooling_balance_c);
      out.push({ x: T, y }); } return out; };
    const bal = { id: "bal", afterDatasetsDraw(c) {
      const { ctx, chartArea: a, scales: { x } } = c;
      [[p.heating_balance_c, "heating below"], [p.cooling_balance_c, "cooling above"]].forEach(([v, l]) => { if (!isNum(v)) return;
        const px = x.getPixelForValue(v); ctx.save(); ctx.strokeStyle = css("--ink"); ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke();
        ctx.setLineDash([]); ctx.fillStyle = css("--ink"); ctx.font = "600 11px Inter, system-ui, sans-serif"; ctx.textAlign = px > a.right - 110 ? "right" : "left";
        ctx.fillText(`${l} ${nf(v, 0)} °C`, px + (ctx.textAlign === "right" ? -4 : 4), a.top + 11); ctx.restore(); }); } };
    chart("c-m4-cp", { type: "scatter", plugins: [bal],
      data: { datasets: [
        { label: "Day", data: rows.map(r => ({ x: r.temp_mean_c, y: r[col] })), backgroundColor: alpha(C.guess, .75), pointRadius: 2.2, order: 3 },
        { type: "line", label: "Model 4, weekdays", data: line(false), borderColor: C.model, borderWidth: 2.6, pointRadius: 0, order: 1 },
        ...(p.weekend_offset_daily ? [{ type: "line", label: "Model 4, weekends", data: line(true), borderColor: C.model, borderWidth: 1.8, borderDash: [6, 4], pointRadius: 0, order: 2 }] : [])] },
      options: { plugins: { tooltip: { callbacks: { label: c => `${c.dataset.label}: ${nf(c.raw.y, 0)} ${u}/day at ${nf(c.raw.x, 1)} °C` } } },
        scales: { x: { type: "linear", title: { display: true, text: "Daily mean outdoor temperature (°C)" } }, y: { beginAtZero: true, title: { display: true, text: `${state.meter} per day (${u})` } } } } });
  },
  good(el, t) {
    const Cp = t.metrics.changepoint || {}, C = COLOR();
    const ms = METERS.filter(m => Cp[m] && isNum(Cp[m].median_test_cvrmse));
    const sel = ms.includes(state.meter) ? state.meter : "electricity", e = Cp[sel] || {};
    const weak = ms.map(m => !(Cp[m].median_test_cvrmse < Cp[m].median_test_baseline_cvrmse));
    el.innerHTML = headline("c-m4-g1", `Knowing the outdoor temperature, Model 4 predicts a typical ${esc(sel)} day to within ${tip(`<b>${pct(e.median_test_cvrmse, 0)}</b>`, "cvrmse")} on 2017 H2 days it never saw; a flat average (with a weekend adjustment) is off by ${pct(e.median_test_baseline_cvrmse, 0)}.`,
        legendHtml([["Model 4", C.model], ["Simple guess: flat average", C.guess]]))
      + headline("c-m4-g2", `For ${tip(`<b>${pct(e["share_reliable_val_cvrmse_le_0.30"], 0)}</b> of ${esc(sel)} buildings`, "reliable")} the outdoor temperature explains daily use reliably (error at most 30% on 2017 H1 days).`,
        legendHtml([["Model 4", C.model]]))
      + `<p class="caveat">${UNIT_NOTE} Errors are % of normal use, so the meters can be compared.</p>`;
    hbar("c-m4-g1", { labels: ms, sets: [{ label: "Model 4", data: ms.map(m => Cp[m].median_test_cvrmse) }, { label: "Flat average", data: ms.map(m => Cp[m].median_test_baseline_cvrmse), kind: "guess" }],
      fmt: v => pct(v, 0), axis: "Typical daily error, % of normal use (lower is better)", weak });
    hbar("c-m4-g2", { labels: ms, sets: [{ label: "Reliable buildings", data: ms.map(m => Cp[m]["share_reliable_val_cvrmse_le_0.30"]) }],
      fmt: v => pct(v, 0), axis: "Buildings where temperature explains use reliably", max: 1 });
    const w = ms.filter((m, i) => weak[i]), known = w.length && w.every(m => m === "water" || m === "irrigation");
    return `${weakList(ms, weak, "a flat average")}${known ? " Their use hardly depends on the weather (documented known exceptions)." : ""}`;
  },
};

// ================================================================== TAB 6: MLOPS (induce drift = simulated drift + monitoring over time)
const DRIFT_KINDS = {
  heatwave: ["Heatwave", "outdoor air temperature up", "°C warmer"],
  sensor_fault: ["Sensor fault", "the meter stops reporting", "days"],
  new_equipment: ["New equipment", "more use every hour", "% more use"],
  schedule_change: ["Schedule change", "weekends used like weekdays", ""],
};
const ACTION_TEXT = {
  check_meter: "Check the meter: the readings look broken, not the building.",
  monitor: "Keep watching: one unusual week is not enough to act on.",
  investigate_building: "Investigate the building: the change has lasted several weeks.",
  retrain_candidate: "Consider retraining the forecast model for this meter.",
};
const ALERT_KIND = { data_quality: "Data quality", data_drift: "Data drift", concept_drift: "Behaviour change", performance_drift: "Forecast error" };
const SCENARIO_ROWS = [["heatwave", "Heatwave (+4 °C, all sites)"], ["sensor_fault", "Sensor fault (one building)"],
  ["new_equipment", "New equipment (+30 %, 10 % of buildings)"], ["schedule_change", "Schedule change (10 % of buildings)"]];
const drift = { kind: "new_equipment", size: {}, mode: "zero", week: null };
const driftOptions = () => once("drift:options", () => api("/api/site/drift/options"));

function alertRows(alerts) {
  if (!alerts.length) return `<p class="sub" style="margin:4px 0">No alert: the week looks like the same weeks of 2016.</p>`;
  return `<ul class="alerts">${alerts.map(a => {
    const thr = isNum(a.value) && isNum(a.threshold) ? `<span class="muted small">value ${nfix(a.value, 3)} vs threshold ${nfix(a.threshold, 3)}</span>` : "";
    return `<li><b>${esc(ALERT_KIND[a.type] || cap(String(a.type).replace(/_/g, " ")))}</b>${a.severity ? ` <span class="pill ${a.severity === "high" ? "high" : ""}">${esc(a.severity)}</span>` : ""}
      <div>${esc(a.message)}</div>${thr}<div class="act">→ ${esc(ACTION_TEXT[a.recommended_action] || a.recommended_action || "")}</div></li>`;
  }).join("")}</ul>`;
}

async function viewMlops(el, { b }) {
  const o = await driftOptions();
  if (!drift.week) drift.week = o.default.week || o.weeks[Math.floor(o.weeks.length / 2)];
  Object.entries(o.sizes).forEach(([k, s]) => { if (!isNum(drift.size[k])) drift.size[k] = s.default; });
  const isDefault = b.building_id === o.default.building_id && state.meter === o.default.meter;
  el.innerHTML = `${mlopsNav("mlops")}<div class="intro"><span class="tag">MLOps</span><h1>Induce drift</h1>
      <p class="lead">Change one real week on purpose and see whether drift monitoring notices. The change is applied to a copy, never to the data.</p></div>
    <div class="card"><h2>Simulated drift <span class="pill">simulated drift</span></h2>
      <p class="sub">Building and meter come from the picker above${isDefault ? " (the suggested example: it is not a “check data” building, its real week raises no alert, and every drift type at its default size raises one)" :
        ` · <button class="link" id="d-example">use the suggested example (${esc(o.default.building_id)}, ${esc(o.default.meter)})</button>`}.</p>
      <div class="controls d-controls">
        <label>Week of 2017 <select id="d-week">${o.weeks.map(w => `<option value="${w}"${w === drift.week ? " selected" : ""}>${new Date(w + "T12:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" })}</option>`).join("")}</select></label>
        <div class="seg typesel" role="group" aria-label="Drift type">${o.kinds.map(k => `<button data-k="${k}" aria-pressed="${k === drift.kind}">${esc(DRIFT_KINDS[k][0])}</button>`).join("")}</div>
        <label id="d-size-l">Size <input type="number" id="d-size" inputmode="decimal"> <span id="d-unit" class="muted"></span></label>
        <label id="d-mode-l">Fault <select id="d-mode"><option value="zero">stuck at 0</option><option value="missing">missing readings</option></select></label>
        <button class="act" id="d-run">Run the drift check</button>
      </div>
      <p class="small muted" id="d-what"></p>
      <div id="d-out"></div></div>
    <div class="card"><h2>Monitoring over time: ${esc(state.meter)}</h2>
      <p class="sub">The batch monitor ran every week of 2017 H2 on real data and on four drifted copies of it. A filled cell is a week with alerts that the real data does not raise; the outlined cell is the week the drift starts.</p>
      <div id="d-time"><span class="muted">Loading…</span></div></div>
    <div class="card"><h2>Thresholds and false alarms: ${esc(state.meter)}</h2><div id="d-batch"><span class="muted">Loading…</span></div></div>`;
  const ex = document.getElementById("d-example");
  if (ex) ex.onclick = () => selectBuilding(o.default.building_id, o.default.meter);
  const sizeIn = document.getElementById("d-size"), modeSel = document.getElementById("d-mode");
  const syncControls = () => {
    el.querySelectorAll(".typesel button").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.k === drift.kind)));
    const s = o.sizes[drift.kind];
    document.getElementById("d-size-l").style.display = s ? "" : "none";
    document.getElementById("d-mode-l").style.display = drift.kind === "sensor_fault" ? "" : "none";
    if (s) { sizeIn.min = s.min; sizeIn.max = s.max; sizeIn.step = drift.kind === "sensor_fault" ? 1 : "any"; sizeIn.value = drift.size[drift.kind]; document.getElementById("d-unit").textContent = s.unit; }
    modeSel.value = drift.mode;
    document.getElementById("d-what").textContent = `${DRIFT_KINDS[drift.kind][0]}: ${DRIFT_KINDS[drift.kind][1]}.`;
  };
  el.querySelectorAll(".typesel button").forEach(x => x.addEventListener("click", () => { drift.kind = x.dataset.k; syncControls(); }));
  sizeIn.addEventListener("change", () => { if (isNum(sizeIn.value)) drift.size[drift.kind] = Number(sizeIn.value); });
  modeSel.addEventListener("change", () => { drift.mode = modeSel.value; });
  document.getElementById("d-week").addEventListener("change", e => { drift.week = e.target.value; });
  syncControls();
  document.getElementById("d-run").onclick = () => runDrift(b, o);
  overTime(state.meter).catch(e => { document.getElementById("d-time").innerHTML = `<p class="notice err">Monitoring results not available (${esc(e.message)}).</p>`; });
  batchDrift(state.meter).catch(e => { document.getElementById("d-batch").innerHTML = `<p class="notice err">Thresholds not available (${esc(e.message)}).</p>`; });
}

// calibrated thresholds + how often the detectors fire on normal (H1) and real (H2) weeks, from GET /api/v1/mlops/drift
async function batchDrift(meter) {
  const d = await mlops(`drift?scenario=none&meter=${encodeURIComponent(meter)}`), el = document.getElementById("d-batch");
  const fa = d.false_alarm_calibration || {}, h1 = fa.H1_calibration || {}, h2 = fa.H2_headline || {};
  const rows = [["Input distribution (KS)", "ks_weeks"], ["Prediction distribution (PSI)", "prediction_psi_weeks"], ["Forecast error ratio", "error_ratio_weeks"],
    ["Site weather", "site_weather_weeks"], ["Data quality (per building)", "data_quality_weeks"], ["Dead meter (per building)", "dead_meter_weeks"],
    ["Usage level (per building)", "building_level_weeks"], ["Weekend schedule (per building)", "building_schedule_weeks"]].filter(([, k]) => k in h1 || k in h2);
  el.innerHTML = `<p class="sub">Rule ${esc(d.rule)}: each threshold is the largest value seen in the ${nf(h1.weeks, 0)} normal weeks of 2017 H1, plus ${pct(d.margin, 0)}. Reference: ${esc(d.reference)}.</p>
    <div class="tablewrap"><table><thead><tr><th>Detector</th><th class="num">Weeks firing, 2017 H1 (${nf(h1.weeks, 0)}, calibration)</th><th class="num">Weeks firing, 2017 H2 (${nf(h2.weeks, 0)}, real data)</th></tr></thead>
      <tbody>${rows.map(([l, k]) => `<tr><td>${esc(l)}</td><td class="num">${nf(h1[k], 0)}</td><td class="num">${nf(h2[k], 0)}</td></tr>`).join("")}</tbody></table></div>
    <p class="caveat">A per-building detector counts a week when any one building fires, so with every building of the meter checked it fires in most weeks; the share of building-weeks is in docs/DRIFT.md.</p>
    <details class="tech-d"><summary><h2>Input thresholds (KS statistic)</h2></summary>
      <div class="tablewrap"><table><thead><tr><th>Model 2 input</th><th class="num">KS threshold</th></tr></thead>
        <tbody>${(d.features || []).map(f => `<tr><td><code>${esc(f.name)}</code></td><td class="num">${nfix(f.ks_threshold, 4)}</td></tr>`).join("")}
        <tr><td>Prediction PSI</td><td class="num">${nfix((d.thresholds || {}).prediction_psi, 4)}</td></tr></tbody></table></div></details>`;
}

async function runDrift(b, o) {
  const out = document.getElementById("d-out"), run = document.getElementById("d-run"), C = COLOR();
  run.disabled = true; out.innerHTML = `<span class="muted">Building the week and checking it twice…</span>`;
  try {
    const q = new URLSearchParams({ meter: state.meter, week: drift.week, type: drift.kind, mode: drift.mode });
    if (o.sizes[drift.kind]) q.set("size", drift.size[drift.kind]);
    const d = await api(`/api/site/drift/week/${encodeURIComponent(b.building_id)}?${q}`);
    const [r0, r1] = await Promise.all([api("/api/v1/monitoring/check", post(d.original)), api("/api/v1/monitoring/check", post(d.drifted))]);
    const heat = d.drift.type === "heatwave", L = d.rows.map(r => r.timestamp);
    out.innerHTML = `<p class="notice"><b>Simulated drift.</b> ${esc(d.drift.description)} Week of ${esc(new Date(d.week + "T12:00").toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" }))}, compared with the same weeks of 2016 (${esc(r1.reference.from)} to ${esc(r1.reference.to)}).</p>
      <p class="hl-s">${r1.alerts.length > r0.alerts.length ? `Monitoring <b>noticed</b>: ${plural(r1.alerts.length, "alert")} with the drift, ${plural(r0.alerts.length, "alert")} on the real week.`
        : r1.alerts.length ? `Monitoring raised ${plural(r1.alerts.length, "alert")}, the same number as on the real week.` : `Monitoring did <b>not</b> notice this change (no alert). Try a larger size.`}</p>
      ${legendHtml([[heat ? "Real outdoor temperature" : "Real week", C.guess, "line"], [heat ? "With the heatwave" : "With simulated drift", C.model, "line"]])}
      <div class="chart"><canvas id="c-drift" role="img" aria-label="The week before and after the simulated drift"></canvas></div>
      <div class="d-cols"><div><h3>Real week</h3>${alertRows(r0.alerts)}</div><div><h3>With simulated drift</h3>${alertRows(r1.alerts)}</div></div>
      <p class="caveat">${esc(cap(r1.not_computed))} are not part of a one-building check${r1.scores.error_note ? `; the forecast-error check needs Model 2 forecasts and is not run here` : ""}. Units: ${esc(d.unit)}.</p>`;
    const k0 = heat ? "air" : "original", k1 = heat ? "air_drifted" : "drifted";
    const unit = heat ? "°C" : d.unit;
    chart("c-drift", { type: "line",
      data: { labels: L, datasets: [
        { label: heat ? "Real" : "Real week", data: d.rows.map(r => r[k0]), borderColor: C.guess, borderWidth: 1.6, pointRadius: 0, spanGaps: false },
        { label: "Simulated drift", data: d.rows.map(r => r[k1]), borderColor: C.model, borderWidth: 2, pointRadius: 0, spanGaps: false }] },
      options: { interaction: { mode: "index", intersect: false },
        plugins: { tooltip: { callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${isNum(c.raw) ? nf(c.raw, 1) + " " + unit : "no reading"}` } } },
        scales: { x: { ticks: tickHours(L), grid: { display: false } },
                  y: { beginAtZero: !heat, title: { display: true, text: heat ? "Outdoor air temperature (°C)" : `${state.meter} per hour (${d.unit})` } } } } });
  } catch (e) {
    out.innerHTML = `<p class="notice err">The drift check could not run (${esc(e.message)}).</p>`;
  } finally { run.disabled = false; }
}

async function overTime(meter) {
  const res = await Promise.all(["none", ...SCENARIO_ROWS.map(r => r[0])].map(s =>
    once(`mon:${s}:${meter}`, () => api(`/api/v1/monitoring?scenario=${s}&meter=${encodeURIComponent(meter)}`)).catch(e => ({ error: e.message }))));
  const [none, ...sc] = res, el = document.getElementById("d-time");
  if (none.error) { el.innerHTML = `<p class="notice err">${esc(none.error)}.</p>`; return; }
  // the drifted copies cover 2017 H2; the real-data run covers all of 2017: show the scenario weeks
  const weeks = [...new Set(sc.flatMap(r => (r.windows || []).map(w => w.week_start)))].sort();
  if (!weeks.length) { el.innerHTML = `<p class="notice err">No drift scenario results for ${esc(meter)}.</p>`; return; }
  const cols = `style="grid-template-columns:repeat(${weeks.length}, minmax(0, 1fr))"`;
  const fmtW = w => new Date(w + "T12:00").toLocaleDateString("en-GB", { day: "numeric", month: "short" });
  const row = (label, r, s) => {
    if (r.error) return `<div class="tl-row"><span class="tl-lab">${esc(label)}</span><span class="muted small">${esc(r.error)}</span></div>`;
    const by = Object.fromEntries(r.windows.map(w => [w.week_start, w.alerts.filter(a => !a.also_in_none)]));
    const max = Math.max(1, ...Object.values(by).map(a => a.length));
    const cells = weeks.map(w => { const a = by[w] || [], n = a.length, start = w === r.drift_start;
      const checks = [...new Set(a.map(x => String(x.check || x.feature || x.type).replace(/_/g, " ")))].join(", ");
      return `<span class="tl-c${start ? " start" : ""}" style="${n ? `background:${alpha(css("--accent"), .25 + .75 * n / max)}` : ""}" title="${esc(`${fmtW(w)}: ${n ? `${plural(n, "new alert")} (${checks})` : "no new alert"}${start ? " · drift starts" : ""}`)}"></span>`; }).join("");
    const sm = r.summary || {};
    const verdict = sm.detected ? `detected ${sm.delay_days === 0 ? "in the first week" : `after ${plural(sm.delay_days, "day")}`}` : "not detected";
    return `<div class="tl-row"><span class="tl-lab">${esc(label)}<br><span class="muted small">${esc(verdict)}</span></span><span class="tl-cells" ${cols}>${cells}</span></div>`;
  };
  const real = weeks.map(w => { const a = (none.windows.find(x => x.week_start === w) || { alerts: [] }).alerts.length;
    return `<span class="tl-c bg" title="${esc(`${fmtW(w)}: ${plural(a, "alert")} on real data`)}" style="opacity:${a ? .35 + .65 * Math.min(1, a / 150) : .15}"></span>`; }).join("");
  el.innerHTML = `<div class="timeline">${SCENARIO_ROWS.map(([s, label], i) => row(label, sc[i], s)).join("")}
      <div class="tl-row"><span class="tl-lab">Real data, no drift<br><span class="muted small">background alerts (grey)</span></span><span class="tl-cells" ${cols}>${real}</span></div>
      <div class="tl-row"><span class="tl-lab"></span><span class="tl-cells tl-axis"><span>${esc(fmtW(weeks[0]))}</span><span>${esc(fmtW(weeks[weeks.length - 1]))}</span></span></div></div>
    <p class="caveat">Weeks of 2017 H2 (Monday to Sunday). Darker = more alerts in that week that the real data does not raise. Hover or tap a cell for its alerts.</p>`;
}

// ================================================================== MLOps pages (lifecycle, pipeline, versioning, scores, governance, system)
// Every value comes from GET /api/v1/mlops/* (src/green_building/api/v1/mlops.py), which reads the repo files at request time.
const mlops = p => once(`mlops:${p}`, () => api(`/api/v1/mlops/${p}`));
const mlopsNav = cur => `<nav class="subtabs" aria-label="MLOps pages">${MLOPS_SUBS.map(([k, l]) =>
  `<a href="#${k}"${k === cur ? ` aria-current="page"` : ""}>${l}</a>`).join("")}</nav>`;
const STATUS_PILL = { ok: ["pass", "in place"], pass: ["pass", "pass"], partial: ["medium", "partial"], unavailable: ["", "not in this deployment"],
  not_deployed: ["", "not in this deployment"], fail: ["fail", "failing"], missing: ["fail", "missing"], production: ["pass", "production"],
  candidate: ["medium", "candidate"], archived: ["", "archived"], active: ["pass", "active"], documented: ["pass", "documented"], configured: ["pass", "configured"] };
const statusPill = s => { const [c, l] = STATUS_PILL[s] || ["", String(s ?? "unknown").replace(/_/g, " ")]; return `<span class="pill ${c}">${esc(l)}</span>`; };
const LIFECYCLE_LINK = { pipeline: "mlops-pipeline", versioning: "mlops-versioning", drift: "mlops", system: "mlops-system", governance: "mlops-governance" };
const when = s => { if (!s) return "—"; const d = new Date(s); return isNaN(d) ? esc(s ?? "—") : d.toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" }); };
const tbl = (head, rows) => `<div class="tablewrap"><table><thead><tr>${head.map(h => `<th${h.startsWith("#") ? ` class="num"` : ""}>${esc(h.replace(/^#/, ""))}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
const kv = obj => `<dl class="kv">${Object.entries(obj).map(([k, v]) => `<dt>${esc(cap(k.replace(/_/g, " ")))}</dt><dd>${typeof v === "object" && v !== null ? esc(JSON.stringify(v)) : esc(v)}</dd>`).join("")}</dl>`;
const intro = (title, lead) => `<div class="intro"><span class="tag">MLOps</span><h1>${esc(title)}</h1><p class="lead">${lead}</p></div>`;

const MLOPS_VIEWS = {
  async "mlops-lifecycle"(el) {
    const [d, o] = await Promise.all([mlops("lifecycle"), mlops("overview").catch(() => null)]);
    const ov = o ? [["Models in production", nf(o.models_in_production, 0), "collections with a production version"],
      ["Versions tracked", nf(o.total_models_tracked, 0), "in the version history"],
      ["Quality gates", nf(o.quality_gates_total, 0), "checked before any promotion"],
      ["Drift scenarios caught", `${nf(o.active_drift_scenarios, 0)} of 4`, "electricity, batch monitor"],
      ["Prediction / efficiency", `${esc(o.production_prediction_version ?? "—")} / ${esc(o.production_efficiency_version ?? "—")}`, "production versions"],
      ["Last commit", esc(o.head_commit ?? "—"), when(o.last_deployment)]] : [];
    el.innerHTML += intro("Lifecycle", "Every MLOps stage from data to governance, in pipeline order, with what is in place for each. Read from the repository when the page loads.")
      + (ov.length ? `<div class="ov-strip">${ov.map(([k, v, s]) => `<div class="tile"><div class="k">${esc(k)}</div><div class="v small-v">${v}</div><div class="d">${s}</div></div>`).join("")}</div>` : "")
      + `<ol class="lc-flow">${d.stages.map((s, i) => `<li><a href="#lc-${esc(s.id)}" onclick="document.getElementById('lc-${esc(s.id)}').scrollIntoView({behavior:'smooth'});return false;"><b>${i + 1}</b> ${esc(s.name)}</a></li>`).join("")}</ol>
      <div class="lc-grid">${d.stages.map((s, i) => `<div class="card" id="lc-${esc(s.id)}"><h3>${i + 1}. ${esc(s.name)} ${statusPill(s.status)}</h3>
        <ul class="kpi-list">${s.facts.map(f => `<li>${esc(f)}</li>`).join("")}</ul>
        <p class="small">${s.files.map(f => `<code>${esc(f)}</code>`).join(" ")}</p>
        ${LIFECYCLE_LINK[s.tab] ? `<p class="small"><a href="#${LIFECYCLE_LINK[s.tab]}">Details →</a></p>` : ""}</div>`).join("")}</div>`;
  },
  // The whole pipeline in detail, from GET /api/v1/mlops/pipeline-map (dvc.yaml, dvc.lock, configs, reports, workflows)
  async "mlops-pipeline"(el) {
    const d = await mlops("pipeline-map"), S = d.stages, A = d.after_pipeline;
    const byId = Object.fromEntries(S.map(s => [s.id, s]));
    const link = id => byId[id] ? `<a href="#st-${esc(id)}" class="stlink" data-st="${esc(id)}"><code>${esc(id)}</code></a>` : `<code>${esc(id)}</code>`;
    const nGates = S.reduce((n, s) => n + s.gates.length, 0), nPass = S.reduce((n, s) => n + s.gates.filter(g => g.passed).length, 0);
    el.innerHTML += intro("The whole MLOps pipeline", `From the raw BDG2 files to a served, monitored and retrainable model: ${plural(S.length, "DVC stage")} joined by ${plural(d.edges.length, "data dependency", "data dependencies")}, then ${plural(A.length, "step")} after training. Every value is read from <code>dvc.yaml</code>, <code>dvc.lock</code>, the configs, the reports and the CI workflows when the page loads. Click any box to jump to its details.`)
      + `<div class="strip4">${[["DVC stages", S.length], ["Dependencies", d.edges.length], ["Gates on these stages, passing", `${nPass} / ${nGates}`], ["Steps after training", A.length]]
          .map(([k, v]) => `<div class="tile"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div></div>`).join("")}</div>
      <div class="card"><h2>1 · Data and model pipeline (DVC)</h2><p class="sub">Each box is a DVC stage; an arrow means the stage on the right reads a file the stage on the left wrote. Re-running <code>dvc repro</code> re-runs a stage only when one of its inputs changed.</p>
        ${legendHtml(Object.entries(PIPE_GROUPS).map(([g, c]) => [g, css(c)]))}<div class="dag-wrap" id="dag"></div></div>
      <div class="card"><h2>2 · After training: track, gate, promote, serve, monitor, retrain</h2>
        <ol class="loop">${A.map((a, i) => `<li><a href="#ap-${esc(a.id)}" class="stlink" data-st="ap-${esc(a.id)}"><b>${i + 1}. ${esc(a.name)}</b><span>${esc(a.tool)}</span></a></li>`).join("")}</ol>
        <p class="caveat">Retraining closes the loop: a retrained version goes back through tracking, quality gates and promotion before it can serve. Nothing retrains by itself.</p></div>
      <h2 class="part">Every DVC stage in detail</h2>
      ${S.map((s, i) => stageCard(s, i, link)).join("")}
      <h2 class="part">Every step after training in detail</h2>
      ${A.map(afterCard).join("")}`;
    drawDag(document.getElementById("dag"), S, d.edges);
    el.querySelectorAll(".stlink").forEach(a => a.addEventListener("click", e => { e.preventDefault(); const t = document.getElementById(a.dataset.st.startsWith("ap-") ? a.dataset.st : `st-${a.dataset.st}`); if (t) t.scrollIntoView({ behavior: "smooth", block: "start" }); }));
  },
  async "mlops-versioning"(el) {
    const d = await mlops("versioning");
    const prod = Object.entries(d.active_production || {}), guard = d.rollback_guard || {};
    el.innerHTML += intro("Versioning", `Every model version in the registry history (<code>${esc(d.registry_source)}</code>), which one serves in production, how each promotion and rollback happened, and the quality gates a version must pass.`)
      + `<div class="card"><h2>In production</h2>${tbl(["Collection", "Production version"], prod.map(([k, v]) => `<tr><td><code>${esc(k)}</code></td><td>${v ? `<b>${esc(v)}</b>` : `<span class="muted">none in production</span>`}</td></tr>`))}</div>
      <div class="card"><h2>Rollback (dry run)</h2><p class="sub">Rolls a collection back to its previous version in a demo copy of the history. It never moves a W&amp;B alias and never writes the committed history. Needs the API key.</p>
        ${tbl(["Collection", "Current", "Would restore", ""], Object.entries(guard).map(([k, g]) => `<tr><td><code>${esc(k)}</code></td><td>${esc(g.current)}</td>
          <td>${g.eligible ? esc(g.target) : `<span class="muted">${esc(g.reason || "not eligible")}</span>`}</td>
          <td>${g.eligible ? `<button class="act" data-rb="${esc(k)}">Dry-run rollback</button>` : ""}</td></tr>`))}
        <div id="rb-out"></div>${d.production_safeguard ? `<p class="caveat">${esc(d.production_safeguard)}</p>` : ""}</div>
      <div class="card"><h2>All versions (${nf(d.total_versions, 0)})</h2>${tbl(["Collection", "Version", "Status", "W&B version", "Trained on", "Gates", "Created", "Commit"],
        d.versions.map(v => `<tr><td><code>${esc(v.model)}</code></td><td><b>${esc(v.label)}</b></td><td>${statusPill(v.status)}</td><td>${esc(v.wandb_version ?? "—")}</td>
          <td>${esc((v.trained_on || {}).dataset || "—")}${(v.trained_on || {}).scenario ? ` <span class="pill medium">${esc(v.trained_on.scenario)}</span>` : ""}</td>
          <td>${v.gates ? `${v.gates.status === "unavailable" ? `<span class="pill">no gate result</span>` : statusPill(v.gates.status)} <span class="muted small">${nf(v.gates.passed, 0)}/${nf(v.gates.total, 0)}</span>` : "—"}</td>
          <td class="small">${when(v.created_at)}</td><td><code>${esc(String(v.git_sha || "").slice(0, 7) || "—")}</code></td></tr>`))}</div>
      <div class="card"><h2>Audit trail (latest ${plural(d.audit_events.length, "event")})</h2>${tbl(["When", "Action", "Collection", "Change", "By", "Reason"],
        [...d.audit_events].reverse().map(e => `<tr><td class="small">${when(e.at)}</td><td><b>${esc(e.action)}</b>${e.dry_run ? ` <span class="pill">dry run</span>` : ""}${e.promotion_type === "demo" ? ` <span class="pill medium">demo</span>` : ""}</td>
          <td><code>${esc(e.model || "—")}</code></td><td>${e.from_label ? `${esc(e.from_label)} → ` : ""}${esc(e.label || e.to_label || (e.records ? plural(e.records, "record") : "—"))}</td>
          <td>${esc(e.by || "—")}</td><td class="small">${esc(e.reason || "")}</td></tr>`))}</div>
      <div class="card"><h2>Quality gates (${nf(d.total_quality_gates, 0)} in total)</h2><p class="sub">The gates below are the ones a promotion checks; each compares the committed metric with its baseline, with a ${pct(d.tolerance_relative, 0)} regression tolerance against the reference.</p>
        ${tbl(["Model", "Gate", "Must be", "Why"], d.quality_gates.map(g => `<tr><td>${esc(g.model)}</td><td>${esc(g.label)}</td>
          <td>${esc(g.rule)} ${esc(g.baseline_label || (isNum(g.threshold) ? g.threshold : ""))}</td><td class="small">${esc(g.reason || "")}</td></tr>`))}</div>`;
    el.querySelectorAll("button[data-rb]").forEach(b => b.addEventListener("click", async () => {
      const out = document.getElementById("rb-out");
      b.disabled = true; out.innerHTML = `<span class="muted">Running the dry run…</span>`;
      try {
        const r = await api("/api/v1/mlops/rollback", post({ model: b.dataset.rb, reason: "dry-run rollback from the site", by: "site user", dry_run: true }));
        out.innerHTML = `<p class="notice"><b>Dry run.</b> ${r.status === "success" ? `${esc(r.model)}: ${esc(r.rolled_back_version)} → ${esc(r.restored_version)}, recorded in ${esc(r.saved_to)}.` : esc(r.message || r.status)}</p>`;
      } catch (e) { out.innerHTML = `<p class="notice err">The rollback did not run (${esc(e.message)}).</p>`; }
      finally { b.disabled = false; }
    }));
  },
  async "mlops-scores"(el) {
    const d = await mlops("performance"), M = d.models || {};
    const m1 = M.M1_Efficiency || {}, m2 = M.M2_Prediction || {}, m3 = M.M3_Anomaly || {}, m4 = M.M4_Performance || {};
    const card = (m, body, tab) => `<div class="card"><h2>${esc(m.name || "")} ${statusPill(m.status === "operational" ? "ok" : m.status)}</h2><p class="sub">${esc(m.model_family || "")}</p>${body}
      <p class="small"><a href="#${tab}">Open the ${esc(TABS.find(([k]) => k === tab)[1])} tab →</a></p></div>`;
    el.innerHTML += intro("Model scores", "The headline test results of the four models on one page, from the committed metrics. Each model's own tab explains them per meter and per building.")
      + card(m1, `<div class="kpis"><div><b>Buildings assessed (electricity)</b><span>${nf(m1.buildings_analyzed, 0)}</span></div>
          <div><b>${tip("Agreement with ENERGY STAR", "energystar")}</b><span>${nfix(m1.energy_star_agreement, 2)}</span><em>${nfix(m1.energy_star_global_baseline, 2)} without peers</em></div></div>
          ${m1.bands ? kv(m1.bands) : ""}`, "m1")
      + card(m2, tbl(["Horizon", "#Model 2 MAE (kWh)", "#Repeat-last-value MAE (kWh)", "#Better by", "#RMSE (kWh)", "#Trees used"],
          Object.values(m2.horizons || {}).map(h => `<tr><td>${esc(h.horizon)}</td><td class="num"><b>${nfix(h.mae, 2)}</b></td><td class="num">${nfix(h.baseline_mae, 2)}</td>
            <td class="num">${esc(h.improvement_pct)}</td><td class="num">${nfix(h.rmse, 2)}</td><td class="num">${nf(h.best_iteration, 0)}</td></tr>`))
          + (m2.note ? `<p class="caveat">${esc(m2.note)}</p>` : ""), "m2")
      + card(m3, `<div class="kpis"><div><b>${tip("F1 on planted anomalies", "caught")}</b><span>${nfix(m3.f1_score, 3)}</span><em>${nfix(m3.baseline_f1, 3)} for the time-of-week rule</em></div>
          <div><b>Precision</b><span>${esc(m3.precision)}</span></div><div><b>Recall</b><span>${esc(m3.recall)}</span></div>
          <div><b>Hours flagged, real test data</b><span>${esc(m3.real_flag_rate)}</span></div></div>`, "m3")
      + card(m4, `<div class="kpis"><div><b>Temperature models fitted (electricity)</b><span>${nf(m4.models_fitted, 0)}</span></div>
          <div><b>${tip("Median test CV(RMSE)", "cvrmse")}</b><span>${esc(m4.median_test_cvrmse)}</span><em>${esc(m4.ashrae_guideline_cvrmse || "")}</em></div>
          <div><b>Beat the flat (1P) model on test</b><span>${esc(m4.share_beats_baseline_test)}</span></div></div>
          ${m4.forms_breakdown ? `<p class="sub">Model forms: ${Object.entries(m4.forms_breakdown).map(([k, v]) => `${esc(k)} ${nf(v, 0)}`).join(" · ")}</p>` : ""}`, "m4")
      + `<p class="caveat">${esc(d.note || "")}</p>`;
  },
  async "mlops-governance"(el) {
    const d = await mlops("governance"), dc = d.data_card || {}, au = d.authentication || {}, lim = d.model_limitations || {};
    el.innerHTML += intro("Governance", "What is documented about the data and the models, the evaluation standards they are held to, their known limits, and how the API is protected.")
      + `<div class="card"><h2>Data card</h2><p class="sub">${esc(dc.title)} · <code>${esc(dc.file)}</code></p>
          <div class="kpis"><div><b>Buildings</b><span>${nf(dc.buildings, 0)}</span></div><div><b>Sites</b><span>${nf(dc.sites, 0)}</span></div>
          <div><b>Meters</b><span>${nf(dc.meters, 0)}</span></div><div><b>Period</b><span>${esc(dc.temporal_range)}</span></div></div></div>
      <div class="card"><h2>Model cards</h2>${tbl(["Model", "Card", "Status"], (d.model_cards || []).map(c => `<tr><td><b>${esc(c.id)}</b> ${esc(c.name)}</td><td><code>${esc(c.file)}</code></td><td>${statusPill(c.status)}</td></tr>`))}</div>
      <div class="card"><h2>Evaluation standards</h2>${tbl(["Metric", "Formula", "Guideline", "Where it stands"], Object.values(d.evaluation_standards || {}).map(s =>
          `<tr><td><b>${esc(s.name)}</b></td><td class="small">${esc(s.formula || "—")}</td><td class="small">${esc(s.ashrae_14_guideline || "—")}</td><td class="small">${esc(s.status || "—")}</td></tr>`))}</div>
      <div class="card"><h2>Model limitations</h2><p class="sub"><code>${esc(lim.file || "")}</code></p>
          <ul class="kpi-list">${Object.entries(lim).filter(([k]) => k !== "file").map(([k, v]) => `<li><b>${esc(cap(k.replace(/_/g, " ")))}:</b> ${esc(v)}</li>`).join("")}</ul></div>
      <div class="card"><h2>API access</h2><p>${esc(au.feature)} ${statusPill(au.status)}</p><p class="caveat">${esc(au.governance_branch_status || "")}</p></div>`;
  },
  async "mlops-system"(el) {
    const d = await mlops("system");
    const tool = (name, t) => `<tr><td><b>${esc(name)}</b></td><td>${statusPill(t.status)}</td><td>${t.url ? `<a href="${esc(t.url)}" target="_blank" rel="noopener">${esc(t.url)}</a>` : "—"}</td><td class="small">${esc(t.note || "")}</td></tr>`;
    el.innerHTML += intro("System", "Health of the running API process, the routes it serves, and the Prometheus / Grafana monitoring stack (part of the Docker setup, not of every deployment).")
      + `<div class="strip4">${[["Status", d.status], ["Live / ready", `${d.api_liveness} / ${d.api_readiness}`], ["Uptime", d.uptime_human], ["Memory", `${nf(d.process_memory_mb, 0)} MB`]]
          .map(([k, v]) => `<div class="tile"><div class="k">${esc(k)}</div><div class="v small-v">${esc(v)}</div></div>`).join("")}</div>
      <div class="card"><h2>This process</h2>${kv({ service: d.service, deployment: d.deployment, platform: d.platform, python: d.python_version, cpus: d.cpu_count })}</div>
      <div class="card"><h2>Monitoring stack</h2>${tbl(["Tool", "Status", "Link", "Note"], [tool("Prometheus", d.prometheus || {}), tool("Grafana", d.grafana || {}), tool("Node exporter", d.node_exporter || {})])}
        <p class="sub">The Grafana boards are on the <a href="#mlops-grafana">Grafana page</a>. Prometheus scrapes this API at <a href="/metrics" target="_blank" rel="noopener"><code>/metrics</code></a>.</p></div>
      <div class="card"><h2>Monitored routes</h2>${tbl(["Route", "Method", "Status"], (d.monitored_endpoints || []).map(r => `<tr><td><code>${esc(r.endpoint)}</code></td><td>${esc(r.method)}</td><td>${statusPill(r.status)}</td></tr>`))}</div>`;
  },
  // the provisioned Grafana boards: embedded live when GBA_GRAFANA_URL points at a running Grafana, described otherwise
  async "mlops-grafana"(el) {
    const d = await mlops("system"), g = d.grafana || {}, p = d.prometheus || {}, boards = g.dashboards || [];
    const base = g.url ? String(g.url).replace(/\/+$/, "") : null;
    const theme = matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    el.innerHTML += intro("Grafana", "Live charts of the running service from Prometheus: API traffic and latency, model inference, the backend process and the host. They show only while the monitoring stack (Prometheus + Grafana, from <code>docker-compose.yml</code>) is running.")
      + (base ? boards.map(b => `<div class="card"><h2>${esc(b.title)} <a class="small" href="${esc(`${base}/d/${b.uid}`)}" target="_blank" rel="noopener">open in Grafana ↗</a></h2>
          <iframe class="gf-frame" src="${esc(`${base}/d/${b.uid}?orgId=1&kiosk&theme=${theme}&refresh=10s`)}" title="${esc(b.title)}" loading="lazy"></iframe></div>`).join("")
        : `<div class="card"><p class="notice"><b>Grafana is not running for this site</b>${g.note ? ` (${esc(g.note)})` : ""}. To see the boards live on this machine:</p>
          <ol class="kpi-list"><li>Start Docker Desktop, set <code>GBA_GRAFANA_ADMIN_PASSWORD</code> in <code>.env</code>, then run <code>docker compose up -d</code>.</li>
            <li>Add <code>GBA_GRAFANA_URL=http://127.0.0.1:3000</code> and <code>GBA_PROMETHEUS_URL=http://127.0.0.1:9090</code> to <code>.env</code> and restart the API.</li>
            <li>This page then shows the boards below, live, refreshed every 10 s.</li></ol>
          <p class="sub">Prometheus: ${statusPill(p.status)} · scrapes <code>${esc(p.metrics_endpoint || "/metrics")}</code> every ${esc(p.scrape_interval || "—")}.</p></div>
          <div class="lc-grid">${boards.map(b => `<div class="card"><h3>${esc(b.title)}</h3>
            ${(b.panels || []).length ? `<ul class="kpi-list">${b.panels.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : `<p class="sub">Panel list not available here.</p>`}
            ${b.file ? `<p class="small"><code>${esc(b.file)}</code></p>` : ""}</div>`).join("")}</div>`);
  },
};
// ------------------------------------------------------------------ pipeline page helpers
const PIPE_GROUPS = { Data: "--s1", Models: "--s3", Outputs: "--s4", Monitoring: "--s7" };
function bytes(n) {
  if (!isNum(n)) return "";
  const u = ["B", "KB", "MB", "GB"]; let x = Number(n), i = 0;
  while (x >= 1024 && i < u.length - 1) { x /= 1024; i++; }
  return `${nf(x, x < 10 && i ? 1 : 0)} ${u[i]}`;
}
const fileMeta = f => [bytes(f.size), isNum(f.nfiles) ? plural(f.nfiles, "file") : ""].filter(Boolean).join(" · ");
const paramText = v => typeof v === "object" && v !== null ? JSON.stringify(v, null, 1).replace(/\n\s*/g, " ") : String(v ?? "—");
function stageCard(s, i, link) {
  const color = css(PIPE_GROUPS[s.group] || "--ink-3");
  const deps = s.deps.map(f => `<li><code>${esc(f.path)}</code> <span class="muted small">${esc(fileMeta(f))}${f.kind === "code" ? " · code" : ""}</span>
      ${f.from_stage ? `<span class="small"> ← from ${link(f.from_stage)}</span>` : f.kind === "code" ? "" : `<span class="small muted"> ← source data</span>`}</li>`).join("");
  const outs = s.outs.map(f => `<li><code>${esc(f.path)}</code> <span class="muted small">${esc(fileMeta(f))}</span>
      ${f.to_stages.length ? `<span class="small"> → read by ${f.to_stages.map(link).join(", ")}</span>` : ""}</li>`).join("");
  const params = Object.entries(s.params);
  return `<div class="card stage-card" id="st-${esc(s.id)}" style="border-left:4px solid ${color}">
    <h3 class="st-h"><span class="st-n">${i + 1}</span> ${esc(s.id)} <span class="pill" style="background:${alpha(color, .18)};color:var(--ink)">${esc(s.group)}</span>
      ${s.locked ? `<span class="pill pass">recorded in dvc.lock</span>` : `<span class="pill fail">not in dvc.lock</span>`}${s.always_changed ? ` <span class="pill">runs every time</span>` : ""}</h3>
    <p>${esc(s.what)}</p>
    <pre class="code">${esc(s.cmd || "")}</pre>
    <div class="d-cols"><div><h3>Inputs (${s.deps.length})</h3><ul class="files">${deps || `<li class="muted">none</li>`}</ul></div>
      <div><h3>Outputs (${s.outs.length})</h3><ul class="files">${outs || `<li class="muted">none</li>`}</ul></div></div>
    ${params.length ? `<h3>Parameters <span class="muted small">configs/phase1.yaml</span></h3><dl class="kv">${params.map(([k, v]) => `<dt>${esc(k)}</dt><dd><code>${esc(paramText(v))}</code></dd>`).join("")}</dl>` : ""}
    ${s.results.length ? `<h3>Results</h3><dl class="kv">${s.results.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>` : ""}
    ${s.gates.length ? `<h3>Quality gates on this stage's metrics (${s.gates.filter(g => g.passed).length} / ${s.gates.length} pass)</h3>
      ${tbl(["Gate", "Meter", "#Value", "Must be", "#Baseline", "Result"], s.gates.map(g => `<tr><td>${esc(g.label)}</td><td>${esc(g.meter || "electricity")}</td>
        <td class="num">${nfix(g.value, 4)}</td><td>${esc(g.rule)} ${esc(g.baseline_label)}</td><td class="num">${nfix(g.baseline, 4)}</td><td>${statusPill(g.passed ? "pass" : "fail")}</td></tr>`))}` : ""}
  </div>`;
}
function afterCard(a, i) {
  const w = a.workflow;
  return `<div class="card stage-card" id="ap-${esc(a.id)}" style="border-left:4px solid var(--accent)">
    <h3 class="st-h"><span class="st-n">${i + 1}</span> ${esc(a.name)} <span class="pill">${esc(a.tool)}</span></h3>
    <p>${esc(a.what)}</p>
    ${(a.facts || []).length ? `<ul class="kpi-list">${a.facts.map(f => `<li>${esc(f)}</li>`).join("")}</ul>` : ""}
    ${w ? `<dl class="kv"><dt>Runs on</dt><dd>${esc(w.triggers.join(", "))}${w.push_branches.length ? ` · push to ${w.push_branches.map(b => `<code>${esc(b)}</code>`).join(", ")}` : ""}</dd></dl>
      <h3>Steps</h3><ol class="kpi-list">${w.steps.map(x => `<li>${esc(x)}</li>`).join("")}</ol>` : ""}
    ${(a.routes || []).length ? `<h3>Routes</h3>${tbl(["Method", "Route", "What"], a.routes.map(r => `<tr><td>${esc(r.method)}</td><td><code>${esc(r.path)}</code></td><td class="small">${esc(r.summary)}</td></tr>`))}` : ""}
    ${(a.events || []).length ? `<h3>Latest registry events</h3>${tbl(["When", "Action", "Collection", "Change", "By", "Reason"], [...a.events].reverse().map(e => `<tr><td class="small">${when(e.at)}</td>
        <td><b>${esc(e.action)}</b>${e.dry_run ? ` <span class="pill">dry run</span>` : ""}</td><td><code>${esc(e.model || "—")}</code></td>
        <td>${e.from_label ? `${esc(e.from_label)} → ` : ""}${esc(e.label || e.to_label || "—")}</td><td>${esc(e.by || "—")}</td><td class="small">${esc(e.reason || "")}</td></tr>`))}` : ""}
    <p class="small">${(a.files || []).map(f => `<code>${esc(f)}</code>`).join(" ")}</p></div>`;
}
// layered drawing of the DVC graph: column = longest path from a source stage
function drawDag(host, S, edges) {
  const depth = {}, ids = S.map(s => s.id);
  ids.forEach(id => depth[id] = 0);
  for (let k = 0; k < ids.length; k++) edges.forEach(([a, b]) => { depth[b] = Math.max(depth[b], depth[a] + 1); });
  const cols = [];
  ids.forEach(id => (cols[depth[id]] ||= []).push(id));
  const order = Object.keys(PIPE_GROUPS);
  cols.forEach(c => c.sort((a, b) => order.indexOf(S.find(s => s.id === a).group) - order.indexOf(S.find(s => s.id === b).group) || a.localeCompare(b)));
  const W = 134, H = 38, GX = 46, GY = 14, PAD = 8, maxRows = Math.max(...cols.map(c => c.length));
  const width = cols.length * W + (cols.length - 1) * GX + 2 * PAD, height = maxRows * H + (maxRows - 1) * GY + 2 * PAD;
  const pos = {};
  cols.forEach((c, ci) => { const off = (height - 2 * PAD - (c.length * H + (c.length - 1) * GY)) / 2;
    c.forEach((id, ri) => pos[id] = { x: PAD + ci * (W + GX), y: PAD + off + ri * (H + GY) }); });
  const grp = Object.fromEntries(S.map(s => [s.id, s.group]));
  host.innerHTML = `<svg class="dag" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="DVC stages and the data dependencies between them">
    <defs><marker id="dag-ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="${css("--ink-3")}"/></marker></defs>
    ${edges.map(([a, b]) => { const p = pos[a], q = pos[b]; const x1 = p.x + W, y1 = p.y + H / 2, x2 = q.x - 2, y2 = q.y + H / 2, mx = (x1 + x2) / 2;
      return `<path class="dag-e" data-a="${esc(a)}" data-b="${esc(b)}" d="M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}" marker-end="url(#dag-ah)"/>`; }).join("")}
    ${ids.map(id => { const p = pos[id], c = css(PIPE_GROUPS[grp[id]] || "--ink-3");
      return `<g class="dag-n" data-id="${esc(id)}" tabindex="0" role="link" aria-label="${esc(id)}: open details"><rect x="${p.x}" y="${p.y}" width="${W}" height="${H}" rx="8" fill="${alpha(c, .16)}" stroke="${c}" stroke-width="1.5"/>
        <text x="${p.x + W / 2}" y="${p.y + H / 2 + 4}" text-anchor="middle">${esc(id)}</text></g>`; }).join("")}
  </svg>`;
  host.querySelectorAll(".dag-n").forEach(n => {
    const go = () => document.getElementById(`st-${n.dataset.id}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
    n.addEventListener("click", go); n.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
    n.addEventListener("mouseenter", () => host.querySelectorAll(".dag-e").forEach(e => e.classList.toggle("hot", e.dataset.a === n.dataset.id || e.dataset.b === n.dataset.id)));
    n.addEventListener("mouseleave", () => host.querySelectorAll(".dag-e").forEach(e => e.classList.remove("hot")));
  });
}

async function viewMlopsPage(el) {
  el.innerHTML = mlopsNav(state.view);
  await MLOPS_VIEWS[state.view](el);
}

// ================================================================== PHASE 1 (the /present page, embedded: it keeps its own styles and scripts)
function viewPhase1(el) {
  if (el.querySelector("iframe")) return;   // keep its scroll position and demo state between visits
  el.innerHTML = `<div class="intro"><span class="tag">Phase 1</span><h1>Phase 1 review and “Try the models”</h1>
      <p class="lead">The Phase 1 results by checklist item, and live model demos. <a href="/present" target="_blank" rel="noopener">Open full screen ↗</a></p></div>
    <iframe class="p1-frame" src="/present" title="Phase 1 review"></iframe>`;
}

// ================================================================== routing, footer, boot
document.getElementById("tabs").innerHTML = TABS.map(([k, l]) => `<a href="#${k === "mlops" ? "mlops-pipeline" : k}" data-v="${k}">${l}</a>`).join("");
window.addEventListener("hashchange", () => { readHash(); show(); });
let showing = 0;
async function show() {
  const n = ++showing, top = topTab(state.view);
  document.querySelectorAll("#tabs a").forEach(a => a.classList.toggle("on", a.dataset.v === top));
  document.querySelectorAll(".view").forEach(s => s.classList.toggle("on", s.id === `v-${top}`));
  const el = document.getElementById(`v-${top}`), pick = document.getElementById("gpick");
  try {
    if (NO_PICKER.has(state.view)) {
      pick.hidden = true;
      writeHash();
      await (state.view === "phase1" ? viewPhase1(el) : viewMlopsPage(el));
      return;
    }
    pick.hidden = false;
    const ctx = await loadContext();
    if (n !== showing) return;
    writeHash();
    renderPicker(ctx);
    await (state.view === "building" ? viewBuilding(el, ctx) : state.view === "mlops" ? viewMlops(el, ctx) : viewModel(el, state.view, ctx));
  } catch (err) {
    console.warn(err);
    el.innerHTML = `<div class="card"><h2>Could not load this view</h2><p class="sub">${esc(err.message)}.</p></div>`;
  }
}
async function renderFooter() {
  const f = await api("/api/site/footer");
  const pass = f.checks.filter(c => c.passed).length;
  document.getElementById("foot").innerHTML = `<div class="foot-line">
    <span>Data checks ${pass}/${f.checks.length} passed</span><span>Train 2016, validation 2017 H1, test 2017 H2</span>
    ${f.wandb_project ? `<a href="${esc(f.wandb_project)}" target="_blank" rel="noopener">W&amp;B project</a>` : ""}
    ${f.repository ? `<a href="${esc(f.repository)}" target="_blank" rel="noopener">Repository</a>` : ""}</div>`;
}
chartDefaults();
readHash();
show();
renderFooter().catch(e => { document.getElementById("foot").innerHTML = `<div class="foot-line"><span>Data summary not available (${esc(e.message)})</span></div>`; });
window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => { chartDefaults(); show(); });
