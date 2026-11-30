/* Live model tabs: replay 2017 hour by hour as if live, inference panel, gradual drift, verdict, quick retrain.
   Owner: platform-live session. Registers its own views with registerView (see site.js).
   Stateless server: this page holds the clock and the drift settings and asks POST /api/v1/live/step for the next
   few hours at a time (prefetching ahead), then plays them back one hour per tick. Every number comes from the API. */
"use strict";

const LIVE_BATCH = 6;            // hours per request
const LIVE_AHEAD = 18;           // keep this many hours buffered ahead of the clock
const LIVE_WINDOW = 24 * 7;      // hours shown on the chart
const LIVE_SPEEDS = [[1, "1 h/s"], [3, "3 h/s"], [6, "6 h/s"], [12, "12 h/s"]];
const RAMPS = [[0, "suddenly"], [24, "over 1 day"], [48, "over 2 days"], [168, "over 1 week"], [336, "over 2 weeks"], [672, "over 4 weeks"]];
const URGENCY_ORDER = ["OK", "Watch", "Medium", "High", "Critical"];
const URGENCY_CLASS = { OK: "ok", Watch: "watch", Medium: "medium", High: "high", Critical: "critical" };
const KIND_TIP = {
  "data drift": "The inputs change (here: the weather); the building still responds the way the model learned.",
  "concept drift": "The building itself behaves differently, so what the model learned no longer holds.",
  "data quality": "The meter reports wrongly; the building may be fine.",
};

const LIVE_QUESTION = {
  m1: "Is this building still as efficient as its peers?",
  m2: "What will this building use in the next hour?",
  m3: "Is anything unusual happening right now?",
  m4: "Is the building performing the way its weather model expects?",
};
const LIVE_RETRAIN_TEXT = { m2: "Refitting Model 2 on this building's last 3 weeks…", m3: "Refitting this building's anomaly detector on its last 4 weeks…" };
const live = {
  catalog: null, key: "", start: null, cursor: null, buffer: new Map(), verdicts: new Map(), playing: false, speed: 3,
  timer: null, fetching: false, gen: 0, factors: [], scenario: null, preset: "default", seed: null, playFrom: null, candidate: null, el: null, lastVerdict: null, unit: "kWh", info: null, retrain: null,
};
const liveCatalog = () => once("live:factors", () => api("/api/v1/live/factors"));
const addH = (t, h) => { const d = new Date(t + ":00Z"); d.setUTCHours(d.getUTCHours() + h); return d.toISOString().slice(0, 16); };
const sign = (v, d = 0) => `${v >= 0 ? "+" : "−"}${nf(Math.abs(v), d)}`;

async function viewPredictionLive(el, ctx, model = "m2") {
  live.currentModel = model;
  const modelLabel = ({ m1: "Efficiency", m2: "Prediction", m3: "Anomaly detection", m4: "Building performance" })[model] || "Model";
  const cat = live.catalog = await liveCatalog();
  const key = `${ctx.b.building_id}|${state.meter}|${model}`;
  if (live.key !== key) {                       // another tab, building or meter
    stopLive();
    if (live.key) SAVED.set(live.key, Object.fromEntries(KEEP.map(k => [k, live[k]])));   // keep the tab we leave
    live.key = key;
    const saved = SAVED.get(key);
    if (saved) {                                 // back to a replay seen before: continue where it was
      Object.assign(live, saved);
      live.gen++; live.fetching = null;          // answers still in flight for the other tab are ignored
    } else {                                     // first visit: start the replay
      live.start = live.start || cat.default.start;
      if (!live.scenario) live.scenario = scenarioFor("default");   // chosen, not applied: the replay starts clean
      live.factors = [];
      resetLive();
    }
  }
  // the four live tabs share element ids (lv-chart, lv-panel, …); hidden sections stay in the page, so clear the other
  // live tabs first or getElementById would find their (hidden) elements instead of this tab's
  document.querySelectorAll(".view").forEach(s => { if (s !== el && s.querySelector("#lv-chart")) s.innerHTML = ""; });
  el.innerHTML = `<div class="card intro live-head"><span class="tag">${esc(model.toUpperCase())} · ${esc(modelLabel)} · live</span>
      <h1>${esc(LIVE_QUESTION[model] || "")}</h1>
      <p class="lead">Replays ${esc(ctx.b.building_id)}'s ${esc(state.meter)} readings from 2017 hour by hour, as if they were arriving live. The original readings stay visible beside the gradually changed copy; ${esc(modelLabel)} updates as the replay advances.</p>
      <p class="small"><span class="pill">Replaying 2017 data as if live</span> <span class="pill simdrift" id="lv-simtag" hidden>simulated drift</span></p></div>
    <div class="card lv-controls">
      <button class="act" id="lv-play" type="button">Play</button>
      <button class="act lv-inject" id="lv-inject" type="button"></button>
      <button type="button" class="lv-btn" id="lv-step">+1 hour</button>
      <button type="button" class="lv-btn" id="lv-day">+1 day</button>
      <label>Speed <select id="lv-speed">${LIVE_SPEEDS.map(([v, l]) => `<option value="${v}">${l}</option>`).join("")}</select></label>
      <label>Start <input type="date" id="lv-start" min="2016-01-20" max="2017-12-20"></label>
      <button type="button" class="lv-btn" id="lv-reset">Restart</button>
      <span class="lv-clock" id="lv-clock" aria-live="polite"></span>
    </div>
    <div class="lv-grid">
      <div class="lv-main">
        <div class="card"><h2>${model === "m2" ? "Readings and forecast" : "Live readings and model signal"}</h2><div id="lv-legend"></div>
          <div class="chart lv-chart"><canvas id="lv-chart" role="img" aria-label="Hourly original readings, readings with simulated drift, and this model's available signal"></canvas></div>
          <div id="lv-model-extra" hidden><h3 id="lv-model-title"></h3><div class="chart lv-chart-t"><canvas id="lv-model-chart" role="img" aria-label="This model's current rating or performance comparison"></canvas></div></div>
          <div id="lv-temp-wrap" hidden><h3>Outdoor air temperature</h3><div class="chart lv-chart-t"><canvas id="lv-temp" role="img" aria-label="Outdoor temperature, real and with the simulated weather drift"></canvas></div></div>
        </div>
        <div class="card" id="lv-verdict"><h2>Drift check</h2><p class="muted">Starts once the replay has run for a moment.</p></div>
        <div class="card" id="lv-retrain" hidden></div>
        ${FULL_TEXT[model] ? `<div class="card" id="lv-full">${fullRetrainCard(model)}</div>` : ""}
      </div>
      <div class="lv-side">
        <div class="card lv-panel" id="lv-panel"><h2>What the model says now</h2><p class="muted">Press Play: the model starts forecasting each next hour.</p></div>
        <div class="card" id="lv-drift"></div>
      </div>
    </div>
    <h2 class="part">${esc(model.toUpperCase())} in detail</h2><div id="lv-static"></div>`;
  live.el = el;
  document.getElementById("lv-speed").value = String(live.speed);
  document.getElementById("lv-start").value = live.start.slice(0, 10);
  document.getElementById("lv-play").addEventListener("click", () => live.playing ? stopLive() : playLive());
  document.getElementById("lv-step").addEventListener("click", () => advance(1));
  document.getElementById("lv-day").addEventListener("click", () => advance(24));
  document.getElementById("lv-speed").addEventListener("change", e => { live.speed = Number(e.target.value); if (live.playing) { stopLive(); playLive(); } });
  document.getElementById("lv-start").addEventListener("change", e => {
    if (!e.target.value) return;
    live.start = `${e.target.value}T00:00`;
    live.factors = [];
    stopLive(); resetLive(); buildChart(); renderDrift(); refill();
  });
  document.getElementById("lv-reset").addEventListener("click", () => { stopLive(); live.factors = []; resetLive(); buildChart(); renderDrift(); refill(); });
  document.getElementById("lv-inject").addEventListener("click", () => live.factors.length ? removeDrift() : injectDrift());
  document.getElementById("lv-full-retrain")?.addEventListener("click", e => fullRetrain(e.currentTarget));
  if (FULL_TEXT[model]) fullRestore(model);       // a Full retrain started earlier: its log and result come back
  renderDrift();
  buildChart();
  refill().then(() => { redrawAll(); });
  viewModel(document.getElementById("lv-static"), model, ctx).catch(e => console.warn(e));
}

// ------------------------------------------------------------------ simulate drift (the button)
function scenarioFor(preset) {
  const cat = live.catalog;
  return { default: JSON.parse(JSON.stringify(cat.default.drift.factors)).map(f => ({ ...f, onset: null })),
    heat: [{ key: "heatwave", intensity: 8, ramp_hours: 48 }, { key: "new_shift", intensity: 80, ramp_hours: 168 }],
    stuck: [{ key: "stuck", intensity: 1, ramp_hours: 0 }] }[preset] || [];
}
function dropAfter(t) {      // forget everything fetched after hour t (it was computed without the new drift)
  live.gen++;
  for (const k of [...live.buffer.keys()]) if (k > t) live.buffer.delete(k);
  for (const k of [...live.verdicts.keys()]) if (k > t) live.verdicts.delete(k);
}
function injectDrift() {
  if (!live.scenario || !live.scenario.length) return;
  const now = live.buffer.size ? live.cursor : live.start;
  live.factors = live.scenario.map(f => ({ ...f, onset: now, mode: f.mode ?? null }));
  dropAfter(now);
  buildChart(); renderDrift(); redrawAll(); refill();
  if (!live.playing) playLive();
}
function removeDrift() {
  live.factors = [];
  stopLive(); resetLive(); buildChart(); renderDrift(); refill();   // back to the clean replay from the start
}
function syncInject() {
  const b = document.getElementById("lv-inject");
  if (!b) return;
  const on = live.factors.length > 0;
  b.textContent = on ? "Remove drift" : "Simulate drift";
  b.classList.toggle("on", on);
  b.disabled = !on && !(live.scenario && live.scenario.length);
}

// ------------------------------------------------------------------ clock + buffer
function resetLive() {
  live.gen++;
  live.cursor = addH(live.start, -48);   // two days of context before the start, already "seen"
  live.buffer = new Map(); live.verdicts = new Map(); live.lastVerdict = null; live.retrain = null; live.shown = [];
  live.playFrom = null; live.candidate = null;
  const r = document.getElementById("lv-retrain"); if (r) { r.hidden = true; r.innerHTML = ""; }
}
function driftBody() {
  return live.factors.length ? { factors: live.factors.map(f => ({ key: f.key, intensity: f.intensity, onset: f.onset, ramp_hours: f.ramp_hours, mode: f.mode })), seed: live.seed } : null;
}
async function refill() {
  if (live.fetching === live.gen) return;      // one loader per replay; a reset (new gen) may start its own at once
  const [bid, meter] = live.key.split("|");
  const gen = live.fetching = live.gen;
  try {
    let next = live.buffer.size ? addH([...live.buffer.keys()].pop(), 1) : live.cursor;
    while (gen === live.gen && hoursBetween(live.cursor, next) < LIVE_AHEAD) {
      const first = !live.buffer.size;
      const hours = first ? 48 + LIVE_BATCH : LIVE_BATCH;
      const r = await api("/api/v1/live/step", post({ model: live.currentModel || "m2", building_id: bid, meter, sim_time: next, hours, drift: driftBody(),
        ...(live.candidate ? { candidate: live.candidate.id, candidate_from: live.candidate.from } : {}) }));
      if (gen !== live.gen) return;
      live.unit = r.unit; live.info = r;
      const panels = new Map(r.panels.map(p => [p.t, p]));
      r.series.forEach(s => live.buffer.set(s.t, { ...s, panel: panels.get(s.t) || null }));
      live.verdicts.set(r.latest, { verdict: r.verdict, suggestions: r.suggestions, drift: r.drift, basis: r.panel_basis,
        modelInference: r.model_inference || r.anomaly || null });
      next = addH(r.latest, 1);
      if (first) { live.cursor = live.start; redrawAll(); }
    }
  } catch (e) {
    console.warn(e);
    stopLive();
    const p = document.getElementById("lv-panel");
    if (p) p.innerHTML = `<h2>What the model says now</h2><p class="sub">${esc(e.message)}.</p>`;
  } finally { if (live.fetching === gen) live.fetching = null; }
}
const hoursBetween = (a, b) => (new Date(b + ":00Z") - new Date(a + ":00Z")) / 3600e3;
function playLive() {
  live.playing = true;
  if (!live.playFrom) { live.playFrom = live.cursor; redrawAll(); }   // forecasts are shown from the first Play on
  const b = document.getElementById("lv-play"); if (b) b.textContent = "Pause";
  clearInterval(live.timer);
  live.timer = setInterval(() => advance(1), 1000 / live.speed);
}
// each tab / building / meter keeps its replay (data, drift, verdicts, retrain) while the page is open
const SAVED = new Map();
const KEEP = ["start", "cursor", "buffer", "verdicts", "factors", "scenario", "preset", "seed", "playFrom", "candidate",
              "lastVerdict", "unit", "info", "retrain", "shown", "speed"];
function stopLive() {
  live.playing = false; clearInterval(live.timer);
  const b = document.getElementById("lv-play"); if (b) b.textContent = "Play";
}
function advance(n) {
  if (!document.getElementById("lv-chart")) { stopLive(); return; }   // left the tab
  for (let i = 0; i < n; i++) {
    if (!live.buffer.has(live.cursor)) break;
    live.cursor = addH(live.cursor, 1);
  }
  redrawAll();
  refill();
}

// ------------------------------------------------------------------ rendering
let lvChart = null, lvTemp = null, lvModelChart = null;
function buildChart() {
  const C = COLOR(), drifted = css("--s2"), retrained = css("--good");
  const isForecast = live.currentModel === "m2", drift = live.factors.length > 0;
  const legend = [["Actual reading", C.guess, "line"]];
  if (drift) legend.push(["Actual reading with simulated drift", drifted, "line"], ["Real 2017 reading (without the drift)", C.guess, "dash"]);
  if (live.currentModel === "m3") legend.push(["Detector flagged", css("--critical"), "dot"]);
  if (isForecast) legend.push(["Model 2 forecast (made 1 hour earlier)", C.model, "line"]);
  if (isForecast && live.candidate) legend.push(["Forecast by the retrained model", retrained, "line"]);
  document.getElementById("lv-legend").innerHTML = legendHtml(legend);
  const seg = (flags, on, off) => ctx => (flags()[ctx.p1DataIndex] ? on : off);
  const ds = [
    { label: "Actual reading", data: [], borderColor: C.guess, borderWidth: 2, pointRadius: 0, spanGaps: false,
      segment: { borderColor: seg(() => live._drifting || [], drifted, C.guess) } },
    { label: "Real 2017 reading (without the drift)", data: [], borderColor: C.guess, borderWidth: 1, borderDash: [2, 3], pointRadius: 0, spanGaps: false, hidden: !drift },
    { label: isForecast ? "Forecast" : "Detector flagged", data: [], borderColor: isForecast ? C.model : css("--critical"), backgroundColor: css("--critical"), borderWidth: 2, borderDash: [5, 3], pointRadius: isForecast ? 0 : 4, showLine: isForecast, spanGaps: false, hidden: !isForecast && live.currentModel !== "m3",
      ...(isForecast ? { segment: { borderColor: seg(() => live._retrained || [], retrained, C.model), borderDash: ctx => ((live._retrained || [])[ctx.p1DataIndex] ? [] : [5, 3]) } } : {}) },
  ];
  lvChart = chart("lv-chart", { type: "line", data: { labels: [], datasets: ds }, options: {
    interaction: { mode: "index", intersect: false },
    plugins: { tooltip: { callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${isNum(c.raw) ? nf(c.raw, 1) + " " + live.unit : "no reading"}` } } },
    scales: { x: { ticks: { maxRotation: 0, autoSkip: false, callback(v) { const l = this.chart.data.labels[v] || ""; return l.endsWith(" 00:00") ? new Date(l.slice(0, 10) + "T12:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric" }) : null; } }, grid: { display: false } },
              y: { beginAtZero: true, title: { display: true, text: `${state.meter} per hour` } } } } });
  const weather = live.factors.some(f => (live.catalog.factors.find(x => x.key === f.key) || {}).group === "Weather");
  document.getElementById("lv-temp-wrap").hidden = !weather;
  lvTemp = weather ? chart("lv-temp", { type: "line", data: { labels: [], datasets: [
    { label: "Real", data: [], borderColor: C.guess, borderWidth: 1.5, pointRadius: 0 },
    { label: "With simulated weather drift", data: [], borderColor: drifted, borderWidth: 2, pointRadius: 0 }] },
    options: { interaction: { mode: "index", intersect: false },
      plugins: { tooltip: { callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${isNum(c.raw) ? nf(c.raw, 1) + " °C" : "—"}` } } },
      scales: { x: { ticks: { display: false }, grid: { display: false } }, y: { title: { display: true, text: "°C" } } } } }) : null;
}
function shownRows() {
  const rows = [];
  for (const [t, r] of live.buffer) { if (t < live.cursor) rows.push(r); }
  return rows.slice(-LIVE_WINDOW);
}
function redrawAll() {
  if (!lvChart || !document.getElementById("lv-chart")) return;
  const rows = shownRows(), drift = !!live.factors.length;
  lvChart.data.labels = rows.map(r => hourKey(r.t));
  const onset = drift ? live.factors.reduce((a, f) => (!a || f.onset < a ? f.onset : a), null) : null;
  live._drifting = rows.map(r => drift && r.t >= onset);
  live._retrained = rows.map(r => r.forecast_by === "retrained");
  lvChart.data.datasets[0].data = rows.map((r, i) => live._drifting[i] && isNum(r.drifted) ? r.drifted : r.original);
  lvChart.data.datasets[1].data = rows.map((r, i) => live._drifting[i] ? r.original : null);
  lvChart.data.datasets[2].data = rows.map(r => live.currentModel === "m3" ? (r.flag ? r.drifted ?? r.original : null)
    : (live.playFrom && r.t >= live.playFrom ? r.forecast : null));
  lvChart.options.scales.y.title.text = `${state.meter} per hour (${live.unit})`;
  lvChart.update("none");
  if (lvTemp) {
    lvTemp.data.labels = lvChart.data.labels;
    lvTemp.data.datasets[0].data = rows.map(r => r.air_c);
    lvTemp.data.datasets[1].data = rows.map(r => r.air_drifted_c);
    lvTemp.update("none");
  }
  document.getElementById("lv-simtag").hidden = !drift;
  const last = rows[rows.length - 1];
  const clock = last ? `Replay clock: ${hourLabel(hourKey(addH(last.t, 1)))}` : "Loading…";
  document.getElementById("lv-clock").textContent = last ? `${clock} (replayed data)` : clock;
  const top = document.getElementById("top-replay-clock"); if (top) { top.textContent = clock; top.hidden = false; }
  const vk = [...live.verdicts.keys()].filter(t => last && t <= last.t).pop();
  if (live.currentModel === "m2") {
    if (live.playFrom) renderPanel(last);
    else document.getElementById("lv-panel").innerHTML = `<h2>What the model says now</h2><p class="muted">${last ? "These are the actual readings. Press Play: the model starts forecasting each next hour." : "Loading the replay…"}</p>`;
  }
  else {
    const info = vk ? live.verdicts.get(vk)?.modelInference : null;
    renderOtherPanel(document.getElementById("lv-panel"), { ...last, model_inference: info });
    renderModelChart(info);
  }
  if (vk && vk !== live.lastVerdict) { live.lastVerdict = vk; renderVerdict(live.verdicts.get(vk)); }
}

function renderPanel(row) {
  const el = document.getElementById("lv-panel");
  if (live.currentModel !== "m2") { renderOtherPanel(el, row); return; }
  const p = row && row.panel;
  if (!p) { el.innerHTML = `<h2>What the model says now</h2><p class="muted">${row ? "No forecast for this hour (the meter has too few readings in the week before)." : "Loading the replay…"}</p>`; return; }
  const u = live.unit, at = hourLabel(hourKey(p.t)), basis = (live.verdicts.values().next().value || {}).basis || {};
  const vs = isNum(p.vs_typical_pct) ? ` That is ${nf(Math.abs(p.vs_typical_pct), 0)}% ${p.vs_typical_pct >= 0 ? "above" : "below"} a <span class="term" tabindex="0" data-tip="${esc(basis.typical || "")}">typical ${esc(new Date(p.t + ":00").toLocaleDateString("en-GB", { weekday: "long" }))} at this hour</span>.` : "";
  const pushes = p.reasons.filter(r => isNum(r.kwh) && Math.abs(r.kwh) >= 0.5).slice(0, 3);
  const reasons = pushes.length ? pushes.map(r => `<li><b>${esc(cap(r.reason))}</b> <span class="${r.kwh >= 0 ? "up" : "down"}">${sign(r.kwh, 1)} ${esc(u)}</span></li>`).join("") : "";
  const a = p.accuracy_24h || {};
  const acc = isNum(a.model_error_pct) ? `Over the last ${a.hours} hours its forecasts were off by <b>${nf(a.model_error_pct, 0)}%</b> on average; simply repeating the last hour would have been off by <b>${nf(a.repeat_last_hour_error_pct, 0)}%</b>.` : "Not enough recent hours yet to say how accurate it has been.";
  const actual = isNum(p.actual) ? `<p class="small muted">Actually used: ${nf(p.actual, 1)} ${esc(u)}${row.drifted !== null && row.drifted !== undefined && live.factors.length ? " (with simulated drift)" : ""}.</p>` : "";
  const v = live.verdicts.get([...live.verdicts.keys()].filter(t => t <= row.t).pop() || "") || {};
  const sugg = (v.suggestions || []).map(s => `<li><b>${esc(s.action)}</b>: ${esc(s.why)}${isNum(s.energy_at_stake_yr) ? ` <span class="muted">(about ${nf(s.energy_at_stake_yr, 0)} ${esc(s.energy_unit)}/yr on this meter above the expected level; not a savings estimate)</span>` : ""}</li>`).join("");
  el.innerHTML = `<h2>What the model says now</h2>
    <p class="lv-say">For <b>${esc(at)}</b> this building will use about <b>${nf(p.forecast, 0)} ${esc(u)}</b>${p.range ? ` <span class="term" tabindex="0" data-tip="${esc(basis.range || "")}">(likely ${nf(p.range[0], 0)}–${nf(p.range[1], 0)} ${esc(u)})</span>` : ""}.${vs}</p>
    ${actual}
    ${reasons ? `<h3>Primary Drivers (Explainable AI)</h3><p class="small muted">Starting from <span class="term" tabindex="0" data-tip="${esc(basis.base || "")}">its baseline expected load (${nf(p.base_kwh, 0)} ${esc(u)})</span>, primary real-time pushes:</p><ul class="lv-reasons">${reasons}</ul>` : ""}
    <h3>Model Forecast Accuracy</h3><p class="small">${acc}</p>
    ${sugg ? `<h3>Actionable Advice (How to Reduce Consumption)</h3><ul class="lv-sugg">${sugg}</ul><p class="small muted">From the recommendation engine for this building, ordered by what drives this forecast.</p>` : ""}`;
}

function renderOtherPanel(el, row) {
  const model = live.currentModel, data = row?.model_inference || row?.anomaly;
  if (!data) { el.innerHTML = `<h2>What the model says now</h2><p class="muted">${row ? "Waiting for this model's inference." : "Loading the replay…"}</p>`; return; }
  if (!data.available) { el.innerHTML = `<h2>What the model says now</h2><p class="notice">${esc(data.reason || "This model is not available for the selected building and meter.")}</p>`; return; }
  if (model === "m1") el.innerHTML = `<h2>What the model says now</h2><p class="lv-say">${esc(data.say || "A current peer rating is not available yet.")}</p><p class="small">${esc(data.rating || "")}</p><p class="small">Current band: <b>${esc(data.band_now || "pending")}</b> · 2016 band: ${esc(data.band_2016 || "pending")} · peer group: ${esc(data.peer_group || "pending")} (${nf(data.peer_n, 0)} buildings).</p><p class="small muted">${esc(data.basis || "")}</p>`;
  else if (model === "m3") el.innerHTML = `<h2>What the model says now</h2><p class="lv-say">${esc(data.rate_text || "Not enough replay hours to summarize flagged readings yet.")}</p><h3>Recent unusual periods</h3>${data.episodes?.length ? `<ul class="lv-sugg">${data.episodes.slice(-3).map(x => `<li>${esc(x.text || `${x.start} – ${x.end}: unusual pattern`)}</li>`).join("")}</ul>` : `<p class="small">No grouped unusual periods recorded in this window.</p>`}<p class="small muted">${esc(data.skill?.text || "Detector quality summary is not available for this meter.")}</p>`;
  else el.innerHTML = `<h2>What the model says now</h2><p class="lv-say">${esc(data.say || data.week || "A complete week is needed for this comparison.")}</p><p class="small">${esc(data.where || "")}</p><p class="small">${esc(data.skill || "")}</p><p class="small muted">Compares daily use with this building's historical weather response at the temperatures that actually occurred.</p>`;
}

function renderModelChart(info) {
  const wrap = document.getElementById("lv-model-extra");
  if (!wrap) return;
  const model = live.currentModel, d = info;
  if (!d?.available || !["m1", "m4"].includes(model)) { wrap.hidden = true; return; }
  let labels, sets, title;
  if (model === "m1") {
    const rows = [...live.verdicts.entries()].filter(([t]) => t < live.cursor).map(([t, v]) => ({ date: t.slice(0, 10) + " " + t.slice(11), percentile: v.modelInference?.percentile_now }))
      .filter(x => isNum(x.percentile));
    title = "Peer percentile at the current rate (higher = more efficient than peers), vs the 2016 rating";
    labels = rows.map(x => x.date);
    sets = [{ label: "Current peer percentile", data: rows.map(x => x.percentile), borderColor: COLOR().model, pointRadius: 3, spanGaps: false },
      { label: "2016 percentile", data: rows.map(() => d.percentile_2016), borderColor: css("--s2"), borderDash: [5, 3], pointRadius: 0 }];
  } else {
    const rows = d.days || []; title = "Daily use vs weather-adjusted expectation";
    labels = rows.map(x => x.date);
    sets = [{ label: "Actual daily use", data: rows.map(x => x.actual), borderColor: COLOR().guess, pointRadius: 0 },
      { label: "Expected for that weather", data: rows.map(x => x.expected), borderColor: COLOR().model, borderDash: [5, 3], pointRadius: 0 }];
  }
  document.getElementById("lv-model-title").textContent = title;
  wrap.hidden = false;
  const spec = { type: "line", data: { labels, datasets: sets }, options: { responsive: true, maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false }, plugins: { tooltip: { callbacks: { title: c => c[0]?.label || "" } } },
    scales: { x: { ticks: { maxTicksLimit: 7 }, grid: { display: false } }, y: { beginAtZero: model === "m4", title: { display: true, text: model === "m1" ? "Peer percentile (0–100)" : live.unit + " per day" } } } } };
  const canvas = document.getElementById("lv-model-chart");
  if (lvModelChart && lvModelChart.canvas === canvas) { lvModelChart.data = spec.data; lvModelChart.options = spec.options; lvModelChart.update("none"); }
  else lvModelChart = chart("lv-model-chart", spec);
}

function renderVerdict(v) {
  const el = document.getElementById("lv-verdict");
  const x = v.verdict, cls = URGENCY_CLASS[x.urgency] || "ok";
  const gauges = (x.gauges || []).map(g => {
    const share = Math.min(1.5, Math.max(0, g.share_of_threshold || 0));
    return `<div class="gauge"><div class="g-top"><span class="term" tabindex="0" data-tip="${esc(g.explain)}">${esc(g.label)}</span>
      <span class="small">${nf(g.value, 2)}${g.unit && g.unit !== "x" ? " " + esc(g.unit) : g.unit === "x" ? "×" : ""} <span class="muted">(alert threshold: ${nf(g.threshold, 2)})</span></span></div>
      <div class="g-bar"><i style="width:${(share / 1.5) * 100}%" class="${share >= 1 ? "over" : share >= 0.75 ? "near" : ""}"></i><b style="left:${100 / 1.5}%"></b></div></div>`;
  }).join("");
  const causes = (x.causes || []).length ? `<p class="small"><b>Detected Root Cause:</b> ${x.causes.map(esc).join("; ")}.</p>` : "";
  
  // a banner only when the verdict says this model is getting worse (Medium and up), with what the verdict recommends
  let alertBanner = "";
  const meterFault = (x.alerts || []).some(a => ["stuck_value", "zero_run", "missing_run", "dead_meter"].includes(a.check));
  const level = x.level ?? URGENCY_ORDER.indexOf(x.urgency);
  const confirmed = level >= 3 && x.retrain_offered && !meterFault;     // High or Critical, not a meter fault
  const g = (x.gauges || [])[0];
  const over = g && isNum(g.share_of_threshold) ? ` ${esc(g.label)} is at ${nf(g.share_of_threshold, 1)}× its alert line.` : "";
  if (live.candidate && live.currentModel === "m2") {
    alertBanner = `<div class="alert-box ok" role="status"><strong>Retrained model in use</strong>
      <p class="small">Forecasts since ${esc(hourLabel(hourKey(live.candidate.from)))} come from the quick-retrain candidate <code>${esc(live.candidate.id)}</code> (this replay only; production is unchanged). The urgency verdict is hidden while it runs: the drift checks look back 7 days, so they still include the hours before the retrain.</p></div>`;
  } else if (meterFault && level >= 2) {
    alertBanner = `<div class="alert-box ${cls}" role="status"><strong>Meter fault</strong><p class="small">${over} Fix the meter first: retraining on faulty readings would teach the model the fault.</p></div>`;
  } else if (confirmed) {
    alertBanner = `<div class="alert-box ${cls} lv-confirmed" role="status"><strong>Drift confirmed: retraining recommended</strong>
      <p class="small">${over} ${x.urgency === "High" ? "It has stayed above the line at every daily check for 3 days, or is at least twice the line." : "The error is at least 3 times the line."}</p>
      <button class="act lv-retrain-btn" type="button" id="lv-do-retrain">Quick retrain</button>
      <span class="small muted">Runs <code>scripts/quick_retrain.py</code> on the server; a candidate, never production.</span></div>`;
  } else if (level >= 2) {
    alertBanner = `<div class="alert-box ${cls}" role="status"><strong>Drift suspected</strong>
      <p class="small">${over} Waiting to confirm before recommending a retrain: it must stay above the line at every daily check for 3 days (or reach twice the line).</p></div>`;
  }

  el.innerHTML = `<h2>Data & Concept Drift Monitor <span class="muted small">· rolling 7 days up to ${esc(hourLabel(hourKey(addH(live.lastVerdict, 1))))}</span></h2>
    ${alertBanner}
    ${live.candidate && live.currentModel === "m2" ? "" : `<div class="verdict ${cls}"><span class="urg">${esc(x.urgency)} Urgency</span><p>${esc(x.headline)}</p></div>`}
    ${causes}
    <div class="gauges">${gauges}</div>
    <p class="small muted">Alert lines come from this building's own real data, never from the drifted copy. ${x.normal_basis ? `Normal is measured on ${esc(x.normal_basis)}.` : ""}
      <span class="term" tabindex="0" data-tip="${esc((live.catalog.urgency || []).map(u => `${u.level}: ${u.when}`).join(" · "))}">How urgency is calculated</span></p>`;
  const b = document.getElementById("lv-do-retrain");
  if (b) b.addEventListener("click", () => quickRetrain(b));
}

async function quickRetrain(btn) {
  const [bid, meter] = live.key.split("|");
  const box = document.getElementById("lv-retrain");
  const model = live.currentModel || "m2";
  stopLive();                                     // hold the replay while the model retrains
  btn.disabled = true; btn.textContent = "Retraining…";
  box.hidden = false;
  box.innerHTML = `<h2>Quick retrain <span class="pill">running</span></h2>
    <p class="small muted">${LIVE_RETRAIN_TEXT[model] || "Refitting…"} The server runs the script below as a separate process; the same lines appear in its terminal.</p>
    <pre class="lv-term" id="lv-term" aria-live="polite">Starting…</pre><div id="lv-rt-result"></div>`;
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  const term = document.getElementById("lv-term");
  const lines = [];
  const show = (cmd, more) => { lines.push(...more); term.textContent = `$ ${cmd}\n${lines.join("\n")}`; term.scrollTop = term.scrollHeight; };
  try {
    const latest = addH(live.cursor, -1);
    let j = await api("/api/v1/live/retrain", post({ model, building_id: bid, meter, latest, drift: driftBody() }));
    show(j.command, j.log || []);
    while (j.status === "running") {
      await new Promise(r => setTimeout(r, 500));
      const k = await api(`/api/v1/live/retrain/${j.job_id}?since=${lines.length}`);
      show(j.command, k.log || []);
      j = { ...j, ...k };
    }
    if (j.status !== "done") throw new Error(j.error || "the retrain did not finish");
    box.querySelector("h2 .pill").textContent = "done";
    const r = j.result, out = document.getElementById("lv-rt-result");
    if (model === "m3") {                         // the refit is compared on held-out hours; the replay keeps the production detector
      renderM3Retrain(out, r);
      playLive();                                 // continue the replay (it was paused for the refit)
      return;
    }
    renderM2Retrain(out, r);
    // the replay continues with the retrained model from the current hour (hours already fetched ahead are refetched)
    live.candidate = { id: r.candidate_id, from: live.cursor };
    dropAfter(addH(live.cursor, -1));
    buildChart(); redrawAll(); refill();
    playLive();                                   // continue the replay with the retrained model
  } catch (e) {
    console.warn(e);
    const pill = box.querySelector("h2 .pill"); if (pill) pill.textContent = "failed";
    show("", [`error: ${e.message}`]);
  } finally { btn.disabled = false; btn.textContent = "Quick retrain"; }
}

function renderM2Retrain(box, r) {
  const C = COLOR();
  box.innerHTML = `<h3>Result <span class="pill">candidate</span> ${r.trained_on.simulated_drift ? `<span class="pill simdrift">trained on simulated drift</span>` : ""}</h3>
    <p>${esc(r.summary)} The replay now continues with the retrained model (green line).</p>
    <div class="gauges">${[["Retrained candidate", r.error_pct_of_use.candidate, css("--good")], ["Production model", r.error_pct_of_use.production, C.model], ["Repeat the last hour", r.error_pct_of_use.repeat_last_hour, C.guess]]
      .map(([l, v, c]) => `<div class="gauge"><div class="g-top"><span>${esc(l)}</span><span class="small">off by ${nf(v, 1)}% of use</span></div><div class="g-bar plain"><i style="width:${Math.min(100, v)}%;background:${c}"></i></div></div>`).join("")}</div>
    ${legendHtml([["Actual reading (with the drift)", css("--s2"), "line"], ["Production forecast", C.model, "line"], ["Retrained forecast", css("--good"), "line"]])}
    <div class="chart lv-chart-t"><canvas id="lv-rt" role="img" aria-label="The held-out hours: readings, production forecast and retrained forecast"></canvas></div>
    <p class="small muted">${esc(r.method)}. Trained on ${nf(r.trained_on.hours, 0)} hours up to ${esc(hourLabel(hourKey(r.trained_on.to)))}; scored on the ${r.held_out.hours} hours after it, which it never saw. Saved as <code>${esc(r.candidate_id)}</code> in ${esc(r.stored)}.</p>
    <p class="small"><b>Not production.</b> ${esc(r.promotion)}</p>`;
  const L = r.series.map(x => hourKey(x.t));
  chart("lv-rt", { type: "line", data: { labels: L, datasets: [
    { label: "Actual", data: r.series.map(x => x.actual), borderColor: css("--s2"), borderWidth: 1.5, pointRadius: 0 },
    { label: "Production", data: r.series.map(x => x.production), borderColor: C.model, borderWidth: 1.8, borderDash: [5, 3], pointRadius: 0 },
    { label: "Retrained", data: r.series.map(x => x.candidate), borderColor: css("--good"), borderWidth: 2, pointRadius: 0 }] },
    options: { interaction: { mode: "index", intersect: false }, plugins: { tooltip: { callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${nf(c.raw, 1)} ${live.unit}` } } },
      scales: { x: { ticks: tickHours(L), grid: { display: false } }, y: { beginAtZero: true } } } });
}

// Always on the Prediction tab: the full retrain does not depend on one building's drift (scripts/full_retrain.py)
const FULL_TEXT = {
  m2: ["Full retrain of Model 2 (all buildings)", "Trains both electricity forecast horizons on real recorded data, logs the version to W&amp;B, and moves the production alias only if the existing quality gates and same-test-row comparison pass. Simulated drift is never used for this run."],
  m3: ["Full retrain of Model 3 (all buildings)", "Refits every building's anomaly detector on real data (2016 + the first half of 2017), scores it and the production detectors on the same planted anomalies in 2017 H2, logs the version to W&amp;B, and moves the production alias only if the quality gates pass and it finds the planted anomalies at least as well. Simulated drift is never used for this run."] };
const fullRetrainCard = (model = "m2") => `<section class="lv-full-retrain"><h2>${FULL_TEXT[model][0]}</h2>
    <p class="small">${FULL_TEXT[model][1]}</p>
    <button class="act" type="button" id="lv-full-retrain">Start full retrain</button>
    <pre class="lv-term" id="lv-full-term" aria-live="polite" hidden></pre><div id="lv-full-result"></div></section>`;

// One Full retrain per model, kept outside the page elements: switching tab (or reloading the page) shows its log and
// result again, and a run still going is followed again. sessionStorage holds the job id for a reload.
const FULL = {};
const FULL_KEY = "gba-full-retrain";
const fullNote = (model, job) => job && job.worker === "github-actions"
  ? `<p class="small muted">The deployed site cannot train (a Vercel function stops after a few minutes and has no training data), so this run goes to a GitHub Actions runner: it pulls the data from DagsHub, runs the same script as the laptop button, and commits the version record. ${model === "m3" ? "Expect about 20 minutes (measured on GitHub: about 11 to download the data and detectors, 4 to refit, 1 to test, plus about 2 to upload 1.1 GB to W&amp;B)" : "Expect about 7–8 minutes (measured on GitHub: about 1 to download the data, 5 to train and test, 1 to log to W&amp;B and commit)"}; you can switch tabs, the run continues.</p>`
  : `<p class="small muted">${model === "m3" ? "This takes about 10–20 minutes on this laptop, most of it uploading about 1 GB of detector files to W&amp;B." : "This takes about 7–10 minutes on this laptop (longer when little memory is free)."} The 2017 H2 test period stays out of training; the run checks W&amp;B access before it starts. You can switch tabs, the run continues.</p>`;
function fullSave() {
  const snapshot = fullSaved();
  for (const [model, f] of Object.entries(FULL)) snapshot[model] =
    { job_id: f.job?.job_id, command: f.command, status: f.status, lines: f.lines, html: f.html };
  const saved = JSON.stringify(snapshot);
  try { localStorage.setItem(FULL_KEY, saved); } catch { /* storage blocked */ }
  try { sessionStorage.setItem(FULL_KEY, saved); } catch { /* storage blocked */ }
}
function fullSaved() {
  try { const saved = window.localStorage.getItem(FULL_KEY); if (saved) return JSON.parse(saved); } catch { /* try session storage */ }
  try { const saved = window.sessionStorage.getItem(FULL_KEY); if (saved) return JSON.parse(saved); } catch { /* nothing saved */ }
  return {};
}
window.addEventListener("storage", e => {          // another browser tab started or updated a full retrain
  if (e.key !== FULL_KEY || !e.newValue) return;
  let saved;
  try { saved = JSON.parse(e.newValue); } catch { return; }
  for (const [model, state] of Object.entries(saved)) {
    if (!FULL_TEXT[model] || !state?.status) continue;
    const current = FULL[model];
    const sameJob = current?.job?.job_id && current.job.job_id === state.job_id;
    if (sameJob) {
      Object.assign(current, { command: state.command || "", status: state.status,
        lines: state.lines || [], html: state.html || "" });
      current.job.status = state.status;
    } else FULL[model] = { job: state.job_id ? { job_id: state.job_id, status: state.status, poll_seconds: 2 } : null,
      command: state.command || "", status: state.status, lines: state.lines || [], html: state.html || "", polling: false };
    fullRender(model); fullFollow(model);
  }
});
function fullRender(model) {                    // draw this model's run into the card, if its tab is the one shown
  const f = FULL[model];
  if (!f || live.currentModel !== model) return;
  const term = document.getElementById("lv-full-term"), result = document.getElementById("lv-full-result"), btn = document.getElementById("lv-full-retrain");
  if (!term || !result) return;
  if (f.lines.length || f.command) { term.hidden = false; term.textContent = `$ ${f.command}\n${f.lines.join("\n")}`; term.scrollTop = term.scrollHeight; }
  result.innerHTML = f.html || "";
  if (btn) { const busy = f.status === "running"; btn.disabled = busy; btn.textContent = busy ? (f.job ? "Training and checking gates…" : "Starting full retrain…") : "Start full retrain"; }
}
async function fullFollow(model) {              // poll until the run ends; safe to call again (one loop per model)
  const f = FULL[model];
  if (!f || f.polling || f.status !== "running" || !f.job?.job_id) return;
  f.polling = true;
  try {
    while (f.job.status === "running") {
      await new Promise(r => setTimeout(r, 1000 * (f.job.poll_seconds || 1)));
      const update = await api(`/api/v1/live/full-retrain/${f.job.job_id}?since=${f.lines.length}`);
      if (update.replace_log) f.lines.length = 0;
      f.lines.push(...(update.log || []));
      f.job = { ...f.job, ...update };
      fullSave(); fullRender(model);
    }
    if (f.job.status !== "done") throw new Error(f.job.error || "The full retrain did not finish.");
    f.status = "done";
    f.html = model === "m3" ? fullRetrainSummaryM3(f.job.result) : fullRetrainSummary(f.job.result, f.job);
    if (live.currentModel === model && document.getElementById("lv-chart")) {
      if (model === "m3") playLive();            // the replay continues (it was paused for the run)
      else if (f.job.result?.promoted && !f.job.result?.dry_run) {
        live.candidate = null;
        dropAfter(addH(live.cursor, -1));
        buildChart(); redrawAll(); refill(); playLive();
      }
    }
  } catch (error) {
    f.status = "failed";
    f.html = `<div class="alert-box fail" role="alert"><b>Full retrain did not complete.</b><p>${esc(error.message || error)}</p><p class="small">The production alias moves only after W&amp;B logging, all quality gates, and the champion comparison pass.</p></div>`;
  } finally { f.polling = false; fullSave(); fullRender(model); }
}
function fullRestore(model) {                   // called when a live tab is drawn
  if (!FULL[model]) {
    const saved = fullSaved()[model];
    if (saved?.status) FULL[model] = { job: saved.job_id ? { job_id: saved.job_id, status: saved.status, poll_seconds: 2 } : null,
      command: saved.command || "", status: saved.status, lines: saved.lines || [], html: saved.html || "", polling: false };
  }
  fullRender(model); fullFollow(model);
}
async function fullRetrain(btn) {
  const model = live.currentModel === "m3" ? "m3" : "m2";
  if (FULL[model]?.status === "running") return;
  const f = FULL[model] = { job: null, command: "", status: "running", lines: [], html: fullNote(model, null) };
  stopLive(); fullSave(); fullRender(model);
  try {
    const job = await api("/api/v1/live/full-retrain", post({ model, until: "2017-06-01", by: model === "m3" ? "live Anomalies tab" : "live Prediction tab" }));
    f.job = job; f.command = job.command; f.lines.push(...(job.log || [])); f.html = fullNote(model, job);
    fullSave(); fullRender(model);
    if (job.status !== "running") f.job.status = job.status;
  } catch (error) {
    f.status = "failed";
    f.html = `<div class="alert-box fail" role="alert"><b>Full retrain did not complete.</b><p>${esc(error.message || error)}</p><p class="small">The production alias moves only after W&amp;B logging, all quality gates, and the champion comparison pass.</p></div>`;
    fullSave(); fullRender(model); return;
  }
  fullFollow(model);
}

function fullRetrainSummaryM3(r) {
  if (!r) return `<p class="notice">The worker finished without a result record. Check the run log above.</p>`;
  const champ = r.champion || "v0", same = r.injection_same_rows || {};
  const row = (name, x) => `<tr><td>${esc(name)}</td><td class="num">${nf(x?.f1, 3)}</td><td class="num">${nf(100 * (x?.precision ?? NaN), 0)}%</td><td class="num">${nf(100 * (x?.recall ?? NaN), 0)}%</td></tr>`;
  const base = Object.entries(r.baselines || {}).map(([k, f1]) => `<tr><td>${esc(k)}</td><td class="num">${nf(f1, 3)}</td><td></td><td></td></tr>`).join("");
  const gates = (r.gate_results || []).map(g => `<tr><td>${esc(g.gate)}</td><td>${g.passed ? pipeStatus(true, "passed") : pipeStatus(false, "failed")}</td><td class="num">${g.value == null ? "pending" : nf(g.value, 3)}</td></tr>`).join("");
  const cc = r.champion_challenger || {};
  const outcome = r.promoted && !r.dry_run
    ? `<div class="alert-box ok"><b>Production of Model 3 moved to ${esc(r.label)}.</b> It found the planted anomalies at least as well as ${esc(champ)} on the same hours, and every gate passed.</div>`
    : `<div class="alert-box ${r.dry_run ? "watch" : "medium"}"><b>${r.dry_run ? "Dry run only" : `Production stays on ${esc(champ)}`}.</b> ${r.dry_run ? "No W&amp;B run or real alias change was made." : "The new version is recorded as a candidate; the gates and the same-hours comparison decide promotion."}</div>`;
  return `<h3>Full retrain result · Model 3 ${esc(r.label || "candidate")}</h3>${outcome}
    <p class="small">W&amp;B version: ${esc(r.wandb_version || "not logged")}. ${nf(r.detectors, 0)} detectors refitted; tested on ${nf(r.hours, 0)} hours of ${nf(r.buildings, 0)} buildings with planted anomalies (2017 H2, never used for training). Took ${nf(r.seconds, 0)} seconds.</p>
    <h4>Finding the planted anomalies, same hours (F1: higher is better)</h4>${pipeTable(["Detector", "Hour F1", "Precision", "Recall"], row(`New version ${r.label}`, same[r.label]) + row(`Current production ${champ}`, same[champ]) + base)}
    <h4>Promotion gates</h4>${pipeTable(["Gate", "Result", "Measured value"], gates)}
    <p class="small">Champion comparison: <b>${esc(cc.status || "pending")}</b>${cc.reason ? ` · ${esc(cc.reason)}` : ""}. The replay on this tab keeps using the detector files on this server.</p>
    ${workerLine(r)}<p class="small">Rollback command: <code>${esc(r.rollback)}</code></p>`;
}
const workerLine = r => r.run_url ? `<p class="small">Ran on ${esc(r.worker || "GitHub Actions")}: <a href="${esc(r.run_url)}" target="_blank" rel="noopener">open the run and its full log ↗</a></p>` : "";

function fullRetrainSummary(r, job) {
  if (!r) return `<p class="notice">The worker finished without a result record. Check the run log above.</p>`;
  const mae = r.test_mae_kwh_same_rows || {};
  const champ = r.champion || "v0";
  const maeRows = Object.entries(mae).map(([h, vals]) => `<tr><td>${esc(h)}</td><td class="num">${nf(vals[r.label], 4)} kWh</td><td class="num">${nf(vals[champ], 4)} kWh</td>${champ !== "v0" ? `<td class="num">${nf(vals.v0, 4)} kWh</td>` : ""}<td class="num">${nf(vals.persistence, 3)} kWh</td></tr>`).join("");
  const gates = (r.gate_results || []).map(g => `<tr><td>${esc(g.gate)}</td><td>${g.passed ? pipeStatus(true, "passed") : pipeStatus(false, "failed")}</td><td class="num">${g.value == null ? "pending" : nf(g.value, 3)}</td></tr>`).join("");
  const cc = r.champion_challenger || {};
  const outcome = r.promoted && !r.dry_run
    ? `<div class="alert-box ok"><b>Production moved to ${esc(r.label)}.</b> New live forecasts will use the promoted version after the cache refresh.</div>`
    : `<div class="alert-box ${r.dry_run ? "watch" : "medium"}"><b>${r.dry_run ? "Dry run only" : `Production stays on ${esc(r.champion || "the current version")}`}.</b> ${r.dry_run ? "No W&amp;B run or real alias change was made." : "The candidate remains recorded for review; the gates decide promotion."}</div>`;
  const wandb = r.wandb_run_url ? `<p><a href="${esc(r.wandb_run_url)}" target="_blank" rel="noopener">Open the W&amp;B training run ↗</a> · ${esc(r.wandb_version || r.wandb_run_id || "version link")}</p>` : `<p class="small">W&amp;B version: ${esc(r.wandb_version || "pending")}</p>`;
  return `<h3>Full retrain result · ${esc(r.label || "candidate")}</h3>${outcome}${wandb}
    <p>Training time: ${nf(r.seconds, 0)} seconds. Trained on real data through ${esc(r.trained_on?.date_range?.[1] || "2017-06-01")} across all electricity buildings. Test rows: ${Object.values(r.test_rows || {}).map(x => nf(x, 0)).join(" / ") || "pending"}.</p>
    <h4>Test MAE on the same held-out rows (lower is better)</h4>${pipeTable(["Forecast horizon", `New version ${r.label || ""}`, `Current production ${champ}`, ...(champ !== "v0" ? ["v0 (Phase 1)"] : []), "Repeat-last-hour baseline"], maeRows)}
    <h4>Promotion gates</h4>${pipeTable(["Gate", "Result", "Measured value"], gates)}
    <p class="small">Champion comparison: <b>${esc(cc.status || "pending")}</b>${cc.reason ? ` · ${esc(cc.reason)}` : ""}. ${job.serving ? esc(job.serving) : job.serving_error ? esc(job.serving_error) : ""}</p>
    ${workerLine(r)}<p class="small">Rollback command: <code>${esc(r.rollback || "python scripts/rollback.py --model gba-prediction")}</code></p>`;
}

function renderM3Retrain(box, r) {
  const C = COLOR(), f = r.flag_rate, sp = r.planted_spikes;
  const bar = (l, v, c, scale) => `<div class="gauge"><div class="g-top"><span>${esc(l)}</span><span class="small">${v}</span></div><div class="g-bar plain"><i style="width:${Math.min(100, scale)}%;background:${c}"></i></div></div>`;
  box.innerHTML = `<h3>Quick refit <span class="pill">candidate</span> ${r.trained_on.simulated_drift ? `<span class="pill simdrift">fitted on simulated drift</span>` : ""}</h3>
    <p>${esc(r.summary)}</p>
    <h3>Hours flagged in the ${r.held_out.hours} held-out hours</h3>
    <div class="gauges">${bar("Refitted detector", `${nf(100 * f.candidate, 0)}%`, C.model, 100 * f.candidate)}${bar("Production detector", `${nf(100 * f.production, 0)}%`, css("--s2"), 100 * f.production)}${bar("A typical week for this building", `${nf(100 * f.normal, 1)}%`, C.guess, 100 * f.normal)}</div>
    <h3>Planted spikes still caught</h3>
    <div class="gauges">${bar("Refitted detector", `${sp.caught_by_candidate} of ${sp.planted}`, C.model, 100 * sp.caught_by_candidate / Math.max(1, sp.planted))}${bar("Production detector", `${sp.caught_by_production} of ${sp.planted}`, css("--s2"), 100 * sp.caught_by_production / Math.max(1, sp.planted))}</div>
    <p class="small muted">${esc(r.method)}. Fitted on ${nf(r.trained_on.hours, 0)} hours up to ${esc(hourLabel(hourKey(r.trained_on.to)))}. Saved as <code>${esc(r.candidate_id)}</code> in ${esc(r.stored)}.</p>
    <p class="small"><b>Not production.</b> ${esc(r.promotion)}</p>
    <p class="small muted">The replay continues with the production detector; the refitted one is only compared above.</p>`;
}

// ------------------------------------------------------------------ drift panel
function renderDrift() {
  const el = document.getElementById("lv-drift"), cat = live.catalog;
  const fmeta = k => cat.factors.find(f => f.key === k);
  const groups = cat.groups.map(g => `<optgroup label="${esc(g.group)}">${g.factors.map(k => `<option value="${k}">${esc(fmeta(k).label)}</option>`).join("")}</optgroup>`).join("");
  const active = live.factors.length > 0;
  const list = active ? live.factors : live.scenario || [];
  const rows = list.map((f, i) => {
    const m = fmeta(f.key);
    return `<div class="lv-factor" data-i="${i}">
      <div class="lv-f-top"><b>${esc(m.label)}</b> <span class="pill kind" tabindex="0" data-tip="${esc(KIND_TIP[m.kind])}">${esc(m.kind)}</span>
        ${active ? "" : `<button type="button" class="lv-x" data-act="rm" aria-label="Remove ${esc(m.label)}">×</button>`}</div>
      <p class="small muted">${esc(m.what)}</p>
      <div class="lv-f-ctl">
        ${m.modes.length ? `<label>How <select data-act="mode"${active ? " disabled" : ""}>${m.modes.map(x => `<option value="${x}"${x === f.mode ? " selected" : ""}>${esc(cat.mode_labels[x] || x)}</option>`).join("")}</select></label>` : ""}
        ${m.min !== m.max ? `<label>Size <input type="number" data-act="intensity" min="${m.min}" max="${m.max}" step="any" value="${f.intensity ?? m.default}"${active ? " disabled" : ""}> <span class="muted small">${esc(m.unit)}</span></label>` : ""}
        <label>Arrives <select data-act="ramp"${active ? " disabled" : ""}>${RAMPS.map(([h, l]) => `<option value="${h}"${h === f.ramp_hours ? " selected" : ""}>${l}</option>`).join("")}</select></label>
        ${active ? `<p class="small">Started ${esc(hourLabel(f.onset))}.</p>` : ""}
      </div></div>`;
  }).join("");
  el.innerHTML = `<h2>Simulated drift</h2>
    <p class="small muted">${active
      ? "Drift is on: from the hour you pressed the button, a copy of the readings changes gradually. The real data is never changed. Press Remove drift to go back to the real readings."
      : "Choose what goes wrong, then press <b>Simulate drift</b>: it starts at the current replay hour and builds up gradually. The real data is never changed; the same settings give the same drift every time."}</p>
    <div class="lv-presets">${[["default", "Pump on a timer"], ["heat", "Heatwave + night shift"], ["stuck", "Stuck meter"]].map(([k, l]) =>
      `<button type="button" class="lv-btn${live.preset === k ? " on" : ""}" data-preset="${k}"${active ? " disabled" : ""} aria-pressed="${live.preset === k}">${l}</button>`).join("")}</div>
    ${rows || `<p class="small">No factor chosen: pick a scenario above or add a factor.</p>`}
    ${!active && list.length < 6 ? `<label class="lv-add">Add a factor <select id="lv-add"><option value="">choose…</option>${groups}</select></label>` : ""}
    <button class="act lv-inject lv-inject-side${active ? " on" : ""}" type="button" data-act="inject">${active ? "Remove drift" : "Simulate drift"}</button>`;
  el.querySelector("[data-act=inject]").addEventListener("click", () => active ? removeDrift() : injectDrift());
  el.querySelectorAll("[data-preset]").forEach(b => b.addEventListener("click", () => {
    live.preset = b.dataset.preset; live.scenario = scenarioFor(live.preset); renderDrift();
  }));
  const add = document.getElementById("lv-add");
  if (add) add.addEventListener("change", () => {
    const m = fmeta(add.value); if (!m) return;
    live.scenario = [...(live.scenario || []), { key: m.key, intensity: m.default, ramp_hours: 48, mode: m.modes[0] || null }];
    live.preset = null; renderDrift();
  });
  if (!active) el.querySelectorAll(".lv-factor").forEach(div => {
    const f = live.scenario[Number(div.dataset.i)], m = fmeta(f.key);
    div.querySelector("[data-act=rm]").addEventListener("click", () => { live.scenario.splice(Number(div.dataset.i), 1); live.preset = null; renderDrift(); });
    div.querySelectorAll("select[data-act], input[data-act]").forEach(c => c.addEventListener("change", () => {
      const a = c.dataset.act;
      if (a === "mode") f.mode = c.value;
      if (a === "intensity") { const v = Number(c.value); if (!isNum(c.value) || v < m.min || v > m.max) { c.value = f.intensity ?? m.default; return; } f.intensity = v; }
      if (a === "ramp") f.ramp_hours = Number(c.value);
      live.preset = null;
    }));
  });
  const tag = document.getElementById("lv-simtag"); if (tag) tag.hidden = !active;
  syncInject();
}

registerView("m2", (el, ctx) => viewPredictionLive(el, ctx, "m2"));
for (const model of ["m1", "m3", "m4"]) registerView(model, (el, ctx) => viewPredictionLive(el, ctx, model));
window.addEventListener("hashchange", () => {     // the header replay clock belongs to the live tabs only
  if (!["m1", "m2", "m3", "m4"].includes(location.hash.slice(1).split("/")[0])) {
    stopLive();
    const top = document.getElementById("top-replay-clock"); if (top) top.hidden = true;
  }
});
