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
const URGENCY_CLASS = { OK: "ok", Watch: "watch", Medium: "medium", High: "high", Critical: "critical" };
const KIND_TIP = {
  "data drift": "The inputs change (here: the weather); the building still responds the way the model learned.",
  "concept drift": "The building itself behaves differently, so what the model learned no longer holds.",
  "data quality": "The meter reports wrongly; the building may be fine.",
};

const live = {
  catalog: null, key: "", start: null, cursor: null, buffer: new Map(), verdicts: new Map(), playing: false, speed: 3,
  timer: null, fetching: false, gen: 0, factors: [], seed: null, el: null, lastVerdict: null, unit: "kWh", info: null, retrain: null,
};
const liveCatalog = () => once("live:factors", () => api("/api/v1/live/factors"));
const addH = (t, h) => { const d = new Date(t + ":00Z"); d.setUTCHours(d.getUTCHours() + h); return d.toISOString().slice(0, 16); };
const sign = (v, d = 0) => `${v >= 0 ? "+" : "−"}${nf(Math.abs(v), d)}`;

async function viewPredictionLive(el, ctx, model = "m2") {
  live.currentModel = model;
  const modelLabel = ({ m1: "Efficiency", m2: "Prediction", m3: "Anomaly detection", m4: "Building performance" })[model] || "Model";
  const cat = live.catalog = await liveCatalog();
  const key = `${ctx.b.building_id}|${state.meter}|${model}`;
  if (live.key !== key) {                       // new building or meter: start the replay again
    stopLive();
    live.key = key;
    live.start = live.start || cat.default.start;
    if (!live.factors.length && !live.touched) live.factors = JSON.parse(JSON.stringify(cat.default.drift.factors));
    resetLive();
  }
  el.innerHTML = `<div class="card intro live-head"><span class="tag">${esc(model.toUpperCase())} · ${esc(modelLabel)} · live</span>
      <h1>${model === "m2" ? "What will this building use in the next hour?" : `How is ${esc(modelLabel.toLowerCase())} working?`}</h1>
      <p class="lead">Replays ${esc(ctx.b.building_id)}'s ${esc(state.meter)} readings from 2017 hour by hour, as if they were arriving live. The original readings stay visible beside the gradually changed copy; ${esc(modelLabel)} updates as the replay advances.</p>
      <p class="small"><span class="pill">Replaying 2017 data as if live</span> <span class="pill simdrift" id="lv-simtag" hidden>simulated drift</span></p></div>
    <div class="card lv-controls">
      <button class="act" id="lv-play" type="button">Play</button>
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
      </div>
      <div class="lv-side">
        <div class="card lv-panel" id="lv-panel"><h2>What the model says now</h2><p class="muted">Press Play.</p></div>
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
    const old = live.start;
    live.start = `${e.target.value}T00:00`;
    const shift = (new Date(live.start + ":00Z") - new Date(old + ":00Z")) / 3600e3;
    live.factors.forEach(f => { if (f.onset) f.onset = addH(f.onset, shift); });
    stopLive(); resetLive(); renderDrift(); refill();
  });
  document.getElementById("lv-reset").addEventListener("click", () => { stopLive(); resetLive(); refill(); });
  renderDrift();
  buildChart();
  refill().then(() => { redrawAll(); });
  viewModel(document.getElementById("lv-static"), model, ctx).catch(e => console.warn(e));
}

// ------------------------------------------------------------------ clock + buffer
function resetLive() {
  live.gen++;
  live.cursor = addH(live.start, -48);   // two days of context before the start, already "seen"
  live.buffer = new Map(); live.verdicts = new Map(); live.lastVerdict = null; live.retrain = null; live.shown = [];
  const r = document.getElementById("lv-retrain"); if (r) { r.hidden = true; r.innerHTML = ""; }
}
function driftBody() {
  return live.factors.length ? { factors: live.factors.map(f => ({ key: f.key, intensity: f.intensity, onset: f.onset, ramp_hours: f.ramp_hours, mode: f.mode })), seed: live.seed } : null;
}
async function refill() {
  if (live.fetching) return;
  const [bid, meter] = live.key.split("|");
  live.fetching = true;
  const gen = live.gen;
  try {
    let next = live.buffer.size ? addH([...live.buffer.keys()].pop(), 1) : live.cursor;
    while (gen === live.gen && hoursBetween(live.cursor, next) < LIVE_AHEAD) {
      const first = !live.buffer.size;
      const hours = first ? 48 + LIVE_BATCH : LIVE_BATCH;
      const r = await api("/api/v1/live/step", post({ model: live.currentModel || "m2", building_id: bid, meter, sim_time: next, hours, drift: driftBody() }));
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
  } finally { live.fetching = false; }
}
const hoursBetween = (a, b) => (new Date(b + ":00Z") - new Date(a + ":00Z")) / 3600e3;
function playLive() {
  live.playing = true;
  const b = document.getElementById("lv-play"); if (b) b.textContent = "Pause";
  clearInterval(live.timer);
  live.timer = setInterval(() => advance(1), 1000 / live.speed);
}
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
  const C = COLOR(), drifted = css("--s2");
  const isForecast = live.currentModel === "m2";
  const legend = [["Original reading", C.guess, "line"]];
  if (live.currentModel === "m3") legend.push(["Detector flagged", "#c84b45", "dot"]);
  if (isForecast) legend.push(["Model 2 forecast (made 1 hour earlier)", C.model, "line"]);
  if (live.factors.length) legend.splice(1, 0, ["Reading with simulated drift", drifted, "line"]);
  document.getElementById("lv-legend").innerHTML = legendHtml(legend);
  const ds = [
    { label: "Original reading", data: [], borderColor: C.guess, borderWidth: 1.5, pointRadius: 0, spanGaps: false },
    { label: "With simulated drift", data: [], borderColor: drifted, borderWidth: 2, pointRadius: 0, spanGaps: false, hidden: !live.factors.length },
    { label: isForecast ? "Forecast" : "Detector flagged", data: [], borderColor: isForecast ? C.model : "#c84b45", backgroundColor: "#c84b45", borderWidth: 2, borderDash: [5, 3], pointRadius: isForecast ? 0 : 4, showLine: isForecast, spanGaps: false, hidden: !isForecast && live.currentModel !== "m3" },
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
  lvChart.data.datasets[0].data = rows.map(r => r.original);
  lvChart.data.datasets[1].data = rows.map(r => drift ? r.drifted : null);
  lvChart.data.datasets[2].data = rows.map(r => live.currentModel === "m3" ? (r.flag ? r.drifted ?? r.original : null) : r.forecast);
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
  document.getElementById("lv-clock").textContent = last ? `Replay clock: ${hourLabel(hourKey(addH(last.t, 1)))} (2017 data)` : "Loading…";
  const vk = [...live.verdicts.keys()].filter(t => last && t <= last.t).pop();
  if (live.currentModel === "m2") renderPanel(last);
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
  const sugg = (v.suggestions || []).map(s => `<li><b>${esc(s.action)}</b>: ${esc(s.why)}${isNum(s.energy_at_stake_kwh_yr) ? ` <span class="muted">(about ${nf(s.energy_at_stake_kwh_yr, 0)} ${esc(u)}/yr involved; not a savings estimate)</span>` : ""}</li>`).join("");
  el.innerHTML = `<h2>What the model says now</h2>
    <p class="lv-say">For <b>${esc(at)}</b> this building will use about <b>${nf(p.forecast, 0)} ${esc(u)}</b>${p.range ? ` <span class="term" tabindex="0" data-tip="${esc(basis.range || "")}">(likely ${nf(p.range[0], 0)}–${nf(p.range[1], 0)})</span>` : ""}.${vs}</p>
    ${actual}
    ${reasons ? `<h3>Why</h3><p class="small muted">Starting from <span class="term" tabindex="0" data-tip="${esc(basis.base || "")}">its usual level (${nf(p.base_kwh, 0)} ${esc(u)})</span>, the biggest pushes (XGBoost's own feature contributions):</p><ul class="lv-reasons">${reasons}</ul>` : ""}
    <h3>How accurate</h3><p class="small">${acc}</p>
    ${sugg ? `<h3>What to do</h3><ul class="lv-sugg">${sugg}</ul><p class="small muted">From the recommendation engine for this building, ordered by what drives the forecast.</p>` : ""}`;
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
    const rows = d.history || []; title = "Current peer rating vs 2016 rating (percentile)";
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
      <span class="small">${nf(g.value, 2)}${g.unit && g.unit !== "x" ? " " + esc(g.unit) : g.unit === "x" ? "×" : ""} <span class="muted">(alert at ${nf(g.threshold, 2)})</span></span></div>
      <div class="g-bar"><i style="width:${(share / 1.5) * 100}%" class="${share >= 1 ? "over" : share >= 0.75 ? "near" : ""}"></i><b style="left:${100 / 1.5}%"></b></div></div>`;
  }).join("");
  const causes = (x.causes || []).length ? `<p class="small"><b>Cause:</b> ${x.causes.map(esc).join("; ")}.</p>` : "";
  el.innerHTML = `<h2>Drift check <span class="muted small">· the 7 days up to ${esc(hourLabel(hourKey(addH(live.lastVerdict, 1))))}</span></h2>
    <div class="verdict ${cls}"><span class="urg">${esc(x.urgency)}</span><p>${esc(x.headline)}</p></div>
    ${causes}
    <div class="gauges">${gauges}</div>
    <p class="small muted">The alert line is measured against this model's recorded normal behavior. "Normal" baseline: ${esc(x.normal_basis || "")}.
      <span class="term" tabindex="0" data-tip="${esc((live.catalog.urgency || []).map(u => `${u.level}: ${u.when}`).join(" · "))}">How urgency is decided</span></p>
    ${x.retrain_offered ? `<button class="act" type="button" id="lv-do-retrain">Quick retrain on the recent data</button>` : ""}`;
  const b = document.getElementById("lv-do-retrain");
  if (b) b.addEventListener("click", () => quickRetrain(b));
}

async function quickRetrain(btn) {
  const [bid, meter] = live.key.split("|");
  const box = document.getElementById("lv-retrain");
  btn.disabled = true; btn.textContent = "Retraining…";
  box.hidden = false; box.innerHTML = `<h2>Quick retrain</h2><p class="muted">Refitting Model 2 on this building's last 3 weeks…</p>`;
  try {
    const latest = addH(live.cursor, -1);
    const model = live.currentModel || "m2";
    const r = await api("/api/v1/live/retrain", post({ model, building_id: bid, meter, latest, drift: driftBody() }));
    const C = COLOR();
    box.innerHTML = `<h2>Quick retrain <span class="pill">candidate</span> ${r.trained_on.simulated_drift ? `<span class="pill simdrift">trained on simulated drift</span>` : ""}</h2>
      <p>${esc(r.summary)}</p>
      <div class="gauges">${[["Retrained candidate", r.error_pct_of_use.candidate, C.model], ["Production model", r.error_pct_of_use.production, css("--s2")], ["Repeat the last hour", r.error_pct_of_use.repeat_last_hour, C.guess]]
        .map(([l, v, c]) => `<div class="gauge"><div class="g-top"><span>${esc(l)}</span><span class="small">off by ${nf(v, 1)}% of use</span></div><div class="g-bar plain"><i style="width:${Math.min(100, v)}%;background:${c}"></i></div></div>`).join("")}</div>
      ${legendHtml([["Real reading", C.guess, "line"], ["Production", css("--s2"), "line"], ["Retrained candidate", C.model, "line"]])}
      <div class="chart lv-chart-t"><canvas id="lv-rt" role="img" aria-label="The held-out hours: readings, production forecast and candidate forecast"></canvas></div>
      <p class="small muted">${esc(r.method)}. Trained on ${nf(r.trained_on.hours, 0)} hours up to ${esc(hourLabel(hourKey(r.trained_on.to)))}; scored on the ${r.held_out.hours} hours after it. Saved as <code>${esc(r.candidate_id)}</code> in ${esc(r.stored)}.</p>
      <p class="small"><b>Not production.</b> ${esc(r.promotion)}</p>`;
    const L = r.series.map(s => hourKey(s.t));
    chart("lv-rt", { type: "line", data: { labels: L, datasets: [
      { label: "Real", data: r.series.map(s => s.actual), borderColor: C.guess, borderWidth: 1.5, pointRadius: 0 },
      { label: "Production", data: r.series.map(s => s.production), borderColor: css("--s2"), borderWidth: 1.8, pointRadius: 0 },
      { label: "Candidate", data: r.series.map(s => s.candidate), borderColor: C.model, borderWidth: 2, pointRadius: 0 }] },
      options: { interaction: { mode: "index", intersect: false }, plugins: { tooltip: { callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${nf(c.raw, 1)} ${live.unit}` } } },
        scales: { x: { ticks: tickHours(L), grid: { display: false } }, y: { beginAtZero: true } } } });
  } catch (e) {
    console.warn(e);
    box.innerHTML = `<h2>Quick retrain</h2><p class="sub">${esc(e.message)}.</p>`;
  } finally { btn.disabled = false; btn.textContent = "Quick retrain on the recent data"; }
}

// ------------------------------------------------------------------ drift panel
function renderDrift() {
  const el = document.getElementById("lv-drift"), cat = live.catalog;
  const fmeta = k => cat.factors.find(f => f.key === k);
  const groups = cat.groups.map(g => `<optgroup label="${esc(g.group)}">${g.factors.map(k => `<option value="${k}">${esc(fmeta(k).label)}</option>`).join("")}</optgroup>`).join("");
  const days = h => Math.round(hoursBetween(live.start, h) / 24);
  const rows = live.factors.map((f, i) => {
    const m = fmeta(f.key);
    return `<div class="lv-factor" data-i="${i}">
      <div class="lv-f-top"><b>${esc(m.label)}</b> <span class="pill kind" tabindex="0" data-tip="${esc(KIND_TIP[m.kind])}">${esc(m.kind)}</span>
        <button type="button" class="lv-x" data-act="rm" aria-label="Remove ${esc(m.label)}">×</button></div>
      <p class="small muted">${esc(m.what)}</p>
      <div class="lv-f-ctl">
        ${m.modes.length ? `<label>How <select data-act="mode">${m.modes.map(x => `<option value="${x}"${x === f.mode ? " selected" : ""}>${esc(cat.mode_labels[x] || x)}</option>`).join("")}</select></label>` : ""}
        ${m.min !== m.max ? `<label>Size <input type="number" data-act="intensity" min="${m.min}" max="${m.max}" step="any" value="${f.intensity ?? m.default}"> <span class="muted small">${esc(m.unit)}</span></label>` : ""}
        <label>Starts <select data-act="onset">${[0, 1, 2, 3, 5, 7, 10, 14].map(d => `<option value="${d}"${d === days(f.onset) ? " selected" : ""}>${d ? `day ${d} of the replay` : "at the start"}</option>`).join("")}</select></label>
        <label>Arrives <select data-act="ramp">${RAMPS.map(([h, l]) => `<option value="${h}"${h === f.ramp_hours ? " selected" : ""}>${l}</option>`).join("")}</select></label>
      </div></div>`;
  }).join("");
  el.innerHTML = `<h2>Simulated drift</h2>
    <p class="small muted">Changes a copy of the replayed data, gradually, from the chosen day. The real data is never changed. Same settings and seed = the same drift every time.</p>
    <div class="lv-presets">${[["default", "Pump on a timer (default)"], ["heat", "Heatwave + night shift"], ["stuck", "Stuck meter"], ["none", "No drift"]].map(([k, l]) => `<button type="button" class="lv-btn" data-preset="${k}">${l}</button>`).join("")}</div>
    ${rows || `<p class="small">No drift: the replay shows the real 2017 data.</p>`}
    ${live.factors.length < 6 ? `<label class="lv-add">Add a factor <select id="lv-add"><option value="">choose…</option>${groups}</select></label>` : ""}`;
  const changed = () => { live.touched = true; stopLive(); resetLive(); buildChart(); renderDrift(); refill(); };
  el.querySelectorAll("[data-preset]").forEach(b => b.addEventListener("click", () => {
    const at = d => addH(live.start, 24 * d);
    live.factors = { default: JSON.parse(JSON.stringify(cat.default.drift.factors)).map(f => ({ ...f, onset: at(3) })),
      heat: [{ key: "heatwave", intensity: 8, onset: at(3), ramp_hours: 48 }, { key: "new_shift", intensity: 80, onset: at(3), ramp_hours: 168 }],
      stuck: [{ key: "stuck", intensity: 1, onset: at(5), ramp_hours: 0 }], none: [] }[b.dataset.preset];
    changed();
  }));
  const add = document.getElementById("lv-add");
  if (add) add.addEventListener("change", () => {
    const m = fmeta(add.value); if (!m) return;
    live.factors.push({ key: m.key, intensity: m.default, onset: addH(live.start, 72), ramp_hours: 48, mode: m.modes[0] || null });
    changed();
  });
  el.querySelectorAll(".lv-factor").forEach(div => {
    const f = live.factors[Number(div.dataset.i)], m = fmeta(f.key);
    div.querySelector("[data-act=rm]").addEventListener("click", () => { live.factors.splice(Number(div.dataset.i), 1); changed(); });
    div.querySelectorAll("select[data-act], input[data-act]").forEach(c => c.addEventListener("change", () => {
      const a = c.dataset.act;
      if (a === "mode") f.mode = c.value;
      if (a === "intensity") { const v = Number(c.value); if (!isNum(c.value) || v < m.min || v > m.max) { c.value = f.intensity ?? m.default; return; } f.intensity = v; }
      if (a === "onset") f.onset = addH(live.start, 24 * Number(c.value));
      if (a === "ramp") f.ramp_hours = Number(c.value);
      changed();
    }));
  });
}

registerView("m2", (el, ctx) => viewPredictionLive(el, ctx, "m2"));
for (const model of ["m1", "m3", "m4"]) registerView(model, (el, ctx) => viewPredictionLive(el, ctx, model));
