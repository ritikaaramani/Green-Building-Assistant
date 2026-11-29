/* The MLOps tab's former 'Drift' sub-page (#mlops), removed from the site on 2026-11-28 at the owner's request:
   drift is shown only on the live Prediction and Anomalies tabs (and the live Performance/Efficiency tabs).
   Moved here unchanged from dashboard/js/mlops.js; not loaded by the site. */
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

