/* MLOps tab (Induce drift, pipeline, lifecycle, versioning, scores, governance, system, Grafana) and the Phase 1 tab.
   Owner: platform-pipeline session. */
"use strict";

// MLOps sub-pages (formerly the separate React dashboard, now legacy/frontend). "mlops" itself is Drift, so older #mlops links still work.
const MLOPS_SUBS = [["mlops-pipeline", "Pipeline map"], ["mlops-lifecycle", "Lifecycle"], ["mlops", "Drift"], ["mlops-versioning", "Versioning"],
  ["mlops-scores", "Model scores"], ["mlops-governance", "Governance"], ["mlops-system", "System"], ["mlops-grafana", "Grafana"]];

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


registerTab("mlops", "MLOps", 80, "#mlops-pipeline");
registerTab("phase1", "Phase 1", 90);
registerView("mlops", viewMlops, { top: "mlops" });
MLOPS_SUBS.filter(([k]) => k !== "mlops").forEach(([k]) => registerView(k, viewMlopsPage, { top: "mlops", picker: false }));
registerView("phase1", viewPhase1, { picker: false });
