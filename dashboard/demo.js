/* "Try the models": interactive sections of the Phase 1 page.
   Everything shown comes from /api/demo/* and the existing /api/* endpoints. Predictions are made live by
   the saved models; anomaly and efficiency controls re-threshold stored model outputs. Nothing is retrained.
   Uses helpers defined in present.js (esc, NA, isNA, int, dec, pct, txt, css, pill, table, R, ACC, G1, G2). */
"use strict";

const DEMO = (() => {
  const SECTIONS = [
    ["demo", "Choose a building"], ["demo-features", "Feature engineering, live"], ["demo-whatif", "What-if prediction"],
    ["demo-forecast", "Forecast explorer"], ["demo-anomaly", "Anomaly detection"], ["demo-efficiency", "Efficiency benchmark"],
    ["demo-performance", "Weather performance"], ["demo-recs", "Recommendations"],
  ];
  const state = { cfg: null, list: [], bid: null, detail: null, date: null, hour: 13, horizon: 1 };
  const charts = {};       // id -> builder, redrawn on theme change
  const live = {};
  const $ = id => document.getElementById(id);
  const q = o => new URLSearchParams(Object.entries(o).filter(([, v]) => v !== null && v !== undefined && v !== "")).toString();

  // Only the four protected demo routes receive this key. Never persist it.
  let demoApiKey = "";
  async function api(url, opts) {
    const protectedRoute = /^\/api\/demo\/(predict|whatif|anomaly|changepoint)(?:\?|$)/.test(url);
    const sentKey = protectedRoute ? demoApiKey : "";
    if (protectedRoute && !sentKey) throw new Error("Enter your API key in Choose a building, then click Unlock demos.");
    const headers = new Headers(opts?.headers);
    if (protectedRoute) headers.set("X-API-Key", sentKey);
    const r = await fetch(url, { ...opts, headers });
    if (protectedRoute && r.status === 401 && demoApiKey === sentKey) {
      demoApiKey = "";
      $("d-key-status").textContent = "Key rejected. Enter a valid API key and retry.";
    }
    let body = null;
    try { body = await r.json(); } catch (e) { /* non-JSON error */ }
    if (!r.ok) throw new Error((body && body.detail) ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : `${url} returned ${r.status}`);
    return body;
  }
  const illustrativeNotice = r => r.reconstructed === true
    ? `<p class="na" role="status"><strong>ILLUSTRATIVE DATA ONLY — not a verified model result.</strong> ${esc(r.notice || "All values in this panel are synthetic; do not use as evidence.")}</p>` : "";
  const debounce = (fn, ms = 250) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const busy = (id, msg = "Loading…") => { const el = $(id); if (el) el.innerHTML = `<p class="muted">${esc(msg)}</p>`; };
  const fail = (id, e) => { const el = $(id); if (el) el.innerHTML = `<p class="na">${esc(e.message || e)}</p>`; };
  const kwh = v => isNA(v) ? NA : `${dec(v, Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2)} kWh`;
  const chip = (ok, yes, no) => ok === true ? pill("Done", yes) : ok === false ? pill("Fail", no) : "";

  function draw(id, build) {
    charts[id] = build;
    const el = $(id);
    if (!el || !window.Chart) return;
    if (live[id]) live[id].destroy();
    const cfg = build();
    cfg.data.datasets.forEach(d => { if (!d.backgroundColor && d.borderColor) d.backgroundColor = d.borderColor; });
    live[id] = new Chart(el, cfg);
  }
  function redraw() { Object.entries(charts).forEach(([id, b]) => draw(id, b)); }
  const canvas = (id, cls = "") => `<div class="chart ${cls}"><canvas id="${id}" role="img" aria-label="${id}"></canvas></div>`;

  // vertical marker lines on a category x-axis: [{index, label, color, dash}]
  const markers = list => ({
    id: "markers",
    afterDatasetsDraw(chart) {
      const { ctx, chartArea: a, scales: { x } } = chart;
      ctx.save();
      list.forEach(m => {
        if (m.index === null || m.index === undefined) return;
        const px = x.getPixelForValue(m.index);
        ctx.strokeStyle = m.color; ctx.lineWidth = 1.5; ctx.setLineDash(m.dash || [5, 4]);
        ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke();
        ctx.setLineDash([]); ctx.fillStyle = m.color; ctx.font = "13px " + getComputedStyle(document.body).fontFamily;
        ctx.textAlign = m.align || "left"; ctx.fillText(m.label, px + (m.align === "right" ? -6 : 6), a.top + 14 + (m.row || 0) * 16);
      });
      ctx.restore();
    },
  });
  const baseOpts = (xTitle, yTitle, extra = {}) => ({
    responsive: true, maintainAspectRatio: false, animation: false, interaction: { mode: "nearest", intersect: false },
    plugins: { legend: { position: "bottom", labels: { color: css("--ink"), boxWidth: 18, boxHeight: 8 } } },
    scales: {
      x: { title: { display: !!xTitle, text: xTitle, color: css("--ink") }, grid: { display: false }, ticks: { color: css("--muted"), maxTicksLimit: 10, maxRotation: 0 } },
      y: { title: { display: !!yTitle, text: yTitle, color: css("--ink") }, grid: { color: css("--line") }, ticks: { color: css("--muted") } },
    }, ...extra,
  });

  // ---------------------------------------------------------------- markup
  function html() {
    const hours = Array.from({ length: 24 }, (_, h) => `<option value="${h}">${String(h).padStart(2, "0")}:00</option>`).join("");
    const days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
    return `
<section class="slide demo" id="demo"><div class="kicker">Try the models</div><h2>Choose a building</h2>
  <p class="lead">Pick any of the BDG2 buildings. Panels use this building and saved model outputs when available. Illustrative fallback values are explicitly labelled.</p>
  <div class="controls">
    <label>Site<select id="d-site"><option value="">All sites</option></select></label>
    <label>Primary use<select id="d-usage"><option value="">All uses</option></select></label>
    <label class="grow">Building<select id="d-bid"></select></label>
    <button class="btn" id="d-example" type="button">Show me an example</button>
  </div>
  <div class="controls">
    <label>Inference API key<input id="d-key" type="password" autocomplete="off" spellcheck="false"></label>
    <button class="btn" id="d-unlock" type="button">Unlock demos</button>
    <span id="d-key-status" role="status" class="small muted">Key required for interactive model demos; stored only in memory.</span>
  </div>
  <div id="d-summary" class="grid g2"></div>
</section>

<section class="slide demo" id="demo-features"><div class="kicker">Model 2 · feature engineering</div><h2>Feature engineering, live</h2>
  <p class="lead">Choose the hour to forecast. The page rebuilds the exact feature row Model 2 receives, using only readings available when the forecast is made, and scores it with the saved XGBoost model.</p>
  <div class="controls">
    <label>Date<input type="date" id="f-date"></label>
    <label>Hour<select id="f-hour">${hours}</select></label>
    <fieldset class="seg" id="f-h"><legend>Forecast horizon</legend></fieldset>
  </div>
  <div id="f-out"></div>
</section>

<section class="slide demo" id="demo-whatif"><div class="kicker">Model 2 · what-if</div><h2>What-if prediction</h2>
  <p class="lead">Change the inputs and watch the forecast respond. Uses the building and hour chosen above.</p>
  <div class="grid g2">
    <div class="card">
      <label class="slider">Outdoor temperature change <b id="w-temp-v"></b><input type="range" id="w-temp" min="-15" max="15" step="1" value="0"></label>
      <label class="slider">Recent consumption (lags and 24 h statistics) <b id="w-load-v"></b><input type="range" id="w-load" min="0.5" max="2" step="0.05" value="1"></label>
      <div class="controls tight">
        <label>Hour of day<select id="w-hour"><option value="">as is</option>${hours}</select></label>
        <label>Day of week<select id="w-dow"><option value="">as is</option>${days.map((d, i) => `<option value="${i}">${d}</option>`).join("")}</select></label>
        <button class="btn ghost" id="w-reset" type="button">Reset</button>
      </div>
      <div id="w-out"></div>
    </div>
    <div class="card"><h4>Forecast vs outdoor temperature</h4>${canvas("c-w-curve")}
      <p class="small muted">The model's response with every other input fixed. It describes the model, not a measured cause.</p></div>
  </div>
</section>

<section class="slide demo" id="demo-forecast"><div class="kicker">Model 2 · evaluation</div><h2>Forecast explorer</h2>
  <p class="lead">Stored forecasts against what actually happened, for any week. XGBoost in the accent colour, the baselines in grey.</p>
  <div class="controls">
    <label>Start<input type="date" id="p-start"></label>
    <label>Days<select id="p-days"><option>3</option><option selected>7</option><option>14</option></select></label>
    <fieldset class="seg" id="p-h"><legend>Horizon</legend></fieldset>
  </div>
  <div id="p-out"></div>
</section>

<section class="slide demo" id="demo-anomaly"><div class="kicker">Model 3</div><h2>Anomaly detection</h2>
  <p class="lead">Move the thresholds to make the detector stricter or looser. Flags are recomputed from the stored Model 3 scores; at the defaults they match the published results.</p>
  <div class="grid g2">
    <div class="card">
      <label class="slider">Isolation Forest score threshold <b id="a-score-v"></b><input type="range" id="a-score" min="-0.1" max="0.2" step="0.01"></label>
      <label class="slider">Residual z-score threshold <b id="a-z-v"></b><input type="range" id="a-z" min="2" max="8" step="0.1"></label>
      <label class="slider">Merge flags separated by up to <b id="a-gap-v"></b><input type="range" id="a-gap" min="0" max="6" step="1"></label>
      <div class="controls tight">
        <label>Period<select id="a-split"><option value="test">Test (2017 H2)</option><option value="validation">Validation (2017 H1)</option></select></label>
        <label>Window start<input type="date" id="a-start"></label>
        <label>Days<select id="a-days"><option>7</option><option selected>14</option><option>28</option></select></label>
        <button class="btn ghost" id="a-reset" type="button">Defaults</button>
      </div>
    </div>
    <div class="card" id="a-sum"></div>
  </div>
  <div id="a-out"></div>
</section>

<section class="slide demo" id="demo-efficiency"><div class="kicker">Model 1</div><h2>Efficiency benchmark</h2>
  <p class="lead">Where this building sits among its peers (same use, same meter). Move the band cut-offs to see how the labels change.</p>
  <div class="controls">
    <label>Meter<select id="e-meter"></select></label>
    <label class="slider inline">Inefficient below percentile <b id="e-lo-v"></b><input type="range" id="e-lo" min="5" max="50" step="1"></label>
    <label class="slider inline">Efficient from percentile <b id="e-hi-v"></b><input type="range" id="e-hi" min="50" max="95" step="1"></label>
    <button class="btn ghost" id="e-reset" type="button">Defaults</button>
  </div>
  <div id="e-out"></div>
</section>

<section class="slide demo" id="demo-performance"><div class="kicker">Model 4</div><h2>Weather performance</h2>
  <p class="lead">Daily consumption against outdoor temperature, with the change-point model fitted on 2016. Pick a temperature to split the forecast into baseload, heating and cooling.</p>
  <div class="controls">
    <label>Meter<select id="m-meter"></select></label>
    <label class="slider inline grow">Daily mean outdoor temperature <b id="m-t-v"></b><input type="range" id="m-t" step="0.5"></label>
  </div>
  <div id="m-out"></div>
</section>

<section class="slide demo" id="demo-recs"><div class="kicker">All models</div><h2>Recommendations</h2>
  <p class="lead">What the integrated engine suggests for this building, with the model evidence behind each action.</p>
  <div id="r-out"></div>
</section>`;
  }

  // ---------------------------------------------------------------- building picker
  function fillSelectors() {
    const site = $("d-site").value, usage = $("d-usage").value;
    const sites = [...new Set(state.list.map(b => b.site_id))].sort();
    const uses = [...new Set(state.list.filter(b => !site || b.site_id === site).map(b => b.usage || "Missing"))].sort();
    if ($("d-site").options.length === 1) sites.forEach(s => $("d-site").add(new Option(s, s)));
    $("d-usage").innerHTML = `<option value="">All uses</option>` + uses.map(u => `<option ${u === usage ? "selected" : ""}>${esc(u)}</option>`).join("");
    const opts = state.list.filter(b => (!site || b.site_id === site) && (!usage || (b.usage || "Missing") === usage));
    $("d-bid").innerHTML = opts.map(b => `<option value="${esc(b.building_id)}" ${b.building_id === state.bid ? "selected" : ""}>${esc(b.building_id)}` +
      ` · ${["m1", "m2", "m3", "m4"].filter(k => b[k]).length}/4 models</option>`).join("");
  }
  // good teaching examples: covered by all four models, a weather-sensitive reliable Model 4 fit,
  // a mid-size floor area, a few recommendations and a moderate number of anomaly episodes
  function examples() {
    return state.list.filter(b => b.m1 && b.m3 && b.m4 && b.m4_reliable && ["5P", "3PC", "3PH"].includes(b.m4_form) &&
      b.sqm >= 3000 && b.sqm <= 30000 && b.recommendations >= 3 && b.test_episodes >= 10 && b.test_episodes <= 80);
  }
  async function selectBuilding(bid) {
    state.bid = bid;
    try { history.replaceState(null, "", `?building=${encodeURIComponent(bid)}${location.hash}`); } catch (e) {}
    fillSelectors();
    busy("d-summary");
    try {
      const [detail, daily] = await Promise.all([api(`/api/building/${encodeURIComponent(bid)}`), api(`/api/building/${encodeURIComponent(bid)}/daily`)]);
      state.detail = detail;
      renderSummary(detail, daily);
    } catch (e) { fail("d-summary", e); }
    runFeatures(); runForecast(); runAnomaly(true); setupEfficiency(); setupPerformance(); renderRecs();
  }
  function renderSummary(d, daily) {
    const b = state.list.find(x => x.building_id === d.building_id) || {};
    const m = d.metadata || {};
    const eff = (d.efficiency || []).find(e => e.meter_type === "electricity") || (d.efficiency || [])[0];
    const cov = [["m1", "Model 1 efficiency"], ["m2", "Model 2 prediction"], ["m3", "Model 3 anomaly"], ["m4", "Model 4 performance"]]
      .map(([k, l]) => `<span class="chip ${b[k] ? "ok" : "na"}">${b[k] ? "✓" : "–"} ${l}</span>`).join("");
    $("d-summary").innerHTML = `
      <div class="card"><h3 style="margin-top:0">${esc(d.building_id)}</h3>
        ${table(["", ""], [
          R(["Site", `${txt(m.site_id)} <span class="muted small">(${txt(m.timezone)})</span>`]), R(["Primary use", txt(m.primaryspaceusage)]),
          R(["Floor area", isNA(m.sqm) ? NA : `${int(Math.round(m.sqm))} m²`]), R(["Year built", txt(m.yearbuilt)]), R(["Floors", txt(m.numberoffloors)]),
          R(["Meters", (d.availability || []).map(a => `<code>${esc(a.meter_type)}</code>`).join(" ") || NA]),
          R(["Efficiency (" + (eff ? esc(eff.meter_type) : "electricity") + ")", eff ? `${esc(eff.efficiency_band)} · percentile ${dec(eff.efficiency_percentile, 0)}` : NA]),
          R(["Anomaly episodes (test)", int(b.test_episodes)]), R(["Recommendations", int((d.recommendations || []).length)]),
        ])}
        <div class="chips">${cov}</div></div>
      <div class="card"><h4 style="margin-top:0">Daily consumption 2016–2017</h4>${canvas("c-d-daily")}
        <p class="small muted">Native units per meter; meters are never added together. Train 2016 · validation 2017 H1 · test 2017 H2.</p></div>`;
    const meters = (daily.meters || []).slice(0, 3);
    const rows = daily.rows || [];
    const cols = [ACC(), G1(), G2()];
    const testIdx = rows.findIndex(r => r.date >= (state.cfg.splits.test || [])[0]);
    const valIdx = rows.findIndex(r => r.date >= (state.cfg.splits.validation || [])[0]);
    draw("c-d-daily", () => ({
      type: "line",
      data: { labels: rows.map(r => r.date), datasets: meters.map((mt, j) => ({ label: `${mt} (${daily.units[mt]})`, data: rows.map(r => r[`${mt}_total`]), borderColor: cols[j], pointRadius: 0, borderWidth: 1.2, spanGaps: false, yAxisID: j ? "y" + j : "y" })) },
      options: baseOpts("", meters[0] ? `${meters[0]} per day (${daily.units[meters[0]]})` : "", {
        scales: Object.assign({ x: { grid: { display: false }, ticks: { color: css("--muted"), autoSkip: false, maxRotation: 0,
            callback(v, i) { const d = rows[i] && rows[i].date; return d && d.endsWith("-01") && ["01", "04", "07", "10"].includes(d.slice(5, 7)) ? d.slice(0, 7) : ""; } } },
          y: { title: { display: true, text: meters[0] ? `${meters[0]} per day (${daily.units[meters[0]]})` : "", color: css("--ink") }, grid: { color: css("--line") }, ticks: { color: css("--muted") } } },
          ...meters.slice(1).map((mt, j) => ({ ["y" + (j + 1)]: { display: false } }))),
      }),
      plugins: [markers([{ index: valIdx, label: "validation", color: css("--muted") }, { index: testIdx, label: "test", color: css("--muted") }])],
    }));
  }

  // ---------------------------------------------------------------- feature engineering, live
  function segmented(id, values, current, onPick, fmt) {
    const el = $(id);
    el.querySelectorAll("button").forEach(b => b.remove());
    values.forEach(v => {
      const b = document.createElement("button");
      b.type = "button"; b.textContent = fmt(v); b.className = v === current ? "on" : "";
      b.addEventListener("click", () => { el.querySelectorAll("button").forEach(x => x.className = ""); b.className = "on"; onPick(v); });
      el.appendChild(b);
    });
  }
  async function runFeatures() {
    if (!state.bid) return;
    const b = state.list.find(x => x.building_id === state.bid) || {};
    if (!b.m2) { $("f-out").innerHTML = `<p class="na">${esc(state.bid)} has no electricity meter; Model 2 forecasts electricity only. Choose another building.</p>`; $("w-out").innerHTML = ""; return; }
    busy("f-out", "Building the feature row and scoring it…");
    try {
      const r = await api(`/api/demo/predict?${q({ building_id: state.bid, timestamp: `${state.date} ${String(state.hour).padStart(2, "0")}:00`, horizon: state.horizon })}`);
      renderFeatures(r);
      runWhatIf();
    } catch (e) { fail("f-out", e); $("w-out").innerHTML = ""; }
  }
  function renderFeatures(r) {
    const err = isNA(r.actual_kwh) ? null : r.prediction_kwh - r.actual_kwh;
    const stored = r.reconstructed ? "No verified stored match." : r.stored ? chip(r.matches_stored, `matches the pipeline's stored ${r.stored.split} prediction`, "differs from the stored prediction")
      : `<span class="small muted">No stored prediction for this hour (2016 is the training year, scored only for Model 3's cross-fitting).</span>`;
    const groups = {};
    r.features.forEach(f => (groups[f.group] = groups[f.group] || []).push(f));
    const maxImp = Math.max(...r.features.map(f => f.importance || 0), 1e-9);
    const rawCell = f => isNA(f.raw) ? NA : typeof f.raw === "string" ? esc(f.raw) : `${dec(f.raw, Math.abs(f.raw) >= 100 ? 1 : 3)} ${esc(f.unit || "")}`;
    const rows = Object.entries(groups).flatMap(([g, fs]) => [
      { cells: [`<b>${esc(g)}</b>`, "", "", "", "", ""], _cls: "grp" },
      ...fs.map(f => R([`<code>${esc(f.name)}</code>`, esc(f.source), rawCell(f), esc(f.how), dec(f.input, 4),
        isNA(f.importance) ? "–" : `<span class="bar" style="width:${Math.max(2, 100 * f.importance / maxImp)}%"></span>`]))]);
    const top = r.contributions.features.slice(0, 10);
    $("f-out").innerHTML = `
      ${illustrativeNotice(r)}
      <div class="grid g4 stats">
        <div class="card stat"><div class="v acc">${kwh(r.prediction_kwh)}</div><div class="k">${r.reconstructed ? "Illustrative forecast" : "XGBoost forecast"} for ${esc(r.timestamp)}</div></div>
        <div class="card stat"><div class="v">${kwh(r.actual_kwh)}</div><div class="k">${r.reconstructed ? "synthetic reference" : "actual"}${isNA(err) ? "" : ` · error ${err >= 0 ? "+" : "−"}${dec(Math.abs(err), 1)} kWh`}</div></div>
        <div class="card stat"><div class="v base">${kwh(r.persistence_kwh)}</div><div class="k">persistence (value ${r.horizon} h earlier)</div></div>
        <div class="card stat"><div class="v base">${kwh(r.seasonal_naive_kwh)}</div><div class="k">seasonal naive (same hour last week)</div></div>
      </div>
      <p class="reading">Forecast made at <b>${esc(r.issued_at)}</b> (T−${r.horizon} h) for <b>${esc(r.timestamp)}</b>, ${esc(r.split)}. ${stored}</p>
      <div class="grid g2">
        <div class="card"><h4>What the model can see</h4>${canvas("c-f-timeline", "tall")}
          <p class="small muted">Every input comes from readings before the dashed "forecast made" line. Dots mark the lag readings; the shaded band is the 24-hour window.</p></div>
        <div class="card"><h4>Why this forecast (contributions, kWh)</h4>${canvas("c-f-contrib", "tall")}
          <p class="small muted">Starts from the model's average of ${kwh(r.contributions.base_kwh)} for this building's scale; each bar is how far one feature moved this forecast (SHAP values from XGBoost).</p></div>
      </div>
      <h3>The feature row (${r.features.length} inputs)</h3>
      <div class="card">${table(["Feature", "Uses data from", "Value", "Transformation", "Model input", "Global importance"], rows, { num: [4], cls: "feat" })}
        <p class="small muted">Scale = mean electricity over the 168 hours before the forecast is made. Lags and rolling statistics are divided by it, so one model serves buildings of every size; the output is multiplied back to kWh.</p></div>`;
    const c = r.context, n = c.timestamps.length;
    const lagIdx = new Set(c.lags.map(k => c.target_index - k));
    const winLo = c.issued_index - 23, winHi = c.issued_index;
    draw("c-f-timeline", () => ({
      type: "line",
      data: { labels: c.timestamps.map(t => t.slice(5)), datasets: [
        { label: "actual electricity", data: c.actual, borderColor: css("--muted"), borderWidth: 1.3, pointRadius: 0, spanGaps: false, order: 3 },
        { label: "24 h window", data: c.actual.map((v, i) => i >= winLo && i <= winHi ? v : null), borderColor: "transparent", backgroundColor: css("--accent-soft"), fill: "origin", pointRadius: 0, order: 4 },
        { label: "lag inputs", data: c.actual.map((v, i) => lagIdx.has(i) ? v : null), showLine: false, pointRadius: 6, pointBackgroundColor: ACC(), borderColor: ACC(), order: 1 },
        { label: "forecast", data: c.actual.map((_, i) => i === c.target_index ? r.prediction_kwh : null), showLine: false, pointRadius: 9, pointStyle: "rectRot", pointBackgroundColor: ACC(), borderColor: ACC(), order: 0 },
      ] },
      options: baseOpts("hour (site local time)", "kWh per hour"),
      plugins: [markers([{ index: c.issued_index, label: "forecast made", color: ACC(), align: "right" }, { index: c.target_index, label: "target", color: css("--ink"), dash: [2, 3], row: 1 }])],
    }));
    draw("c-f-contrib", () => ({
      type: "bar",
      data: { labels: top.map(t => t.name), datasets: [{ label: "contribution (kWh)", data: top.map(t => +t.kwh.toFixed(2)), backgroundColor: top.map(t => t.kwh >= 0 ? ACC() : G1()), borderRadius: 3 }] },
      options: baseOpts("kWh added to (accent) or removed from (grey) the forecast", "", { indexAxis: "y", plugins: { legend: { display: false } } }),
    }));
  }

  // ---------------------------------------------------------------- what-if
  const runWhatIf = debounce(async () => {
    if (!state.bid) return;
    const t = +$("w-temp").value, load = +$("w-load").value;
    $("w-temp-v").textContent = `${t > 0 ? "+" : ""}${t} °C`;
    $("w-load-v").textContent = `${Math.round(load * 100)}%`;
    const body = { building_id: state.bid, timestamp: `${state.date} ${String(state.hour).padStart(2, "0")}:00`, horizon: state.horizon,
      temp_offset_c: t, recent_load_factor: load, hour: $("w-hour").value === "" ? null : +$("w-hour").value, day_of_week: $("w-dow").value === "" ? null : +$("w-dow").value };
    try {
      const r = await api("/api/demo/whatif", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const d = r.whatif_kwh - r.original_kwh, rel = r.original_kwh > 0 ? d / r.original_kwh : null;
      $("w-out").innerHTML = `
        ${illustrativeNotice(r)}
        <div class="grid g2 stats" style="margin-top:14px">
          <div class="stat"><div class="v base">${kwh(r.original_kwh)}</div><div class="k">${r.reconstructed ? "illustrative reference" : "forecast with the real inputs"}</div></div>
          <div class="stat"><div class="v acc">${kwh(r.whatif_kwh)}</div><div class="k">what-if forecast · ${isNA(rel) ? NA : `${d >= 0 ? "+" : "−"}${dec(Math.abs(d), 1)} kWh (${d >= 0 ? "+" : "−"}${(Math.abs(rel) * 100).toFixed(1)}%)`}</div></div>
        </div>
        <p class="small muted">${r.changed_inputs.length ? `Changed inputs: ${r.changed_inputs.map(c => `<code>${esc(c.name)}</code>`).join(" ")}.` : "No inputs changed."}
          Month, season and the 168-hour scale stay as they are.</p>`;
      const tc = r.temperature_curve, ix = tc.prediction_kwh.length >> 1;
      draw("c-w-curve", () => ({
        type: "line",
        data: { labels: tc.air_temperature_c.map(v => isNA(v) ? "" : v.toFixed(0)), datasets: [
          { label: r.reconstructed ? "Illustrative forecast" : "XGBoost forecast", data: tc.prediction_kwh, borderColor: ACC(), backgroundColor: ACC(), pointRadius: tc.prediction_kwh.map((_, i) => i === ix ? 7 : 0), borderWidth: 2 }] },
        options: (() => { const o = baseOpts("outdoor air temperature at the target hour (°C)", "forecast (kWh per hour)", { plugins: { legend: { display: false } } }); o.scales.y.beginAtZero = true; return o; })(),
      }));
    } catch (e) { fail("w-out", e); }
  });

  // ---------------------------------------------------------------- forecast explorer
  async function runForecast() {
    if (!state.bid) return;
    const b = state.list.find(x => x.building_id === state.bid) || {};
    if (!b.m2) { $("p-out").innerHTML = `<p class="na">No electricity meter, so no Model 2 forecasts for this building.</p>`; return; }
    busy("p-out");
    try {
      const r = await api(`/api/building/${encodeURIComponent(state.bid)}/prediction?${q({ horizon: state.fh || 1, start: $("p-start").value, days: $("p-days").value })}`);
      const rows = r.rows || [];
      const methods = [["xgboost", "XGBoost (M2)", ACC()], ["persistence", "Persistence", G1()], ["seasonal_naive", "Seasonal naive", G2()]];
      const m = k => { const e = rows.filter(x => !isNA(x[k]) && !isNA(x.actual)).map(x => x[k] - x.actual);
        return e.length ? { mae: e.reduce((s, v) => s + Math.abs(v), 0) / e.length, rmse: Math.sqrt(e.reduce((s, v) => s + v * v, 0) / e.length), n: e.length } : null; };
      const tm = r.test_metrics || {};
      $("p-out").innerHTML = rows.length ? `
        <div class="grid g2">
          <div class="card">${canvas("c-p", "tall")}</div>
          <div class="card"><h4>Error in this window</h4>${table(["Method", "MAE (kWh)", "RMSE (kWh)", "Hours"], methods.map(([k, l]) => { const s = m(k); return R([esc(l), s ? dec(s.mae, 2) : NA, s ? dec(s.rmse, 2) : NA, s ? int(s.n) : NA], k === "xgboost" ? "me" : ""); }), { num: [1, 2, 3] })}
            <h4>Whole test half-year, this building</h4>${table(["Method", "MAE (kWh)", "CV(RMSE)"], methods.map(([k, l]) => R([esc(l), dec(tm[`${k}_mae`], 2), dec(tm[`${k}_cvrmse`], 3)], k === "xgboost" ? "me" : "")), { num: [1, 2] })}
            <p class="small muted">Training (2016) hours are not shown: the model was fitted on them.</p></div>
        </div>` : `<p class="na">No stored forecasts in this window (choose dates in 2017).</p>`;
      if (rows.length) draw("c-p", () => ({
        type: "line",
        data: { labels: rows.map(x => x.timestamp.slice(5)), datasets: [
          { label: "actual", data: rows.map(x => x.actual), borderColor: css("--ink"), borderWidth: 1.6, pointRadius: 0 },
          ...methods.map(([k, l, col]) => ({ label: l, data: rows.map(x => x[k]), borderColor: col, borderWidth: k === "xgboost" ? 2 : 1.2, borderDash: k === "xgboost" ? [] : [4, 3], pointRadius: 0 }))] },
        options: baseOpts("hour (site local time)", "electricity (kWh per hour)"),
      }));
    } catch (e) { fail("p-out", e); }
  }

  // ---------------------------------------------------------------- anomaly
  function anomalyLabels() {
    $("a-score-v").textContent = (+$("a-score").value).toFixed(2);
    $("a-z-v").textContent = (+$("a-z").value).toFixed(1);
    $("a-gap-v").textContent = `${$("a-gap").value} h`;
  }
  const runAnomaly = debounce(async (newBuilding) => {
    if (!state.bid) return;
    const b = state.list.find(x => x.building_id === state.bid) || {};
    if (!b.m3) { $("a-sum").innerHTML = ""; $("a-out").innerHTML = `<p class="na">No Model 3 detector for this building (it needs an electricity meter with enough 2016 data).</p>`; return; }
    anomalyLabels();
    if (newBuilding) $("a-start").value = "";
    busy("a-out");
    try {
      const r = await api(`/api/demo/anomaly?${q({ building_id: state.bid, split: $("a-split").value, start: $("a-start").value, days: $("a-days").value,
        score_threshold: $("a-score").value, z_threshold: $("a-z").value, gap_hours: $("a-gap").value })}`);
      $("a-start").value = r.window.start;
      const y = r.yours, p = r.published;
      const sev = o => ["high", "medium", "low"].map(k => `${k} ${int(o[k] || 0)}`).join(" · ");
      $("a-sum").innerHTML = `${illustrativeNotice(r)}<h4 style="margin-top:0">${r.split === "test" ? "Test half-year (2017 H2)" : "Validation half-year (2017 H1)"} · ${int(r.hours_scored)} hours scored</h4>
        ${table(["", r.reconstructed ? "Illustrative counts" : "Your thresholds", r.reconstructed ? "Synthetic reference" : "Published"], [
          R(["Flagged hours", `<b>${int(y.flagged_hours)}</b> (${pct(y.flag_rate)})`, `${int(p.flagged_hours)} (${pct(p.flag_rate)})`]),
          R(["  by the forest / by z-score", `${int(y.flagged_by_forest)} / ${int(y.flagged_by_zscore)}`, "–"]),
          R(["Episodes", `<b>${int(y.episodes)}</b>`, int(p.episodes)]), R(["Episodes by severity", sev(y.by_severity), sev(p.by_severity)]),
          R(["Baselines (fixed)", `time-of-week MAD ${int(r.baselines.time_of_week_mad)} · raw z-score ${int(r.baselines.raw_zscore)} flagged hours`, ""]),
        ])}
        <p>${r.reconstructed ? pill("Open", "not verified") : r.reproduces_published === true ? pill("Done", "defaults reproduce the published results") : r.reproduces_published === false ? pill("Fail", "defaults differ from published") : pill("Open", "custom thresholds")}</p>`;
      const rows = r.window.rows;
      const sevCol = { high: css("--bad"), medium: css("--warn"), low: css("--warn") };
      $("a-out").innerHTML = `
        ${illustrativeNotice(r)}
        <div class="grid g2" style="margin-top:18px">
          <div class="card"><h4>Actual vs Model 2 forecast, flagged hours marked</h4>${canvas("c-a", "tall")}</div>
          <div class="card"><h4>Isolation Forest score and your threshold</h4>${canvas("c-a-score", "tall")}
            <p class="small muted">Hours above the line are flagged by the forest; |z| above the z threshold are flagged too. Typical score ${dec(r.score_range.p50, 3)}, 99th percentile ${dec(r.score_range.p99, 3)}.</p></div>
        </div>
        <h3>Strongest episodes with your thresholds</h3>
        <div class="card">${r.episodes.length ? table(["Start", "End", "Hours", "Type", "Severity", "Excess energy"], r.episodes.map(e => R([esc(e.start), esc(e.end), int(e.hours), esc(e.type.replace(/_/g, " ")),
          pill(e.severity === "high" ? "Fail" : "Open", e.severity), isNA(e.excess_kwh) ? NA : `${e.excess_kwh >= 0 ? "+" : "−"}${int(Math.round(Math.abs(e.excess_kwh)))} kWh`])), { num: [2, 5] }) : "<p>No episodes with these thresholds.</p>"}</div>`;
      draw("c-a", () => ({
        type: "line",
        data: { labels: rows.map(x => x.t.slice(5)), datasets: [
          { label: "actual", data: rows.map(x => x.actual), borderColor: css("--ink"), borderWidth: 1.4, pointRadius: 0 },
          { label: "Model 2 forecast", data: rows.map(x => x.forecast), borderColor: ACC(), borderWidth: 1.4, pointRadius: 0 },
          { label: "flagged (colour = severity)", data: rows.map(x => x.flag ? x.actual : null), showLine: false, pointRadius: 4, pointBackgroundColor: rows.map(x => sevCol[x.severity] || css("--warn")), borderColor: "transparent" }] },
        options: baseOpts("hour (site local time)", "electricity (kWh per hour)"),
      }));
      const thr = +$("a-score").value;
      draw("c-a-score", () => ({
        type: "line",
        data: { labels: rows.map(x => x.t.slice(5)), datasets: [
          { label: "anomaly score", data: rows.map(x => x.score), borderColor: ACC(), borderWidth: 1.2, pointRadius: 0 },
          { label: "your threshold", data: rows.map(() => thr), borderColor: css("--bad"), borderDash: [6, 4], borderWidth: 1.5, pointRadius: 0 }] },
        options: baseOpts("hour (site local time)", "Isolation Forest score (higher = more unusual)"),
      }));
    } catch (e) { $("a-sum").innerHTML = ""; fail("a-out", e); }
  }, 300);

  // ---------------------------------------------------------------- efficiency
  let effCache = {};
  function setupEfficiency() {
    const effs = (state.detail && state.detail.efficiency) || [];
    if (!effs.length) { $("e-meter").innerHTML = ""; $("e-out").innerHTML = `<p class="na">This building was not assessed by Model 1 (no meter with enough 2016 coverage or a large enough peer group).</p>`; return; }
    $("e-meter").innerHTML = effs.map(e => `<option>${esc(e.meter_type)}</option>`).join("");
    runEfficiency();
  }
  async function runEfficiency() {
    const meter = $("e-meter").value;
    let lo = +$("e-lo").value, hi = +$("e-hi").value;
    $("e-lo-v").textContent = lo; $("e-hi-v").textContent = hi;
    if (!meter) return;
    try {
      const all = effCache[meter] || (effCache[meter] = await api(`/api/efficiency?meter=${encodeURIComponent(meter)}`));
      const me = (state.detail.efficiency || []).find(e => e.meter_type === meter);
      const peers = all.rows.filter(r => r.peer_group === me.peer_group);
      const band = p => p < lo ? "inefficient" : p < hi ? "typical" : "efficient";
      const keepUncertain = r => r.confidence_level === "low" ? "uncertain" : band(r.efficiency_percentile);
      const count = (rows, f) => rows.reduce((o, r) => (o[f(r)] = (o[f(r)] || 0) + 1, o), {});
      const yours = count(all.rows, keepUncertain), pub = count(all.rows, r => r.efficiency_band);
      const B = ["inefficient", "typical", "efficient", "uncertain"];
      const colB = { inefficient: css("--bad"), typical: G1(), efficient: css("--ok"), uncertain: css("--warn") };
      const unit = all.unit ? `${all.unit} per m² per year` : "per m² per year";
      $("e-out").innerHTML = `
        <div class="grid g4 stats">
          <div class="card stat"><div class="v acc">${dec(me.efficiency_percentile, 0)}</div><div class="k">efficiency percentile among ${int(me.peer_n)} peers (100 = most efficient)</div></div>
          <div class="card stat"><div class="v">${esc(keepUncertain(me))}</div><div class="k">band with your cut-offs · published: ${esc(me.efficiency_band)}</div></div>
          <div class="card stat"><div class="v">${dec(me.intensity_per_sqm_yr, 1)}</div><div class="k">${esc(unit)} · peer median ${dec(me.peer_median_intensity, 1)}</div></div>
          <div class="card stat"><div class="v">${isNA(me.percentile_ci_low) ? NA : `${dec(me.percentile_ci_low, 0)}–${dec(me.percentile_ci_high, 0)}`}</div><div class="k">90% bootstrap range of the percentile · 2017 percentile ${dec(me.efficiency_percentile_2017, 0)}</div></div>
        </div>
        <div class="grid g2">
          <div class="card"><h4>Peer group: ${esc(me.peer_group)} (${esc(meter)})</h4>${canvas("c-e", "tall")}
            <p class="small muted">Each dot is a building in the same peer group, placed by its 2016 intensity. The large dot is ${esc(state.bid)}.</p></div>
          <div class="card"><h4>All ${int(all.rows.length)} assessed ${esc(meter)} buildings</h4>
            ${table(["Band", "Your cut-offs", "Published"], B.map(k => R([esc(k), int(yours[k] || 0), int(pub[k] || 0)])), { num: [1, 2] })}
            <p class="small muted">"Uncertain" (bootstrap confidence low) is kept from the published run; the confidence itself was computed for the default cut-offs (${state.cfg.efficiency_bands.map(v => v.toFixed(1)).join(" / ")}).</p></div>
        </div>`;
      const pts = peers.map((r, i) => ({ x: r.intensity_per_sqm_yr, y: ((i * 37) % 100) / 100, b: keepUncertain(r), me: r.building_id === state.bid }));
      draw("c-e", () => ({
        type: "scatter",
        data: { datasets: [...B.map(k => ({ label: k, data: pts.filter(p => p.b === k && !p.me), backgroundColor: colB[k], pointRadius: 4 })),
          { label: state.bid, data: pts.filter(p => p.me), backgroundColor: ACC(), borderColor: css("--ink"), borderWidth: 2, pointRadius: 11, pointStyle: "rectRot" }] },
        options: baseOpts(`2016 intensity (${unit})`, "", { scales: { x: { type: "logarithmic", title: { display: true, text: `2016 intensity (${unit}), log scale`, color: css("--ink") }, grid: { color: css("--line") },
          ticks: { color: css("--muted"), autoSkip: false, maxRotation: 0, callback: v => { const m = v / 10 ** Math.floor(Math.log10(v) + 1e-9); return [1, 2, 5].some(k => Math.abs(m - k) < 1e-6) ? v.toLocaleString("en-US") : ""; } } }, y: { display: false, min: -0.1, max: 1.1 } } }),
      }));
    } catch (e) { fail("e-out", e); }
  }

  // ---------------------------------------------------------------- performance (Model 4)
  let perfData = null;
  async function setupPerformance(meter) {
    const b = state.list.find(x => x.building_id === state.bid) || {};
    if (!b.m4) { $("m-meter").innerHTML = ""; $("m-out").innerHTML = `<p class="na">No Model 4 change-point card for this building (needs 180+ days of 2016 data on a meter).</p>`; return; }
    busy("m-out");
    try {
      perfData = await api(`/api/demo/changepoint?${q({ building_id: state.bid, meter: meter || ((state.detail.performance || [])[0] || {}).meter_type || "electricity" })}`);
      $("m-meter").innerHTML = perfData.available_meters.map(m => `<option ${m === perfData.meter ? "selected" : ""}>${esc(m)}</option>`).join("");
      const ts = perfData.days.map(d => d.t).filter(v => !isNA(v));
      const s = $("m-t");
      s.min = Math.floor(Math.min(...ts)); s.max = Math.ceil(Math.max(...ts)); s.value = Math.round(ts.reduce((a, v) => a + v, 0) / ts.length);
      renderPerformance();
    } catch (e) { fail("m-out", e); }
  }
  const updatePerf = debounce(async () => {
    if (!perfData) return;
    try {
      const r = await api(`/api/demo/changepoint?${q({ building_id: state.bid, meter: perfData.meter, temp_c: $("m-t").value })}`);
      if (r.reconstructed !== perfData.reconstructed) {
        perfData = r;
        renderPerformance(false);
      } else {
        perfData.at_temperature = r.at_temperature;
        renderBreakdown();
      }
    } catch (e) { fail("m-break", e); }
  }, 150);
  function renderBreakdown() {
    const a = perfData.at_temperature, u = perfData.unit;
    $("m-t-v").textContent = `${(+$("m-t").value).toFixed(1)} °C`;
    if (!a) return;
    $("m-break").innerHTML = table(["Day type", "Baseload", "Heating", "Cooling", "Total per day"], ["weekday", "weekend"].map(k =>
      R([k, dec(a[k].base, 0), dec(a[k].heating, 0), dec(a[k].cooling, 0), `<b>${dec(a[k].total, 0)}</b> ${esc(u)}`], k === "weekday" ? "me" : "")), { num: [1, 2, 3, 4] });
    if (live["c-m"]) live["c-m"].update("none");
  }
  function renderPerformance(refresh = true) {
    const p = perfData, c = p.card, u = p.unit;
    const form = { "1P": "1P: flat, no weather dependence", "3PH": "3PH: heating only", "3PC": "3PC: cooling only", "5P": "5P: heating and cooling" }[c.model_form] || c.model_form;
    $("m-out").innerHTML = `
      ${illustrativeNotice(p)}
      <div class="grid g2">
        <div class="card">${canvas("c-m", "tall")}</div>
        <div class="card"><h4>Model card · ${esc(p.meter)} (${esc(u)} per day)</h4>
          ${table(["", ""], [R(["Model form", esc(form)]), R(["Heating below", isNA(c.heating_balance_c) ? "–" : `${dec(c.heating_balance_c, 0)} °C (+${dec(c.heating_slope_per_c_day, 1)} ${esc(u)} per °C·day)`]),
            R(["Cooling above", isNA(c.cooling_balance_c) ? "–" : `${dec(c.cooling_balance_c, 0)} °C (+${dec(c.cooling_slope_per_c_day, 1)} ${esc(u)} per °C·day)`]),
            R(["Baseload", `${dec(c.baseload_daily, 0)} ${esc(u)} per weekday · weekend ${c.weekend_offset_daily >= 0 ? "+" : "−"}${dec(Math.abs(c.weekend_offset_daily), 0)}`]),
            R(["Test CV(RMSE)", `${dec(c.test_cvrmse, 3)} vs ${dec(c.test_baseline_cvrmse, 3)} for the flat 1P baseline`]),
            R(["Reliable (validation CV(RMSE) ≤ 0.30)", p.reliable === true ? pill("Done", "yes") : p.reliable === false ? pill("Open", "no: weather findings not used") : NA]),
            R(["Check", p.check ? chip(p.check.matches, "test CV(RMSE) recomputed from the stored parameters matches", "recomputed CV(RMSE) differs") : NA])])}
          <h4>Forecast at the chosen temperature</h4><div id="m-break"></div></div>
      </div>`;
    const pts = sp => p.days.filter(d => d.split === sp && !isNA(d.y)).map(d => ({ x: d.t, y: d.y }));
    draw("c-m", () => ({
      type: "scatter",
      data: { datasets: [
        { label: "2016 days (fitted)", data: pts("train"), backgroundColor: G2(), pointRadius: 2.5 },
        { label: "2017 days (not used for fitting)", data: [...pts("validation"), ...pts("test")], backgroundColor: G1(), pointRadius: 2.5 },
        { label: "model, weekday", type: "line", data: p.curve.t.map((t, i) => ({ x: t, y: p.curve.weekday[i] })), borderColor: ACC(), borderWidth: 2.5, pointRadius: 0 },
        { label: "model, weekend", type: "line", data: p.curve.t.map((t, i) => ({ x: t, y: p.curve.weekend[i] })), borderColor: ACC(), borderDash: [6, 4], borderWidth: 2, pointRadius: 0 }] },
      options: baseOpts("daily mean outdoor temperature (°C)", `${p.meter} per day (${u})`, { scales: {
        x: { type: "linear", title: { display: true, text: "daily mean outdoor temperature (°C)", color: css("--ink") }, grid: { color: css("--line") }, ticks: { color: css("--muted") } },
        y: { title: { display: true, text: `${p.meter} per day (${u})`, color: css("--ink") }, grid: { color: css("--line") }, ticks: { color: css("--muted") } } } }),
      plugins: [{ id: "tline", afterDatasetsDraw(chart) {
        const T = +$("m-t").value, { ctx, chartArea: a, scales: { x } } = chart, px = x.getPixelForValue(T);
        ctx.save(); ctx.strokeStyle = css("--ink"); ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke(); ctx.restore();
      } }],
    }));
    if (refresh) updatePerf(); else renderBreakdown();
  }

  // ---------------------------------------------------------------- recommendations
  function renderRecs() {
    const recs = (state.detail && state.detail.recommendations) || [];
    if (!state.detail) return;
    $("r-out").innerHTML = recs.length ? `<div class="grid g2">${recs.map(r => `
      <div class="card rec"><div class="rec-head"><span class="rank">${int(r.rank)}</span><h4>${esc(r.action)}</h4>${pill(r.severity === "high" ? "Fail" : r.severity === "medium" ? "Open" : "Done", r.severity)}</div>
        <p>${esc(r.reason || r.description || "")}</p>
        <ul class="lim">${(r.evidence || []).map(e => `<li>${esc(e)}</li>`).join("")}</ul>
        <div class="chips">${(r.models || []).map(m => `<span class="chip">${esc(m)}</span>`).join("")}</div>
        <p class="small muted">Priority ${dec(r.priority_score, 2)} = 0.6 × catalogue priority ${dec(r.catalog_priority, 2)} + 0.4 × evidence strength ${dec(r.evidence_strength, 2)}${r.requires_capability_check ? " · needs a check that the building has this capability" : ""}</p></div>`).join("")}</div>
      <p class="small muted">Priority scores combine catalogue assumptions with the strength of the model evidence; they are not measured energy savings${(recs[0] || {}).score_basis ? ` (score basis: ${esc(recs[0].score_basis)})` : ""}.</p>`
      : `<p class="muted">No recommendation for this building: no model produced evidence that matches an action in the catalogue.</p>`;
  }

  // ---------------------------------------------------------------- init
  async function init() {
    try {
      const [cfg, list] = await Promise.all([api("/api/demo/config"), api("/api/demo/buildings")]);
      state.cfg = cfg; state.list = list.buildings;
    } catch (e) { fail("d-summary", e); return; }
    const c = state.cfg;
    // defaults from config: first test day, split boundaries, thresholds, bands
    const testStart = c.splits.test[0];
    state.date = /^\d{4}-\d{2}-\d{2}$/.test(new URLSearchParams(location.search).get("date") || "") ? new URLSearchParams(location.search).get("date") : testStart;
    Object.assign($("f-date"), { min: c.first_hour.slice(0, 10), max: c.last_hour.slice(0, 10), value: state.date });
    $("f-hour").value = state.hour;
    segmented("f-h", c.horizons, state.horizon, v => { state.horizon = v; runFeatures(); }, v => `t+${v} h`);
    state.fh = c.horizons[0];
    segmented("p-h", c.horizons, state.fh, v => { state.fh = v; runForecast(); }, v => `t+${v} h`);
    Object.assign($("p-start"), { min: c.splits.validation[0], max: c.last_hour.slice(0, 10), value: testStart });
    const resetAnomaly = () => { $("a-score").value = c.anomaly.score_threshold; $("a-z").value = c.anomaly.z_threshold; $("a-gap").value = c.anomaly.gap_hours; };
    const resetBands = () => { $("e-lo").value = Math.round(c.efficiency_bands[0]); $("e-hi").value = Math.round(c.efficiency_bands[1]); };
    resetAnomaly(); resetBands();

    fillSelectors();
    $("d-site").addEventListener("change", () => { fillSelectors(); const first = $("d-bid").value; if (first && first !== state.bid) selectBuilding(first); });
    $("d-usage").addEventListener("change", () => { fillSelectors(); const first = $("d-bid").value; if (first && first !== state.bid) selectBuilding(first); });
    $("d-bid").addEventListener("change", e => selectBuilding(e.target.value));
    $("d-example").addEventListener("click", () => { const ex = examples(); if (ex.length) { $("d-site").value = ""; $("d-usage").value = ""; selectBuilding(ex[Math.floor(Math.random() * ex.length)].building_id); } });
    $("f-date").addEventListener("change", e => { state.date = e.target.value; runFeatures(); });
    $("f-hour").addEventListener("change", e => { state.hour = +e.target.value; runFeatures(); });
    ["w-temp", "w-load"].forEach(id => $(id).addEventListener("input", runWhatIf));
    ["w-hour", "w-dow"].forEach(id => $(id).addEventListener("change", runWhatIf));
    $("w-reset").addEventListener("click", () => { $("w-temp").value = 0; $("w-load").value = 1; $("w-hour").value = ""; $("w-dow").value = ""; runWhatIf(); });
    ["p-start", "p-days"].forEach(id => $(id).addEventListener("change", runForecast));
    ["a-score", "a-z", "a-gap"].forEach(id => $(id).addEventListener("input", () => { anomalyLabels(); runAnomaly(false); }));
    ["a-split", "a-days"].forEach(id => $(id).addEventListener("change", () => { if (id === "a-split") $("a-start").value = ""; runAnomaly(false); }));
    $("a-start").addEventListener("change", () => runAnomaly(false));
    $("a-reset").addEventListener("click", () => { resetAnomaly(); runAnomaly(false); });
    $("e-meter").addEventListener("change", runEfficiency);
    ["e-lo", "e-hi"].forEach(id => $(id).addEventListener("input", runEfficiency));
    $("e-reset").addEventListener("click", () => { resetBands(); runEfficiency(); });
    $("m-meter").addEventListener("change", e => setupPerformance(e.target.value));
    $("m-t").addEventListener("input", () => { $("m-t-v").textContent = `${(+$("m-t").value).toFixed(1)} °C`; if (live["c-m"]) live["c-m"].update("none"); updatePerf(); });

    $("d-unlock").addEventListener("click", () => {
      demoApiKey = $("d-key").value;
      $("d-key").value = "";
      $("d-key-status").textContent = demoApiKey ? "Key supplied; checking protected demo requests." : "Enter an API key to unlock demos.";
      perfData = null;
      if (state.bid) { runFeatures(); runAnomaly(false); setupPerformance(); }
    });
    const wanted = new URLSearchParams(location.search).get("building");
    const pick = state.list.find(b => b.building_id === wanted) || examples().sort((a, b) => a.building_id.localeCompare(b.building_id))[0] || state.list[0];
    selectBuilding(pick.building_id);
  }

  return { sections: SECTIONS, html, init, redraw };
})();
window.DEMO = DEMO;
