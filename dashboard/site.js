/* Green Building Assistant - Building view + one tab per model (M1-M4) + data footer.
   All numbers come from the API (src/green_building/api/site.py and app.py); nothing is hardcoded. */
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
const year = v => isNum(v) ? String(Math.round(Number(v))) : "—";       // no thousands separator
function ordinal(v) {
  if (!isNum(v)) return "—";
  const n = Math.round(Number(v)), m100 = n % 100, m10 = n % 10;
  const suf = (m100 >= 11 && m100 <= 13) ? "th" : m10 === 1 ? "st" : m10 === 2 ? "nd" : m10 === 3 ? "rd" : "th";
  return `${n}${suf}`;
}
const plural = (n, one, many = one + "s") => `${nf(n, 0)} ${Number(n) === 1 ? one : many}`;
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
async function api(p, opts) {
  let r;
  try { r = await fetch(p, opts); } catch (e) { throw new Error("The API could not be reached"); }
  let body = null;
  try { body = await r.json(); } catch (e) { /* non-JSON */ }
  if (!r.ok) {
    const d = body && body.detail;
    const msg = Array.isArray(d) ? d.map(x => x.msg || JSON.stringify(x)).join("; ") : (d || r.statusText || `HTTP ${r.status}`);
    const err = new Error(msg); err.status = r.status; throw err;
  }
  return body;
}

const METERS = ["electricity", "chilledwater", "steam", "hotwater", "gas", "water", "irrigation", "solar"];
const METER_COLOR = Object.fromEntries(METERS.map((m, i) => [m, `--s${i + 1}`]));   // fixed slot per meter, never by rank
const BAND_LABEL = { efficient: "efficient", typical: "typical", inefficient: "inefficient", uncertain: "uncertain", check_data: "check data" };
const SEV_ICON = { high: "▲", medium: "◆", low: "●" };
const pill = (t, cls = "") => `<span class="pill ${esc(cls)}">${esc(t)}</span>`;
const bandPill = b => pill(BAND_LABEL[b] || b || "not assessed", b || "");
const sevPill = s => `<span class="pill ${esc(s)}"><span class="ico" aria-hidden="true">${SEV_ICON[s] || ""}</span>${esc(s)}</span>`;
const unitPerM2 = u => u === "kWh" ? "kWh/m²/yr" : "native units/m²/yr";

// ------------------------------------------------------------------ state + routing
const TABS = [["building", "Building"], ["m1", "Efficiency"], ["m2", "Prediction"], ["m3", "Anomalies"], ["m4", "Performance"]];
const state = { view: "building", building: null, meter: "electricity", horizon: 1, days: 14, start: null, cache: {} };
function readHash() {   // #<view>[/<building>[/<meter>]] on every view: the model tabs share the Building page's choice
  const [v, b, m] = location.hash.replace(/^#/, "").split("/").map(decodeURIComponent);
  state.view = TABS.some(([k]) => k === v) ? v : "building";
  if (b) state.building = b;
  if (m && METERS.includes(m)) state.meter = m;
}
function writeHash() {
  const h = state.building ? `#${state.view}/${encodeURIComponent(state.building)}/${state.meter}` : `#${state.view}`;
  if (location.hash !== h) history.replaceState(null, "", h);
}
document.getElementById("tabs").innerHTML = TABS.map(([k, l]) => `<a href="#${k}" data-v="${k}">${l}</a>`).join("");
window.addEventListener("hashchange", () => { readHash(); show(); });
const charts = {};
function chart(id, cfg) {
  if (charts[id]) charts[id].destroy();
  const el = document.getElementById(id);
  if (!el) return null;
  charts[id] = new Chart(el, cfg);
  return charts[id];
}
function show() {
  document.querySelectorAll("#tabs a").forEach(a => a.classList.toggle("on", a.dataset.v === state.view));
  document.querySelectorAll(".view").forEach(s => s.classList.toggle("on", s.id === `v-${state.view}`));
  const el = document.getElementById(`v-${state.view}`);
  const run = state.view === "building" ? viewBuilding(el) : viewModel(el, state.view);
  run.catch(err => fail(el, err));
  writeHash();
}
function fail(el, err) {
  console.warn(err);
  el.innerHTML = `<div class="card"><h2>Could not load this view</h2><p class="sub">${esc(err.message)}.</p></div>`;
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

// ------------------------------------------------------------------ shared lookups
const once = (k, f) => state.cache[k] || (state.cache[k] = f().catch(e => { delete state.cache[k]; throw e; }));
const modelTab = k => once(`model:${k}`, () => api(`/api/site/model/${k}`));
const buildingList = () => once("buildings", () => api("/api/buildings"));

// ================================================================== VIEW 1: BUILDING
async function viewBuilding(el) {
  if (!el.dataset.ready) {
    el.innerHTML = `<div id="b-portfolio"></div>
      <div class="picker" role="search">
        <input type="search" id="b-search" list="b-list" placeholder="Search a building, e.g. Panther_office_Hannah" aria-label="Building search" autocomplete="off">
        <datalist id="b-list"></datalist>
        <span class="muted small" id="b-search-msg"></span>
      </div>
      <div id="b-body"></div>`;
    el.dataset.ready = "1";
    const input = document.getElementById("b-search");
    const go = () => {
      const v = input.value.trim();
      if (!v) return;
      const known = state.cache.ids && state.cache.ids.has(v);
      document.getElementById("b-search-msg").textContent = known ? "" : "No building with that id.";
      if (known) openBuilding(v);
    };
    input.addEventListener("change", go);
    input.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
    buildingList().then(bl => {
      state.cache.ids = new Set(bl.map(b => b.building_id));
      document.getElementById("b-list").innerHTML = bl.map(b => `<option value="${esc(b.building_id)}">${esc(b.site_id)} · ${esc(b.usage ?? "")}</option>`).join("");
    }).catch(() => {});
  }
  const p = await renderPortfolio();
  if (!state.building) state.building = p.default_building;
  document.getElementById("b-search").value = state.building;
  await renderBuilding();
}

function openBuilding(id, meter) {
  state.building = id;
  if (meter) state.meter = meter;
  state.start = null;
  state.view = "building";
  writeHash(); show();
  document.getElementById("b-body").scrollIntoView({ behavior: "smooth", block: "start" });
}
window.gbaOpen = openBuilding;

async function renderPortfolio() {
  const key = `portfolio:${state.meter}`;
  const p = await once(key, () => api(`/api/site/portfolio?meter=${state.meter}`));
  const s = p.strip;
  const box = document.getElementById("b-portfolio");
  if (box.dataset.meter === state.meter) return p;
  box.dataset.meter = state.meter;
  const item = (id, val, meter) => `<li><button class="item" onclick="gbaOpen('${esc(id)}'${meter ? `,'${esc(meter)}'` : ""})"><span class="id">${esc(id)}</span><span class="val">${val}</span></button></li>`;
  const list = (title, sub, rows) => `<div class="card"><h3>${title}</h3><p class="sub small">${sub}</p><ol>${rows || `<li class="muted small">Nothing to list.</li>`}</ol></div>`;
  box.innerHTML = `
    <div class="strip">
      <div class="tile"><div class="k">Buildings</div><div class="v">${nf(s.buildings, 0)}</div><div class="d">${nf(s.sites, 0)} sites</div></div>
      <div class="tile"><div class="k">Meter series</div><div class="v">${nf(s.series, 0)}</div><div class="d">${nf(s.meters, 0)} meter types, never summed</div></div>
      <div class="tile"><div class="k">Assessed (${esc(state.meter)})</div><div class="v">${nf(s.assessed, 0)}</div><div class="d">Model 1 efficiency</div></div>
      <div class="tile"><div class="k">Anomaly episodes</div><div class="v">${isNum(s.test_episodes) ? nf(s.test_episodes, 0) : "—"}</div><div class="d">${esc(state.meter)}, 2017 H2 test</div></div>
      <div class="tile"><div class="k">Recommendations</div><div class="v">${nf(s.recommendations, 0)}</div><div class="d">${nf(s.high_severity, 0)} high · ${nf(s.buildings_with_recommendations, 0)} buildings</div></div>
      <div class="tile"><div class="k">Check data</div><div class="v">${nf(s.check_data, 0)}</div><div class="d">intensity &gt; 5× peer median</div></div>
    </div>
    <h2 style="margin:4px 0 8px">Where to look <span class="muted small">· ${esc(state.meter)} (pick a meter below)</span></h2>
    <div class="look">
      ${list("Least efficient", `${esc(state.meter)} intensity vs peer median (Model 1)`,
             p.least_efficient.map(r => item(r.building_id, `${nf(r.ratio, 1)}× peers`, state.meter)).join(""))}
      ${list("Suspected data errors", `All meters, &gt; 5× the peer median: check the meter before acting (${nf(p.check_data_total, 0)} in total)`,
             p.check_data.map(r => item(r.building_id, `${esc(r.meter_type)} ${nf(r.ratio, 1)}×`, r.meter_type)).join(""))}
      ${list("Most anomaly energy", p.anomaly_energy_available ? `${esc(state.meter)} ${state.meter === "solar" ? "generation" : "use"} above the Model 2 forecast in Model 3 episodes, 2017 H2${state.meter === "solar" ? " (indicative)" : ""}` : `No Model 3 detectors for ${esc(state.meter)}`,
             p.anomaly_energy.map(r => item(r.building_id, `${nf(r.excess, 0)} ${r.kwh_confirmed ? "kWh" : "units"} · ${plural(r.episodes, "episode")}`, state.meter)).join(""))}
      ${list("Top recommendations", "Highest priority, all meters (ranking scores are assumptions)",
             p.top_recommendations.map(r => item(r.building_id, `${esc(r.action)}`)).join(""))}
    </div>`;
  return p;
}

async function renderBuilding() {
  const body = document.getElementById("b-body");
  const id = state.building;
  let b;
  try { b = await once(`b:${id}`, () => api(`/api/site/building/${encodeURIComponent(id)}`)); }
  catch (e) { body.innerHTML = `<div class="card"><h2>${esc(id)}</h2><p class="sub">${esc(e.message)}.</p></div>`; return; }
  const meters = b.meters.map(m => m.meter);
  if (!meters.includes(state.meter)) {  // the building lacks the selected meter: switch, and keep the portfolio lists on the same meter
    state.meter = meters.includes("electricity") ? "electricity" : meters[0];
    renderPortfolio().catch(() => {});
  }
  writeHash();
  const md = b.metadata;
  const mi = b.meters.find(m => m.meter === state.meter) || {};
  body.innerHTML = `
    <div class="card" style="margin-bottom:12px">
      <h1>${esc(id)}</h1>
      <div class="meta"><span><b>${esc(md.usage ?? "Usage not recorded")}</b>${md.sub_usage && md.sub_usage !== md.usage ? ` · ${esc(md.sub_usage)}` : ""}</span>
        <span>Site <b>${esc(md.site_id)}</b> (${esc(md.timezone)}, times are site-local)</span>
        <span>Floor area <b>${nf(md.sqm, 0)} m²</b></span><span>Year built <b>${year(md.yearbuilt)}</b></span><span>Floors <b>${isNum(md.floors) ? nf(md.floors, 0) : "—"}</b></span></div>
      <div style="margin-top:12px"><div class="muted small" style="margin-bottom:4px">Meter</div>
        <div class="chips" role="group" aria-label="Meter">${b.meters.map(m => `<button class="chip" aria-pressed="${m.meter === state.meter}" data-meter="${esc(m.meter)}">
          <span class="dot" style="background:var(${METER_COLOR[m.meter]})"></span>${esc(m.meter)}<span class="u">${esc(m.unit)}</span></button>`).join("")}</div></div>
    </div>
    <div class="grid">
      <div class="card s12" id="sec-eff"></div>
      <div class="card s12" id="sec-fc"></div>
      <div class="card s12" id="sec-perf"></div>
      <div class="card s7" id="sec-rec"></div>
      <div class="card s5 panel-run" id="sec-run"></div>
    </div>`;
  body.querySelectorAll(".chip[data-meter]").forEach(c => c.addEventListener("click", () => {
    state.meter = c.dataset.meter; state.start = null; writeHash();
    renderPortfolio().catch(() => {}); renderBuilding();
  }));
  secEfficiency(b, mi);
  secForecast(b, mi).catch(e => { document.getElementById("sec-fc").innerHTML = `<h2>Forecast and anomalies</h2><p class="sub">${esc(e.message)}.</p>`; });
  secPerformance(b, mi).catch(e => { document.getElementById("sec-perf").innerHTML = `<h2>Performance</h2><p class="sub">${esc(e.message)}.</p>`; });
  secRecs(b);
  secRun(b);
}

function head(tag, title) { return `<div class="section-head"><span class="tag">${tag}</span><h2>${title}</h2></div>`; }

// ---- a. Model 1
async function secEfficiency(b, mi) {
  const el = document.getElementById("sec-eff");
  const e = b.efficiency.find(r => r.meter_type === state.meter);
  const unit = unitPerM2(mi.unit);
  let html = head("Model 1", `Efficiency · ${esc(state.meter)}`);
  if (state.meter === "solar") {
    html += `<p class="sub">Solar is generation, not consumption: it is never benchmarked against consumption or added to it. ${e ? "" : "No generation benchmark for this building."}</p>`;
  }
  if (!e) {
    html += `<p class="sub">Not assessed for ${esc(state.meter)}: fewer than half of the 2016 days have a valid daily total, or the peer group has fewer than 10 buildings.</p>`;
    el.innerHTML = html; return;
  }
  const fallback = /\/ all usages$/.test(e.peer_group || "");
  const pctl = e.efficiency_percentile;
  html += `<div class="bandrow">${bandPill(e.efficiency_band)}
      <span><span class="big">${ordinal(pctl)}</span> <span class="muted">efficiency percentile</span></span>
      <span><span class="big">${nf(e.intensity_per_sqm_yr, 1)}</span> <span class="muted">${unit}</span></span>
      <span><span class="big">${nf(e.intensity_vs_peer_median, 2)}×</span> <span class="muted">the peer median (${nf(e.peer_median_intensity, 1)} ${unit})</span></span></div>
    <div class="scale" role="img" aria-label="Percentile ${nf(pctl, 0)} of 100">
      <div class="mark" style="left:${Math.max(0, Math.min(100, pctl))}%"></div>
      <span class="lbl" style="left:16.7%">inefficient</span><span class="lbl" style="left:50%">typical</span><span class="lbl" style="left:83.3%">efficient</span></div>
    <p class="sub">Percentile = share of the ${nf(e.peer_n, 0)} peers in <b>${esc(e.peer_group)}</b> that use more per m² (100 = least intensive), from 2016 data.
      Confidence ${pct(e.confidence, 0)} (share of bootstrap resamples that keep this band).
      ${fallback ? `<br><b>Peer group “${esc(e.peer_group)}”:</b> this meter's unit is not confirmed across sites, so peers are buildings at the same site; fewer than 10 of them share this building's usage, so all usages at the site are used.` : ""}
      ${e.efficiency_band === "check_data" ? `<br><b>Check data:</b> the intensity is more than 5× the peer median. That is more often a metering or floor-area error than a real difference, so the building is listed under “Suspected data errors” and not ranked as inefficient.` : ""}</p>`;
  el.innerHTML = html + `<div class="acc" id="acc-eff">Loading accuracy…</div>`;
  try {
    const t = await modelTab("m1");
    const mm = (t.metrics.meters || {})[state.meter] || {};
    const ext = (t.metrics.external_validity_electricity || {}).energystar_score_hog;
    document.getElementById("acc-eff").innerHTML = `<b>Accuracy (${esc(state.meter)}):</b> rank stability 2016→2017 Spearman ρ <b>${nfix(mm.stability_spearman_2016_vs_2017, 3)}</b>, band agreement <b>${pct(mm.band_agreement_2017, 1)}</b>`
      + (state.meter === "electricity" && ext ? `; ENERGY STAR check (Hog, n = ${ext.n}): peer percentile ρ <b>${nfix(ext.spearman_peer_percentile, 2)}</b> vs no-peer baseline ${nfix(ext.spearman_global_baseline, 2)}.` : ".");
  } catch (err) { document.getElementById("acc-eff").textContent = "Accuracy not available."; }
}

// ---- b. Model 2 + Model 3 chart
const shadePlugin = {
  id: "episodes",
  beforeDatasetsDraw(c, args, opts) {
    const eps = opts.items || [];
    if (!eps.length) return;
    const { ctx, chartArea: a, scales: { x } } = c;
    const labels = c.data.labels;
    const idx = ts => labels.indexOf(ts);
    ctx.save();
    eps.forEach(e => {
      let i0 = idx(e.start.slice(0, 13) + ":00"), i1 = idx(e.end.slice(0, 13) + ":00");
      if (i0 < 0) i0 = e.start < labels[0] ? 0 : -1;
      if (i1 < 0) i1 = e.end > labels[labels.length - 1] ? labels.length - 1 : -1;
      if (i0 < 0 || i1 < 0) return;
      const x0 = x.getPixelForValue(i0) - 2, x1 = x.getPixelForValue(i1) + 2;
      ctx.fillStyle = css({ high: "--critical-soft", medium: "--warn-soft", low: "--grid" }[e.severity] || "--grid");
      ctx.fillRect(x0, a.top, Math.max(3, x1 - x0), a.bottom - a.top);
    });
    ctx.restore();
  }
};

async function secForecast(b, mi) {
  const el = document.getElementById("sec-fc");
  const u = mi.unit || "native units";
  el.innerHTML = head("Model 2 + Model 3", `Actual vs forecast, with anomaly episodes · ${esc(state.meter)}`) + `
    <div class="controls">
      <div><div class="muted small">Horizon</div><div class="seg" role="group" aria-label="Horizon">
        <button data-h="1" aria-pressed="${state.horizon === 1}">t+1 h</button><button data-h="24" aria-pressed="${state.horizon === 24}">t+24 h</button></div></div>
      <label>Start<input type="date" id="fc-start" min="2016-01-08" max="2017-12-31"></label>
      <label>Days<select id="fc-days">${[3, 7, 14, 31].map(d => `<option ${d === state.days ? "selected" : ""}>${d}</option>`).join("")}</select></label>
      <button class="act" id="fc-go">Show</button>
    </div>
    <div class="legend" id="fc-legend"></div>
    <div class="chart"><canvas id="c-fc" aria-label="Hourly actual and forecast"></canvas></div>
    <div class="chart temp"><canvas id="c-fc-t" aria-label="Outdoor temperature, °C"></canvas></div>
    <p class="small muted" id="fc-eps" style="margin:6px 0 0"></p>
    <div class="acc" id="acc-fc"></div>
    <p class="caveat">Forecasts use the weather observed at the target hour, so they are more accurate than with a real weather forecast. Model 3 has no real anomaly labels: its accuracy is measured on injected anomalies, and genuine anomalies in that test count as false positives, so precision is a lower bound.</p>`;
  el.querySelectorAll(".seg button").forEach(btn => btn.addEventListener("click", () => { state.horizon = Number(btn.dataset.h); secForecast(b, mi); }));
  document.getElementById("fc-go").onclick = () => { state.start = document.getElementById("fc-start").value || null; state.days = Number(document.getElementById("fc-days").value); secForecast(b, mi); };
  const q = new URLSearchParams({ meter: state.meter, horizon: state.horizon, days: state.days });
  if (state.start) q.set("start", state.start);
  const s = await api(`/api/site/series/${encodeURIComponent(b.building_id)}?${q}`);
  document.getElementById("fc-start").value = s.start.slice(0, 10);
  const labels = s.rows.map(r => r.timestamp);
  const ink = css("--ink"), fc = css("--s1"), muted = css("--ink-3");
  const has = s.prediction_available && s.rows.some(r => isNum(r.xgboost));
  document.getElementById("fc-legend").innerHTML = `<span style="color:${ink}"><i></i>Actual (${esc(u)})</span>`
    + (has ? `<span style="color:${fc}"><i></i>Model 2 forecast t+${s.horizon} h</span><span style="color:${muted}"><i class="dash"></i>Persistence</span>` : "")
    + `<span><i class="box" style="background:${css("--critical-soft")}"></i>high episode</span><span><i class="box" style="background:${css("--warn-soft")}"></i>medium</span><span><i class="box" style="background:${css("--grid")}"></i>low</span>`;
  const tick = { maxTicksLimit: 8, maxRotation: 0, autoSkip: true, callback(v) { const l = labels[v] || ""; return l.endsWith("00:00") ? l.slice(5, 10) : l.slice(11, 16); } };
  chart("c-fc", {
    type: "line", plugins: [shadePlugin],
    data: { labels, datasets: [
      { label: "Actual", data: s.rows.map(r => r.actual), borderColor: ink, borderWidth: 2, pointRadius: 0, spanGaps: false },
      ...(has ? [{ label: `Forecast t+${s.horizon} h`, data: s.rows.map(r => r.xgboost), borderColor: fc, borderWidth: 2, pointRadius: 0 },
                 { label: "Persistence", data: s.rows.map(r => r.persistence), borderColor: muted, borderWidth: 1, borderDash: [4, 3], pointRadius: 0 }] : [])] },
    options: { interaction: { mode: "index", intersect: false },
      plugins: { episodes: { items: s.episodes }, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${nf(c.raw, 1)} ${u}` } } },
      scales: { x: { ticks: tick, grid: { display: false } }, y: { beginAtZero: true, title: { display: true, text: u } } } }
  });
  chart("c-fc-t", {
    type: "line",
    data: { labels, datasets: [{ label: "Outdoor temperature", data: s.rows.map(r => r.airTemperature), borderColor: css("--s2"), borderWidth: 1.5, pointRadius: 0 }] },
    options: { interaction: { mode: "index", intersect: false }, plugins: { tooltip: { callbacks: { label: c => `${nf(c.raw, 1)} °C` } } },
      scales: { x: { ticks: { display: false }, grid: { display: false } }, y: { title: { display: true, text: "°C" }, ticks: { maxTicksLimit: 3 } } } }
  });
  const inWin = s.episodes.length;
  document.getElementById("fc-eps").textContent = mi.anomaly || s.episodes_total
    ? `${plural(inWin, "episode")} in this window · ${plural(s.episodes_test, "episode")} in the 2017 H2 test period for this meter.`
    : `No Model 3 detector for ${state.meter} in this building.`;
  const a = (b.accuracy[state.meter] || {})[`m2_h${s.horizon}`];
  const acc = document.getElementById("acc-fc");
  if (!s.prediction_available) acc.innerHTML = `No Model 2 forecast for ${esc(state.meter)} in this deployment.`;
  else if (!a) acc.innerHTML = `No 2017 H2 test score for this building and meter (too few observed hours).`;
  else if (mi.kwh_confirmed) acc.innerHTML = `<b>Accuracy (this building, 2017 H2 test, t+${s.horizon} h):</b> mean absolute error <b>${nf(a.xgboost_mae, 2)} kWh</b> vs persistence ${nf(a.persistence_mae, 2)} kWh and seasonal naive ${nf(a.seasonal_naive_mae, 2)} kWh.`;
  else acc.innerHTML = `<b>Accuracy (this building, 2017 H2 test, t+${s.horizon} h):</b> normalised MAE <b>${pct(a.xgboost_nmae, 1)}</b> of mean use vs persistence ${pct(a.persistence_nmae, 1)} and seasonal naive ${pct(a.seasonal_naive_nmae, 1)} (unit not confirmed, so no kWh errors).`;
}

// ---- c. Model 4
async function secPerformance(b, mi) {
  const el = document.getElementById("sec-perf");
  const p = b.performance.find(r => r.meter_type === state.meter);
  const u = mi.unit || "native units";
  let html = head("Model 4", `Weather-normalised baseline and operating KPIs · ${esc(state.meter)}`);
  if (!p) { el.innerHTML = html + `<p class="sub">No performance profile: this meter has fewer than 180 valid days in 2016${state.meter === "solar" ? " or is generation" : ""}.</p>`; return; }
  const form = { "1P": "constant (no weather dependence)", "3PH": "heating change-point", "3PC": "cooling change-point", "5P": "heating and cooling change-points" }[p.model_form] || p.model_form;
  const flags = [["flag_high_baseload", "high baseload"], ["flag_high_after_hours", "after-hours use"], ["flag_weekend_operation", "weekend use"], ["flag_weather_sensitive", "weather-sensitive"]].filter(([k]) => p[k]).map(([, l]) => pill(l, "medium")).join(" ");
  const kp = (k, v, peer) => `<div><b>${k}</b><span>${v}</span>${peer ? `<em>${peer}</em>` : ""}</div>`;
  html += `<p class="sub">Daily use modelled from daily mean temperature (${esc(form)}), fitted on 2016 and checked on 2017. ${flags ? "Flags: " + flags : "No peer flags."}</p>
    <div class="legend"><span style="color:${css("--ink")}"><i></i>Daily actual (${esc(u)}/day)</span><span style="color:${css("--s1")}"><i></i>Model 4 weather-normalised baseline</span></div>
    <div class="chart short"><canvas id="c-perf"></canvas></div>
    <div class="chart temp"><canvas id="c-perf-t"></canvas></div>
    <div class="kpis">
      ${kp("Baseload", `${nf(p.baseload_daily, 1)} ${esc(u)}/day`)}
      ${kp("Heating slope", isNum(p.heating_balance_c) ? `${nf(p.heating_slope_per_c_day, 2)} /°C·day` : "—", isNum(p.heating_balance_c) ? `below ${nf(p.heating_balance_c, 0)} °C` : "no heating term")}
      ${kp("Cooling slope", isNum(p.cooling_balance_c) ? `${nf(p.cooling_slope_per_c_day, 2)} /°C·day` : "—", isNum(p.cooling_balance_c) ? `above ${nf(p.cooling_balance_c, 0)} °C` : "no cooling term")}
      ${kp("Night / day", nf(p.night_to_day_ratio, 2), `peer 75th pct ${nf(p.night_to_day_ratio_peer_p75, 2)}`)}
      ${kp("Weekend / weekday", nf(p.weekend_to_weekday_ratio, 2), `peer 75th pct ${nf(p.weekend_to_weekday_ratio_peer_p75, 2)}`)}
      ${kp("Baseload ratio", nf(p.baseload_ratio, 2), `peer 75th pct ${nf(p.baseload_ratio_peer_p75, 2)}`)}
      ${kp("Load factor", nf(p.load_factor, 2), "mean / 99th pct")}
      ${kp("Normalised annual", `${nf(p.normalized_annual_per_sqm, 1)} ${unitPerM2(u)}`)}
    </div>
    <div class="acc"><b>Accuracy (this building, 2017 H2 test):</b> CV(RMSE) <b>${pct(p.test_cvrmse, 1)}</b> vs ${pct(p.test_baseline_cvrmse, 1)} for the 1P baseline (mean + weekend offset)${p.model_reliable ? "; reliable (validation CV(RMSE) ≤ 30%)" : "; <b>not reliable</b> (validation CV(RMSE) above 30%), so it is not used for demand evidence"}.</div>`;
  el.innerHTML = html;
  const d = await once(`daily:${b.building_id}`, () => api(`/api/building/${encodeURIComponent(b.building_id)}/daily`));
  const col = `${state.meter}_total`;
  const T = r => r.temp_mean_c;
  const base = r => {
    if (!isNum(T(r))) return null;
    const wk = [0, 6].includes(new Date(r.date + "T12:00:00").getDay()) ? 1 : 0;
    let y = p.baseload_daily + (p.weekend_offset_daily || 0) * wk;
    if (isNum(p.heating_balance_c)) y += p.heating_slope_per_c_day * Math.max(0, p.heating_balance_c - T(r));
    if (isNum(p.cooling_balance_c)) y += p.cooling_slope_per_c_day * Math.max(0, T(r) - p.cooling_balance_c);
    return y;
  };
  const labels = d.rows.map(r => r.date);
  const tick = { maxTicksLimit: 8, maxRotation: 0, callback(v) { return (labels[v] || "").slice(0, 7); } };
  chart("c-perf", { type: "line", data: { labels, datasets: [
      { label: "Daily actual", data: d.rows.map(r => r[col] ?? null), borderColor: css("--ink"), borderWidth: 1, pointRadius: 0 },
      { label: "Baseline", data: d.rows.map(base), borderColor: css("--s1"), borderWidth: 2, pointRadius: 0 }] },
    options: { interaction: { mode: "index", intersect: false }, plugins: { tooltip: { callbacks: { label: c => `${c.dataset.label}: ${nf(c.raw, 0)} ${u}/day` } } },
      scales: { x: { ticks: tick, grid: { display: false } }, y: { beginAtZero: true, title: { display: true, text: `${u}/day` } } } } });
  chart("c-perf-t", { type: "line", data: { labels, datasets: [{ label: "Daily mean temperature", data: d.rows.map(T), borderColor: css("--s2"), borderWidth: 1.2, pointRadius: 0 }] },
    options: { interaction: { mode: "index", intersect: false }, plugins: { tooltip: { callbacks: { label: c => `${nf(c.raw, 1)} °C` } } },
      scales: { x: { ticks: { display: false }, grid: { display: false } }, y: { title: { display: true, text: "°C" }, ticks: { maxTicksLimit: 3 } } } } });
}

// ---- d. recommendations
function evidenceTarget(t) {
  const m = t.model || "", out = t.output || "";
  const meter = METERS.find(x => out.startsWith(x + " ") || out.includes(` ${x} `)) || null;
  if (m.startsWith("Model 1")) return { sec: "sec-eff", label: "Model 1", meter };
  if (m.startsWith("Model 3")) return { sec: "sec-fc", label: "Model 3", meter };
  if (m.startsWith("Model 2")) return { sec: "sec-fc", label: "Model 2 + 4", meter: meter || "electricity" };
  return { sec: "sec-perf", label: "Model 4", meter };
}
window.gbaEvidence = (sec, meter) => {
  if (meter && meter !== state.meter) { state.meter = meter; state.start = null; writeHash(); renderBuilding().then(() => document.getElementById(sec)?.scrollIntoView({ behavior: "smooth" })); return; }
  document.getElementById(sec)?.scrollIntoView({ behavior: "smooth" });
};
function secRecs(b) {
  const el = document.getElementById("sec-rec");
  let html = head("All models", "Recommendations");
  if (!b.recommendations.length) { el.innerHTML = html + `<p class="sub">No recommendation: none of the four models raised a condition for this building.</p>`; return; }
  html += b.recommendations.map(r => {
    const trig = r.triggered_by || [];
    const items = (r.evidence || []).map((ev, i) => {
      const t = evidenceTarget(trig[i] || {});
      return `<li><a class="ev" href="#${t.sec}" onclick="gbaEvidence('${t.sec}', ${t.meter ? `'${t.meter}'` : "null"}); return false;">${esc(t.label)}${t.meter ? " · " + esc(t.meter) : ""}</a><span>${esc(ev)}</span></li>`;
    }).join("");
    return `<div class="rec"><div class="head"><b>${esc(r.action)}</b>${sevPill(r.severity)}<span class="pill">priority ${nfix(r.priority_score, 2)}</span>${isNum(r.confidence) ? `<span class="pill">confidence ${pct(r.confidence, 0)}</span>` : ""}</div>
      <div class="sub small" style="margin:6px 0 0">${esc(r.reason)}</div><ul>${items}</ul></div>`;
  }).join("");
  el.innerHTML = html + `<p class="caveat">Priority = 0.6 × catalogue score (an expert assumption) + 0.4 × evidence strength. No energy savings are claimed.</p>`;
}

// ---- Run a forecast (live /api/v1 calls)
function secRun(b) {
  const el = document.getElementById("sec-run");
  const hasE = b.meters.some(m => m.meter === "electricity");
  el.innerHTML = head("Live", "Run a forecast") + `<p class="sub small">Calls <code>POST /api/v1/predict/energy</code> and <code>POST /api/v1/score/anomaly</code> with this building's stored electricity readings and weather, and compares the live answer with the stored prediction.</p>`
    + (hasE ? `<div class="controls"><label>Target hour<input type="datetime-local" id="run-t" value="2017-10-11T13:00" min="2017-01-15T00:00" max="2017-12-31T23:00" step="3600"></label>
      <label>Horizon<select id="run-h"><option value="1">t+1 h</option><option value="24">t+24 h</option></select></label><button class="act" id="run-go">Run</button></div><div class="result" id="run-out"></div>`
      : `<p class="notice">This building has no electricity meter; the live service serves the electricity models.</p>`);
  if (!hasE) return;
  document.getElementById("run-go").onclick = async () => {
    const btn = document.getElementById("run-go"), out = document.getElementById("run-out");
    const t = document.getElementById("run-t").value.replace("T", " "), h = document.getElementById("run-h").value;
    btn.disabled = true; out.innerHTML = `<span class="muted">Running…</span>`;
    try {
      const fi = await api(`/api/site/forecast-input/${encodeURIComponent(b.building_id)}?target=${encodeURIComponent(t)}&horizon=${h}`);
      const post = body => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const [p, s] = await Promise.allSettled([api("/api/v1/predict/energy", post(fi.predict)), api("/api/v1/score/anomaly", post(fi.anomaly))]);
      let html = "";
      if (p.status === "fulfilled") {
        const r = p.value;
        html += `<table><tbody>
          <tr><td>Live forecast (${esc(r.model.name)} ${esc(r.model.version || r.model.source)})</td><td class="num"><b>${nf(r.prediction_kwh, 1)} kWh</b></td></tr>
          <tr><td>Stored prediction</td><td class="num">${fi.stored ? nf(fi.stored.prediction_kwh, 1) + " kWh" : "—"}</td></tr>
          <tr><td>Actual</td><td class="num">${fi.stored ? nf(fi.stored.actual_kwh, 1) + " kWh" : "—"}</td></tr>
          <tr><td>Persistence / seasonal naive</td><td class="num">${nf(r.baselines.persistence_kwh, 1)} / ${nf(r.baselines.seasonal_naive_kwh, 1)} kWh</td></tr>
          <tr><td>Missing inputs</td><td class="num">${r.missing_inputs.length ? esc(r.missing_inputs.join(", ")) : "none"}</td></tr></tbody></table>`;
      } else html += `<p class="notice err">Forecast: ${esc(p.reason.message)}${p.reason.status === 503 ? " (the model files are not available in this deployment)" : ""}.</p>`;
      if (s.status === "fulfilled") {
        const r = s.value, eps = r.episodes || [];
        html += `<p style="margin:10px 0 0">Anomaly score for the 48 h ending at the target: <b>${plural(r.flagged_hours, "flagged hour")}</b> of ${nf(r.hours_scored, 0)} (${pct(r.flag_rate, 1)}), ${plural(eps.length, "episode")}${eps.length ? ": " + eps.map(e => `${esc(e.type.replace(/_/g, " "))} ${esc(String(e.start).slice(5, 16).replace("T", " "))} (${esc(e.severity)})`).join(", ") : ""}.</p>`;
      } else html += `<p class="notice err">Anomaly score: ${esc(s.reason.message)}.</p>`;
      out.innerHTML = html;
    } catch (e) {
      out.innerHTML = `<p class="notice err">The inference API is not available here (${esc(e.message)}). Run it locally with <code>uvicorn src.green_building.api.app:app</code>.</p>`;
    } finally { btn.disabled = false; }
  };
}

// ================================================================== VIEWS 2-5: MODELS
const METHOD = {
  m1: { title: "Model 1 · Efficiency benchmark", text: [
    "BDG2 has no efficiency labels, so none are invented. Each building's 2016 energy use per m² (energy intensity) is compared with its peers: buildings of the same usage, and for meters whose units are not confirmed across sites, buildings at the same site.",
    "The efficiency percentile is the share of peers that use more per m². The bottom third is “inefficient”, the top third “efficient”. Bootstrap resampling of the 2016 days gives a confidence; unstable results are “uncertain”. An intensity above 5× the peer median is labelled “check data” instead, because it is more likely a metering or floor-area error than a real difference.",
    "It is checked by whether the ranking holds in 2017 (rank stability, band agreement) and against two external ratings that are never used for fitting: ENERGY STAR scores (one site) and UK/IE letter ratings."],
    boxes: ["2016 daily totals", "÷ floor area", "Peer group", "Percentile + band", "2017 check"] },
  m2: { title: "Model 2 · Consumption prediction", text: [
    "One XGBoost model per meter and horizon forecasts the next hour (t+1 h) and the same hour tomorrow (t+24 h). Every input is from before the issue time: the meter's own lags and 24-hour statistics, the building's other meters, weather, the calendar and building metadata.",
    "Each series is divided by its own mean of the past 168 hours, so large and small buildings share one model. Training is on 2016, early stopping on 2017 H1, and the 2017 H2 test is scored once against two baselines: persistence (the value at the issue time) and seasonal naive (the same hour last week).",
    "Errors are in kWh only where the unit is confirmed (electricity; chilled and hot water at the checked sites). Elsewhere they are normalised by the series mean."],
    boxes: ["Readings ≤ issue time", "÷ 168-h mean", "XGBoost per meter", "× scale", "vs persistence"] },
  m3: { title: "Model 3 · Anomaly detection", text: [
    "Anomalies are hours where use departs from what Model 2 expected. Per building and meter, an Isolation Forest scores the Model 2 residual, its 6- and 24-hour means and the deviation from the building's usual time-of-week profile; a z-score rule on the residual adds clear spikes. All parameters are fitted on cross-fitted 2016 residuals.",
    "Consecutive flagged hours form an episode with a type (spike, drop, level shift, elevated baseload, weekend operation, abnormal operation) and a severity.",
    "There are no labelled anomalies in BDG2, so the detector is evaluated by injecting synthetic anomalies into real series. Genuine anomalies in those series count as false positives, so the measured precision is a lower bound."],
    boxes: ["Actual", "− Model 2 forecast", "Residual features", "Isolation Forest + z", "Episodes"] },
  m4: { title: "Model 4 · Performance analysis", text: [
    "Each building's daily use is modelled from the daily mean outdoor temperature with change-point models (constant, heating, cooling, or both, chosen by BIC), the standard way to separate weather-driven use from baseload. The models are fitted on 2016 and checked out of sample on 2017.",
    "Operating KPIs from the 2016 hourly data (night-to-day ratio, weekend-to-weekday ratio, baseload ratio, load factor) are compared with the 75th percentile of peers to raise flags.",
    "A model counts as reliable when its validation CV(RMSE) is at most 30%; only reliable models feed demand evidence into the recommendations."],
    boxes: ["Daily totals", "Daily mean °C", "Change-point fit", "Baseline + KPIs", "Peer flags"] },
};

function diagram(boxes, hl) {
  const w = 150, gap = 26, h = 46, W = boxes.length * w + (boxes.length - 1) * gap;
  return `<svg class="diagram" viewBox="0 0 ${W} ${h + 4}" role="img" aria-label="${esc(boxes.join(" → "))}">
    <defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path class="ahead" d="M0,0 L8,4 L0,8 z"/></marker></defs>
    ${boxes.map((b, i) => { const x = i * (w + gap);
      return `<rect class="box ${i === hl ? "hl" : ""}" x="${x + 1}" y="2" width="${w - 2}" height="${h - 2}" rx="8"/><text x="${x + w / 2}" y="${h / 2 + 6}" text-anchor="middle">${esc(b)}</text>`
        + (i < boxes.length - 1 ? `<path class="arrow" d="M${x + w + 2},${h / 2 + 2} L${x + w + gap - 4},${h / 2 + 2}"/>` : ""); }).join("")}
  </svg>`;
}

function gatesTable(gates) {
  if (!gates.length) return `<p class="sub">No quality gates defined for this model.</p>`;
  return `<div class="tablewrap"><table><thead><tr><th>Gate</th><th class="num">Value</th><th>Rule</th><th class="num">Baseline</th><th>Result</th></tr></thead><tbody>
    ${gates.map(g => `<tr><td>${esc(g.label || g.id)}<div class="muted small">${esc(g.id)}</div></td><td class="num">${nfix(g.value, 3)}</td><td>${esc(g.rule || "")} ${esc(g.baseline_label || "")}</td><td class="num">${nfix(g.baseline, 3)}</td>
      <td>${g.known_exception ? pill("known exception", "exception") : g.passed ? pill("✓ pass", "pass") : pill("✗ fail", "fail")}</td></tr>`).join("")}</tbody></table></div>
    <p class="caveat">Known exceptions are documented weak spots that are expected to miss their baseline (configs/quality_gates.yaml).</p>`;
}

function featureList(f) {
  const used = f.used.map(x => `<li><code>${esc(x.column)}</code> <span class="muted small">(${esc(x.source)}${x.coverage ? ", " + esc(x.coverage) : ""})</span><br><span class="small">${esc(x.as)}</span></li>`).join("");
  const not = f.not_used.length ? `<details style="margin-top:10px"><summary class="small">Columns not used, and why (${f.not_used.length})</summary><ul class="feat" style="margin-top:6px">${f.not_used.map(x => `<li><code>${esc(x.column)}</code><br><span class="small muted">${esc(x.why)}</span></li>`).join("")}</ul></details>` : "";
  return `<ul class="feat">${used}</ul>${not}<p class="caveat">From docs/FEATURE_INVENTORY.md.</p>`;
}

// ------------------------------------------------------------------ model tab scaffold
// Every model tab: 1. What it does (plain words) · 2. See it working (charts on the chosen building + meter) ·
// 3. How good is it (≤ 3 headline numbers: sentence, model-vs-simple-guess chart, technical name with tooltip) ·
// Technical details (collapsed: method, metric tables, quality gates, features, model card).
const TAB = {};   // key -> { tag, title, intro: [..], see(el, ctx, t), good(el, t, ctx) }

// Plain-language explanations: tooltips on technical names and the footer glossary (GLOSSARY_KEYS, in order).
const TIPS = {
  baseline: ["Baseline / simple guess", "A naive method the model has to beat, such as “the next hour will be the same as this hour”. A model that cannot beat it is not useful."],
  mae: ["MAE (mean absolute error)", "How far off the forecast is on average, in the meter's own unit (kWh for electricity), ignoring whether it is too high or too low."],
  nmae: ["nMAE (normalised MAE)", "The MAE divided by the building's average use: 5% means the forecast is off by 5% of normal use. It lets large and small buildings, and meters in different units, be compared."],
  cvrmse: ["CV(RMSE)", "The model's typical error divided by average use, with big misses counting more. Lower is better; it is the usual score for energy baselines (ASHRAE Guideline 14)."],
  precision: ["Precision", "Of the hours the detector flagged, the share that really were anomalies. Low precision means many false alarms."],
  recall: ["Recall", "Of the anomalous hours (here: the planted ones), the share the detector flagged. Low recall means missed anomalies."],
  f1: ["F1 score", "One number that combines precision and recall: 1 is perfect, 0 means the detector finds nothing useful."],
  spearman: ["Spearman ρ (rank correlation)", "How well two rankings agree: 1 means the same order, 0 means no relation, −1 means the reverse order."],
  changepoint: ["Change-point model", "A line that stays flat until the outdoor temperature passes a “balance” point and then rises as it gets colder (heating) or warmer (cooling). The flat part is the baseload."],
  gate: ["Quality gate", "An automatic check that a model still beats its simple guess and has not got worse than its recorded result. A model that fails is not published."],
  exception: ["Known exception", "A documented case where the model does not beat its simple guess, for example water use, which hardly depends on the weather. It is shown, not hidden."],
  band: ["Band agreement", "The share of buildings that are in the same band (efficient, typical or inefficient) in 2017 as in 2016."],
  share: ["Share of buildings beating the simple guess", "For how many buildings the model's own average error is smaller than the simple guess's."],
  ablation: ["Feature ablation", "The same model trained twice on the same data, with and without the extra inputs; the difference in error is what the extra inputs bring."],
  window: ["Window detection rate", "The share of planted anomalies with at least one flagged hour, i.e. that the detector noticed at all."],
  falarm: ["Flag rate on clean hours", "The share of normal (not planted) hours the detector flags: the false-alarm load. Lower is better; genuine anomalies count here too, so it is an upper bound."],
  reliable: ["Reliable model", "A change-point model whose error on 2017 H1 validation days (CV(RMSE)) is at most 30%. Only reliable models feed the recommendations."],
};
const GLOSSARY_KEYS = ["baseline", "mae", "nmae", "cvrmse", "precision", "recall", "f1", "spearman", "changepoint", "gate", "exception"];
const term = (text, key) => `<span class="term" tabindex="0" data-tip="${esc(TIPS[key][1])}">${esc(text)}<span class="i" aria-hidden="true">i</span></span>`;

const COLOR = () => ({ model: css("--accent"), guess: css("--guess"), guess2: css("--guess-2"), soft: css("--accent-soft"), ink: css("--ink") });
const legendHtml = items => `<div class="legend">${items.map(([label, color, kind]) =>
  `<span><i class="${kind || "box"}" style="${kind === "line" || kind === "dash" ? `color:${color}` : `background:${color}`}"></i>${esc(label)}</span>`).join("")}</div>`;

// vertical reference line on a horizontal bar chart (x value), e.g. a gate bar or peer 75th percentile
const refLinePlugin = {
  id: "refline",
  afterDatasetsDraw(c, args, o) {
    if (!o || !isNum(o.value)) return;
    const { ctx, chartArea: a, scales: { x } } = c, px = x.getPixelForValue(o.value);
    ctx.save(); ctx.strokeStyle = css("--ink-2"); ctx.setLineDash([4, 3]); ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke(); ctx.setLineDash([]);
    if (o.label) { ctx.fillStyle = css("--ink-2"); ctx.font = "11px Inter, system-ui, sans-serif"; ctx.textAlign = px > a.right - 80 ? "right" : "left";
      ctx.fillText(o.label, px + (ctx.textAlign === "right" ? -4 : 4), a.top + 10); }
    ctx.restore();
  }
};

// Horizontal bars per meter (or per item): model in the accent colour, simple guesses in grey. Readable at phone width.
function hbar(id, { labels, sets, fmt = v => nfix(v, 2), axis, max, weak = [], weakText = "weak", ref }) {
  const C = COLOR(), el = document.getElementById(id);
  if (!el) return;
  el.parentElement.style.height = `${Math.max(120, labels.length * (12 * sets.length + 14) + 56)}px`;
  chart(id, {
    type: "bar", plugins: [refLinePlugin],
    data: { labels: labels.map((l, i) => weak[i] ? `${l} · ${weakText}` : l),
            datasets: sets.map(s => ({ label: s.label, data: s.data, backgroundColor: C[s.kind || "model"], borderRadius: 3, barPercentage: .92, categoryPercentage: .78 })) },
    options: { indexAxis: "y",
      plugins: { refline: ref || {}, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${isNum(c.raw) ? fmt(c.raw) : "not available"}` } } },
      scales: { x: { beginAtZero: true, max, title: { display: true, text: axis }, ticks: { maxTicksLimit: 6, callback: v => fmt(v) } },
                y: { grid: { display: false }, ticks: { autoSkip: false, color: c => weak[c.index] ? css("--critical") : css("--ink-2") } } } }
  });
}

function headline(id, sentence, techText, tipKey, legend) {
  return `<div class="card hl s12"><p class="hl-s">${sentence}</p>${legend || ""}<div class="chart bars-c"><canvas id="${id}" role="img" aria-label="${esc(techText)}"></canvas></div>
    <p class="tech">${term(techText, tipKey)}</p></div>`;
}
const notAvail = what => `<div class="card s12"><p class="sub">${esc(what)}</p></div>`;

async function tabContext() {
  if (!state.building) {
    const p = await once("portfolio:electricity", () => api("/api/site/portfolio?meter=electricity"));
    state.building = p.default_building;
  }
  let b;
  try { b = await once(`b:${state.building}`, () => api(`/api/site/building/${encodeURIComponent(state.building)}`)); }
  catch (e) {   // unknown id in the URL: fall back to the default demo building
    const p = await once("portfolio:electricity", () => api("/api/site/portfolio?meter=electricity"));
    state.building = p.default_building;
    b = await once(`b:${state.building}`, () => api(`/api/site/building/${encodeURIComponent(state.building)}`));
  }
  const meters = b.meters.map(m => m.meter);
  if (!meters.includes(state.meter)) state.meter = meters.includes("electricity") ? "electricity" : meters[0];
  return { b, mi: b.meters.find(m => m.meter === state.meter) || {} };
}

function tabPicker(key, b) {
  return `<div class="picker" role="search">
      <input type="search" id="${key}-search" list="${key}-list" value="${esc(b.building_id)}" aria-label="Building" placeholder="Search a building" autocomplete="off">
      <datalist id="${key}-list"></datalist>
      <span class="muted small">${esc(b.metadata.usage || "")} · site ${esc(b.metadata.site_id)} · ${nf(b.metadata.sqm, 0)} m²</span>
      <span class="muted small" id="${key}-msg"></span>
    </div>
    <div class="chips" role="group" aria-label="Meter">${b.meters.map(m => `<button class="chip" aria-pressed="${m.meter === state.meter}" data-meter="${esc(m.meter)}">
      <span class="dot" style="background:var(${METER_COLOR[m.meter]})"></span>${esc(m.meter)}<span class="u">${esc(m.unit)}</span></button>`).join("")}</div>`;
}

function wirePicker(el, key) {
  const input = document.getElementById(`${key}-search`);
  buildingList().then(bl => {
    state.cache.ids = new Set(bl.map(x => x.building_id));
    document.getElementById(`${key}-list`).innerHTML = bl.map(x => `<option value="${esc(x.building_id)}">${esc(x.site_id)} · ${esc(x.usage ?? "")}</option>`).join("");
  }).catch(() => {});
  const go = () => {
    const v = input.value.trim();
    if (!v || v === state.building) return;
    const known = state.cache.ids && state.cache.ids.has(v);
    document.getElementById(`${key}-msg`).textContent = known ? "" : "No building with that id.";
    if (known) { state.building = v; state.start = null; writeHash(); viewModel(el, key).catch(err => fail(el, err)); }
  };
  input.addEventListener("change", go);
  input.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
  el.querySelectorAll(".chip[data-meter]").forEach(c => c.addEventListener("click", () => {
    state.meter = c.dataset.meter; state.start = null; writeHash(); viewModel(el, key).catch(err => fail(el, err));
  }));
}

function technical(key, t) {
  const M = METHOD[key];
  return `<details class="card tech-d"><summary><h2>Technical details</h2><span class="muted small">method, metrics by meter, quality gates, features, model card</span></summary>
    <div class="method">${M.text.map(p => `<p>${esc(p)}</p>`).join("")}</div>${diagram(M.boxes, 2)}
    <div id="${key}-metrics" class="tech-block"></div>
    <div class="tech-block"><h2>Quality gates</h2>${gatesTable(t.gates)}</div>
    <div class="tech-block"><h2>Features</h2>${featureList(t.features)}</div>
    <p class="small"><a href="${esc(t.model_card)}" target="_blank" rel="noopener">Model card (${esc(t.model_card.split("/").pop())})</a></p>
  </details>`;
}

async function viewModel(el, key) {
  const t = await modelTab(key);
  const T = TAB[key], ctx = await tabContext();
  writeHash();
  el.innerHTML = `<div class="card intro"><span class="tag">${esc(T.tag)}</span><h1>${esc(T.title)}</h1>
      <h2 class="part-s">What it does</h2>${T.intro.map(p => `<p class="lead">${p}</p>`).join("")}</div>
    <div class="card pick">${tabPicker(key, ctx.b)}</div>
    <h2 class="part">See it working <span class="muted small">· ${esc(ctx.b.building_id)} · ${esc(state.meter)}</span></h2>
    <div class="grid" id="${key}-see"><div class="card s12"><p class="muted">Loading…</p></div></div>
    <h2 class="part">How good is it</h2>
    <div class="grid" id="${key}-good"></div>
    ${technical(key, t)}`;
  wirePicker(el, key);
  ({ m1: metricsM1, m2: metricsM2, m3: metricsM3, m4: metricsM4 })[key](document.getElementById(`${key}-metrics`), t);
  try { T.good(document.getElementById(`${key}-good`), t, ctx); }
  catch (e) { console.warn(e); document.getElementById(`${key}-good`).innerHTML = notAvail(`Accuracy summary not available (${e.message}).`); }
  const see = document.getElementById(`${key}-see`);
  await T.see(see, ctx, t).catch(e => { console.warn(e); see.innerHTML = notAvail(`${e.message}.`); });
}

// gate bar of one gate id (from configs/quality_gates.yaml via the API), used as a reference line
const gateBar = (t, id) => { const g = (t.gates || []).find(x => x.id === id); return g && isNum(g.baseline) ? Number(g.baseline) : null; };

// ================================================================== TAB M1: EFFICIENCY
TAB.m1 = {
  tag: "Model 1", title: "Efficiency",
  intro: ["It compares how much energy a building uses per square metre in a year with similar buildings: the same type of use, and the same site when a meter's unit is not confirmed across sites.",
          "Each building gets a place on a 0–100 scale (100 = uses less than all of its peers) and a band: efficient, typical or inefficient. The dataset has no official efficiency labels, so none are invented."],
  async see(el, { b, mi }) {
    const d = await once(`m1:${b.building_id}:${state.meter}`, () => api(`/api/site/m1/${encodeURIComponent(b.building_id)}?meter=${state.meter}`));
    const unit = unitPerM2(d.unit), e = d.building, C = COLOR();
    let top;
    if (!e) top = `<p class="sub">${esc(b.building_id)} is not assessed for ${esc(state.meter)}: fewer than half of the 2016 days have a valid daily total, or the peer group has fewer than 10 buildings. The chart on the right still shows every assessed building.</p>`;
    else {
      const band = BAND_LABEL[e.efficiency_band] || e.efficiency_band;
      top = `<p class="hl-s">${esc(b.building_id)} used <b>${nf(e.intensity_per_sqm_yr, 1)} ${unit}</b> of ${esc(state.meter)} in 2016. ${nf(e.efficiency_percentile, 0)}% of its ${nf(e.peer_n, 0)} peers used more, so it is in the <b>${esc(BAND_LABEL[e.efficiency_band] || e.efficiency_band)}</b> band${e.efficiency_band === "check_data" ? " (more than 5× the peer median: more likely a metering or floor-area error than a real difference)" : e.efficiency_band === "uncertain" ? " (the band changes too often when the 2016 days are resampled)" : ""}.</p>
        <p class="sub">Peers: <b>${esc(e.peer_group)}</b>. ${band === "check data" ? "" : `The shaded bars are the peers in the same ${esc(BAND_LABEL[e.efficiency_band_raw] || e.efficiency_band_raw)} third.`}</p>`;
    }
    el.innerHTML = `<div class="card s12">${top}</div>
      <div class="card s7"><h3>Where this building sits among its peers</h3>
        ${e ? legendHtml([["Peer buildings", C.guess], [`Same band (${BAND_LABEL[e.efficiency_band_raw] || ""})`, C.model], ["This building", C.ink, "line"]]) : ""}
        <div class="chart"><canvas id="c-m1-hist" role="img" aria-label="Histogram of peer energy use per square metre"></canvas></div>
        ${e ? "" : `<p class="muted small">No peer group for this building and meter.</p>`}</div>
      <div class="card s5"><h3>Does the ranking hold the next year?</h3>
        ${legendHtml([["Every assessed building", C.guess], ["This building", C.model], ["Same place both years", C.ink, "dash"]])}
        <div class="chart"><canvas id="c-m1-stab" role="img" aria-label="2016 vs 2017 efficiency percentile"></canvas></div>
        <p class="caveat">Each dot is one building's ${esc(state.meter)} place among its peers in 2016 (across) and 2017 (up). Dots near the dashed line kept their place.</p></div>`;
    if (e && d.peers.length) {
      const vals = d.peers.map(p => p.intensity).filter(isNum).sort((x, y) => x - y);
      const hi = Math.max(vals[Math.floor(0.97 * (vals.length - 1))], e.intensity_per_sqm_yr <= vals[vals.length - 1] ? Math.min(e.intensity_per_sqm_yr * 1.05, vals[vals.length - 1]) : 0);
      const nb = 20, w = hi / nb, cnt = Array(nb).fill(0), same = Array(nb).fill(0);
      const sameBand = d.peers.filter(p => p.band_raw === e.efficiency_band_raw).map(p => p.intensity);
      const lo = Math.min(...sameBand), up = Math.max(...sameBand);
      d.peers.forEach(p => { if (!isNum(p.intensity)) return; const i = Math.min(nb - 1, Math.floor(p.intensity / w)); cnt[i]++; });
      for (let i = 0; i < nb; i++) { const c = (i + 0.5) * w; same[i] = c >= lo && c <= up; }
      const labels = cnt.map((_, i) => i === nb - 1 ? `≥ ${nf(i * w, 0)}` : `${nf(i * w, 0)}–${nf((i + 1) * w, 0)}`);
      const mark = { id: "mark", afterDatasetsDraw(c) {
        const { ctx, chartArea: a, scales: { x } } = c, step = x.getPixelForValue(1) - x.getPixelForValue(0);
        const v = Math.min(e.intensity_per_sqm_yr, hi * 0.999), px = x.getPixelForValue(0) + (v / w - 0.5) * step;
        ctx.save(); ctx.strokeStyle = css("--ink"); ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(px, a.top + 14); ctx.lineTo(px, a.bottom); ctx.stroke();
        ctx.fillStyle = css("--ink"); ctx.font = "600 11px Inter, system-ui, sans-serif"; ctx.textAlign = px > a.right - 90 ? "right" : "left";
        ctx.fillText(e.intensity_per_sqm_yr > hi ? "this building (off the scale) →" : "this building", px + (ctx.textAlign === "right" ? -5 : 5), a.top + 10); ctx.restore(); } };
      chart("c-m1-hist", { type: "bar", plugins: [mark],
        data: { labels, datasets: [{ label: "Peers", data: cnt, backgroundColor: same.map(s => s ? C.model : C.guess), barPercentage: 1, categoryPercentage: .96 }] },
        options: { plugins: { tooltip: { callbacks: { title: c => `${c[0].label} ${unit}`, label: c => plural(c.raw, "peer building") } } },
          scales: { x: { title: { display: true, text: `${state.meter} use per m² in 2016 (${unit})` }, grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 6 } },
                    y: { beginAtZero: true, title: { display: true, text: "Peer buildings" }, ticks: { precision: 0 } } } } });
    }
    const pts = d.stability.map(([x, y]) => ({ x, y }));
    const me = e && isNum(e.efficiency_percentile_2017) ? [{ x: e.efficiency_percentile, y: e.efficiency_percentile_2017 }] : [];
    chart("c-m1-stab", { type: "scatter",
      data: { datasets: [
        { label: "This building", data: me, backgroundColor: C.model, borderColor: css("--panel"), borderWidth: 1.5, pointRadius: 7, order: 0 },
        { label: "Buildings", data: pts, backgroundColor: C.guess + "88", pointRadius: 2, order: 2 },
        { type: "line", label: "Same place", data: [{ x: 0, y: 0 }, { x: 100, y: 100 }], borderColor: C.ink, borderDash: [5, 4], borderWidth: 1, pointRadius: 0, order: 1 }] },
      options: { plugins: { tooltip: { filter: c => c.datasetIndex === 0, callbacks: { label: c => `${b.building_id}: ${nf(c.raw.x, 0)} in 2016, ${nf(c.raw.y, 0)} in 2017` } } },
        scales: { x: { min: 0, max: 100, title: { display: true, text: "2016 place among peers (0–100)" } }, y: { min: 0, max: 100, title: { display: true, text: "2017 place (0–100)" } } } } });
  },
  good(el, t) {
    const M = t.metrics.meters || {}, ext = t.metrics.external_validity_electricity || {};
    const ms = METERS.filter(m => M[m] && isNum(M[m].stability_spearman_2016_vs_2017));
    const spBar = gateBar(t, "m1_electricity_stability_spearman"), baBar = gateBar(t, "m1_electricity_band_agreement_2017");
    const sel = M[state.meter] && isNum(M[state.meter].stability_spearman_2016_vs_2017) ? state.meter : "electricity";
    const el1 = M[sel] || {}, es = ext.energystar_score_hog, lr = ext.rating_letter_uk_ie;
    const C = COLOR();
    el.innerHTML =
      headline("c-m1-g1", `Rankings barely move from one year to the next: for ${esc(sel)} the 2016 and 2017 orders agree with a rank correlation of <b>${nfix(el1.stability_spearman_2016_vs_2017, 2)}</b> (1 = the same order).`,
        "Spearman ρ, 2016 vs 2017 percentile, by meter", "spearman",
        legendHtml([["Model 1", C.model], [`Electricity quality gate (${nfix(spBar, 2)}); no simple guess exists for this check`, C.ink, "dash"]]))
      + headline("c-m1-g2", `<b>${pct(el1.band_agreement_2017, 0)}</b> of ${esc(sel)} buildings are in the same band (efficient, typical or inefficient) in 2017 as in 2016.`,
        "Band agreement 2017, by meter", "band",
        legendHtml([["Model 1", C.model], [`Electricity quality gate (${pct(baBar, 0)})`, C.ink, "dash"]]))
      + (es ? headline("c-m1-g3", `Checked for electricity against ENERGY STAR scores (${nf(es.n, 0)} buildings at one site, never used for fitting), comparing each building with its peers agrees better (<b>${nfix(es.spearman_peer_percentile, 2)}</b>) than one ranking of all buildings (${nfix(es.spearman_global_baseline, 2)}).`,
        "Spearman ρ with external ratings, sign-adjusted (higher = agrees more)", "spearman",
        legendHtml([["Model 1 (compared with peers)", C.model], ["Simple guess: one ranking without peers", C.guess]])) : "");
    // no simple guess exists for year-to-year stability, so no meter is called weak here; the dashed line is the
    // electricity gate's bar (configs/quality_gates.yaml), shown for reference only
    hbar("c-m1-g1", { labels: ms, sets: [{ label: "Spearman ρ", data: ms.map(m => M[m].stability_spearman_2016_vs_2017) }],
      axis: "Rank correlation 2016 vs 2017 (1 = same order)", max: 1, ref: { value: spBar, label: "electricity gate" } });
    hbar("c-m1-g2", { labels: ms, sets: [{ label: "Same band in 2017", data: ms.map(m => M[m].band_agreement_2017) }], fmt: v => pct(v, 0),
      axis: "Buildings in the same band in 2017", max: 1, ref: { value: baBar, label: "electricity gate" } });
    if (es) {
      const chk = [["ENERGY STAR score", es], ["Letter rating A–G (UK/IE)", lr]].filter(x => x[1]);
      const adj = v => v.expected_sign === "negative" ? -1 : 1;   // a letter: A (best) = low, so agreement is a negative ρ
      hbar("c-m1-g3", { labels: chk.map(x => `${x[0]} (n = ${x[1].n})`),
        sets: [{ label: "Compared with peers", data: chk.map(x => adj(x[1]) * x[1].spearman_peer_percentile) },
               { label: "One ranking without peers", data: chk.map(x => adj(x[1]) * x[1].spearman_global_baseline), kind: "guess" }],
        axis: "Agreement with the external rating (ρ, sign-adjusted)", max: 1,
        weak: chk.map(x => adj(x[1]) * x[1].spearman_peer_percentile <= adj(x[1]) * x[1].spearman_global_baseline) });
    }
  },
};

const weakTag = w => w ? ` ${pill("weak: does not beat baseline", "uncertain")}` : "";

function metricsM1(el, t) {
  const M = t.metrics.meters || {}, ext = t.metrics.external_validity_electricity || {};
  el.innerHTML = `<h2>Metrics by meter</h2><p class="sub">Rank stability compares 2016 and 2017 percentiles; band agreement is the share of buildings in the same band in 2017.</p>
    <div class="tablewrap"><table><thead><tr><th>Meter</th><th class="num">Assessed</th><th class="num">Spearman ρ 2016→2017</th><th class="num">Band agreement</th><th class="num">High-confidence agreement</th><th class="num">Check data</th></tr></thead><tbody>
    ${Object.entries(M).map(([m, v]) => `<tr><td>${esc(m)}${m === "solar" ? " " + pill("indicative only", "uncertain") : ""}</td><td class="num">${nf(v.assessed, 0)}</td><td class="num">${nfix(v.stability_spearman_2016_vs_2017, 3)}</td><td class="num">${pct(v.band_agreement_2017, 1)}</td><td class="num">${pct(v.band_agreement_2017_high_confidence, 1)}</td><td class="num">${nf((v.bands || {}).check_data || 0, 0)}</td></tr>`).join("")}
    </tbody></table></div>
    <h3 style="margin-top:14px">External checks vs the no-peer baseline (electricity)</h3>
    <div class="tablewrap"><table><thead><tr><th>Check</th><th class="num">n</th><th>Expected sign</th><th class="num">Peer percentile ρ</th><th class="num">No-peer baseline ρ</th></tr></thead><tbody>
    ${Object.entries(ext).map(([k, v]) => { const better = v.expected_sign === "positive" ? v.spearman_peer_percentile > v.spearman_global_baseline : v.spearman_peer_percentile < v.spearman_global_baseline;
      return `<tr class="${better ? "" : "weak"}"><td>${esc(k === "energystar_score_hog" ? "ENERGY STAR score (Hog)" : k === "rating_letter_uk_ie" ? "Letter rating A–G (UK/IE)" : k)}${better ? "" : weakTag(true)}</td><td class="num">${nf(v.n, 0)}</td><td>${esc(v.expected_sign)}</td><td class="num">${nfix(v.spearman_peer_percentile, 2)}</td><td class="num">${nfix(v.spearman_global_baseline, 2)}</td></tr>`; }).join("")}
    </tbody></table></div><p class="caveat">External ratings are checks only, never features or labels.</p>`;
}

function metricsM2(el, t) {
  const M = t.metrics, A = t.ablation || {};
  const rows = [];
  const vs = (x, p, q) => `${x} <span class="muted">vs ${p} / ${q}</span>`;
  METERS.filter(m => M[m]).forEach(m => ["1", "24"].forEach(h => {
    const x = (M[m][h] || {}).test; if (!x) return;
    const pb = x.per_building || {};
    const kwh = m === "electricity" ? x : (x.kwh_confirmed && x.kwh_confirmed.xgboost ? x.kwh_confirmed : null);
    const nm = pb.median_nmae || {}, cv = pb.median_cvrmse || {};
    const weak = !(nm.xgboost < nm.persistence);
    const mae = kwh ? `${vs(nf(kwh.xgboost.mae, 2), nf(kwh.persistence.mae, 2), nf(kwh.seasonal_naive.mae, 2))} <span class="small muted">kWh${m === "electricity" ? "" : `, ${nf(x.kwh_confirmed.series, 0)} series`}</span>`
      : `${vs(pct(nm.xgboost, 1), pct(nm.persistence, 1), pct(nm.seasonal_naive, 1))} <span class="small muted">of mean</span>`;
    rows.push(`<tr class="${weak ? "weak" : ""}"><td>${esc(m)}${m === "solar" ? " " + pill("indicative", "uncertain") : ""}${weakTag(weak)}</td><td>t+${h} h</td>
      <td class="num">${mae}</td>
      <td class="num">${vs(pct(cv.xgboost, 1), pct(cv.persistence, 1), pct(cv.seasonal_naive, 1))}</td>
      <td class="num">${pct(pb.share_buildings_xgb_beats_persistence_mae, 0)} <span class="muted">/ ${pct(pb.share_buildings_xgb_beats_seasonal_mae, 0)}</span></td><td class="num">${nf(x.buildings, 0)}</td></tr>`);
  }));
  const ab = [];
  const gs = (a, k) => a.gain_share_by_group && isNum(a.gain_share_by_group[k]) ? pct(a.gain_share_by_group[k], 0) : "—";
  METERS.filter(m => A[m]).forEach(m => { const v = A[m]; ["1", "24"].forEach(h => { const a = v[h]; if (!a) return;
    const ch = a.relative_change, better = isNum(ch) && ch < 0;
    ab.push(`<tr><td>${esc(m)}${m === "electricity" && v.sample_buildings ? ` <span class="muted small">(${nf(v.sample_buildings, 0)}-building sample)</span>` : ""}</td><td>t+${h} h</td><td class="num">${pct(a.test_median_nmae_base, 2)}</td><td class="num">${pct(a.test_median_nmae_full, 2)}</td>
      <td class="num">${isNum(ch) ? `${ch > 0 ? "+" : ""}${pct(ch, 1)} <span class="small ${better ? "" : "muted"}">${better ? "▼ better" : ch > 0 ? "▲ worse" : "same"}</span>` : "—"}</td>
      <td class="num">${gs(a, "cross-meter")}</td><td class="num">${gs(a, "weather")}</td><td class="num">${gs(a, "metadata")}${a.gain_share_by_group && a.gain_share_by_group["solar clear-sky"] ? ` <span class="muted small">+ clear-sky ${pct(a.gain_share_by_group["solar clear-sky"], 0)}</span>` : ""}</td></tr>`); }); });
  el.innerHTML = `<h2>Metrics by meter (2017 H2 test)</h2><p class="sub">Each cell: Model 2 <span class="muted">vs persistence / seasonal naive</span>. MAE is in kWh where the unit is confirmed (electricity; chilled and hot water at the checked sites, pooled over those series); elsewhere it is normalised: the median over buildings of MAE ÷ the building's mean use. CV(RMSE) is the median over buildings. Weak = the median normalised MAE does not beat persistence.</p>
    <div class="tablewrap"><table><thead><tr><th>Meter</th><th>Horizon</th><th class="num">MAE</th><th class="num">Median CV(RMSE)</th><th class="num">Buildings beating persistence / seasonal</th><th class="num">Buildings</th></tr></thead><tbody>${rows.join("") || `<tr><td colspan="6" class="muted">No metrics yet.</td></tr>`}</tbody></table></div>
    <h3 style="margin-top:14px">Feature ablation: current feature set vs new features</h3>
    <p class="sub">Current = the electricity model's features (own lags and 24-h statistics, 5 weather variables, calendar, 6 static columns). New = current + the building's other meters (cross-meter), precipitation and wind direction (weather), metadata with ≥ 10 % coverage plus missing flags and the meter set (metadata). Same rows, split and settings; only the features differ. Metric: median per-building nMAE on the 2017 H2 test. The gain-share columns say how much of the new model's split gain goes to each new group; they describe the model, the nMAE change is the measured effect.</p>
    <div class="tablewrap"><table><thead><tr><th>Meter</th><th>Horizon</th><th class="num">Current features</th><th class="num">+ new features</th><th class="num">Change</th><th class="num">Gain: cross-meter</th><th class="num">Gain: weather</th><th class="num">Gain: metadata</th></tr></thead><tbody>${ab.join("") || `<tr><td colspan="8" class="muted">Ablation not run yet.</td></tr>`}</tbody></table></div>
    <p class="caveat">Electricity: the ablation runs on a fixed 500-building sample and its full model is not saved, so no gain shares; the published electricity model keeps its current features.</p>
    <p class="caveat">Weather inputs are the observed values at the target hour, so day-ahead errors are optimistic compared with a real weather forecast.</p>`;
}

function metricsM3(el, t) {
  const M = t.metrics;
  const DET = [["iforest_residual (Model 3)", "Model 3"], ["time_of_week (baseline)", "Time-of-week MAD"], ["zscore_raw (baseline)", "Raw z-score"]];
  const TYPES = ["spike", "level_shift", "elevated_baseload", "weekend_operation"];
  const rows = [], notes = [];
  METERS.filter(m => M[m] && M[m].injection).forEach(m => {
    const v = M[m], inj = v.injection, hl = inj.hour_level, wd = inj.window_detection_rate || {};
    const f1 = (hl["iforest_residual (Model 3)"] || {}).f1;
    const weak = DET.slice(1).some(([k]) => hl[k] && hl[k].f1 >= f1);
    DET.forEach(([k, name], i) => { const b = hl[k] || {}, isM = i === 0;
      rows.push(`<tr class="${weak ? "weak" : ""}${i === 2 ? " grp-end" : ""}">${i === 0 ? `<td rowspan="3">${esc(m)}${m === "solar" ? " " + pill("indicative", "uncertain") : ""}${weakTag(weak)}<div class="small muted">${nf(inj.buildings, 0)} buildings · ${nf(inj.injected_windows, 0)} windows</div></td>` : ""}
        <td class="${isM ? "" : "muted"}" style="white-space:nowrap">${esc(name)}</td><td class="num">${isM ? `<b>${pct(b.f1, 1)}</b>` : pct(b.f1, 1)}</td><td class="num">${pct(b.flag_rate_clean_hours, 1)}</td>
        ${TYPES.map(x => `<td class="num">${pct((wd[k] || {})[x], 0)}</td>`).join("")}</tr>`); });
    if (v.transition_suppression) { const ts = v.transition_suppression;
      notes.push(`${esc(m)} ${pct(ts.f1_before, 1)} → ${pct(ts.f1_after, 1)} (${ts.kept ? "kept" : "not kept"})`); }
  });
  el.innerHTML = `<h2>Metrics by meter (synthetic injection, 2017 H2 test)</h2><p class="sub">Known anomalies of four types are injected into real test series. Hour F1 scores flagged hours against injected hours. The clean-hour flag rate is the share of non-injected hours flagged: the false-alarm load, lower is better. Window columns = share of injected windows of each type with at least one flagged hour. Weak = a baseline reaches Model 3's hour F1. Precision is a lower bound: genuine anomalies in the test series count as false positives.</p>
    <div class="tablewrap"><table class="grouped"><thead><tr><th>Meter</th><th>Detector</th><th class="num">Hour F1</th><th class="num">Flag rate, clean hours</th>${TYPES.map(x => `<th class="num">Window: ${esc(x.replace(/_/g, " "))}</th>`).join("")}</tr></thead><tbody>${rows.join("") || `<tr><td colspan="8" class="muted">No metrics yet.</td></tr>`}</tbody></table></div>
    ${notes.length ? `<p class="small" style="margin-top:10px">Transition suppression, hour F1 before → after (kept only if F1 does not drop): ${notes.join(" · ")}.</p>` : ""}`;
}

function metricsM4(el, t) {
  const C = t.metrics.changepoint || {}, rf = t.metrics.random_forest_drivers;
  el.innerHTML = `<h2>Metrics by meter (2017 H2 test)</h2><p class="sub">CV(RMSE) of daily use, median over buildings, against a 1P baseline (mean + weekend offset). Reliable = validation CV(RMSE) ≤ 30%.</p>
    <div class="tablewrap"><table><thead><tr><th>Meter</th><th class="num">Models</th><th class="num">Median CV(RMSE)</th><th class="num">1P baseline</th><th class="num">Buildings beating 1P</th><th class="num">Reliable</th></tr></thead><tbody>
    ${METERS.filter(m => C[m]).map(m => { const v = C[m], weak = !(v.median_test_cvrmse < v.median_test_baseline_cvrmse);
      return `<tr class="${weak ? "weak" : ""}"><td>${esc(m)}${m === "solar" ? " " + pill("indicative only", "uncertain") : ""}${weakTag(weak)}</td><td class="num">${nf(v.cards, 0)}</td><td class="num">${pct(v.median_test_cvrmse, 1)}</td><td class="num">${pct(v.median_test_baseline_cvrmse, 1)}</td><td class="num">${pct(v.share_beats_baseline_test, 0)}</td><td class="num">${pct(v["share_reliable_val_cvrmse_le_0.30"], 0)}</td></tr>`; }).join("")}
    </tbody></table></div>
    ${rf ? `<h3 style="margin-top:16px">Drivers of electricity intensity across buildings (Random Forest)</h3>
      <p class="sub">Daily electricity use per m² (log) from building and weather columns. Test R² ${nfix(rf.test.rf.r2, 3)} vs ${nfix(rf.test.peer_mean_baseline.r2, 3)} for the peer-mean baseline; median absolute error ${pct(rf.test.rf.median_abs_pct_error, 0)} vs ${pct(rf.test.peer_mean_baseline.median_abs_pct_error, 0)}. Bars: permutation importance on 2017 H1 = drop in R² when the column is shuffled (mean of 3 repeats). It describes the model's associations, not causes.</p>
      ${driverBars(t.rf_drivers || [])}` : ""}`;
}

function driverBars(D) {
  if (!D.length) return `<p class="muted small">Driver importances not available.</p>`;
  const max = Math.max(...D.map(d => d.importance_mean), 1e-9);
  return `<div class="bars" role="list">${D.map(d => { const v = d.importance_mean, w = v > 0 ? 100 * v / max : 0;
    return `<div class="row" role="listitem" title="${esc(d.feature)}: ${nfix(v, 4)} ± ${nfix(d.importance_std, 4)}"><span class="lab"><code>${esc(d.feature)}</code></span><div class="track"><div class="fill" style="width:${w.toFixed(1)}%"></div></div><span class="n">${v >= 0.0005 ? nfix(v, 3) : "≈ 0"}</span></div>`; }).join("")}</div>
    <p class="caveat">≈ 0 (including small negatives) = shuffling the column does not hurt the model. Weather drives use within a building over time (the change-point models above), not differences between buildings.</p>`;
}

// ================================================================== TAB M2: PREDICTION
const DEMO_WEEK = "2017-10-09";   // a Monday in the 2017 H2 test period; the live forecast defaults to the Wednesday 13:00 of the shown week
const hourLabel = s => { const d = new Date(s.replace(" ", "T")); return isNaN(d) ? s : d.toLocaleString("en-GB", { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }); };
const tickHours = labels => ({ maxRotation: 0, autoSkip: false, callback(v) { const l = labels[v] || ""; return l.endsWith(" 00:00") ? new Date(l.slice(0, 10) + "T12:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric" }) : null; } });

TAB.m2 = {
  tag: "Model 2", title: "Prediction",
  intro: ["It forecasts how much each meter will use in the next hour and at the same hour tomorrow, from the building's recent readings, its other meters, the weather and the calendar.",
          "A forecast is only worth having if it beats the simplest guess, “use will be the same as the last reading” (persistence), so every number below is shown next to that guess."],
  async see(el, { b, mi }) {
    const u = mi.unit || "native units", C = COLOR(), h = state.horizon;
    const start = state.start || DEMO_WEEK;
    el.innerHTML = `<div class="card s12">
      <div class="controls">
        <div><div class="muted small">Forecast made</div><div class="seg" role="group" aria-label="Horizon">
          <button data-h="1" aria-pressed="${h === 1}">1 hour ahead</button><button data-h="24" aria-pressed="${h === 24}">1 day ahead</button></div></div>
        <label>Week starting<input type="date" id="m2-start" min="2016-01-08" max="2017-12-25" value="${esc(start.slice(0, 10))}"></label>
        <button class="act" id="m2-go">Show week</button>
      </div>
      ${legendHtml([[`Actual use (${u})`, C.ink, "line"], [`Model 2 forecast, ${h === 1 ? "1 hour" : "1 day"} ahead`, C.model, "line"], [`Simple guess: ${h === 1 ? "last hour's" : "yesterday's same-hour"} reading`, C.guess, "dash"], ["Live forecast (run below)", C.model]])}
      <div class="chart"><canvas id="c-m2-week" role="img" aria-label="Hourly actual use, forecast and simple guess for one week"></canvas></div>
      <p class="sub small" id="m2-acc" style="margin-top:8px"></p></div>
      <div class="card s12 panel-run"><h3>Run a live forecast</h3>
        <p class="sub small">Sends this building's stored readings and weather up to the forecast time to the live service (<code>POST /api/v1/predict/energy</code>) and puts its answer on the chart next to the stored forecast for the same hour.</p>
        <div class="controls"><label>Hour to forecast<input type="datetime-local" id="m2-t" step="3600"></label><button class="act" id="m2-run">Run live forecast</button></div>
        <div class="result" id="m2-out"></div></div>`;
    el.querySelectorAll(".seg button").forEach(x => x.addEventListener("click", () => { state.horizon = Number(x.dataset.h); viewModel(document.getElementById("v-m2"), "m2"); }));
    document.getElementById("m2-go").onclick = () => { state.start = document.getElementById("m2-start").value || null; TAB.m2.see(el, { b, mi }); };
    const q = new URLSearchParams({ meter: state.meter, horizon: h, days: 7, start });
    const s = await api(`/api/site/series/${encodeURIComponent(b.building_id)}?${q}`);
    const labels = s.rows.map(r => r.timestamp), has = s.prediction_available && s.rows.some(r => isNum(r.xgboost));
    const live = Array(labels.length).fill(null);
    const draw = () => chart("c-m2-week", { type: "line",
      data: { labels, datasets: [
        { label: "Actual", data: s.rows.map(r => r.actual), borderColor: C.ink, borderWidth: 1.6, pointRadius: 0 },
        ...(has ? [{ label: "Forecast", data: s.rows.map(r => r.xgboost), borderColor: C.model, borderWidth: 2.2, pointRadius: 0 },
                   { label: "Simple guess", data: s.rows.map(r => r.persistence), borderColor: C.guess, borderWidth: 1.4, borderDash: [5, 4], pointRadius: 0 }] : []),
        { label: "Live forecast", data: live, borderColor: css("--panel"), backgroundColor: C.model, pointRadius: live.map(v => isNum(v) ? 7 : 0), pointStyle: "rectRot", showLine: false }] },
      options: { interaction: { mode: "index", intersect: false },
        plugins: { tooltip: { filter: c => isNum(c.raw), callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${nf(c.raw, 1)} ${u}` } } },
        scales: { x: { ticks: tickHours(labels), grid: { display: false } }, y: { beginAtZero: true, title: { display: true, text: `${state.meter} per hour (${u})` } } } } });
    draw();
    const a = (b.accuracy[state.meter] || {})[`m2_h${h}`], acc = document.getElementById("m2-acc");
    if (!has) acc.textContent = `No stored ${state.meter} forecast for this building in this deployment.`;
    else if (a && mi.kwh_confirmed) acc.innerHTML = `Over the whole 2017 H2 test period, this building's forecast is off by <b>${nf(a.xgboost_mae, 1)} kWh</b> per hour on average; the simple guess is off by ${nf(a.persistence_mae, 1)} kWh.`;
    else if (a) acc.innerHTML = `Over the whole 2017 H2 test period, this building's forecast is off by <b>${pct(a.xgboost_nmae, 1)}</b> of its average use; the simple guess is off by ${pct(a.persistence_nmae, 1)} (this unit is not confirmed as kWh, so errors are shown relative to normal use).`;
    // live forecast: electricity, the hour defaults to the Wednesday 13:00 of the shown week
    const t0 = new Date(s.start.slice(0, 10) + "T13:00"); t0.setDate(t0.getDate() + 2);
    const pad = n => String(n).padStart(2, "0");
    const tIn = document.getElementById("m2-t"), out = document.getElementById("m2-out"), btn = document.getElementById("m2-run");
    tIn.value = `${t0.getFullYear()}-${pad(t0.getMonth() + 1)}-${pad(t0.getDate())}T13:00`;
    if (state.meter !== "electricity") { btn.disabled = true; out.innerHTML = `<p class="notice">The live forecast on this page runs the electricity model; pick the electricity meter above. The service also serves the other meters' models, but they need every other meter's readings as inputs.</p>`; return; }
    btn.onclick = async () => {
      const t = tIn.value.replace("T", " ");
      btn.disabled = true; out.innerHTML = `<span class="muted">Running…</span>`;
      try {
        const fi = await api(`/api/site/forecast-input/${encodeURIComponent(b.building_id)}?target=${encodeURIComponent(t)}&horizon=${h}`);
        const r = await api("/api/v1/predict/energy", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(fi.predict) });
        const i = labels.indexOf(t.slice(0, 13) + ":00");
        if (i >= 0) { live.fill(null); live[i] = r.prediction_kwh; draw(); }
        const st = fi.stored, diff = st ? Math.abs(r.prediction_kwh - st.prediction_kwh) : null;
        out.innerHTML = `<p class="hl-s" style="margin:0">Live forecast for ${esc(hourLabel(t))}, made ${h === 1 ? "1 hour" : "1 day"} earlier: <b>${nf(r.prediction_kwh, 1)} kWh</b>.
          ${st ? `The stored forecast for that hour is ${nf(st.prediction_kwh, 1)} kWh: ${diff < 0.05 ? "<b>the same</b>" : `a difference of ${nf(diff, 2)} kWh`}. Actual use was ${nf(st.actual_kwh, 1)} kWh; the simple guess was ${nf(r.baselines.persistence_kwh, 1)} kWh.` : "No stored forecast for that hour to compare with."}
          ${i < 0 ? `<span class="muted">(That hour is outside the week shown.)</span>` : ""}</p>
          <p class="tech">${esc(r.model.name)} ${esc(r.model.version || r.model.source)}${r.missing_inputs.length ? ` · missing inputs: ${esc(r.missing_inputs.join(", "))}` : ""}</p>`;
      } catch (e) {
        out.innerHTML = `<p class="notice err">The live service could not answer (${esc(e.message)}).</p>`;
      } finally { btn.disabled = false; }
    };
  },
  good(el, t) {
    const h = String(state.horizon), C = COLOR(), M = t.metrics, A = t.ablation || {};
    const ms = METERS.filter(m => M[m] && M[m][h] && M[m][h].test);
    const pb = m => M[m][h].test.per_building || {};
    const nm = (m, k) => (pb(m).median_nmae || {})[k];
    const weak = ms.map(m => !(nm(m, "xgboost") < nm(m, "persistence")));
    const e = (M.electricity || {})[h], et = e && e.test;
    const sel = ms.includes(state.meter) ? state.meter : "electricity";
    const ahead = h === "1" ? "one hour" : "one day", guess = h === "1" ? "repeating the last hour" : "repeating the reading from 24 hours earlier";
    const abm = METERS.filter(m => A[m] && A[m][h] && isNum(A[m][h].test_median_nmae_base));
    const better = abm.filter(m => A[m][h].relative_change < 0).length;
    const asel = A[state.meter] && A[state.meter][h] ? state.meter : "electricity", ea = (A[asel] || {})[h];
    el.innerHTML =
      (sel !== "electricity" ? headline("c-m2-g1", `${esc(sel[0].toUpperCase() + sel.slice(1))} forecasts ${ahead} ahead are off by <b>${pct(nm(sel, "xgboost"), 1)}</b> of normal use for a typical building; just ${guess} is off by ${pct(nm(sel, "persistence"), 1)}.`,
        `Median nMAE per building, by meter, t+${h} h`, "nmae", legendHtml([["Model 2", C.model], ["Simple guess (persistence)", C.guess]]))
      : et ? headline("c-m2-g1", `Electricity forecasts ${ahead} ahead are off by <b>${nf(et.xgboost.mae, 1)} kWh</b> per building-hour on average; just ${guess} is off by ${nf(et.persistence.mae, 1)} kWh. For a typical building that is ${pct(nm("electricity", "xgboost"), 1)} of its normal use, against ${pct(nm("electricity", "persistence"), 1)} for the guess.`,
        `MAE (kWh, electricity) · median nMAE per building, by meter, t+${h} h`, "nmae",
        legendHtml([["Model 2", C.model], ["Simple guess (persistence)", C.guess]])) : "")
      + headline("c-m2-g2", `The forecast beats the simple guess in <b>${pct(pb(sel).share_buildings_xgb_beats_persistence_mae, 0)}</b> of ${esc(sel)} buildings (${ahead} ahead).`,
        "Share of buildings where the model's MAE < persistence MAE, by meter", "share", legendHtml([["Model 2", C.model], ["Half of the buildings", C.ink, "dash"]]))
      + (abm.length ? headline("c-m2-g3", `Giving the model the building's other meters, more weather and building details lowered the typical error for <b>${better} of ${abm.length}</b> meters${ea ? `; for ${esc(asel)} it went from ${pct(ea.test_median_nmae_base, 2)} to <b>${pct(ea.test_median_nmae_full, 2)}</b> of normal use` : ""} (${ahead} ahead). “No gain” marks meters where the extra inputs did not help.`,
        "Feature ablation: median nMAE, current vs + cross-meter, weather and metadata features", "ablation",
        legendHtml([["With the other meters, weather and metadata", C.model], ["Without them (current inputs)", C.guess]])) : "")
      + `<div class="card s12"><p class="caveat">Errors are relative to each building's normal use (nMAE), so meters in different units can sit on one chart: chilled and hot water are kWh at the checked sites and native units elsewhere; steam, gas, water and irrigation are native units. Solar is indicative only. Weak = the model does not beat the simple guess on this measure. The forecasts use the weather actually observed at the target hour, so day-ahead errors are a little optimistic compared with a real weather forecast.</p></div>`;
    hbar("c-m2-g1", { labels: ms, sets: [{ label: "Model 2", data: ms.map(m => nm(m, "xgboost")) }, { label: "Simple guess", data: ms.map(m => nm(m, "persistence")), kind: "guess" }],
      fmt: v => pct(v, 0), axis: "Typical error, % of the building's normal use (lower is better)", weak });
    hbar("c-m2-g2", { labels: ms, sets: [{ label: "Buildings where the model wins", data: ms.map(m => pb(m).share_buildings_xgb_beats_persistence_mae) }],
      fmt: v => pct(v, 0), axis: "Buildings where the model beats the simple guess", max: 1, weak: ms.map(m => pb(m).share_buildings_xgb_beats_persistence_mae < 0.5), ref: { value: 0.5, label: "half" } });
    if (abm.length) hbar("c-m2-g3", { labels: abm.map(m => m === "electricity" && A[m].sample_buildings ? `electricity (${A[m].sample_buildings}-bldg sample)` : m),
      sets: [{ label: "With them", data: abm.map(m => A[m][h].test_median_nmae_full) }, { label: "Without them", data: abm.map(m => A[m][h].test_median_nmae_base), kind: "guess" }],
      fmt: v => pct(v, 0), axis: "Typical error, % of normal use (lower is better)", weak: abm.map(m => !(A[m][h].relative_change < 0)), weakText: "no gain" });
  },
};

// ================================================================== TAB M3: ANOMALIES
const EP_LABEL = t => String(t || "").replace(/_/g, " ");
const INJECT = {   // what models/anomaly/train.py inject() plants (same formulas; scale = the building's 2016 mean hourly use)
  spike: ["Spike", "use raised by 1.5 × the building's 2016 average hour, for 2 hours"],
  level_shift: ["Level shift", "use multiplied by 1.4 for 3 days"],
  elevated_baseload: ["Night baseload", "0.6 × the 2016 average hour added to every night hour (00–06) for 5 nights"],
  weekend_operation: ["Weekend operation", "Saturday 08:00–18:00 replaced by Friday's daytime use"],
};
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
const hourKey = ts => String(ts).slice(0, 13).replace("T", " ") + ":00";
const alpha = (hex, a) => hex.startsWith("#") && hex.length === 7 ? hex + Math.round(a * 255).toString(16).padStart(2, "0") : hex;

TAB.m3 = {
  tag: "Model 3", title: "Anomalies",
  intro: ["It watches each meter for hours where use departs from what Model 2 expected, given the time, the weather and the building's other meters, and groups them into episodes: a spike, a drop, a level shift, high night-time baseload, weekend operation.",
          "There are no labelled anomalies in this dataset, so it is tested by planting known anomalies into real readings and checking which ones it finds."],
  async see(el, { b, mi }, t) {
    const u = mi.unit || "native units", C = COLOR();
    el.innerHTML = `<div class="card s12"><h3>What it flagged on this building</h3>
        <div class="controls"><label>Week starting<input type="date" id="m3-start" min="2016-01-08" max="2017-12-25"></label><button class="act" id="m3-go">Show week</button></div>
        <p class="hl-s" id="m3-sum"></p>
        ${legendHtml([[`Actual use (${u})`, C.ink, "line"], ["What Model 2 expected", C.guess, "dash"], ["Episode found by Model 3", alpha(C.model, .28)], ["Live check: flagged hour", C.model]])}
        <div class="chart"><canvas id="c-m3-week" role="img" aria-label="Hourly use with anomaly episodes shaded"></canvas></div>
        <div class="controls" style="margin-top:10px"><button class="act" id="m3-run">Run live check</button><span class="small muted">Scores the week shown with the live service (<code>POST /api/v1/score/anomaly</code>).</span></div>
        <div class="result" id="m3-out"></div></div>
      <div class="card s12"><h3>Worked example: plant an anomaly and see if it is found</h3>
        <div class="seg typesel" role="group" aria-label="Anomaly type">${Object.entries(INJECT).map(([k, [l]]) => `<button data-k="${k}" aria-pressed="${k === (state.inject || "level_shift")}">${l}</button>`).join("")}</div>
        <p class="hl-s" id="m3-inj-sum">Planting…</p>
        ${legendHtml([["Real reading", C.guess, "line"], ["After planting", C.ink, "line"], ["Planted hours", alpha(css("--warning"), .3)], ["Flagged by Model 3 after planting", C.model], ["Flagged before planting", C.guess]])}
        <div class="chart"><canvas id="c-m3-inj" role="img" aria-label="Series before and after planting an anomaly, with flagged hours"></canvas></div>
        <p class="caveat">The same planting code and seed as the accuracy test below (models/anomaly/train.py), applied to this building's 2017 H2 readings; both series are scored by the live service.</p></div>`;
    // --- week with stored episodes
    const q = new URLSearchParams({ meter: state.meter, horizon: 1, days: 7 });
    if (state.start) q.set("start", state.start);
    const s = await api(`/api/site/series/${encodeURIComponent(b.building_id)}?${q}`);
    document.getElementById("m3-start").value = s.start.slice(0, 10);
    document.getElementById("m3-go").onclick = () => { state.start = document.getElementById("m3-start").value || null; TAB.m3.see(el, { b, mi }, t); };
    const labels = s.rows.map(r => r.timestamp), live = Array(labels.length).fill(null);
    const items = s.episodes.map(e => ({ start: hourKey(e.start), end: hourKey(e.end), label: `${EP_LABEL(e.type)} · ${e.severity}`, color: alpha(C.model, e.severity === "high" ? .32 : e.severity === "medium" ? .22 : .13) }));
    const draw = () => chart("c-m3-week", { type: "line", plugins: [spanPlugin],
      data: { labels, datasets: [
        { label: "Actual", data: s.rows.map(r => r.actual), borderColor: C.ink, borderWidth: 1.6, pointRadius: 0 },
        { label: "Expected (Model 2)", data: s.rows.map(r => r.xgboost), borderColor: C.guess, borderWidth: 1.3, borderDash: [5, 4], pointRadius: 0 },
        { label: "Live check: flagged", data: live, backgroundColor: C.model, borderColor: css("--panel"), pointRadius: live.map(v => isNum(v) ? 4.5 : 0), showLine: false }] },
      options: { interaction: { mode: "index", intersect: false }, layout: { padding: { top: 30 } },
        plugins: { spans: { items }, tooltip: { filter: c => isNum(c.raw), callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${nf(c.raw, 1)} ${u}` } } },
        scales: { x: { ticks: tickHours(labels), grid: { display: false } }, y: { beginAtZero: true, title: { display: true, text: `${state.meter} per hour (${u})` } } } } });
    draw();
    const types = {}; s.episodes.forEach(e => { types[EP_LABEL(e.type)] = (types[EP_LABEL(e.type)] || 0) + 1; });
    document.getElementById("m3-sum").innerHTML = !s.episodes_total && !mi.anomaly
      ? `No Model 3 detector for ${esc(state.meter)} in this building (it needs enough 2016 data).`
      : `In this week Model 3 found <b>${plural(s.episodes.length, "episode")}</b>${s.episodes.length ? ": " + Object.entries(types).map(([k, n]) => `${n} ${esc(k)}${n > 1 ? "s" : ""}`).join(", ") : ""}. Over the 2017 H2 test period it found ${plural(s.episodes_test, "episode")} for this meter.`;
    // --- live check of the week shown (electricity)
    const run = document.getElementById("m3-run"), out = document.getElementById("m3-out");
    if (state.meter !== "electricity") { run.disabled = true; out.innerHTML = `<p class="notice">The live check on this page runs the electricity detector; pick the electricity meter above.</p>`; }
    else run.onclick = async () => {
      run.disabled = true; out.innerHTML = `<span class="muted">Scoring ${labels.length} hours…</span>`;
      try {
        const end = labels[labels.length - 1];
        const fi = await api(`/api/site/forecast-input/${encodeURIComponent(b.building_id)}?target=${encodeURIComponent(end)}&horizon=1&window_hours=${labels.length}`);
        const r = await api("/api/v1/score/anomaly", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(fi.anomaly) });
        live.fill(null);
        r.hours.forEach(hh => { const i = labels.indexOf(hourKey(hh.timestamp)); if (i >= 0 && hh.is_anomaly) live[i] = hh.actual_kwh; });
        draw();
        const key = e => `${hourKey(e.start)}|${hourKey(e.end)}|${e.type}`;
        const stored = new Set(s.episodes.map(key)), same = r.episodes.filter(e => stored.has(key(e))).length;
        out.innerHTML = `<p class="hl-s" style="margin:0">Live check: <b>${plural(r.flagged_hours, "flagged hour")}</b> of ${nf(r.hours_scored, 0)} (${pct(r.flag_rate, 1)}), in ${plural(r.episodes.length, "episode")}${r.episodes.length ? " (" + r.episodes.map(e => `${esc(EP_LABEL(e.type))} ${esc(hourLabel(hourKey(e.start)))}`).join("; ") + ")" : ""}.
          ${same} of them ${same === 1 ? "is" : "are"} identical to a stored episode (same start, end and type)${r.episodes.length - same ? "; episodes touching the edge of the week can differ, because the stored run scored the whole period at once" : ""}.</p>
          <p class="tech">${esc(r.model.name)} ${esc(r.model.version || r.model.source)}</p>`;
      } catch (e) { out.innerHTML = `<p class="notice err">The live service could not answer (${esc(e.message)}).</p>`; }
      finally { run.disabled = false; }
    };
    // --- worked example
    const showInj = async kind => {
      state.inject = kind;
      el.querySelectorAll(".typesel button").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.k === kind)));
      const sum = document.getElementById("m3-inj-sum");
      sum.textContent = "Planting and scoring…";
      let d;
      try { d = await once(`inj:${b.building_id}:${state.meter}:${kind}`, () => api(`/api/site/m3/injection/${encodeURIComponent(b.building_id)}?meter=${state.meter}&type=${kind}`)); }
      catch (e) { sum.innerHTML = `${esc(e.message)}.`; chart("c-m3-inj", { type: "line", data: { labels: [], datasets: [] } }); return; }
      const L = d.rows.map(r => r.timestamp), fa = new Set(d.after.hours.filter(x => x.flag).map(x => x.timestamp)), fb = new Set(d.before.hours.filter(x => x.flag).map(x => x.timestamp));
      const planted = d.rows.filter(r => r.planted).map(r => r.timestamp);
      const other = [...fa].filter(x => !planted.includes(x)).length;
      sum.innerHTML = `Planted: <b>${esc(INJECT[kind][0].toLowerCase())}</b>, ${esc(INJECT[kind][1])}. Model 3 flagged <b>${d.caught_hours} of the ${d.planted_hours} planted hours</b>${d.caught_hours ? "" : " (it missed this one)"}, plus ${plural(other, "other hour")} in this week. On the untouched readings it flagged ${plural(d.before.flagged, "hour")} in the same week.`;
      const runs = []; let r0 = null;   // contiguous planted runs -> shaded spans
      L.forEach((x, i) => { const p = d.rows[i].planted; if (p && r0 === null) r0 = x; if ((!p || i === L.length - 1) && r0 !== null) { runs.push({ start: r0, end: p ? x : L[i - 1], color: alpha(css("--warning"), .18) }); r0 = null; } });
      chart("c-m3-inj", { type: "line", plugins: [spanPlugin],
        data: { labels: L, datasets: [
          { label: "Real reading", data: d.rows.map(r => r.original), borderColor: C.guess, borderWidth: 1.4, pointRadius: 0 },
          { label: "After planting", data: d.rows.map(r => r.injected), borderColor: C.ink, borderWidth: 1.6, pointRadius: 0 },
          { label: "Flagged after planting", data: d.rows.map(r => fa.has(r.timestamp) ? r.injected : null), backgroundColor: C.model, borderColor: css("--panel"), pointRadius: 4.5, showLine: false },
          { label: "Flagged before planting", data: d.rows.map(r => fb.has(r.timestamp) ? r.original : null), backgroundColor: C.guess, pointRadius: 3, pointStyle: "rect", showLine: false }] },
        options: { interaction: { mode: "index", intersect: false },
          plugins: { spans: { items: runs }, tooltip: { filter: c => isNum(c.raw), callbacks: { title: c => hourLabel(c[0].label), label: c => `${c.dataset.label}: ${nf(c.raw, 1)} ${d.unit}` } } },
          scales: { x: { ticks: tickHours(L), grid: { display: false } }, y: { beginAtZero: true, title: { display: true, text: `${state.meter} per hour (${d.unit})` } } } } });
    };
    el.querySelectorAll(".typesel button").forEach(x => x.addEventListener("click", () => showInj(x.dataset.k)));
    showInj(state.inject || "level_shift");
  },
  good(el, t) {
    const M = t.metrics, C = COLOR();
    const DET = [["iforest_residual (Model 3)", "Model 3", "model"], ["time_of_week (baseline)", "Simple rule: unusual for this hour of the week", "guess"], ["zscore_raw (baseline)", "Simple rule: unusually high or low reading", "guess2"]];
    const ms = METERS.filter(m => M[m] && M[m].injection && M[m].injection.hour_level);
    const sel = ms.includes(state.meter) ? state.meter : "electricity", inj = (M[sel] || {}).injection || {};
    const wd = inj.window_detection_rate || {}, TYPES = Object.keys(INJECT);
    const best = k => Math.max(...DET.slice(1).map(([d]) => (wd[d] || {})[k] ?? -1));
    const hl = m => M[m].injection.hour_level, f1 = (m, d) => (hl(m)[d] || {}).f1;
    const fr = (m, d) => (hl(m)[d] || {}).flag_rate_clean_hours;
    const m3 = DET[0][0], frE = fr(sel, m3);
    const legend = legendHtml(DET.map(([, l, k]) => [l, C[k]]));
    el.innerHTML =
      headline("c-m3-g1", `Of the anomalies planted in ${nf(inj.buildings, 0)} ${esc(sel)} buildings, Model 3 noticed ${TYPES.map(k => `<b>${pct((wd[m3] || {})[k], 0)}</b> of ${esc(INJECT[k][0].toLowerCase())}s`).join(", ")}.`,
        `Window detection rate by anomaly type, ${sel}`, "window", legend)
      + headline("c-m3-g2", `On normal hours it raises an alarm on <b>${pct(frE, 1)}</b> of ${esc(sel)} hours${isNum(frE) && frE > 0 ? ` (about 1 hour in ${nf(1 / frE, 0)})` : ""}. ${DET.slice(1).map(([d, l]) => { const v = fr(sel, d); return isNum(v) && isNum(frE) ? `The rule “${esc(l.replace("Simple rule: ", ""))}” ${v > frE ? `raises more (${pct(v, 1)})` : `raises fewer (${pct(v, 1)}) but notices fewer planted anomalies`}.` : ""; }).join(" ")}`,
        "Flag rate on clean (not planted) hours, by meter", "falarm", legend)
      + headline("c-m3-g3", `Combining catches and false alarms into one score, Model 3 reaches <b>${nfix(f1(sel, m3), 2)}</b> for ${esc(sel)}, against ${nfix(f1(sel, DET[1][0]), 2)} and ${nfix(f1(sel, DET[2][0]), 2)} for the two simple rules.`,
        "Hour-level F1 on planted anomalies, by meter", "f1", legend)
      + `<div class="card s12"><p class="caveat">Tested on the 2017 H2 readings. Genuine anomalies already in those readings count as false alarms, so the false-alarm rate is an upper bound and precision a lower bound. Weak = a simple rule does at least as well as Model 3. Solar is indicative only.</p></div>`;
    hbar("c-m3-g1", { labels: TYPES.map(k => INJECT[k][0]), sets: DET.map(([d, l, k]) => ({ label: l, data: TYPES.map(x => (wd[d] || {})[x]), kind: k })),
      fmt: v => pct(v, 0), axis: "Planted anomalies noticed (at least one flagged hour)", max: 1, weak: TYPES.map(k => best(k) >= (wd[m3] || {})[k]) });
    hbar("c-m3-g2", { labels: ms, sets: DET.map(([d, l, k]) => ({ label: l, data: ms.map(m => fr(m, d)), kind: k })),
      fmt: v => pct(v, 1), axis: "Normal hours flagged (false alarms, lower is better)" });
    hbar("c-m3-g3", { labels: ms, sets: DET.map(([d, l, k]) => ({ label: l, data: ms.map(m => f1(m, d)), kind: k })),
      fmt: v => nfix(v, 2), axis: "F1 score (1 = perfect)", weak: ms.map(m => DET.slice(1).some(([d]) => f1(m, d) >= f1(m, m3))) });
  },
};

// ================================================================== TAB M4: PERFORMANCE
const FORM = { "1P": "flat: use does not depend on the outdoor temperature", "3PH": "use rises as it gets colder (heating)", "3PC": "use rises as it gets warmer (cooling)", "5P": "use rises when it is cold and when it is warm (heating and cooling)" };

TAB.m4 = {
  tag: "Model 4", title: "Performance",
  intro: ["It learns how each meter's daily use depends on the outdoor temperature: a flat part that is always there (baseload) and extra use for heating below a balance temperature or cooling above one.",
          "With that baseline it separates weather-driven use from everything else and compares operating habits, such as night-time and weekend use, with similar buildings."],
  async see(el, { b, mi }) {
    const p = b.performance.find(r => r.meter_type === state.meter), u = mi.unit || "native units", C = COLOR();
    if (!p) { el.innerHTML = notAvail(`No performance model for ${state.meter} in this building: it needs at least 180 valid days in 2016${state.meter === "solar" ? ", and solar is generation" : ""}.`); return; }
    const pctOr = v => isNum(v) ? pct(v, 0) : "—";
    const heat = isNum(p.heating_share) ? p.heating_share : 0, cool = isNum(p.cooling_share) ? p.cooling_share : 0, rest = Math.max(0, 1 - heat - cool);
    const kp = [["Night use vs day use", p.night_to_day_ratio, p.night_to_day_ratio_peer_p75, p.flag_high_after_hours, "night-time (after-hours) use"],
                ["Weekend use vs weekday use", p.weekend_to_weekday_ratio, p.weekend_to_weekday_ratio_peer_p75, p.flag_weekend_operation, "weekend use"],
                ["Baseload vs average use", p.baseload_ratio, p.baseload_ratio_peer_p75, p.flag_high_baseload, "always-on baseload"]];
    const flagged = kp.filter(k => k[3]).map(k => k[4]);
    el.innerHTML = `<div class="card s12"><p class="hl-s">${esc(b.building_id)}'s ${esc(state.meter)} follows this pattern: <b>${esc(FORM[p.model_form] || p.model_form)}</b> <span class="small muted">(${esc(p.model_form)} change-point model)</span>.
        ${isNum(p.heating_balance_c) ? `Heating use starts below about <b>${nf(p.heating_balance_c, 0)} °C</b>.` : ""} ${isNum(p.cooling_balance_c) ? `Cooling use starts above about <b>${nf(p.cooling_balance_c, 0)} °C</b>.` : ""}
        On 2017 H2 days it is off by ${pct(p.test_cvrmse, 0)} of normal use, against ${pct(p.test_baseline_cvrmse, 0)} for a flat average${p.model_reliable ? "" : `; <b>not reliable</b> for this building (error above 30% on 2017 H1), so it is not used for recommendations`}.</p></div>
      <div class="card s7"><h3>Daily use against outdoor temperature</h3>
        ${legendHtml([[`One day, 2016 (${u}/day)`, C.guess], ["One day, 2017", alpha(C.guess, .45)], ["Model 4 line, weekdays", C.model, "line"], ...(p.weekend_offset_daily ? [["weekends", C.model, "dash"]] : []), ["Balance temperature", C.ink, "dash"]])}
        <div class="chart"><canvas id="c-m4-cp" role="img" aria-label="Daily use against daily mean outdoor temperature with the fitted change-point line"></canvas></div></div>
      <div class="card s5"><h3>Where a normal year's use goes</h3>
        <div class="stack" role="img" aria-label="Not weather-driven ${pctOr(rest)}, heating ${pctOr(heat)}, cooling ${pctOr(cool)}">
          ${[[rest, "--ink-3", "Not weather-driven"], [heat, "--s2", "Heating"], [cool, "--s1", "Cooling"]].filter(x => x[0] > 0.004).map(([v, c, l]) => `<div style="width:${(100 * v).toFixed(1)}%;background:var(${c})" title="${l} ${pct(v, 0)}">${v >= .12 ? pct(v, 0) : ""}</div>`).join("")}</div>
        ${legendHtml([[`Not weather-driven (baseload, incl. the weekend difference) ${pctOr(rest)}`, css("--ink-3")], [`Heating ${pctOr(heat)}`, css("--s2")], [`Cooling ${pctOr(cool)}`, css("--s1")]])}
        <p class="caveat">Modelled use over a year of typical temperatures for the site (weather-normalised), split by the change-point line.</p>
        <h3 style="margin-top:18px">Operating habits vs similar buildings</h3>
        ${kp.map(([l, v, p75, f]) => { const mx = Math.max(isNum(v) ? v : 0, isNum(p75) ? p75 : 0) * 1.25 || 1;
          return `<div class="kbar"><span>${esc(l)}${f ? ` ${pill("high", "medium")}` : ""}</span><div class="track" role="img" aria-label="${esc(l)} ${nfix(v, 2)}, peer 75th percentile ${nfix(p75, 2)}">
            <div class="fill" style="width:${isNum(v) ? (100 * v / mx).toFixed(1) : 0}%"></div>${isNum(p75) ? `<div class="p75" style="left:${(100 * p75 / mx).toFixed(1)}%"></div>` : ""}</div>
            <span class="n">${nfix(v, 2)} <span class="muted">· peers ${nfix(p75, 2)}</span></span></div>`; }).join("")}
        ${legendHtml([["This building", C.model], ["3 in 4 similar buildings are at or below this line (75th percentile)", css("--ink-2"), "dash"]])}
        <p class="sub small">${flagged.length ? `Flagged: ${esc(flagged.join(", "))} is higher than for 3 in 4 similar buildings.` : "No habit is above the 75th percentile of similar buildings."}</p></div>`;
    const d = await once(`daily:${b.building_id}`, () => api(`/api/building/${encodeURIComponent(b.building_id)}/daily`));
    const col = `${state.meter}_total`, rows = d.rows.filter(r => isNum(r[col]) && isNum(r.temp_mean_c));
    const pts = y => rows.filter(r => r.date.startsWith(y)).map(r => ({ x: r.temp_mean_c, y: r[col] }));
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
        { label: "2016", data: pts("2016"), backgroundColor: C.guess, pointRadius: 2.2, order: 3 },
        { label: "2017", data: pts("2017"), backgroundColor: alpha(C.guess, .45), pointRadius: 2.2, order: 4 },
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
    const exc = new Set((t.gates || []).filter(g => g.known_exception).map(g => (METERS.find(m => g.id.includes(`_${m}_`)) || "")));
    el.innerHTML =
      headline("c-m4-g1", `Knowing the outdoor temperature, Model 4 predicts a typical ${esc(sel)} day to within <b>${pct(e.median_test_cvrmse, 0)}</b> of normal use (2017 H2 days it never saw); a flat average with a weekend adjustment is off by ${pct(e.median_test_baseline_cvrmse, 0)}.`,
        "Median test CV(RMSE) per building vs the 1P baseline, by meter", "cvrmse",
        legendHtml([["Model 4", C.model], ["Simple guess: flat average (1P)", C.guess]]))
      + headline("c-m4-g2", `For <b>${pct(e["share_reliable_val_cvrmse_le_0.30"], 0)}</b> of ${esc(sel)} buildings the temperature model is reliable (error at most 30% on 2017 H1), so its weather and baseload findings are used in the recommendations.`,
        "Share of buildings with validation CV(RMSE) ≤ 30% (reliable), by meter", "reliable", legendHtml([["Model 4", C.model]]))
      + `<div class="card s12"><p class="caveat">Weak = the temperature model does not beat the flat average for that meter${exc.size ? `; ${[...exc].filter(Boolean).map(esc).join(" and ")} ${exc.size > 1 ? "are" : "is a"} documented known exception${exc.size > 1 ? "s" : ""}: their use hardly depends on the weather` : ""}. Errors are relative to normal use, so meters in different units can be compared. Solar is indicative only.</p></div>`;
    hbar("c-m4-g1", { labels: ms, sets: [{ label: "Model 4", data: ms.map(m => Cp[m].median_test_cvrmse) }, { label: "Flat average (1P)", data: ms.map(m => Cp[m].median_test_baseline_cvrmse), kind: "guess" }],
      fmt: v => pct(v, 0), axis: "Typical daily error, % of normal use (lower is better)", weak });
    hbar("c-m4-g2", { labels: ms, sets: [{ label: "Reliable buildings", data: ms.map(m => Cp[m]["share_reliable_val_cvrmse_le_0.30"]) }],
      fmt: v => pct(v, 0), axis: "Buildings where the temperature model is reliable", max: 1 });
  },
};

// ================================================================== FOOTER
async function renderFooter() {
  const f = await api("/api/site/footer");
  const pass = f.checks.filter(c => c.passed).length;
  document.getElementById("foot").innerHTML = `<div class="card"><h2>Data and reproducibility</h2>
    <div class="grid" style="margin-top:8px">
      <div class="s4"><h3>Data checks: ${pass} of ${f.checks.length} pass</h3><div class="checks">${f.checks.map(c => `<span class="${c.passed ? "ok" : "no"}">${esc(c.id.replace(/_/g, " "))}</span>`).join("")}</div></div>
      <div class="s5"><h3>Meter coverage</h3><div class="tablewrap"><table><thead><tr><th>Meter</th><th>Unit</th><th class="num">Buildings</th><th class="num">Sites</th><th class="num">Observed 2017 H2</th></tr></thead><tbody>
        ${f.meters.map(m => `<tr><td>${esc(m.meter)}</td><td class="small muted"${m.kwh_sites && m.kwh_sites.length ? ` title="kWh at ${esc(m.kwh_sites.join(", "))}"` : ""}>${(m.unit_label || (m.unit === "kWh" ? "kWh" : "native")).split(", ").map(x => `<span style="white-space:nowrap">${esc(x)}</span>`).join(",<br>")}</td><td class="num">${nf(m.buildings, 0)}</td><td class="num">${nf(m.sites, 0)}</td><td class="num">${pct(m.coverage_test, 0)}</td></tr>`).join("")}</tbody></table></div></div>
      <div class="s3"><h3>Runs (Weights &amp; Biases)</h3><ul style="margin:0;padding-left:16px;font-size:13px">${f.wandb.map(w => `<li><a href="${esc(w.url)}" target="_blank" rel="noopener">${esc(w.component)}</a></li>`).join("") || "<li class='muted'>No runs recorded.</li>"}</ul>
        <p class="caveat">Split: train 2016, validation 2017 H1, test 2017 H2. Code, data versions (DVC) and runs are linked from the repository.</p></div>
    </div></div>
    <div class="card glossary" id="glossary"><h2>What these numbers mean</h2>
      <dl>${GLOSSARY_KEYS.map(k => `<div><dt>${esc(TIPS[k][0])}</dt><dd>${esc(TIPS[k][1])}</dd></div>`).join("")}</dl></div>`;
}

// ------------------------------------------------------------------ boot
chartDefaults();
readHash();
show();
renderFooter().catch(e => { document.getElementById("foot").innerHTML = `<div class="card"><p class="sub">Data summary not available (${esc(e.message)}).</p></div>`; });
window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => { chartDefaults(); state.cache = Object.fromEntries(Object.entries(state.cache).filter(([k]) => k !== "")); show(); });
