/* Checkpoint tabs for the Green Building Assistant MLOps pipeline.
   Values are read from the existing site APIs and reports; missing records stay pending. */
"use strict";

const PIPE_API = p => api(`/api/v1/platform/${p}`);
const PIPE_MLOPS = p => api(`/api/v1/mlops/${p}`);
const pipeUrl = p => `/reports/${p}`;
// Repo documents and configs are served read-only by /api/v1/platform/file (the site has no /docs/ route).
const PIPE_DOC = /^\/(docs\/.+\.md|dvc\.(yaml|lock)|docker-compose\.yml|deployment\/docker\/Dockerfile\.api)$/;
const pipeHref = href => PIPE_DOC.test(href) ? `/api/v1/platform/file?path=${encodeURIComponent(href.slice(1))}` : href;
const pipeLink = (href, label, cls = "") => `<a${cls ? ` class="${cls}"` : ""} href="${esc(pipeHref(href))}" target="_blank" rel="noopener">${esc(label)}</a>`;
// plain-language tooltip for a technical term (same markup and styling as the site's tip())
const pipeTerm = (text, explain) => `<span class="term" tabindex="0" data-tip="${esc(explain)}">${text}</span>`;
const PIPE_TERMS = {
  mae: "Mean absolute error: the average size of the forecast miss, in the meter's unit. Lower is better.",
  persistence: "The simplest guess: the next hour (or day) will be the same as the last one seen.",
  nmae: "Normalized MAE: the miss divided by the building's typical use, so small and large buildings can be compared.",
  gate: "An automatic check a model must pass before it can be put into production.",
  alias: "A name tag on one model version in the W&B Registry; the API serves the version tagged production.",
  champion: "Champion = the version in production now; challenger = the new version that wants to replace it.",
  junit: "A standard file format in which the test run records every test and its result.",
  parity: "The served API gives the same answer as the stored pipeline output for the same input.",
  dvc: "Data Version Control: keeps large data and model files versioned outside Git, with a checksum for each.",
};
const pipeCard = (title, body) => `<section class="card pipe-card"><h2>${title}</h2>${body}</section>`;
const pipeWhat = text => `<section class="card pipe-meaning"><h2>What this means</h2><p>${text}</p></section>`;
const pipePending = what => `<p class="pipe-pending"><b>Pending:</b> ${esc(what)}</p>`;
const pipeIntro = (title, text) => `<div class="intro"><span class="tag">Pipeline checkpoint</span><h1>${esc(title)}</h1><p class="lead">${text}</p></div>`;
const pipeTable = (headers, rows) => `<div class="tablewrap"><table><thead><tr>${headers.map((h, i) => `<th${i && h.startsWith("#") ? ` class="num"` : ""}>${esc(h.replace(/^#/, ""))}</th>`).join("")}</tr></thead><tbody>${(Array.isArray(rows) ? rows.join("") : rows) || `<tr><td colspan="${headers.length}">No recorded rows.</td></tr>`}</tbody></table></div>`;
const pipeStatus = (ok, label = null) => `<span class="pill ${ok ? "pass" : "fail"}">${esc(label || (ok ? "pass" : "fail"))}</span>`;
const pipeTheme = () => matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
const pipeFrame = section => `<iframe class="pipe-frame" data-section="${esc(section)}" src="/present?section=${encodeURIComponent(section)}&theme=${pipeTheme()}" title="Phase 1 record: ${esc(section)}" loading="lazy"></iframe>`;
window.addEventListener("message", e => {
  if (e.origin !== location.origin || !e.data || !isNum(e.data.gbaPresentHeight)) return;
  document.querySelectorAll(`iframe.pipe-frame[data-section="${CSS.escape(String(e.data.section))}"]`)
    .forEach(f => { if (f.contentWindow === e.source) f.style.height = `${Math.ceil(e.data.gbaPresentHeight) + 4}px`; });
});
// ------------------------------------------------------------------ Phase 1 / 2 / 3 navigation
// Three top tabs; each lists its own steps (the owner's mapping of the course phases to the pages). A page that serves
// two phases (Git = CI/CD page; versioning = registry page) gets a second address so the right phase stays selected.
// Entries: [address, label, what renders it]: "pipe:<key>" = a pipeline page below, "view:<key>" = another module's
// view (registered there), "link" = a plain link to a tab outside the phase tabs.
const PHASES = {
  ph1: ["Phase 1 · Development and reproducibility", [
    ["pipe-acquisition", "Data acquisition", "pipe:acquisition"], ["pipe-exploration", "Data exploration", "pipe:exploration"],
    ["pipe-validation", "Data validation", "pipe:validation"], ["pipe-features", "Feature engineering", "pipe:features"],
    ["pipe-tracking", "Experiment tracking", "pipe:tracking"], ["pipe-training", "Training and baselines", "pipe:training"],
    ["pipe-git", "Git repository", "pipe:delivery"], ["phase1", "Phase 1 review", "view:phase1"]]],
  ph2: ["Phase 2 · Productionization and deployment", [
    ["pipe-testing", "Model testing", "pipe:testing"], ["pipe-quality", "Quality checks", "pipe:quality"],
    ["pipe-registry", "Model registry", "pipe:registry"], ["pipe-serving", "Serving (FastAPI)", "pipe:serving"],
    ["pipe-delivery", "CI/CD and deployment", "pipe:delivery"]]],
  ph3: ["Phase 3 · Monitoring and governance", [
    ["m2", "Induce drift (live model tabs) ↗", "link"], ["pipe-monitoring", "Monitoring and drift", "pipe:monitoring"],
    ["pipe-versioning", "Versioning and retrains", "pipe:registry"], ["mlops-pipeline", "The whole platform", "view:mlops-pipeline"],
    ["pipe-governance", "Governance", "pipe:governance"]]],
};
const PHASE_OF = {};   // address -> phase tab
Object.entries(PHASES).forEach(([ph, [, steps]]) => steps.forEach(([k, , r]) => { if (r !== "link") PHASE_OF[k] = ph; }));
// the MLOps sub-pages sit under "The whole platform" (Phase 3)
["mlops-lifecycle", "mlops-versioning", "mlops-scores", "mlops-governance", "mlops-system", "mlops-grafana"].forEach(k => { PHASE_OF[k] = "ph3"; });
function phaseNav(view) {
  const ph = PHASE_OF[view];
  if (!ph) return "";
  const [title, steps] = PHASES[ph];
  const cur = view.startsWith("mlops-") ? "mlops-pipeline" : view;
  return `<nav class="pipe-nav phase-nav" aria-label="${esc(title)}"><span class="phase-title">${esc(title)}</span>${steps.map(([k, label], i) =>
    `<a href="#${k}"${k === cur ? ` aria-current="page"` : ""}><span class="pipe-n">${i + 1}</span>${esc(label)}</a>`).join("")}</nav>`;
}
const PIPE_FN = {};
const pipeView = (key, fn) => { PIPE_FN[key] = fn; };

pipeView("acquisition", async el => {
  const ingest = await api("/reports/phase1/data/ingest.json").catch(() => null);
  const meters = ingest?.meters || [];
  const acquisitionRows = meters.map(m => `<tr><td>${esc(m.meter || m.name || "Meter")}</td><td class="num">${nf(m.buildings, 0)}</td><td class="num">${nf(m.rows, 0)}</td><td class="num">${nf(m.observed, 0)}</td><td class="num">${Number.isFinite(m.rows) && m.rows ? `${nf(100 * m.observed / m.rows, 1)}%` : "pending"}</td></tr>`).join("");
  el.innerHTML += pipeIntro("Data acquisition", "Where the building data came from, how it is versioned, and whether approval is recorded.")
    + pipeCard("Source and license", `<p>Building Data Genome Project 2 (BDG2): 1,636 non-residential buildings, 19 sites, hourly readings for 2016–2017. The source repository was cloned at commit <code>9b97ccbe90096aff42ed4fd6493bf7ae692d7118</code>; its 19 data files are tracked with DVC.</p><p>${pipeLink("https://github.com/buds-lab/building-data-genome-project-2", "BDG2 source repository")} · Miller et al. 2020, <i>Scientific Data</i> ${pipeLink("https://doi.org/10.1038/s41597-020-00712-x", "research citation")}</p><p><b>License:</b> CC BY-SA 4.0, confirmed by the project owner on 27 November 2026.</p><p><b>Approval to use:</b> <span class="pill medium">pending</span> The data card has no approval date or approver recorded.</p><p>${pipeLink("/docs/DATA_CARD.md", "Open the data card")}</p>`)
    + pipeCard("Recorded coverage", ingest ? `<p>${nf(ingest.buildings, 0)} buildings · ${nf(ingest.sites, 0)} sites · ${nf(ingest.series_installed, 0)} installed meter series · ${nf(ingest.readings_rows, 0)} reading rows</p>${pipeTable(["Meter", "# Buildings", "# Reading rows", "# Observed", "Observed share"], acquisitionRows)}<p>Observed share is the recorded observed count divided by available reading rows; it describes coverage, not accuracy.</p>` : pipePending("The Phase 1 ingestion summary is unavailable."))
    + pipeCard("Acquisition record", pipeFrame("acquisition"))
    + pipeWhat("The project uses a public, attributed dataset under CC BY-SA 4.0, with derived data shared under the same license. The dataset license is recorded; project approval is still pending.");
});

pipeView("exploration", async el => {
  const d = await api("/reports/phase1/eda_summary.json").catch(() => null);
  const byMeter = Object.keys(d?.installed_series_by_meter || {});
  const month = n => Number.isFinite(n) ? new Date(2000, n - 1, 1).toLocaleString("en", { month: "short" }) : "pending";
  const explorationRows = byMeter.map(m => {
    const corr = d.temperature_correlation?.[m]?.median_building_corr;
    const relation = Number.isFinite(corr) ? `${corr > 0 ? "positive" : "negative"} (${nf(corr, 2)})` : "pending";
    const s = d.seasonality?.[m] || {};
    return `<tr><td>${esc(m)}</td><td class="num">${nf(d.installed_series_by_meter[m], 0)}</td><td class="num">${nf(d.sites_by_meter?.[m], 0)}</td><td class="num">${Number.isFinite(d.observed_pct_by_meter?.[m]) ? `${nf(d.observed_pct_by_meter[m], 1)}%` : "pending"}</td><td>${relation}</td><td>${month(s.peak_month)} / ${month(s.trough_month)}</td></tr>`;
  }).join("");
  const weatherRows = Object.entries(d?.weather_missing_pct || {}).map(([k, v]) => `<tr><td>${esc(cap(k.replace(/_/g, " ")))}</td><td class="num">${nf(v, 1)}%</td></tr>`).join("");
  el.innerHTML += pipeIntro("Data exploration", "Explore coverage, patterns and data limitations before selecting features or fitting models.")
    + pipeCard("Coverage and patterns by meter", d ? `${pipeTable(["Meter", "# Installed series", "# Sites", "Observed", "Temperature association", "Peak / low month"], explorationRows)}<p>Temperature association is a historical correlation, not proof that temperature caused the meter change. Peak and low months describe seasonal patterns in the report.</p>` : pipePending("The Phase 1 exploration summary is unavailable."))
    + pipeCard("Weather data gaps", d ? pipeTable(["Weather field", "# Missing readings"], weatherRows) : pipePending("Weather missingness is not recorded."))
    + pipeCard("Phase 1 exploration", pipeFrame("exploration"))
    + pipeCard("BDG2 exploration report", `<p>Summaries, figures and the analysis report are committed with the project outputs.</p><p>${pipeLink("/reports/bdg2_eda_report.txt", "Open the exploration report")} · ${pipeLink("/reports/phase1/eda_report.md", "Open Phase 1 report")}</p>`)
    + pipeWhat("Exploration describes what is present in the readings and where coverage is thin. These summaries guide later checks and model choices; they do not establish that every meter is reliable.");
});

pipeView("validation", async el => {
  try {
    const d = await PIPE_API("validation"), dead = d.dead_meters;
    const checks = d.checks.map(c => `<details class="pipe-check"><summary>${pipeStatus(c.passed)} <b>${esc(c.name)}</b></summary><p>${esc(c.what)}</p><p class="small muted">Protects against: ${esc(c.protects)}</p>${c.numbers?.length ? `<ul>${c.numbers.map(([k, v]) => `<li>${esc(cap(k))}: ${esc(v)}</li>`).join("")}</ul>` : ""}</details>`).join("");
    const rows = dead?.rows?.map(r => `<tr><td>${esc(r.meter)}</td><td>${nf(r.year, 0)}</td><td class="num">${nf(r.series, 0)}</td><td class="num">${nf(r.with_dead_week, 0)}</td><td class="num">${nf(r.dead_all_year, 0)}</td><td class="num">${nf(r.no_reading_all_year, 0)}</td></tr>`).join("") || "";
    el.innerHTML += pipeIntro("Data validation", "Sixteen recorded checks cover the source tables and reading contracts. Dead-meter reporting is shown separately because a structurally valid table can still contain non-reporting meters.")
      + pipeCard(`${nf(d.passed_count, 0)} / ${nf(d.total, 0)} checks passed`, `<div class="pipe-checks">${checks}</div><p class="small muted">Source: ${esc(d.source)}${d.generated ? ` · generated ${esc(d.generated)}` : ""}</p>`)
      + pipeCard("Dead meters", dead ? `<p>${esc(dead.rule)}. Counts below are meter series, grouped by meter and year.</p>${pipeTable(["Meter", "Year", "#Series", "#With a dead week", "#Dead all year", "#No reading all year"], rows)}<p class="small muted">Source: ${esc(dead.source)}</p>` : pipePending("The dead-meter report is not available in this deployment."))
      + pipeWhat("The checks protect against missing or duplicated time rows, invalid readings, incorrect units, and gaps filled as if they were zero use. Dead-meter counts flag series that may need investigation; passing table checks does not make a dead meter useful for forecasting.");
  } catch (e) { pipeFailure(el, "Data validation", e); }
});

pipeView("features", async el => {
  el.innerHTML += pipeIntro("Feature engineering", "Features are built from information available at prediction time, with explicit rules against using the answer or future readings.")
    + pipeCard("Feature inventory", `<p>The inventory lists each input, the models that use it, and columns excluded because they are identifiers, duplicates, too sparse, or derived from the target.</p><p>${pipeLink("/docs/FEATURE_INVENTORY.md", "Open the feature inventory")} · ${pipeLink("/reports/bdg2_feature_engineering_report.txt", "Open the feature report")}</p>`)
    + pipeCard("Phase 1 feature record", pipeFrame("features"))
    + pipeCard("Features and exclusions", `<p>Forecast inputs include previous meter readings and rolling summaries, site weather, hour and calendar cycles, plus selected building size, use, site and year-built fields. Feature sets vary by model and by meter; the inventory names each column and its use.</p><ul class="kpi-list"><li><b>Leakage excluded:</b> EUI, site EUI and source EUI are derived from consumption; ENERGY STAR score and ratings are outcomes or external checks, not model inputs.</li><li><b>Duplicate or identity columns excluded:</b> <code>building_id_kaggle</code> is an identifier, <code>sqft</code> duplicates square metres, and timezone duplicates the site context because readings are already site-local.</li><li><b>Too sparse or too fine:</b> <code>date_opened</code> has only 21 values (1.3 %), none of them a usable date; <code>subindustry</code> would split already small groups. Missing building details are handled using explicit missing-value indicators where the full feature set supports them.</li></ul>`)
    + pipeWhat("Features give the models past readings, calendar and weather context, plus selected building details. Leakage rules keep future readings and energy-derived outcomes out of the inputs, while the inventory explains unused columns.");
});

pipeView("tracking", async el => {
  try {
    const [d, perf] = await Promise.all([PIPE_API("tracking"), PIPE_MLOPS("performance").catch(() => null)]);
    const runs = [...(d.runs || []), ...(d.meter_runs || [])].map(r => `<tr><td>${esc(r.name)}</td><td>${esc(r.status || "pending")}</td><td>${r.url ? pipeLink(r.url, "Open W&B run") : "pending"}</td><td>${esc(r.run_id || "—")}</td></tr>`).join("");
    const links = d.project_url ? pipeLink(d.project_url, "Open the W&B project") : pipePending("A W&B project link is not recorded.");
    el.innerHTML += pipeIntro("Experiment tracking", "Recorded runs and links are read from the committed tracking index. This page does not create or update experiments.")
      + pipeCard("Weights & Biases runs", `<p>${links}</p>${pipeTable(["Run", "Status", "Link", "Run ID"], runs)}<p class="small muted">Recorded at: ${esc(d.logged_at || "pending")}</p>`)
      + pipeCard("Why W&amp;B?", `<p>W&amp;B is the current shared run and model registry used by the project. MLflow and DVCLive appear in the history as earlier Model 2 tracking approaches; they are not the active registry for these recorded versions.</p><p>${pipeLink("/docs/TRACKING.md", "Tracking notes")}</p>`)
      + pipeWhat("W&amp;B lets the team link a run to its metrics, charts and registered model version in one shared record. MLflow and DVCLive are documented as earlier approaches; the records shown here are only the runs actually listed by the project.");
  } catch (e) { pipeFailure(el, "Experiment tracking", e); }
});

pipeView("training", async el => {
  try {
    const [d, perMeter] = await Promise.all([PIPE_MLOPS("performance"), api("/reports/phase1/prediction_meters/metrics.json").catch(() => null)]), models = d.models || {}, m2 = models.M2_Prediction || {};
    const hs = Object.values(m2.horizons || {}).map(h => `<tr><td>${esc(h.horizon)}</td><td class="num">${nfix(h.mae, 2)}</td><td class="num">${nfix(h.baseline_mae, 2)}</td><td class="num">${esc(h.improvement_pct ?? "—")}</td></tr>`).join("");
    const meterRows = perMeter ? Object.entries(perMeter.meters || {}).flatMap(([meter, info]) => Object.entries(info.horizons || {}).map(([horizon, result]) => {
      const t = result.full?.splits?.test || result.base?.splits?.test || {}, pb = t.per_building || {}, nm = pb.median_nmae || {};
      return `<tr><td>${esc(meter)}</td><td>${horizon === "1" ? "t+1h" : "t+24h"}</td><td class="num">${nf(t.buildings, 0)}</td><td class="num">${nf(t.rows, 0)}</td><td class="num">${pct(nm.xgboost)}</td><td class="num">${pct(nm.persistence)}</td><td class="num">${pct(pb.share_buildings_xgb_beats_persistence_mae)}</td></tr>`;
    })) : [];
    el.innerHTML += pipeIntro("Training and baselines", "Models are trained on recorded time splits and compared with simple references so their scores have context.")
      + pipeCard("Recorded Model 2 forecast results", pipeTable(["Horizon", "#Model MAE", "#Repeat-last baseline MAE", "#Improvement"], hs) + `<p class="small muted">${esc(m2.note || "")}</p>`)
      + pipeCard("Meter forecasts · all eight meters", meterRows.length ? `${pipeTable(["Meter", "Horizon", "#Buildings", "#Test rows", "#Model median nMAE", "#Persistence median nMAE", "#Buildings beating persistence"], meterRows)}<p class="small muted">Per-building normalized MAE. Inputs: saved Phase 1 prediction-meter metrics.</p>` : pipePending("Per-meter forecast metrics are not available in this deployment."))
      + pipeCard("Four models and their baselines", `<ul class="kpi-list"><li><b>Model 1 · efficiency:</b> compares each building with similar buildings using peer-group energy use per area.</li><li><b>Model 2 · prediction:</b> XGBoost forecasts are compared with repeating the last reading; the per-meter table shows both horizons where recorded.</li><li><b>Model 3 · anomalies:</b> residual-based detector results are compared with a time-of-week median absolute deviation (MAD) rule on planted anomalies.</li><li><b>Model 4 · performance:</b> weather-based change-point models are compared with a flat (1P) model.</li></ul><p>${pipeLink("/reports/phase1/prediction/metrics.json", "Phase 1 prediction metrics")} · ${pipeLink("/docs/TESTING.md", "Testing notes")}</p><p>${pipePending("A separate dated training event and operator are not recorded for every model.")}</p>`)
      + pipeWhat("The forecast is compared with a repeat-last-reading baseline, which shows whether the model adds value beyond a simple guess. Reported scores come from saved evaluation outputs; missing run details remain pending.");
  } catch (e) { pipeFailure(el, "Training and baselines", e); }
});

pipeView("testing", async el => {
  try {
    const d = await PIPE_API("tests"), r = d.run;
    const groups = d.groups.map(g => `<details class="pipe-check"><summary><b>${esc(g.title)}</b><span>${nf(g.passed, 0)} passed · ${nf(g.failed, 0)} failed · ${nf(g.skipped, 0)} skipped (${nf(g.tests, 0)} total)</span></summary><p>${esc(g.proves || "No description recorded.")}</p><ul>${g.files.map(f => `<li><code>${esc(f.file)}</code> · ${nf(f.tests, 0)} tests</li>`).join("")}</ul></details>`).join("");
    el.innerHTML += pipeIntro("Model testing", "Test groups show what each part of the suite is intended to prove. Counts below come from the committed JUnit report, not a new run.")
      + pipeCard("Recorded test run", `<div class="strip4">${[["Tests", nf(r.tests, 0)], ["Failures", nf(r.failures, 0)], ["Errors", nf(r.errors, 0)], ["Skipped", nf(r.skipped, 0)]].map(([k, v]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("")}</div><p class="small muted">${esc(r.timestamp || "Timestamp pending")} · ${nf(r.seconds, 1)} seconds · ${esc(d.source)}</p>`)
      + pipeCard("Groups and what they prove", `<div class="pipe-checks">${groups}</div><p>${d.not_in_this_run?.length ? `Not represented in this report: ${d.not_in_this_run.map(x => `<code>${esc(x)}</code>`).join(", ")}` : "Every current test file is represented in this report."}</p>`)
      + pipeWhat("Data tests check cleaning, features and time splits; model and parity tests check saved models and served outputs; gate tests check promotion rules. API, versioning, monitoring, tracking and deployment groups cover the corresponding safeguards, with counts tied to the recorded test report.");
  } catch (e) { pipeFailure(el, "Model testing", e); }
});

pipeView("quality", async el => {
  try {
    const d = await PIPE_API("gates"), rows = d.gates.map(g => `<tr><td>${esc(d.models[g.model] || g.model)}</td><td>${esc(g.meter || "all meters")}</td><td>${esc(g.label)}</td><td class="num">${nfix(g.value, 4)}</td><td class="num">${nfix(g.baseline, 4)}</td><td>${pipeStatus(g.passed)}</td></tr>`).join("");
    const exceptions = d.known_exceptions.map(g => `<li><b>${esc(d.models[g.model] || g.model)}${g.meter ? ` · ${esc(g.meter)}` : ""}:</b> ${esc(g.label)} — ${esc(g.reason || "Reason not recorded.")} <span class="pill medium">known exception</span></li>`).join("");
    el.innerHTML += pipeIntro("Quality checks", `Every configured ${pipeTerm("quality gate", PIPE_TERMS.gate)} is shown by model and meter, alongside any explicitly recorded exception.`)
      + pipeCard("Configured gates", `${pipeTable(["Model", "Meter", "Check", "#Value", "#Reference", "Status"], rows)}<p class="small muted">Relative tolerance ${pct(d.tolerance_relative)} · reference ${esc(d.reference_commit || "not recorded")} · ${esc(d.source)}</p>`)
      + pipeCard("Known exceptions", exceptions ? `<ul class="kpi-list">${exceptions}</ul>` : `<p>No known exceptions are recorded in the gate configuration.</p>`)
      + pipeWhat("A gate compares a model result with its recorded reference and blocks promotion when the configured rule fails. Known exceptions are called out in plain language; a missing or failed gate is not presented as a pass.");
  } catch (e) { pipeFailure(el, "Quality checks", e); }
});

const PIPE_STATUS = { production: "pass", candidate: "medium", rolled_back: "fail", archived: "" };
const pipeVersionStatus = s => `<span class="pill ${PIPE_STATUS[s] ?? ""}">${esc(String(s || "pending").replace(/_/g, " "))}</span>`;
const pipeNum = (v, d = 3) => isNum(v) ? nfix(v, d) : "—";
// One promote event: the quality gates, champion vs challenger on the same rows, and (for drift retrains) rule C.
function pipePromotion(e) {
  const g = e.gates || {}, cc = e.champion_challenger, rc = e.retrain_gates;
  const ccRows = (cc?.checks || []).map(c => `<tr><td>${esc(c.metric || c.gate)}</td><td>${esc(c.rows || "")}</td><td class="num">${pipeNum(c.champion, 4)}</td><td class="num">${pipeNum(c.challenger, 4)}</td><td>${pipeStatus(!c.worse, c.worse ? "worse" : "not worse")}</td></tr>`);
  const rcRows = (rc?.gates || []).flatMap(x => (x.checks || []).map(c => `<tr><td>t+${esc(c.horizon)} h</td><td>${esc(String(c.group).replace(/_/g, " "))}</td><td class="num">${nf(c.rows, 0)}</td><td class="num">${pipeNum(c.mae)}</td><td class="num">${pipeNum(c.v0)}</td><td class="num">${pipeNum(c.persistence)}</td><td>${pipeStatus(c.passed)}</td></tr>`));
  const type = e.promotion_type === "demo" ? ` · <span class="pill medium">demo promotion</span>` : e.promotion_type ? ` · <span class="pill pass">normal promotion</span>` : "";
  return `<div class="pipe-promo"><p><b>Promoted ${esc(e.label)}</b> (replacing ${esc(e.from_label || "—")}) on ${when(e.at)} by ${esc(e.by || "not recorded")}${type}</p>
    <p>${pipeTerm("Quality gates", PIPE_TERMS.gate)}: ${pipeStatus(g.status === "pass", `${nf(g.passed, 0)} / ${nf(g.total, 0)} passed`)}</p>
    ${cc ? `<p>${pipeTerm("Champion vs challenger", PIPE_TERMS.champion)} (${esc(cc.champion)} vs ${esc(cc.challenger)}): ${pipeStatus(cc.status === "pass", cc.status === "pass" ? "not worse on any gate metric" : `worse on ${(cc.failed || []).length} gate metric`)}. Rule: ${esc(cc.rule)}.</p>${pipeTable(["Metric", "Rows compared", "#Champion", "#Challenger", "Result"], ccRows)}` : ""}
    ${rc ? `<p>Retrain gate (rule C): ${pipeStatus(rc.status === "pass")} ${esc((rc.gates || [])[0]?.description || "")}.</p>${pipeTable(["Horizon", "Buildings", "#Rows", "#MAE", "#v0 MAE", "#Persistence MAE", "Result"], rcRows)}` : ""}</div>`;
}

pipeView("registry", async el => {
  try {
    const d = await PIPE_API("registry");
    const cards = Object.entries(d.models || {}).map(([id, m]) => {
      const versions = m.versions.map(v => `<tr><td><b>${esc(v.label || "—")}</b></td><td>${pipeVersionStatus(v.status)}</td><td>${esc(v.trained_on?.scenario ? `synthetic ${String(v.trained_on.scenario).replace(/_/g, " ")} drift` : "real data")}</td><td>${when(v.created_at)}</td><td>${v.run_url ? pipeLink(v.run_url, `W&B run ${v.wandb_run_id}`) : "not logged"}</td></tr>`).join("");
      const metric = m.versions.filter(v => v.metrics && v.metrics["1"]).map(v => `<tr><td><b>${esc(v.label)}</b></td><td class="num">${pipeNum(v.metrics["1"].mae)}</td><td class="num">${pipeNum(v.metrics["24"]?.mae)}</td><td class="num">${pipeNum(v.metrics["1"].persistence_mae)}</td><td class="num">${pipeNum(v.metrics["24"]?.persistence_mae)}</td></tr>`);
      const events = m.events.map(e => `<li><b>${esc(cap(e.action || "event"))}</b> ${esc(e.label || "")}${e.from_label ? ` (from ${esc(e.from_label)})` : ""} · ${when(e.at)} · ${esc(e.by || "")}<div class="small muted">${esc(e.reason || "Reason not recorded")}</div></li>`).join("");
      const promos = m.events.filter(e => e.action === "promote").map(pipePromotion).join("");
      const title = id === "gba-prediction" ? "Model 2 · prediction (gba-prediction)" : id === "gba-efficiency" ? "Model 1 · efficiency (gba-efficiency)" : id === "gba-anomaly" ? "Model 3 · anomaly detection (gba-anomaly)" : id;
      const m3 = (m.injection_tests || []).map(t => `<p class="small"><b>Retrain ${esc(t.label)}</b>: anomalies planted into real 2017 H2 readings, ${nf(t.hours, 0)} hours, every version scored on the same hours.</p>`
        + pipeTable(["Version", "#Precision", "#Recall", "#F1", "#False alarms on normal hours"], t.rows.map(r => `<tr><td><b>${esc(r.version)}</b></td><td class="num">${pipeNum(r.precision)}</td><td class="num">${pipeNum(r.recall)}</td><td class="num">${pipeNum(r.f1)}</td><td class="num">${isNum(r.flag_rate_clean_hours) ? nfix(100 * r.flag_rate_clean_hours, 2) + "%" : "—"}</td></tr>`).join(""))
        + `<p class="small muted">Source: ${esc(t.source)}. Promotion needs F1 not worse than production on these hours, plus the quality gates.</p>`).join("");
      return pipeCard(esc(title), `${pipeTable(["Version", "Status", "Trained on", "Created", "Run"], versions)}
        ${metric.length ? `<h3>Test results recorded for each version</h3>${pipeTable(["Version", "#t+1 h MAE (kWh)", "#t+24 h MAE (kWh)", "#t+1 h persistence", "#t+24 h persistence"], metric)}<p class="small muted">${pipeTerm("MAE", PIPE_TERMS.mae)} = average miss in kWh; ${pipeTerm("persistence", PIPE_TERMS.persistence)} = repeat the last reading. v0 and v1 are scored on the 2017 H2 test rows; v2 on held-out weeks of its drifted copy, so its row is not directly comparable. The fair comparison on the same rows is in the promotion below.</p>` : ""}
        ${m3 ? `<h3>Injection test recorded for each retrain</h3>${m3}` : ""}
        ${promos ? `<h3>How the promotion was decided</h3>${promos}` : ""}
        <h3>Every recorded event</h3>${events ? `<ul class="kpi-list">${events}</ul>` : `<p>No version events are recorded.</p>`}`);
    }).join("");
    el.innerHTML += pipeIntro("Registry and versioning", `Every model version is logged to the W&B Registry; the ${pipeTerm("production alias", PIPE_TERMS.alias)} decides what the API serves. Below: the real Model 2 retrains (v1 on real data, v2 on simulated drift), the demo promotion of v2 and its rollback, and Model 1 v1, all read from the committed version history.`)
      + `<div class="strip4"><div class="tile"><div class="k">Model collections</div><div class="v">${nf(d.collections, 0)}</div></div><div class="tile"><div class="k">Version records</div><div class="v">${nf(d.records, 0)}</div></div><div class="tile"><div class="k">Model 2 in production</div><div class="v">${esc(d.production["gba-prediction"] || "—")}</div></div><div class="tile"><div class="k">Model 1 in production</div><div class="v">${esc(d.production["gba-efficiency"] || "—")}</div></div></div>`
      + cards
      + pipeCard("Where to check it", `<p>${d.wandb_project_url ? pipeLink(d.wandb_project_url, "W&B project") + " · " : ""}${pipeLink("/docs/MODEL_VERSIONING.md", "Versioning guide")} · ${pipeLink("/api/v1/versions", "Version history API")}</p><p class="small muted">Source: ${esc(d.source)}. Retraining was run by hand (scripts/train_m2_version.py); there is no automatic retraining job in CI.</p>`)
      + pipeWhat("Both models were fully retrained, and each new version had to pass the same quality gates before it could reach production. Model 2's retrains did not beat the version already in production, so production stayed on v0; v2 was promoted only as a demo and rolled back in one command. Model 1 v1 passed every check and is in production.");
  } catch (e) { pipeFailure(el, "Registry and versioning", e); }
});

pipeView("delivery", async el => {
  try {
    const d = await PIPE_MLOPS("pipeline-map"), stages = d.stages || [];
    const gates = stages.reduce((n, s) => n + (s.gates || []).length, 0);
    el.innerHTML += pipeIntro("CI/CD and deployment", "A code change moves through review and checks before the deployment target builds and serves it.")
      + pipeCard("Push to deployment flow", `<div class="pipe-flow" role="img" aria-label="Push, tests and quality gates, merge, deploy"><span>Push</span><b>→</b><span>Tests + quality gates</span><b>→</b><span>Merge</span><b>→</b><span>Deploy</span></div><p>Repository pipeline map records ${nf(stages.length, 0)} DVC stages and ${nf(gates, 0)} stage gate entries. The flow describes the intended CI/CD path; it does not claim a deployment happened for every push.</p>`)
      + pipeCard("Docker and where it is used", `<p>Docker packages the API and its runtime so the service runs in a consistent container. Docker Compose is used for local demonstration and for the optional Prometheus/Grafana monitoring stack; the hosted site may use a different deployment platform.</p><p>${pipeLink("/deployment/docker/Dockerfile.api", "API Dockerfile")} · ${pipeLink("/docker-compose.yml", "Docker Compose configuration")} · ${pipeLink("/docs/DOCKER_DEMO.md", "Docker demonstration notes")}</p>`)
      + pipeCard("Recorded pipeline", `<p>${pipeLink("/dvc.yaml", "DVC pipeline")} · ${pipeLink("/dvc.lock", "Locked inputs and outputs")} · ${pipeLink("/api/v1/mlops/pipeline-map", "Pipeline map API")}</p>`)
      + pipeWhat("Tests and configured quality gates are the checks before a change is merged and deployed. Docker is used to package the API and to run the local demo and optional monitoring stack; a specific release is only confirmed when a deployment record exists.");
  } catch (e) { pipeFailure(el, "CI/CD and deployment", e); }
});

pipeView("serving", async el => {
  try {
    const [d, map] = await Promise.all([PIPE_MLOPS("governance"), PIPE_MLOPS("pipeline-map")]);
    const auth = d.authentication || {}, serving = (map.after_pipeline || []).find(a => a.id === "serving") || {};
    const routes = (serving.routes || []).map(r => `<tr><td><code>${esc(r.path)}</code></td><td>${esc(r.method)}</td><td>${esc(r.summary || "")}</td></tr>`).join("");
    el.innerHTML += pipeIntro("Serving", "The service exposes versioned endpoints for model predictions and operational checks. Protected inference routes require an API key.")
      + pipeCard("API endpoints", `<p>${esc(serving.what || "")}</p>` + pipeTable(["Endpoint", "Method", "What it does"], routes) + `<p class="small muted">Read from the running app's own route list. Each served answer equals the stored pipeline output for the same input (${pipeTerm("training-serving parity", PIPE_TERMS.parity)}, tested on the Model testing step).</p>`)
      + pipeCard("API key", `<p>${esc(auth.feature || "Inference API key protection")}: ${(auth.status === "configured" ? `<span class="pill pass">key set on this server</span>` : `<span class="pill medium">no key set on this server</span>`)}</p><p>Send the key in the <code>X-API-Key</code> header to protected inference endpoints. Do not put keys in URLs or share them in screenshots.</p>`)
      + pipeWhat("The API serves forecasts and anomaly scores through versioned routes, with access controlled by an API key. Route status describes this deployment; a route marked unavailable is not counted as a working endpoint.");
  } catch (e) { pipeFailure(el, "Serving", e); }
});

pipeView("monitoring", async el => {
  try {
    const meters = ["electricity", "chilledwater", "steam", "hotwater", "gas", "water", "irrigation", "solar"];
    const [drifts, sys] = await Promise.all([Promise.all(meters.map(m => PIPE_MLOPS(`drift?scenario=none&meter=${encodeURIComponent(m)}`).catch(() => null))), PIPE_MLOPS("system")]);
    const items = [["Input distribution", "ks_weeks"], ["Prediction distribution", "prediction_psi_weeks"], ["Forecast error", "error_ratio_weeks"], ["Site weather", "site_weather_weeks"], ["Data quality", "data_quality_weeks"], ["Dead meter", "dead_meter_weeks"], ["Usage level", "building_level_weeks"], ["Weekend schedule", "building_schedule_weeks"]];
    const rows = drifts.flatMap((d, i) => {
      if (!d) return [`<tr><td>${esc(meters[i])}</td><td colspan="3">${esc("Monitoring record pending")}</td></tr>`];
      const h1 = d.false_alarm_calibration?.H1_calibration || {}, h2 = d.false_alarm_calibration?.H2_headline || {};
      return items.filter(([, k]) => k in h1 || k in h2).map(([name, k]) => `<tr><td>${esc(meters[i])}</td><td>${esc(name)}</td><td class="num">${nf(h1[k], 0)}</td><td class="num">${nf(h2[k], 0)}</td></tr>`);
    }).join("");
    const first = drifts.find(Boolean) || {};
    const calWeeks = drifts.map(d => d?.false_alarm_calibration?.H1_calibration?.weeks).filter(isNum);
    const prom = sys.prometheus || {}, graf = sys.grafana || {};
    el.innerHTML += pipeIntro("Monitoring and drift", "Monitoring checks incoming readings, changing inputs and forecast errors. Thresholds are calibrated from recorded data, and simulated scenarios are clearly identified as simulations.")
      + pipeCard("Drift checks · all eight meters", `<p>Rule ${esc(first.rule || "pending")}; each meter uses its own recorded calibration. Week counts are from ${calWeeks.length ? `${nf(Math.min(...calWeeks), 0)}–${nf(Math.max(...calWeeks), 0)} normal weeks` : "pending"}; detector counts below are weeks with at least one alert.</p>${pipeTable(["Meter", "Detector", "#2017 H1 calibration", "#2017 H2 real data"], rows)}<p class="small">These are real-data counts. Simulated drift is shown live on the <a href="#m2">Prediction</a> and <a href="#m3">Anomalies</a> tabs.</p>`)
      + pipeCard("Service monitoring", `<p>Prometheus: ${statusPill(prom.status === "configured" || prom.status === "active" ? "ok" : prom.status || "pending")} · Grafana: ${statusPill(graf.status === "configured" || graf.status === "active" ? "ok" : graf.status || "pending")}</p><p>${esc(prom.note || "")}${graf.note ? ` ${esc(graf.note)}` : ""}</p><p>${pipeLink("/docs/DRIFT.md", "Drift methods and thresholds")} · ${pipeLink("/reports/phase3/drift_summary.json", "Drift summary")}</p>`)
      + pipeWhat("The thresholds compare current readings and forecasts with normal historical behavior, and the table shows how often alerts occurred in the recorded calibration and real-data periods. Simulated drift helps check whether known changes trigger alerts; it is not evidence of a real building change.");
  } catch (e) { pipeFailure(el, "Monitoring and drift", e); }
});

pipeView("governance", async el => {
  try {
    const d = await PIPE_MLOPS("governance"), dc = d.data_card || {}, lim = d.model_limitations || {};
    const cards = (d.model_cards || []).map(c => `<tr><td>${esc(c.id)}</td><td>${esc(c.name)}</td><td>${esc(c.status)}</td><td>${pipeLink(`/${c.file}`, "Open card")}</td></tr>`).join("");
    el.innerHTML += pipeIntro("Governance", "Data provenance, licensing, model limitations and access rules are kept alongside the project so decisions can be reviewed.")
      + pipeCard("Data provenance", `<p>${esc(dc.title || "BDG2")} · ${nf(dc.buildings, 0)} buildings · ${nf(dc.sites, 0)} sites · ${nf(dc.meters, 0)} meters · ${esc(dc.temporal_range || "period pending")}</p><p>Dataset license: CC BY-SA 4.0. Project use approval remains pending in the data card.</p>${pipeLink("/docs/DATA_CARD.md", "Open the data card")}`)
      + pipeCard("Model cards", pipeTable(["ID", "Model", "Status", "Details"], cards))
      + pipeCard("Limitations", `<ul class="kpi-list">${Object.entries(lim).filter(([k]) => k !== "file").map(([k, v]) => `<li><b>${esc(cap(k.replace(/_/g, " ")))}:</b> ${esc(v)}</li>`).join("") || `<li>${pipePending("Model limitations are not available in this deployment.")}</li>`}</ul><p>${pipeLink("/docs/GOVERNANCE.md", "Governance notes")} · ${pipeLink("/docs/MODEL_LIMITATIONS.md", "Model limitations")}</p>`)
      + pipeWhat("Governance records where the data came from, which license applies, what each model can and cannot support, and how access is protected. The data card confirms the license but leaves project approval pending.");
  } catch (e) { pipeFailure(el, "Governance", e); }
});

function pipeFailure(el, title, error) {
  el.innerHTML += pipeIntro(title, "Recorded project information for this checkpoint.")
    + pipeCard("Information unavailable", pipePending(error?.message || "The source record is not available."))
    + pipeWhat("This checkpoint only shows information that the project has recorded. Details that are not available are marked pending rather than inferred.");
}

// Phase tabs (pipeline tabs own 70-79); each phase's pages are numbered steps inside it (phaseNav).
registerTab("ph1", "Phase 1", 70, "#pipe-acquisition");
registerTab("ph2", "Phase 2", 74, "#pipe-testing");
registerTab("ph3", "Phase 3", 78, "#pipe-monitoring");
Object.entries(PHASES).forEach(([ph, [, steps]]) => steps.forEach(([k, , r]) => {
  if (!r.startsWith("pipe:")) return;
  const fn = PIPE_FN[r.slice(5)];
  registerView(k, async el => { el.innerHTML = phaseNav(k); await fn(el); }, { top: ph, picker: false });
}));
