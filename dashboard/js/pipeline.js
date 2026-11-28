/* Checkpoint tabs for the Green Building Assistant MLOps pipeline.
   Values are read from the existing site APIs and reports; missing records stay pending. */
"use strict";

const PIPE_TABS = [
  ["acquisition", "Data acquisition"], ["exploration", "Data exploration"], ["validation", "Data validation"],
  ["features", "Feature engineering"], ["tracking", "Experiment tracking"], ["training", "Training & baselines"],
  ["testing", "Model testing"], ["quality", "Quality checks"], ["registry", "Registry & versions"],
  ["delivery", "CI/CD & deployment"], ["serving", "Serving"], ["monitoring", "Monitoring & drift"], ["governance", "Governance"],
];
const PIPE_API = p => api(`/api/v1/platform/${p}`);
const PIPE_MLOPS = p => api(`/api/v1/mlops/${p}`);
const pipeUrl = p => `/reports/${p}`;
const pipeLink = (href, label, cls = "") => `<a${cls ? ` class="${cls}"` : ""} href="${esc(href)}" target="_blank" rel="noopener">${esc(label)}</a>`;
const pipeCard = (title, body) => `<section class="card pipe-card"><h2>${title}</h2>${body}</section>`;
const pipeWhat = text => `<section class="card pipe-meaning"><h2>What this means</h2><p>${text}</p></section>`;
const pipePending = what => `<p class="pipe-pending"><b>Pending:</b> ${esc(what)}</p>`;
const pipeIntro = (title, text) => `<div class="intro"><span class="tag">Pipeline checkpoint</span><h1>${esc(title)}</h1><p class="lead">${text}</p></div>`;
const pipeTable = (headers, rows) => `<div class="tablewrap"><table><thead><tr>${headers.map((h, i) => `<th${i && h.startsWith("#") ? ` class="num"` : ""}>${esc(h.replace(/^#/, ""))}</th>`).join("")}</tr></thead><tbody>${(Array.isArray(rows) ? rows.join("") : rows) || `<tr><td colspan="${headers.length}">No recorded rows.</td></tr>`}</tbody></table></div>`;
const pipeStatus = (ok, label = null) => `<span class="pill ${ok ? "pass" : "fail"}">${esc(label || (ok ? "pass" : "fail"))}</span>`;
const pipeNav = key => `<nav class="pipe-nav" aria-label="Pipeline checkpoints">${PIPE_TABS.map(([k, label]) => `<a href="#pipe-${k}"${k === key ? ` aria-current="page"` : ""}>${esc(label)}</a>`).join("")}</nav>`;
const pipeFrame = section => `<iframe class="pipe-frame" src="/present?section=${encodeURIComponent(section)}" title="Phase 1 ${esc(section)}" loading="lazy"></iframe>`;
const pipeView = (key, fn) => registerView(`pipe-${key}`, async el => {
  el.innerHTML = pipeNav(key);
  await fn(el);
}, { top: `pipe-${key}`, picker: false });

pipeView("acquisition", async el => {
  el.innerHTML += pipeIntro("Data acquisition", "Where the building data came from, how it is versioned, and whether approval is recorded.")
    + pipeCard("Source and license", `<p>Building Data Genome Project 2 (BDG2): 1,636 non-residential buildings, 19 sites, hourly readings for 2016–2017. The source repository was cloned at commit <code>9b97ccbe90096aff42ed4fd6493bf7ae692d7118</code>; its 19 data files are tracked with DVC.</p><p>${pipeLink("https://github.com/buds-lab/building-data-genome-project-2", "BDG2 source repository")} · Miller et al. 2020, <i>Scientific Data</i> ${pipeLink("https://doi.org/10.1038/s41597-020-00712-x", "research citation")}</p><p><b>License:</b> CC BY-SA 4.0, confirmed by the project owner on 27 November 2026.</p><p><b>Approval to use:</b> <span class="pill medium">pending</span> The data card has no approval date or approver recorded.</p><p>${pipeLink("/docs/DATA_CARD.md", "Open the data card")}</p>`)
    + pipeCard("Acquisition record", pipeFrame("acquisition"))
    + pipeWhat("The project uses a public, attributed dataset under CC BY-SA 4.0, with derived data shared under the same license. The dataset license is recorded; project approval is still pending.");
});

pipeView("exploration", async el => {
  el.innerHTML += pipeIntro("Data exploration", "Explore coverage, patterns and data limitations before selecting features or fitting models.")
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
    + pipeCard("Features and exclusions", `<p>Forecast inputs include previous meter readings and rolling summaries, site weather, hour and calendar cycles, plus selected building size, use, site and year-built fields. Feature sets vary by model and by meter; the inventory names each column and its use.</p><ul class="kpi-list"><li><b>Leakage excluded:</b> EUI, site EUI and source EUI are derived from consumption; ENERGY STAR score and ratings are outcomes or external checks, not model inputs.</li><li><b>Duplicate or identity columns excluded:</b> <code>building_id_kaggle</code> is an identifier, <code>sqft</code> duplicates square metres, and timezone duplicates the site context because readings are already site-local.</li><li><b>Too sparse or too fine:</b> <code>date_opened</code> has only 21 usable values; <code>subindustry</code> would split already small groups. Missing building details are handled using explicit missing-value indicators where the full feature set supports them.</li></ul>`)
    + pipeWhat("Features give the models past readings, calendar and weather context, plus selected building details. Leakage rules keep future readings and energy-derived outcomes out of the inputs, while the inventory explains unused columns.");
});

pipeView("tracking", async el => {
  try {
    const [d, perf] = await Promise.all([PIPE_API("tracking"), PIPE_MLOPS("performance").catch(() => null)]);
    const runs = [...(d.runs || []), ...(d.meter_runs || [])].map(r => `<tr><td>${esc(r.name)}</td><td>${esc(r.status || "pending")}</td><td>${r.url ? pipeLink(r.url, "Open W&amp;B run") : "pending"}</td><td>${esc(r.run_id || "—")}</td></tr>`).join("");
    const links = d.project ? pipeLink(d.project, "Open W&amp;B project") : pipePending("A W&amp;B project link is not recorded.");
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
    const d = await PIPE_API("gates"), rows = d.gates.map(g => `<tr><td>${esc(d.models[g.model] || g.model)}</td><td>${esc(g.meter || "all meters")}</td><td>${esc(g.label)}</td><td class="num">${esc(g.value ?? "—")}</td><td class="num">${esc(g.baseline ?? "—")}</td><td>${pipeStatus(g.passed)}</td></tr>`).join("");
    const exceptions = d.known_exceptions.map(g => `<li><b>${esc(d.models[g.model] || g.model)}${g.meter ? ` · ${esc(g.meter)}` : ""}:</b> ${esc(g.label)} — ${esc(g.reason || "Reason not recorded.")} <span class="pill medium">known exception</span></li>`).join("");
    el.innerHTML += pipeIntro("Quality checks", "Every configured gate is shown by model and meter, alongside any explicitly recorded exception.")
      + pipeCard("Configured gates", `${pipeTable(["Model", "Meter", "Check", "#Value", "#Reference", "Status"], rows)}<p class="small muted">Relative tolerance ${pct(d.tolerance_relative)} · reference ${esc(d.reference_commit || "not recorded")} · ${esc(d.source)}</p>`)
      + pipeCard("Known exceptions", exceptions ? `<ul class="kpi-list">${exceptions}</ul>` : `<p>No known exceptions are recorded in the gate configuration.</p>`)
      + pipeWhat("A gate compares a model result with its recorded reference and blocks promotion when the configured rule fails. Known exceptions are called out in plain language; a missing or failed gate is not presented as a pass.");
  } catch (e) { pipeFailure(el, "Quality checks", e); }
});

pipeView("registry", async el => {
  try {
    const d = await PIPE_API("registry"), cards = Object.entries(d.models || {}).map(([id, m]) => {
    const versions = m.versions.map(v => `<tr><td>${esc(v.label || "—")}</td><td>${pipeStatus(v.status === "production", v.status || "pending")}</td><td>${esc((v.aliases || []).join(", ") || "—")}</td><td>${esc(v.created_at || "—")}</td><td>${v.run_url ? pipeLink(v.run_url, "W&B run") : "pending"}</td></tr>`).join("");
      const events = m.events.map(e => `<li><b>${esc(e.action || "event")}</b> · ${esc(e.version || e.label || "version pending")} · ${esc(e.reason || e.promotion_reason || e.rollback_reason || "Reason not recorded")} ${e.at ? `(${esc(e.at)})` : ""}</li>`).join("");
      return pipeCard(esc(id), `${pipeTable(["Version", "Status", "Aliases", "Created", "Run"], versions)}<h3>History and reasons</h3>${events ? `<ul class="kpi-list">${events}</ul>` : `<p>No version events are recorded.</p>`}`)
        + (id === "gba-prediction" ? pipeCard("The real Model 2 retrains", `<ul class="kpi-list"><li><b>v1 · real-data retrain:</b> trained with the all-meter feature set. It remains a candidate because the serving API expects the base electricity features.</li><li><b>v2 · drift demonstration retrain:</b> trained using simulated new-equipment drift. It was briefly promoted for demonstration, then rolled back: it was worse on the ordinary t+1h test and was not a real-data production model.</li></ul><p>The history above contains the recorded dates, run links and reasons.</p>`) : "");
    }).join("");
    el.innerHTML += pipeIntro("Registry and versioning", "The registry history shows real versions, production aliases, promotion and rollback events when recorded.")
      + `<div class="strip4"><div class="tile"><div class="k">Model collections</div><div class="v">${nf(d.collections, 0)}</div></div><div class="tile"><div class="k">Version records</div><div class="v">${nf(d.records, 0)}</div></div></div>`
      + (d.wandb_project_url ? pipeCard("W&amp;B registry", pipeLink(d.wandb_project_url, "Open W&amp;B project")) : "") + cards
      + pipeCard("Rollback", `<p>Rollback restores a previous production version through the registry workflow. Each version's recorded event reason is shown above; missing reasons are marked as not recorded.</p><p>${pipeLink("/docs/MODEL_VERSIONING.md", "Versioning guide")}</p>`)
      + pipeWhat("Version history lets the team see which model is in production, why a change was made, and which version can be restored. Only versions and reasons present in the registry history are shown; unrecorded retrains remain pending.");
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
    const [d, sys] = await Promise.all([PIPE_MLOPS("governance"), PIPE_MLOPS("system")]);
    const auth = d.authentication || {};
    const routes = (sys.monitored_endpoints || []).map(r => `<tr><td><code>${esc(r.endpoint)}</code></td><td>${esc(r.method)}</td><td>${esc(r.status)}</td></tr>`).join("");
    el.innerHTML += pipeIntro("Serving", "The service exposes versioned endpoints for model predictions and operational checks. Protected inference routes require an API key.")
      + pipeCard("API endpoints", pipeTable(["Endpoint", "Method", "Availability"], routes) + `<p>Prediction: <code>POST /api/v1/predict/energy</code> · anomaly scoring: <code>POST /api/v1/score/anomaly</code> · model list: <code>GET /api/v1/models</code>.</p>`)
      + pipeCard("API key", `<p>${esc(auth.feature || "Inference API key protection")}: ${statusPill(auth.status === "implemented" || auth.status === "configured" ? "ok" : auth.status || "pending")}</p><p>Send the key in the <code>X-API-Key</code> header to protected inference endpoints. Do not put keys in URLs or share them in screenshots.</p>`)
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
      + pipeCard("Drift checks · all eight meters", `<p>Rule ${esc(first.rule || "pending")}; each meter uses its own recorded calibration. Week counts are from ${calWeeks.length ? `${nf(Math.min(...calWeeks), 0)}–${nf(Math.max(...calWeeks), 0)} normal weeks` : "pending"}; detector counts below are weeks with at least one alert.</p>${pipeTable(["Meter", "Detector", "#2017 H1 calibration", "#2017 H2 real data"], rows)}<p class="small">These are real-data counts. Simulated drift scenarios are available on the <a href="#mlops">MLOps drift page</a>.</p>`)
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

PIPE_TABS.forEach(([key, label], i) => {
  const view = `pipe-${key}`;
  registerTab(view, label, 60 + i, `#${view}`);
});
