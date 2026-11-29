/* MLOps tab (Induce drift, pipeline, lifecycle, versioning, scores, governance, system, Grafana) and the Phase 1 tab.
   Owner: platform-pipeline session. */
"use strict";

// MLOps sub-pages (formerly the separate React dashboard, now legacy/frontend). Older #mlops links open the Pipeline map.
const MLOPS_SUBS = [["mlops-pipeline", "Pipeline map"], ["mlops-lifecycle", "Lifecycle"], ["mlops-versioning", "Versioning"],
  ["mlops-scores", "Model scores"], ["mlops-governance", "Governance"], ["mlops-system", "System"], ["mlops-grafana", "Grafana"]];

// The former Drift sub-page moved to legacy/dashboard_mlops_drift_page_2026-11-28/ (drift is shown on the live
// Prediction and Anomalies tabs). driftOptions stays: site.js uses it to pick the default building for old #mlops links.
const driftOptions = () => once("drift:options", () => api("/api/site/drift/options"));

// ================================================================== MLOps pages (lifecycle, pipeline, versioning, scores, governance, system)
// Every value comes from GET /api/v1/mlops/* (src/green_building/api/v1/mlops.py), which reads the repo files at request time.
const mlops = p => once(`mlops:${p}`, () => api(`/api/v1/mlops/${p}`));
const mlopsNav = cur => `<nav class="subtabs" aria-label="MLOps pages">${MLOPS_SUBS.map(([k, l]) =>
  `<a href="#${k}"${k === cur ? ` aria-current="page"` : ""}>${l}</a>`).join("")}</nav>`;
const STATUS_PILL = { ok: ["pass", "in place"], pass: ["pass", "pass"], partial: ["medium", "partial"], unavailable: ["", "not in this deployment"],
  not_deployed: ["", "not in this deployment"], fail: ["fail", "failing"], missing: ["fail", "missing"], production: ["pass", "production"],
  candidate: ["medium", "candidate"], archived: ["", "archived"], active: ["pass", "active"], documented: ["pass", "documented"], configured: ["pass", "configured"] };
const statusPill = s => { const [c, l] = STATUS_PILL[s] || ["", String(s ?? "unknown").replace(/_/g, " ")]; return `<span class="pill ${c}">${esc(l)}</span>`; };
const LIFECYCLE_LINK = { pipeline: "mlops-pipeline", versioning: "mlops-versioning", drift: "m2", system: "mlops-system", governance: "mlops-governance" };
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
  el.innerHTML = phaseNav(state.view) + mlopsNav(state.view);
  await MLOPS_VIEWS[state.view](el);
}

// ================================================================== PHASE 1 (the /present page, embedded: it keeps its own styles and scripts)
function viewPhase1(el) {
  if (el.querySelector("iframe")) return;   // keep its scroll position and demo state between visits
  el.innerHTML = phaseNav("phase1") + `<div class="intro"><span class="tag">Phase 1</span><h1>Phase 1 review and “Try the models”</h1>
      <p class="lead">The Phase 1 results by checklist item, and live model demos. <a href="/present" target="_blank" rel="noopener">Open full screen ↗</a></p></div>
    <iframe class="p1-frame" src="/present" title="Phase 1 review"></iframe>`;
}


// No top tabs of their own: the MLOps pages are "The whole platform" in Phase 3, the review page is the last Phase 1 step
// (phaseNav and the phase tabs are in js/pipeline.js). Old #mlops, #pipe and #pipe-* links keep working.
registerView("mlops", () => { location.replace("#mlops-pipeline"); }, { top: "ph3", picker: false });   // old Drift links
registerView("pipe", () => { location.replace("#pipe-acquisition"); }, { top: "ph1", picker: false });
MLOPS_SUBS.filter(([k]) => k !== "mlops").forEach(([k]) => registerView(k, viewMlopsPage, { top: "ph3", picker: false }));
registerView("phase1", viewPhase1, { top: "ph1", picker: false });
