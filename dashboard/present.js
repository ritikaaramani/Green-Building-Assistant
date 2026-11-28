/* Phase 1 presentation page. Renders only from /api/phase1/summary; no number is typed here. */
"use strict";

const SECTIONS = [
  ["header", "Overview"], ["acquisition", "Dataset acquisition"], ["exploration", "Data exploration"],
  ["features", "Feature engineering"], ["models", "Baselines & evaluation"], ["git", "Git repository"],
  ["dvc", "DVC versioning"], ["tracking", "Experiment tracking"], ["open_items", "Open questions"],
];

// ------------------------------------------------------------------ helpers
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const NA = '<span class="na">not available</span>';
const isNA = v => v === null || v === undefined || v === "" || (typeof v === "number" && !isFinite(v));
const int = v => isNA(v) ? NA : Number(v).toLocaleString("en-US");
const dec = (v, d = 3) => isNA(v) ? NA : Number(v).toFixed(d);
const sgn = (v, d = 3) => isNA(v) ? NA : (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d);
const pct = (v, d = 1) => isNA(v) ? NA : (v * 100).toFixed(d) + "%";
const txt = v => isNA(v) ? NA : esc(v);
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const pill = (status, label) => {
  const cls = status === "Done" ? "done" : status === "Fail" ? "fail" : "open";
  return `<span class="pill ${cls}">${esc(label || status)}</span>`;
};
const pendingOr = v => v === "Pending" ? pill("Open", "Pending") : md(v);

function md(src) {
  if (isNA(src)) return NA;
  const inline = s => esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (m, t, u) => `<a href="${u}" target="_blank" rel="noopener">${t}</a>`)
    .replace(/&lt;(https?:\/\/[^&\s]+)&gt;/g, '<a href="$1" target="_blank" rel="noopener">$1</a>');
  const lines = String(src).split("\n");
  let html = "", i = 0;
  while (i < lines.length) {
    const l = lines[i].trim();
    if (l.startsWith("|")) {
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        const cells = lines[i].trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
        if (!cells.every(c => /^:?-{3,}:?$/.test(c))) rows.push(cells);
        i++;
      }
      html += '<div class="tablewrap"><table><thead><tr>' + rows[0].map(c => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>" +
        rows.slice(1).map(r => "<tr>" + r.map(c => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") + "</tbody></table></div>";
      continue;
    }
    if (/^[-*] /.test(l)) {
      html += "<ul>";
      while (i < lines.length && /^[-*] /.test(lines[i].trim())) { html += `<li>${inline(lines[i].trim().slice(2))}</li>`; i++; }
      html += "</ul>";
      continue;
    }
    if (l === "" || l.startsWith(">")) { if (l.startsWith(">")) html += `<p class="muted">${inline(l.replace(/^>\s?/, ""))}</p>`; i++; continue; }
    let para = l; i++;
    while (i < lines.length && lines[i].trim() && !/^(\||[-*] |>)/.test(lines[i].trim())) { para += " " + lines[i].trim(); i++; }
    html += `<p>${inline(para)}</p>`;
  }
  return `<div class="md">${html}</div>`;
}

function table(headers, rows, opts = {}) {
  const th = headers.map((h, j) => `<th class="${(opts.num || []).includes(j) ? "num" : ""}">${h}</th>`).join("");
  const body = rows.map(r => `<tr class="${r._cls || ""}">` + r.cells.map((c, j) =>
    `<td class="${(opts.num || []).includes(j) ? "num" : ""}${r._z && r._z[j] ? " z" : ""}">${c}</td>`).join("") + "</tr>").join("");
  return `<div class="tablewrap"><table class="${opts.cls || ""}"><thead><tr>${th}</tr></thead><tbody>${body}</tbody></table></div>`;
}
const R = (cells, cls) => ({ cells, _cls: cls });

function limitations(list) {
  const items = (list || []).length ? list.map(x => `<li>${md(x).replace(/^<div class="md"><p>|<\/p><\/div>$/g, "")}</li>`).join("") : `<li>${NA}</li>`;
  return `<div class="limits"><h4>Known limitations</h4><ul class="lim">${items}</ul></div>`;
}

// ------------------------------------------------------------------ charts
const CHARTS = [];   // [canvasId, builder()] so charts can be redrawn on theme change
let LIVE = {};
function chart(id, build) { CHARTS.push([id, build]); return `<div class="chart" ><canvas id="${id}" role="img"></canvas></div>`; }
function drawCharts() {
  if (!window.Chart) return;
  Chart.defaults.font.size = 15;
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  Chart.defaults.color = css("--muted");
  Chart.defaults.borderColor = css("--line");
  for (const [id, build] of CHARTS) {
    const el = document.getElementById(id);
    if (!el) continue;
    if (LIVE[id]) LIVE[id].destroy();
    const cfg = build();
    el.setAttribute("aria-label", cfg.options?.plugins?.title?.text || id);
    LIVE[id] = new Chart(el, cfg);
  }
}
const ACC = () => css("--accent"), G1 = () => css("--base"), G2 = () => css("--base-2");
function bars({ labels, sets, yTitle, xTitle, horizontal = false, title, zero = true }) {
  return {
    type: "bar",
    data: { labels, datasets: sets.map(s => ({ label: s.label, data: s.data, backgroundColor: s.color, borderRadius: 4, maxBarThickness: 46 })) },
    options: {
      indexAxis: horizontal ? "y" : "x", responsive: true, maintainAspectRatio: false, animation: false,
      plugins: { legend: { display: sets.length > 1, position: "bottom", labels: { color: css("--ink") } },
                 title: { display: !!title, text: title, color: css("--ink"), font: { size: 17, weight: "600" } },
                 tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.raw === null ? "not available" : c.raw}` } } },
      scales: {
        [horizontal ? "x" : "y"]: { beginAtZero: zero, title: { display: !!yTitle, text: yTitle, color: css("--ink") }, grid: { color: css("--line") } },
        [horizontal ? "y" : "x"]: { title: { display: !!xTitle, text: xTitle, color: css("--ink") }, grid: { display: false }, ticks: { color: css("--ink") } },
      },
    },
  };
}

// ------------------------------------------------------------------ sections
function sHeader(S) {
  const h = S.header, ck = h.checklist || [];
  const done = ck.filter(c => c.status === "Done").length;
  return `<section class="slide hero" id="header"><h2>${txt(h.project)}</h2>
    <p class="lead">${txt(h.phase)}: ${done} of ${ck.length} checklist items done. Open items are shown as open.</p>
    <div class="meta"><span>Branch <b>${txt(h.branch)}</b></span>
      <span>Commit <b title="${esc(h.commit || "")}">${txt(h.commit_short)}</b> ${h.commit_subject ? "· " + esc(h.commit_subject) : ""}</span>
      <span>Generated <b>${txt((h.generated_at || "").slice(0, 10))}</b></span></div>
    ${window.DEMO ? `<p><a class="btn" href="#demo">Try the models live →</a> <span class="small muted">pick a building, change inputs and thresholds, and see every model respond</span></p>` : ""}
    <div class="strip">${ck.map(c => `<a href="#${c.section}">${pill(c.status)}<div class="lbl">${esc(c.label)}</div><div class="det">${esc(c.detail)}</div></a>`).join("")}</div>
  </section>`;
}

function sAcquisition(S) {
  const a = S.acquisition, sc = a.scope || {}, sp = a.split || {};
  const src = a.source || {};
  const days = s => Date.parse(s) / 864e5;
  const order = ["train", "validation", "test"].filter(k => sp[k]);
  const lo = order.length ? days(sp[order[0]].start) : 0, hi = order.length ? days(sp[order.at(-1)].end) : 1;
  const tl = order.map(k => `<div class="${k}" style="flex:${(days(sp[k].end) - days(sp[k].start)) / (hi - lo)}">${k} · ${esc(sp[k].start)} → ${esc(sp[k].end)}</div>`).join("");
  return `<section class="slide" id="acquisition"><h2>Dataset acquisition and approval</h2>
    <p class="lead">Building Data Genome Project 2. Source, license and approval as recorded in <code>docs/DATA_CARD.md</code>.</p>
    <div class="grid g4">
      <div class="card stat"><div class="v">${int(sc.buildings)}</div><div class="k">buildings</div></div>
      <div class="card stat"><div class="v">${int(sc.sites)}</div><div class="k">sites</div></div>
      <div class="card stat"><div class="v">${int(sc.meter_series)}</div><div class="k">meter series</div></div>
      <div class="card stat"><div class="v">${int(sc.hours)}</div><div class="k">hourly steps, ${txt((sc.time_start || "").slice(0, 10))} → ${txt((sc.time_end || "").slice(0, 10))}</div></div>
    </div>
    <h3>Split (one for every model)</h3>
    <div class="timeline">${tl || NA}</div>
    <div class="tl-axis"><span>${txt(order.length ? sp[order[0]].start : null)}</span><span>end-exclusive dates from <code>configs/phase1.yaml</code></span><span>${txt(order.length ? sp[order.at(-1)].end : null)}</span></div>
    <div class="grid g2" style="margin-top:22px">
      <div class="card"><h4>Source and citation</h4>${Object.keys(src).length ? Object.entries(src).map(([k, v]) => `<p><strong>${esc(k)}:</strong> ${md(v).replace(/^<div class="md"><p>|<\/p><\/div>$/g, "")}</p>`).join("") : NA}</div>
      <div class="card"><h4>Approval</h4>${table(["Field", "Value"], Object.entries(a.approval || {}).map(([k, v]) => R([esc(k), pendingOr(v)])))}
        <h4>License</h4>${md(a.license)}</div>
    </div>
  </section>`;
}

function sExploration(S) {
  const e = S.exploration;
  const bm = e.availability_by_meter || [];
  const site = e.availability_by_site;
  let matrix = NA;
  if (site) {
    matrix = table(["Site", ...site.meters], site.rows.map(r => ({ cells: [esc(r.site), ...site.meters.map(m => r[m] ? int(r[m]) : "–")], _z: [false, ...site.meters.map(m => !r[m])] })),
      { num: site.meters.map((_, j) => j + 1), cls: "matrix" });
  }
  return `<section class="slide" id="exploration"><h2>Data exploration</h2>
    <p class="lead">From <code>${txt(e.report)}</code> (generated ${txt((e.generated || "").slice(0, 10))}). Meters stay separate; units are never combined.</p>
    <div class="grid g2">
      <div class="card"><h4>Availability by meter</h4>${table(["Meter", "Series", "Sites", "Observed", "Removed by BDG2 cleaning"],
        bm.map(r => R([esc(r.meter), int(r.series), int(r.sites), isNA(r.observed_pct) ? NA : r.observed_pct + "%", isNA(r.removed_by_cleaning_pct) ? NA : r.removed_by_cleaning_pct + "%"])), { num: [1, 2, 3, 4] })}</div>
      <div class="card"><h4>Buildings with each meter, by site</h4>${matrix}</div>
    </div>
    <h3>Figures</h3>
    <div class="grid g2">${(e.figures || []).map((f, _, all) => ({ ...f, caption: all.filter(g => g.caption === f.caption).length > 1 && f.alt ? `${f.caption} · ${f.alt}` : f.caption })).map(f => `<figure>${f.exists ? `<img loading="lazy" src="${esc(f.url)}" alt="${esc(f.caption || f.alt)}">` : NA}<figcaption>${txt(f.caption)}</figcaption></figure>`).join("") || NA}</div>
  </section>`;
}

function sFeatures(S) {
  const f = S.features;
  const evid = (f.rule_evidence || []).map(r => {
    const chips = (r.evidence || []).map(e => `<span class="chip ${e.passed === true ? "ok" : e.passed === false ? "no" : "na"}">${e.passed === true ? "✓" : e.passed === false ? "✗" : "?"} ${esc(e.name)}${e.passed === null || e.passed === undefined ? " · not available" : ""}</span>`).join("");
    let detail = "";
    const d = r.detail || {};
    if (d.zero_readings_removed_by_bdg2_cleaning) detail = `<div class="small muted">Zero readings removed by BDG2 cleaning (kept missing, never zero): ` +
      Object.entries(d.zero_readings_removed_by_bdg2_cleaning).filter(([, v]) => v).map(([m, v]) => `${esc(m)} ${int(v)}`).join(" · ") + "</div>";
    if (d.dvc_stages_reading_params) detail = `<div class="small muted">DVC stages reading <code>configs/phase1.yaml</code> params: ${d.dvc_stages_reading_params.map(esc).join(", ")}</div>`;
    return `<div class="card"><h4>${esc(r.rule)}</h4><div class="chips">${chips || NA}</div>${detail}</div>`;
  }).join("");
  const groups = (f.m2_feature_groups || {})["1"] || {};
  const top = (f.m2_top_features || {})["1"] || [];
  return `<section class="slide" id="features"><h2>Feature engineering</h2>
    <p class="lead">Six unified tables built from raw BDG2; ${f.validation_passed === true ? "all data contracts pass" : f.validation_passed === false ? "some data contracts fail" : "contract status not available"}.</p>
    <div class="card">${table(["Table", "Grain and contents", "Rows"], (f.tables || []).map(t => R([`<code>${esc(t.table)}</code>`, md(t.grain), int(t.rows)])), { num: [2] })}</div>
    <h3>Hard rules and their evidence</h3>
    <div class="grid g2">${evid}</div>
    <h3>Model 2 features (t+1h)</h3>
    <div class="grid g2">
      <div class="card">${table(["Group", "Features"], Object.entries(groups).filter(([, v]) => v.length).map(([g, v]) => R([esc(g), v.map(x => `<code>${esc(x)}</code>`).join(" ")])))}</div>
      <div class="card">${top.length ? chart("c-top", () => bars({ labels: top.map(t => t[0]), sets: [{ label: "importance", data: top.map(t => +t[1].toFixed(4)), color: ACC() }], yTitle: "XGBoost gain importance (share)", horizontal: true, title: "Top features, t+1h" })) : NA}</div>
    </div>
  </section>`;
}

function cardM1(m) {
  const meters = m.meters || {}, ext = m.external || {}, sens = m.sensitivity;
  const order = Object.keys(meters).sort((a, b) => (meters[b].assessed || 0) - (meters[a].assessed || 0));
  const extKeys = Object.keys(ext);
  const label = k => k === "energystar_score_hog" ? "ENERGY STAR (Hog)" : k === "rating_letter_uk_ie" ? "Letter rating A–G (UK/IE)" : k;
  const reading = extKeys.map(k => `${label(k)}, n=${int(ext[k].n)}: peer ${sgn(ext[k].spearman_peer_percentile)} vs global ${sgn(ext[k].spearman_global_baseline)} (expected ${esc(ext[k].expected_sign)})`).join("; ");
  let sensHtml = "";
  if (sens && sens.scenarios) {
    const b = sens.baseline || {};
    sensHtml = `<h4>Coverage-threshold sensitivity (electricity)</h4>` + table(["Train days covered", "Hours per day", "Assessed", "All meters assessed", "Rank stability", "Band agreement", "ENERGY STAR ρ"],
      sens.scenarios.map(s => {
        const e = (s.meters || {}).electricity || {};
        const all = Object.values(s.meters || {}).reduce((t, v) => t + (v.assessed || 0), 0);
        const es = (s.external_validity_electricity || {}).energystar_score_hog || {};
        const cur = s.min_train_coverage === b.min_train_coverage && s.daily_min_hours === b.daily_min_hours;
        return R([pct(s.min_train_coverage, 0) + (cur ? " (current)" : ""), `${int(s.daily_min_hours)}/24`, int(e.assessed), int(all), dec(e.stability_spearman_2016_vs_2017), dec(e.band_agreement_2017), sgn(es.spearman_peer_percentile)], cur ? "me" : "");
      }), { num: [2, 3, 4, 5, 6] }) + `<p class="small muted">${txt(sens.note)}</p>`;
  }
  return `<div class="card model" id="m1"><h3>Model 1 — Efficiency peer benchmark</h3>
    <p class="reading">${reading || NA}</p>
    <div class="grid g2">
      <div>${extKeys.length ? chart("c-m1", () => bars({ labels: extKeys.map(label), yTitle: "Spearman ρ with external label", zero: true,
        sets: [{ label: "Peer percentile (M1)", data: extKeys.map(k => ext[k].spearman_peer_percentile), color: ACC() },
               { label: "Global ranking (baseline)", data: extKeys.map(k => ext[k].spearman_global_baseline), color: G1() }], title: "External checks (labels never used for fitting)" })) : NA}</div>
      <div>${table(["Meter", "Assessed", "Inefficient", "Uncertain", "Rank stability", "Band agreement"],
        order.map(k => { const v = meters[k], bd = v.bands || {}; return R([esc(k), int(v.assessed), int(bd.inefficient), int(bd.uncertain), dec(v.stability_spearman_2016_vs_2017), dec(v.band_agreement_2017)]); }), { num: [1, 2, 3, 4, 5] })}
        <p class="small muted">Rank stability: Spearman between 2016 and 2017 percentiles. Band agreement: share of buildings in the same band in 2017.</p></div>
    </div>${sensHtml}${limitations(m.limitations)}</div>`;
}

function cardM2(m) {
  const H = m.horizons || {}, hs = Object.keys(H).sort((a, b) => a - b);
  const models = [["xgboost", "XGBoost (M2)"], ["persistence", "Persistence"], ["seasonal_naive", "Seasonal naive (168 h)"]];
  const get = (h, k, f) => ((H[h] || {})[k] || {})[f];
  const cv = (h, k) => (((H[h] || {}).per_building || {}).median_cvrmse || {})[k];
  const reading = hs.map(h => {
    const x = get(h, "xgboost", "rmse"), p = get(h, "persistence", "rmse");
    return `t+${h}h: RMSE ${dec(x, 2)} kWh vs persistence ${dec(p, 2)} (${isNA(x) || isNA(p) ? NA : Math.round((1 - x / p) * 100) + "% lower"})`;
  }).join("; ");
  const rows = [];
  hs.forEach(h => models.forEach(([k, l]) => rows.push(R([`t+${h}h`, esc(l), dec(get(h, k, "mae"), 2), dec(get(h, k, "rmse"), 2), dec(get(h, k, "r2")), dec(cv(h, k))], k === "xgboost" ? "me" : ""))));
  const dummy = hs.map(h => `t+${h}h dummy (train mean) MAE ${dec(get(h, "dummy", "mae"), 2)} kWh`).join(", ");
  const blds = hs.map(h => `t+${h}h ${int((H[h] || {}).buildings)} test buildings`).join(", ");
  return `<div class="card model" id="m2"><h3>Model 2 — Energy prediction (XGBoost)</h3>
    <p class="reading">${reading || NA}</p>
    <div class="grid g2">
      <div>${hs.length ? chart("c-m2", () => bars({ labels: hs.map(h => `t+${h}h`), yTitle: "Test RMSE (kWh per building-hour)",
        sets: models.map(([k, l], j) => ({ label: l, data: hs.map(h => get(h, k, "rmse") ?? null), color: j === 0 ? ACC() : j === 1 ? G1() : G2() })), title: "Test RMSE, lower is better" })) : NA}</div>
      <div>${table(["Horizon", "Model", "MAE (kWh)", "RMSE (kWh)", "R²", "Median CV(RMSE)"], rows, { num: [2, 3, 4, 5] })}
        <p class="small muted">${dummy}. Not charted: it would flatten the scale. ${blds}; trained on ${int((H[hs[0]] || {}).train_buildings)} buildings, ${int(m.rows_per_building)} rows each.</p></div>
    </div>${limitations(m.limitations)}</div>`;
}

function cardM3(m) {
  const inj = m.injection || {}, hl = inj.hour_level || {}, rec = inj.hour_recall_by_type || {}, win = inj.window_detection_rate || {};
  const names = Object.keys(hl);
  const mine = names.find(n => /model 3/i.test(n)) || names[0];
  const others = names.filter(n => n !== mine);
  const ordered = [mine, ...others].filter(Boolean);
  const color = (n, j) => n === mine ? ACC() : j % 2 ? G1() : G2();
  // display names for the metric keys, as the evaluation describes the baselines
  const LABEL = { "time_of_week (baseline)": "Time-of-week MAD baseline", "zscore_raw (baseline)": "Raw z-score baseline" };
  const lbl = n => LABEL[n] || n;
  const reading = mine ? `Hour-level F1 ${dec(hl[mine].f1)} vs ${others.map(o => `${dec(hl[o].f1)} (${esc(lbl(o))})`).join(" and ")} on ${int(inj.injected_windows)} injected windows in ${int(inj.buildings)} test buildings` : NA;
  const types = Object.keys(rec[mine] || {});
  const test = (m.real_data || {}).test || {};
  const sev = test.episodes_by_severity || {};
  return `<div class="card model" id="m3"><h3>Model 3 — Anomaly detection</h3>
    <p class="reading">${reading}</p>
    <div class="grid g2">
      <div>${ordered.length ? chart("c-m3", () => bars({ labels: ["Precision", "Recall", "F1"], yTitle: "Score (0–1), injected test anomalies",
        sets: ordered.map((n, j) => ({ label: lbl(n), data: [hl[n].precision, hl[n].recall, hl[n].f1].map(v => +v.toFixed(3)), color: color(n, j) })), title: "Hour-level detection vs baselines" })) : NA}</div>
      <div>${table(["Method", "Precision", "Recall", "F1", "Flag rate, clean hours"], ordered.map(n => R([esc(lbl(n)), dec(hl[n].precision), dec(hl[n].recall), dec(hl[n].f1), pct(hl[n].flag_rate_clean_hours)], n === mine ? "me" : "")), { num: [1, 2, 3, 4] })}
        <p class="small muted">${txt(m.method_note)}</p></div>
    </div>
    <div class="grid g2">
      <div>${types.length ? chart("c-m3t", () => bars({ labels: types.map(t => t.replace(/_/g, " ")), yTitle: "Hour-level recall (0–1)",
        sets: ordered.map((n, j) => ({ label: lbl(n), data: types.map(t => +((rec[n] || {})[t] ?? 0).toFixed(3)), color: color(n, j) })), title: "Recall by anomaly type" })) : NA}</div>
      <div><h4>Window detection rate</h4>${table(["Type", ...ordered.map(n => esc(lbl(n)))], types.map(t => R([esc(t.replace(/_/g, " ")), ...ordered.map(n => pct((win[n] || {})[t], 0))])), { num: ordered.map((_, j) => j + 1) })}
        <h4>Real test data (2017 H2)</h4>${table(["Detectors", "Buildings", "Flag rate", "Episodes", "High", "Medium", "Low"],
          [R([int(m.detectors), int(test.buildings), pct(test.flag_rate), int(test.episodes), int(sev.high), int(sev.medium), int(sev.low)])], { num: [0, 1, 2, 3, 4, 5, 6] })}
        <p class="small muted">Flag rates on real data are not accuracy: BDG2 has no anomaly labels.</p></div>
    </div>${limitations(m.limitations)}</div>`;
}

function cardM4(m) {
  const cp = m.changepoint || {}, rf = m.rf || {};
  const meters = Object.keys(cp).sort((a, b) => (cp[b].cards || 0) - (cp[a].cards || 0));
  const el = cp.electricity || {};
  const reading = el.cards ? `Electricity: median test CV(RMSE) ${dec(el.median_test_cvrmse)} vs ${dec(el.median_test_baseline_cvrmse)} for a flat 1P model; beats it in ${pct(el.share_beats_baseline_test, 0)} of ${int(el.cards)} buildings` : NA;
  const drivers = Object.entries(rf.drivers_permutation_importance_validation || {}).sort((a, b) => b[1] - a[1]).slice(0, 8);
  const rft = rf.test || {}, rfv = rf.validation || {};
  const mainForm = f => { const e = Object.entries(f || {}).sort((a, b) => b[1] - a[1])[0]; return e ? `${esc(e[0])} ${int(e[1])}` : NA; };
  return `<div class="card model" id="m4"><h3>Model 4 — Building performance</h3>
    <p class="reading">${reading}</p>
    <div class="grid g2">
      <div>${meters.length ? chart("c-m4", () => bars({ labels: meters, yTitle: "Median test CV(RMSE), lower is better",
        sets: [{ label: "Change-point model (M4)", data: meters.map(k => +cp[k].median_test_cvrmse.toFixed(3)), color: ACC() },
               { label: "Flat 1P baseline", data: meters.map(k => +cp[k].median_test_baseline_cvrmse.toFixed(3)), color: G1() }], title: "Daily weather models by meter" })) : NA}</div>
      <div>${table(["Meter", "Cards", "Main form", "Test CV(RMSE)", "1P", "Beats 1P", "Reliable"],
        meters.map(k => { const v = cp[k]; return R([esc(k), int(v.cards), mainForm(v.forms), dec(v.median_test_cvrmse), dec(v.median_test_baseline_cvrmse), pct(v.share_beats_baseline_test, 0), pct(v["share_reliable_val_cvrmse_le_0.30"], 0)]); }), { num: [1, 3, 4, 5, 6] })}
        <p class="small muted">Reliable = validation CV(RMSE) ≤ 0.30; only reliable models feed weather-based findings.</p></div>
    </div>
    <div class="grid g2">
      <div>${drivers.length ? chart("c-m4rf", () => bars({ labels: drivers.map(d => d[0]), horizontal: true, yTitle: "Permutation importance (validation)",
        sets: [{ label: "importance", data: drivers.map(d => +d[1].toFixed(4)), color: ACC() }], title: "RF drivers of daily electricity per m²" })) : NA}</div>
      <div><h4>RF vs peer-mean baseline</h4>${table(["Split", "Model", "R²", "Median abs % error"],
        [["validation", rfv], ["test", rft]].flatMap(([n, s]) => [R([n, "Random Forest", dec((s.rf || {}).r2), pct((s.rf || {}).median_abs_pct_error, 0)], "me"),
          R([n, "Peer mean (baseline)", dec((s.peer_mean_baseline || {}).r2), pct((s.peer_mean_baseline || {}).median_abs_pct_error, 0)])]), { num: [2, 3] })}
        <p class="small muted">Importances are cross-building associations, not causes.</p></div>
    </div>${limitations(m.limitations)}</div>`;
}

function cardRec(m) {
  const sev = m.by_severity || {}, cite = m.recommendations_citing_each_model || {};
  const sevK = ["high", "medium", "low"].filter(k => k in sev);
  const citeK = Object.keys(cite).sort((a, b) => cite[b] - cite[a]);
  const reading = isNA(m.recommendations) ? NA : `${int(m.recommendations)} recommendations for ${int(m.buildings_with_recommendations)} of ${int(m.buildings)} buildings; ${int(m.recommendations_combining_2plus_models)} combine evidence from two or more models`;
  return `<div class="card model" id="mrec"><h3>Recommendations</h3>
    <p class="reading">${reading}</p>
    <div class="grid g2">
      <div>${sevK.length ? chart("c-rs", () => bars({ labels: sevK, yTitle: "Recommendations", sets: [{ label: "by severity", data: sevK.map(k => sev[k]), color: ACC() }], title: "By severity" })) : NA}</div>
      <div>${citeK.length ? chart("c-rc", () => bars({ labels: citeK, horizontal: true, yTitle: "Recommendations citing the model", sets: [{ label: "citing", data: citeK.map(k => cite[k]), color: ACC() }], title: "By evidence source" })) : NA}</div>
    </div>
    <p class="small muted">${txt(m.score_basis)}</p>${limitations(m.limitations)}</div>`;
}

function sModels(S) {
  const m = S.models;
  return `<section class="slide" id="models"><h2>Baseline models and initial evaluation</h2>
    <p class="lead">Every model is compared with a baseline on the test half-year (2017 H2). All fitting uses 2016 only. Our model in the accent colour, baselines in grey.</p>
    ${cardM1(m.efficiency)}${cardM2(m.prediction)}${cardM3(m.anomaly)}${cardM4(m.performance)}${cardRec(m.recommendations)}
  </section>`;
}

function sGit(S) {
  const g = S.git, t = g.tests, ci = g.ci || {}, pr = g.pr || {};
  const sync = isNA(g.ahead) ? NA : g.ahead === 0 && g.behind === 0 ? pill("Done", "in sync with " + (g.upstream || "remote")) : pill("Open", `${g.ahead} ahead, ${g.behind} behind`);
  const tests = t ? `${pill(t.failed + t.errors === 0 ? "Done" : "Fail", t.failed + t.errors === 0 ? "passing" : "failing")} <b>${int(t.passed)}</b> passed · ${int(t.skipped)} skipped · ${int(t.failed)} failed · ${int(t.errors)} errors <span class="small muted">(run ${txt((t.timestamp || "").slice(0, 16).replace("T", " "))})</span>` : NA;
  const ciRun = ci.run ? `${pill(ci.run.conclusion === "success" ? "Done" : ci.run.conclusion ? "Fail" : "Open", ci.run.conclusion || ci.run.status)} <a href="${esc(ci.run.url)}" target="_blank" rel="noopener">run</a>` : NA;
  const prGh = Array.isArray(pr.github) ? (pr.github.length ? pr.github.map(p => `<a href="${esc(p.url)}" target="_blank" rel="noopener">#${p.number}</a> ${esc(p.state)}`).join(", ") : pill("Open", "not opened")) : NA;
  return `<section class="slide" id="git"><h2>Git repository</h2>
    <p class="lead">Code, configs, <code>dvc.yaml</code>/<code>dvc.lock</code>, reports and tests are in Git; data and models are in DVC.</p>
    <div class="grid g3">
      <div class="card"><h4>Branch</h4><p><code>${txt(g.branch)}</code> on <code>${txt(g.remote)}</code></p><p>${sync}</p></div>
      <div class="card"><h4>Tests</h4><p>${tests}</p><p class="small muted">pytest with WANDB_MODE=disabled, read from <code>reports/phase1/tests/junit.xml</code></p></div>
      <div class="card"><h4>CI and PR</h4><p>CI workflow: ${ci.configured ? `<code>${esc(ci.file)}</code>` : pill("Open", "not configured")}</p><p>Latest run: ${ciRun}</p>
        <p>PR into main: ${prGh}</p><p class="small muted">Draft: ${pr.draft_file ? `<code>${esc(pr.draft_file)}</code>` : NA}</p></div>
    </div>
    <h3>Recent commits</h3>
    <div class="card">${table(["Date", "Commit", "Message"], (g.commits || []).map(c => R([`<span class="nowrap">${esc(c.date)}</span>`, `<code class="nowrap">${esc(c.sha)}</code>`, esc(c.subject)])))}</div>
  </section>`;
}

function flowSvg(stages, edges) {
  const names = stages.map(s => s.name), preds = {};
  edges.forEach(([a, b]) => (preds[b] = preds[b] || []).push(a));
  const depth = {};
  const d = n => depth[n] ?? (depth[n] = Math.max(0, ...(preds[n] || []).map(p => d(p) + 1)));
  names.forEach(d);
  const cols = {};
  names.forEach(n => (cols[depth[n]] = cols[depth[n]] || []).push(n));
  const W = 150, H = 46, GX = 54, GY = 22, P = 16;
  const ncol = Math.max(...Object.keys(cols).map(Number)) + 1, nrow = Math.max(...Object.values(cols).map(c => c.length));
  const pos = {};
  Object.entries(cols).forEach(([c, list]) => list.forEach((n, r) => {
    const off = (nrow - list.length) * (H + GY) / 2;
    pos[n] = { x: P + c * (W + GX), y: P + off + r * (H + GY) };
  }));
  const width = P * 2 + ncol * W + (ncol - 1) * GX, height = P * 2 + nrow * H + (nrow - 1) * GY;
  const lines = edges.map(([a, b]) => {
    const s = pos[a], t = pos[b], x1 = s.x + W, y1 = s.y + H / 2, x2 = t.x - 4, y2 = t.y + H / 2, mx = (x1 + x2) / 2;
    return `<path d="M${x1} ${y1} C${mx} ${y1} ${mx} ${y2} ${x2} ${y2}" marker-end="url(#arr)"/>`;
  }).join("");
  const boxes = stages.map(s => `<g><title>${esc(s.cmd || s.name)}${s.locked ? " (locked in dvc.lock)" : " (NOT in dvc.lock)"}</title><rect class="${s.locked ? "locked" : ""}" x="${pos[s.name].x}" y="${pos[s.name].y}" width="${W}" height="${H}" rx="8"/>
    <text x="${pos[s.name].x + W / 2}" y="${pos[s.name].y + H / 2 + 5}" text-anchor="middle">${esc(s.name)}</text></g>`).join("");
  return `<svg class="flow" viewBox="0 0 ${width} ${height}" role="img" aria-label="DVC pipeline stages and their dependencies">
    <defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z"/></marker></defs>${lines}${boxes}</svg>`;
}

function sDvc(S) {
  const v = S.dvc, st = v.stages || [];
  const locked = st.filter(s => s.locked).length;
  const legacy = v.legacy_pending || [];
  const lh = legacy.length ? Object.keys(legacy[0]) : [];
  return `<section class="slide" id="dvc"><h2>DVC dataset versioning</h2>
    <p class="lead">${int(st.length)} pipeline stages in <code>dvc.yaml</code>, ${int(locked)} locked in <code>dvc.lock</code>. Remote: <code>${txt(v.remote)}</code>.</p>
    <div class="card">${st.length ? flowSvg(st, v.edges || []) : NA}<p class="small muted">Arrows are direct data dependencies (dvc.yaml deps on another stage's outs). Hover a stage for its command.</p></div>
    <div class="grid g2" style="margin-top:18px">
      <div class="card"><h4>Phase 1 pipeline objects ${/in sync/i.test(v.phase1_status || "") ? pill("Done", "pushed") : pill("Open", "check")}</h4>${md(v.phase1_status)}</div>
      <div class="card"><h4>Legacy objects, out of Phase 1 scope ${legacy.length ? pill("Open", `${legacy.length} pending owners`) : ""}</h4>${legacy.length ? table(lh, legacy.map(r => R(lh.map(k => md(r[k]).replace(/^<div class="md"><p>|<\/p><\/div>$/g, ""))))) : NA}</div>
    </div>
  </section>`;
}

function sTracking(S) {
  const t = S.tracking, runs = t.runs || {}, bf = t.backfill || {};
  const runRow = ([k, r]) => R([esc(k), r && r.url ? `<a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.run_id)}</a>` : txt(r && r.run_id), r && r.registry ? `<code class="nowrap" title="${esc(r.registry)}">${esc(r.registry.split("/").pop())}</code>` : "–", r && r.status === "logged" ? pill("Done", "logged") : pill("Open", (r && r.status) || "missing")]);
  return `<section class="slide" id="tracking"><h2>Experiment tracking</h2>
    <p class="lead">Weights &amp; Biases project <code>${txt(t.project)}</code>; entity ${t.entity ? `<code>${esc(t.entity)}</code>` : pill("Open", "team entity pending")}. Logged ${txt((t.logged_at || "").slice(0, 10))} at commit <code>${txt((t.logged_git_sha || "").slice(0, 7))}</code>.</p>
    <div class="card">${md(t.approval_note)}</div>
    <div class="grid g2" style="margin-top:18px">
      <div class="card"><h4>Phase 1 runs</h4>${table(["Component", "Run", "Registry", "Status"], Object.entries(runs).map(runRow))}</div>
      <div class="card"><h4>Backfilled results (original numbers, no retraining)</h4>${table(["Component", "Run", "Registry", "Status"], Object.entries(bf).map(runRow))}
        <h4>Registry collections</h4>${Object.values(t.registry || {}).map(r => `<div><code>${esc(r)}</code></div>`).join("") || NA}
        <h4>Read-only history</h4><ul class="lim">${(t.history || []).map(h => `<li>${md(h).replace(/^<div class="md"><p>|<\/p><\/div>$/g, "")}</li>`).join("") || `<li>${NA}</li>`}</ul></div>
    </div>
  </section>`;
}

function sOpen(S) {
  const o = S.open_items;
  return `<section class="slide" id="open_items"><h2>Open questions and next steps</h2>
    <p class="lead">From <code>${txt(o.source)}</code>.</p>
    <div class="grid g2">
      <div class="card"><h4>Open questions</h4>${(o.open_questions || []).map(q => `<div class="q"><b>${q.n}.</b>${md(q.markdown)}</div>`).join("") || NA}</div>
      <div class="card"><h4>Before merging</h4><ul class="checklist">${(o.before_merge || []).map(c => `<li><span class="box ${c.done ? "x" : ""}"></span><span>${md(c.item).replace(/^<div class="md"><p>|<\/p><\/div>$/g, "")}</span></li>`).join("") || NA}</ul>
        <h4>Shown as "Pending" on this page</h4><ul class="lim">${(S.pending || []).map(p => `<li>${esc(p)}</li>`).join("") || "<li>none</li>"}</ul>
        <h4>Shown as "not available" on this page</h4><ul class="lim">${(S.not_available || []).map(p => `<li>${esc(p)}</li>`).join("") || "<li>none</li>"}</ul></div>
    </div>
  </section>`;
}

// ------------------------------------------------------------------ boot
function nav() {
  const demo = window.DEMO ? window.DEMO.sections : [];
  const all = SECTIONS.concat(demo);
  document.getElementById("nav").innerHTML = `<li class="navgroup">Phase 1 results</li>` +
    SECTIONS.map(([k, l]) => `<li><a href="#${k}" data-k="${k}">${esc(l)}</a></li>`).join("") +
    (demo.length ? `<li class="navgroup">Try the models</li>` + demo.map(([k, l]) => `<li><a href="#${k}" data-k="${k}">${esc(l)}</a></li>`).join("") : "");
  const links = [...document.querySelectorAll("#nav a")];
  const obs = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) links.forEach(a => a.classList.toggle("on", a.dataset.k === e.target.id));
  }), { rootMargin: "-40% 0px -55% 0px" });
  all.forEach(([k]) => { const el = document.getElementById(k); if (el) obs.observe(el); });
}

function themeButton() {
  const btn = document.getElementById("theme");
  const cur = () => document.documentElement.dataset.theme === "dark" ? "dark" : "light";
  const label = () => { btn.textContent = cur() === "dark" ? "Light theme" : "Dark theme"; };
  label();
  btn.addEventListener("click", () => {
    const next = cur() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("gba-present-theme", next); } catch (e) {}
    label();
    drawCharts();
    if (window.DEMO) window.DEMO.redraw();
  });
}

// /present?section=<id>[&theme=dark|light]: one section only, no side nav (embedded by the site's Pipeline tab).
// The page tells its parent frame its height so the frame can grow with the content.
const EMBED = new URLSearchParams(location.search);
const SECTION_FN = { acquisition: sAcquisition, exploration: sExploration, features: sFeatures, models: sModels, git: sGit,
  dvc: sDvc, tracking: sTracking, open_items: sOpen };
function embedSection(S, id) {
  const f = SECTION_FN[id];
  document.documentElement.classList.add("embed");
  if (["dark", "light"].includes(EMBED.get("theme"))) document.documentElement.dataset.theme = EMBED.get("theme");
  let html;
  try { html = f ? f(S) : `<section class="slide"><p class="na">Unknown section "${esc(id)}".</p></section>`; }
  catch (e) { console.error(e); html = `<section class="slide"><p class="na">This section could not be rendered: ${esc(e.message)}</p></section>`; }
  document.getElementById("main").innerHTML = html;
  drawCharts();
  const tell = () => parent !== window && parent.postMessage({ gbaPresentHeight: document.documentElement.scrollHeight, section: id }, location.origin);
  new ResizeObserver(tell).observe(document.body);
  tell();
}

fetch("/api/phase1/summary").then(r => { if (!r.ok) throw new Error(`/api/phase1/summary returned ${r.status}`); return r.json(); }).then(S => {
  if (EMBED.get("section")) return embedSection(S, EMBED.get("section"));
  document.getElementById("main").innerHTML = [sHeader, sAcquisition, sExploration, sFeatures, sModels, sGit, sDvc, sTracking, sOpen].map(f => {
    try { return f(S); } catch (e) { console.error(e); return `<section class="slide"><h2>${esc(f.name)}</h2><p class="na">This section could not be rendered: ${esc(e.message)}</p></section>`; }
  }).join("") + (window.DEMO ? window.DEMO.html() : "");
  nav();
  themeButton();
  drawCharts();
  if (window.DEMO) window.DEMO.init();
  // content arrives after load, so honour a #section link ourselves
  const target = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)));
  if (target) target.scrollIntoView({ behavior: "instant", block: "start" });
}).catch(e => {
  const el = document.getElementById("error");
  el.style.display = "block";
  el.textContent = "Could not load the Phase 1 summary: " + e.message;
});
