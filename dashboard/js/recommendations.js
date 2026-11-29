/* Recommendations tab: what to do in each building, and why, from all four models.
   Owner: platform-live session. Reads GET /api/v1/live/recommendations (the stored results of
   src/green_building/recommendations/integrated.py); nothing here is computed in the browser except the layout. */
"use strict";

const REC_SEV = { high: "High", medium: "Medium", low: "Low" };
const REC_MODELS = ["Model 1 efficiency", "Model 2 prediction", "Model 3 anomaly", "Model 4 performance"];
const recState = { severity: "", action: "", model: "", meter: "" };
const REC_METER = { chilledwater: "chilled water", hotwater: "hot water" };
const recMeter = m => REC_METER[m] || m;
const recApi = q => api(`/api/v1/live/recommendations?${new URLSearchParams(Object.entries(q).filter(([, v]) => v !== "" && v !== null && v !== undefined))}`);

function recCard(r, { showBuilding = true } = {}) {
  const ev = (r.evidence || []).map(e => `<li>${esc(e)}</li>`).join("");
  const ebm = r.energy_by_meter || [];
  const energy = ebm.length
    ? `<span class="term" tabindex="0" data-tip="Use above the expected or peer level, annualised, one figure per meter in that meter's own unit. Meters are never added or compared; the rank is against the same meter's figures only. Not a savings estimate.">energy at stake:</span> ${ebm.map(x =>
        `${esc(recMeter(x.meter))} ${nf(x.value, 0)} ${esc(x.unit)}/yr${isNum(x.rank_in_meter) ? ` <span class="muted">(#${nf(x.rank_in_meter, 0)} for ${esc(recMeter(x.meter))})</span>` : ""}`).join("; ")}`
    : `<span class="muted">no energy quantity in the evidence</span>`;
  return `<article class="rec-card sev-${esc(r.severity)}">
    <div class="rec-top"><span class="pill sev">${esc(REC_SEV[r.severity] || r.severity)}</span> <b>${esc(r.action)}</b>
      ${showBuilding ? `<a class="rec-b" href="#recs/${encodeURIComponent(r.building_id)}/electricity" data-b="${esc(r.building_id)}">${esc(r.building_id)}</a>` : ""}</div>
    <p>${esc(r.reason)}</p>
    ${ev ? `<details><summary>Evidence (${(r.evidence || []).length})</summary><ul class="small">${ev}</ul></details>` : ""}
    <p class="small rec-meta">${(r.models || []).map(m => `<span class="pill kind">${esc(m)}</span>`).join(" ")} · ${energy}
      ${r.requires_capability_check ? ` · <span class="term" tabindex="0" data-tip="This action assumes equipment the dataset cannot confirm (for example LED-ready lighting); check on site first.">check the building has this first</span>` : ""}</p>
  </article>`;
}

function recBars(obj, total) {
  const rows = Object.entries(obj || {}).sort((a, b) => b[1] - a[1]);
  const max = Math.max(1, ...rows.map(r => r[1]));
  return `<div class="gauges">${rows.map(([k, v]) => `<div class="gauge"><div class="g-top"><span>${esc(k)}</span><span class="small">${nf(v, 0)}${total ? ` <span class="muted">(${pct(v / total)})</span>` : ""}</span></div>
    <div class="g-bar plain"><i style="width:${(100 * v) / max}%"></i></div></div>`).join("")}</div>`;
}

async function viewRecommendations(el, ctx) {
  const bid = ctx && ctx.b ? ctx.b.building_id : null;
  el.innerHTML = `<div class="card intro"><span class="tag">Recommendations · all four models</span>
      <h1>What should be done, and why?</h1>
      <p class="lead">Each recommendation is an action from a fixed catalogue, triggered only by evidence from the models: low efficiency against peers (Model 1), forecasts above the weather-normal level (Models 2 + 4), anomaly episodes (Model 3) and schedule or weather findings (Model 4). Results of the 2017 H2 test period.</p></div>
    <div class="card" id="rc-b"><h2>Loading…</h2></div>
    <div class="card" id="rc-best"></div>
    <div class="card" id="rc-list"></div>
    <div class="card" id="rc-why"></div>
    <div class="card what"><h2>What this means</h2><p>Every action on this page is backed by named model evidence, shown under each one, so nothing is recommended without a reason. The priority is a documented rule (catalogue weight and strength of evidence), not a predicted saving, and the energy figure is the energy involved, not what an action would save. Each meter's energy figure is in that meter's own unit and is never added to or compared with another meter's. Many buildings tie at the top priority, so we break ties by the energy at stake as a share of that meter's own yearly use (which has no unit), then by how many models agree.</p></div>`;
  const [mine, all] = await Promise.all([bid ? recApi({ building_id: bid, limit: 10 }) : null, recApi({ limit: 1 })]);
  const s = all.summary || {};
  const b = document.getElementById("rc-b");
  b.innerHTML = bid ? `<h2>For ${esc(bid)}</h2>
      ${mine.rows.length ? mine.rows.map(r => recCard(r, { showBuilding: false })).join("") : `<p>No recommendation for this building: none of the models found evidence that matches a catalogue action.</p>`}`
    : `<h2>Pick a building</h2><p class="muted">Choose one above to see its recommendations.</p>`;

  document.getElementById("rc-best").innerHTML = `<h2>Top action of each kind</h2>
    <p class="sub small">The highest-priority building for each of the ${Object.keys(all.facets.action || {}).length} actions, so one action cannot fill the list. ${esc(all.tie.recommendations_at_top_priority)} recommendations share the top priority score (${nf(all.tie.top_priority, 3)}); ties are ordered by ${esc(all.order.replace(/^priority score, then /, ""))}.</p>
    ${all.best_per_action.map(r => recCard(r)).join("")}`;

  const why = document.getElementById("rc-why");
  why.innerHTML = `<h2>Across the portfolio</h2>
    <p class="sub small">${nf(s.recommendations, 0)} recommendations for ${nf(s.buildings_with_recommendations, 0)} of ${nf(s.buildings, 0)} buildings; ${nf(s.recommendations_combining_2plus_models, 0)} combine evidence from two or more models.</p>
    <div class="rec-cols"><div><h3>By action</h3>${recBars(s.by_action, s.recommendations)}</div>
      <div><h3>Model behind the evidence</h3>${recBars(s.recommendations_citing_each_model, s.recommendations)}<p class="small muted">A recommendation can cite more than one model, so these add up to more than the total.</p></div></div>
    <p class="small muted">${esc(all.energy_note)}</p>`;

  const list = document.getElementById("rc-list");
  const acts = Object.entries(all.facets.action || {});
  const sel = (id, label, opts) => `<label>${label} <select id="${id}"><option value="">all</option>${opts.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("")}</select></label>`;
  list.innerHTML = `<h2>Find recommendations</h2>
    <div class="rec-filters">${sel("rc-sev", "Severity", Object.entries(REC_SEV))}${sel("rc-act", "Action", acts)}${sel("rc-model", "Model", REC_MODELS.map(m => [m.split(" ").slice(0, 2).join(" "), m]))}${sel("rc-meter", "Meter", METERS.filter(m => m !== "solar").map(m => [m, m]))}</div>
    <div id="rc-rows"><p class="muted">Loading…</p></div>`;
  const ids = { "rc-sev": "severity", "rc-act": "action", "rc-model": "model", "rc-meter": "meter" };
  const load = async () => {
    const rows = document.getElementById("rc-rows");
    try {
      const r = await recApi({ ...recState, limit: 25 });
      rows.innerHTML = `<p class="small muted">${nf(r.total, 0)} match; the first ${Math.min(25, r.total)}, ordered by ${esc(r.order)}.</p>` + r.rows.map(x => recCard(x)).join("");
    } catch (e) { rows.innerHTML = `<p class="sub">${esc(e.message)}.</p>`; }
  };
  Object.entries(ids).forEach(([id, k]) => {
    const c = document.getElementById(id);
    c.value = recState[k];
    c.addEventListener("change", () => { recState[k] = c.value; load(); });
  });
  el.addEventListener("click", e => {
    const a = e.target.closest("a.rec-b");
    if (!a) return;
    e.preventDefault();
    selectBuilding(a.dataset.b, "electricity");
  });
  load();
}

registerTab("recs", "Recommendations", 56);
registerView("recs", viewRecommendations);
