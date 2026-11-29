/* Routing, footer and boot: loaded last, after every module has registered its tabs. Shared; change only with both sessions agreeing. */
"use strict";

document.getElementById("tabs").innerHTML = TABS.map(([k, l, href]) => `<a href="${href}" data-v="${k}">${esc(l)}</a>`).join("");
const main = document.getElementById("main");
TABS.forEach(([k, l]) => { if (!document.getElementById(`v-${k}`)) main.insertAdjacentHTML("beforeend", `<section class="view" id="v-${k}" aria-label="${esc(l)}"></section>`); });
window.addEventListener("hashchange", () => { readHash(); show(); });
let showing = 0;
async function show() {
  const n = ++showing, top = topTab(state.view);
  document.querySelectorAll("#tabs a").forEach(a => a.classList.toggle("on", a.dataset.v === top));
  document.querySelectorAll(".view").forEach(s => s.classList.toggle("on", s.id === `v-${top}`));
  const el = document.getElementById(`v-${top}`), pick = document.getElementById("gpick");
  try {
    const v = VIEW[state.view];
    if (!v.picker) {
      pick.hidden = true;
      writeHash();
      await v.fn(el);
      return;
    }
    pick.hidden = false;
    const ctx = await loadContext();
    if (n !== showing) return;
    writeHash();
    renderPicker(ctx);
    await v.fn(el, ctx);
  } catch (err) {
    console.warn(err);
    el.innerHTML = `<div class="card"><h2>Could not load this view</h2><p class="sub">${esc(err.message)}.</p></div>`;
  }
}
async function renderFooter() {
  const f = await api("/api/site/footer");
  const pass = f.checks.filter(c => c.passed).length;
  document.getElementById("foot").innerHTML = `<div class="foot-line">
    <span>Data checks ${pass}/${f.checks.length} passed</span><span>Train 2016, validation 2017 H1, test 2017 H2</span>
    ${f.wandb_project ? `<a href="${esc(f.wandb_project)}" target="_blank" rel="noopener">W&amp;B project</a>` : ""}
    ${f.repository ? `<a href="${esc(f.repository)}" target="_blank" rel="noopener">Repository</a>` : ""}</div>`;
}
chartDefaults();
readHash();
show();
renderFooter().catch(e => { document.getElementById("foot").innerHTML = `<div class="foot-line"><span>Data summary not available (${esc(e.message)})</span></div>`; });
window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => { chartDefaults(); show(); });
