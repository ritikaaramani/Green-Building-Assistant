/* "Ask the assistant": floating button + chat panel. Answers come from POST /api/v1/assistant/chat
   (src/green_building/assistant), which reads only our data and models; this file never sees an API key.
   Uses site.js helpers (api, esc, state) and the site's hash routing for the building links. Adds no tab. */
"use strict";

(() => {
  const MAX = 500, KEEP = 8, STORE = "gba-assistant-v1";
  let turns = [], lastBuilding = null, lastQuestion = "", busy = false, status = null;
  try { const s = JSON.parse(sessionStorage.getItem(STORE) || "null"); if (s) { turns = s.turns || []; lastBuilding = s.lastBuilding || null; } } catch (e) { /* storage blocked */ }
  const save = () => { try { sessionStorage.setItem(STORE, JSON.stringify({ turns: turns.slice(-KEEP), lastBuilding })); } catch (e) { /* ignore */ } };

  const ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>`;
  document.body.insertAdjacentHTML("beforeend", `
    <button class="gba-fab" id="gba-fab" type="button" aria-expanded="false" aria-controls="gba-chat">${ICON}<span>Ask the assistant</span></button>
    <section class="gba-chat" id="gba-chat" role="dialog" aria-label="Ask the assistant" hidden>
      <div class="gba-chat-head">
        <div><h2>Ask the assistant</h2><p>Answers only from this project's BDG2 data and models (2016–2017).</p></div>
        <button class="gba-clear" type="button" id="gba-clear">Clear</button>
        <button class="gba-x" type="button" id="gba-close" aria-label="Close the assistant">×</button>
      </div>
      <div class="gba-log" id="gba-log" aria-live="polite"></div>
      <div class="gba-suggest" id="gba-suggest"></div>
      <form class="gba-form" id="gba-form">
        <textarea id="gba-q" rows="1" maxlength="${MAX}" placeholder="Ask about a building, a model or the project…" aria-label="Your question"></textarea>
        <button type="submit" id="gba-send">Send</button>
      </form>
      <div class="gba-count" id="gba-count"></div>
    </section>`);
  const $ = id => document.getElementById(id);
  const fab = $("gba-fab"), panel = $("gba-chat"), log = $("gba-log"), q = $("gba-q"), send = $("gba-send");

  // answer text -> safe HTML: escaped, **bold**, "- " lines as a list
  function rich(text) {
    const lines = esc(text).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").split(/\n+/);
    let out = "", list = false;
    for (const l of lines) {
      const m = l.match(/^\s*[-•*]\s+(.*)$/);
      if (m) { if (!list) { out += "<ul>"; list = true; } out += `<li>${m[1]}</li>`; continue; }
      if (list) { out += "</ul>"; list = false; }
      if (l.trim()) out += `<p>${l}</p>`;
    }
    return out + (list ? "</ul>" : "");
  }
  const scroll = () => { log.scrollTop = log.scrollHeight; };
  function bubble(cls, html) { log.insertAdjacentHTML("beforeend", `<div class="gba-msg ${cls}">${html}</div>`); scroll(); return log.lastElementChild; }

  function botHtml(r) {
    let h = rich(r.answer || "");
    if (r.matched) h += `<div class="gba-note">${esc(r.matched)}</div>`;
    if (r.grounded === false) h += `<div class="gba-note">The written answer used a number not in our data, so the facts are shown as they are.</div>`;
    if (r.candidates && r.candidates.length) h += `<div class="gba-actions">${r.candidates.map(c => `<button type="button" class="chip" data-pick="${esc(c)}">${esc(c)}</button>`).join("")}</div>`;
    if (r.links && r.links.length) h += `<div class="gba-actions">${r.links.slice(0, 6).map(l => `<button type="button" class="chip" data-hash="${esc(l.hash)}">${esc(l.label)} →</button>`).join("")}</div>`;
    if (r.facts && r.facts.length) {
      const label = r.kind === "answer" ? "Facts used" : "What our data says";
      h += `<details${r.available === false ? " open" : ""}><summary>${label} (${r.facts.length})</summary><ul>${r.facts.map(f => `<li>${esc(f.text)}</li>`).join("")}</ul></details>`;
    }
    if (r.sources && r.sources.length)
      h += `<details><summary>Sources (${r.sources.length})</summary><ul>${r.sources.map(s => `<li>${esc(s.label)}<br><span class="gba-src">${esc(s.file)}${s.endpoint ? ` · ${esc(s.endpoint)}` : ""}</span></li>`).join("")}</ul></details>`;
    return h;
  }

  function suggestions(list) {
    $("gba-suggest").innerHTML = (list || []).slice(0, 3).map(s => `<button type="button" class="chip" data-ask="${esc(s)}">${esc(s)}</button>`).join("");
  }

  async function ask(text) {
    text = String(text || "").trim();
    if (!text || busy) return;
    if (text.length > MAX) { bubble("bot err", `<p>Questions are limited to ${MAX} characters.</p>`); return; }
    busy = true; send.disabled = true; q.value = ""; count();
    bubble("user", esc(text)); lastQuestion = text;
    const wait = bubble("bot", `<span class="gba-typing">Looking this up in our data…</span>`);
    const history = turns.slice(-6).map(t => ({ role: t.role, text: t.text }));
    turns.push({ role: "user", text });
    try {
      const ctx = lastBuilding || (typeof state !== "undefined" ? state.building : null);
      const r = await api("/api/v1/assistant/chat", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text, history, building_id: ctx || null }) });
      // the site's picker opens only buildings with all four model outputs (coverage); never link to one it would replace
      const cov = typeof coverage === "function" ? await coverage().catch(() => null) : null;
      if (cov && r.links) {
        const keep = r.links.filter(l => { const id = l.hash.split("/")[1]; return !id || cov.buildings[decodeURIComponent(id)]; });
        if (keep.length < r.links.length && r.building_id && !cov.buildings[r.building_id])
          r.matched = [r.matched, `${r.building_id} has no building page on this site (it lacks one of the four model outputs).`].filter(Boolean).join(" ");
        r.links = keep;
      }
      wait.innerHTML = botHtml(r);
      if (r.available === false) wait.classList.add("err");
      if (r.building_id) lastBuilding = r.building_id;
      turns.push({ role: "assistant", text: String(r.answer || "").slice(0, 400) });
      suggestions(r.suggestions);
    } catch (e) {
      wait.classList.add("err");
      wait.innerHTML = `<p>${e.status === 429 || e.status === 413 || e.status === 422 ? esc(e.message) : "The assistant is unavailable right now."}</p>`;
      turns.pop();
    } finally {
      busy = false; send.disabled = false; save(); scroll(); q.focus();
    }
  }

  function count() { const n = q.value.length; $("gba-count").textContent = n > MAX - 100 ? `${n}/${MAX}` : ""; }

  async function open() {
    panel.hidden = false; fab.setAttribute("aria-expanded", "true"); q.focus();
    if (!log.childElementCount) {
      if (status === null) status = await api("/api/v1/assistant/status").catch(() => ({ available: false }));
      const intro = "Hi! I answer questions using this project's data: efficiency (Model 1), forecasts (Model 2), anomalies (Model 3), weather performance (Model 4), recommendations and model versions.";
      bubble("bot", `<p>${esc(intro)}</p>` + (status && status.available === false ? `<div class="gba-note">The assistant is unavailable right now for written answers; I can still show what our data says.</div>` : ""));
      for (const t of turns) bubble(t.role === "user" ? "user" : "bot", t.role === "user" ? esc(t.text) : rich(t.text));
      const b = lastBuilding || (typeof state !== "undefined" && state.building);   // the building in the picker
      suggestions([...(b ? [`How efficient is ${b}?`, `What should ${b} do to save energy?`] : []),
        "Which buildings use the most electricity?", "Which model version is in production?", "What do the 4 models do?"]);
    }
  }
  function close() { panel.hidden = true; fab.setAttribute("aria-expanded", "false"); fab.focus(); }

  fab.addEventListener("click", open);
  $("gba-close").addEventListener("click", close);
  $("gba-clear").addEventListener("click", () => { turns = []; lastBuilding = null; save(); log.innerHTML = ""; panel.hidden = true; open(); });
  panel.addEventListener("keydown", e => { if (e.key === "Escape") close(); });
  $("gba-form").addEventListener("submit", e => { e.preventDefault(); ask(q.value); });
  q.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(q.value); } });
  q.addEventListener("input", count);
  panel.addEventListener("click", e => {
    const t = e.target.closest("button");
    if (!t) return;
    if (t.dataset.ask) ask(t.dataset.ask);
    else if (t.dataset.pick) { lastBuilding = t.dataset.pick; ask(`${lastQuestion} (${t.dataset.pick})`); }
    else if (t.dataset.hash) {
      const parts = t.dataset.hash.replace(/^#/, "").split("/");
      if (parts[1] && typeof selectBuilding === "function" && typeof VIEW !== "undefined" && VIEW[parts[0]]) {
        state.view = parts[0];
        if (parts[2]) state.meter = parts[2];
        selectBuilding(parts[1], parts[2]);          // the site's own navigation (picker + view)
      } else location.hash = t.dataset.hash;
      if (window.matchMedia("(max-width: 560px)").matches) close();
    }
  });
})();
