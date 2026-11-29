# AI-Based Green Building Assistant: project context

> **Maintenance rule.** Keep this file short; it is loaded into every session. After any change, update the relevant
> line here (only if it changes what a future session must know) and add one dated line to `docs/CHANGELOG.md` under your
> branch's heading. Keep **Now** current. Numbers must be measured, never estimated. Full history: `docs/CHANGELOG.md`.

## Goal

One MLOps platform for the Building Data Genome Project 2 (BDG2): M1 efficiency (peer benchmark), M2 prediction (XGBoost
t+1 h / t+24 h), M3 anomaly (IsolationForest on M2 residuals), M4 performance (change-point weather models),
recommendations, all 8 meters. One site (`dashboard/`) served by the FastAPI app, deployed on Vercel.

## Hard rules (project owner)

- Don't delete files: move superseded code to `legacy/`.
- Don't retrain, modify datasets or overwrite evaluation reports unless asked. Never invent statistics, results or labels.
  Never sum meters with different units; never treat missing readings as zero.
- Commits: **no `Co-Authored-By` line** (Vercel Hobby blocks the deploy). PR bodies end with
  "🤖 Generated with [Claude Code](https://claude.com/claude-code)". Report pushes by commit message, not hash.
- Merge stage by stage into `phase3-monitoring` with normal merge commits once CI is green; `main` only after the owner
  confirms.
- Never print or write the DagsHub token, W&B key or `GBA_API_KEY` (only in the git-ignored `.env`, `~/_netrc`,
  `.dvc/config.local`). Never set `GBA_MODEL_ALIAS=latest`. Tests never touch real W&B (`tests/conftest.py` guard).
  gba-prediction production may move only when all configured quality gates pass and the same-row champion comparison is not worse; simulated-drift candidates never promote. Production is v0 (v4, the Full retrain that beat it, was deleted from W&B on 2026-11-30 at the owner's request; files in `legacy/prediction_v4_deleted_2026-11-30/`); a Full retrain (`scripts/full_retrain.py`, 7-10 min) promotes only if it beats it. gba-anomaly: v0 in production; the
  Anomalies tab's Full retrain (`scripts/full_retrain_m3.py`, about 14 min + about 1 GB W&B upload) promotes only if the gates pass and
  its injected-anomaly F1 is not worse on the same hours; detector files in git-ignored `artifacts/models/phase3/anomaly/`.
  On Vercel both Full retrain buttons run on GitHub Actions (`.github/workflows/full-retrain.yml`, started by a
  `full-retrain/...` tag; docs/MODEL_VERSIONING.md "Full retrain from the deployed site"); new M2 versions are DVC-tracked. Don't touch or run the DVC `track` stage.
- LF line endings: write files with `newline="\n"`; after `dvc commit` run `sed -i 's/\r$//' dvc.lock`;
  `git ls-files --eol | grep -c w/crlf` must be 0.

## Environment and commands (Windows, this machine)

- Python: `.venv/Scripts/python.exe` (3.9; CI uses 3.12). DVC: `.venv/Scripts/dvc.exe`. GitHub CLI:
  `"/c/Program Files/GitHub CLI/gh.exe"`. W&B login in `~/_netrc`.
- Site + API: `.venv/Scripts/python.exe -m uvicorn src.green_building.api.app:app --port 8000 --env-file .env`, then
  http://127.0.0.1:8000/ (POST inference needs `GBA_API_KEY`; the site asks once per session).
- All tests + quality gates: `.venv/Scripts/python.exe scripts/run_quality_checks.py` (must end ALL CHECKS PASSED).
  Lint as CI: `.venv/Scripts/python.exe -m ruff check src tests scripts --select F`. Test counts live in
  `reports/phase1/tests/junit.xml` and CI logs, never hardcoded here.
- Data: `dvc pull dvc.yaml data/raw/bdg2.dvc data/processed/bdg2_integrated.parquet.dvc` (DagsHub remote `dagshub`).
- Monitoring (local): uvicorn with `--host 0.0.0.0`, then `docker compose -f docker-compose.yml -f
  deployment/monitoring/docker-compose.host-api.yml up -d prometheus node-exporter grafana` (Grafana :3000, Prometheus :9090).
- Vercel: `vercel.json` build = `deployment/vercel/fetch_data.py`; data/models/reports are downloaded at cold start
  (`runtime_files.py`, `remote_data.py`); bundle 427 MB of 500 MB: nothing new goes into the function bundle. /tmp is the hard limit: Vercel installs the
  dependencies into /tmp/_vc_deps (529 of 537 MB, 2026-11-29); `runtime_files` deletes the libraries' test suites there
  first (~79 MB), which is what the 85 MB of runtime files fit into. Adding runtime files or dependencies can break cold start.

## Data facts (measured)

BDG2: 1,636 buildings, 19 sites, hourly 2016-01-01 → 2017-12-31 (17,544 h), site-local time. Meters (buildings): electricity
1,578 · chilledwater 555 · steam 370 · hotwater 185 · gas 177 · water 146 · irrigation 37 · solar 5. Units: electricity and
solar kWh; chilled/hot water kWh at the checked Kaggle sites, native elsewhere; steam, gas, water, irrigation native.
Split: train 2016 / validation 2017 H1 / test 2017 H2 (`configs/phase1.yaml` `splits`). License CC BY-SA 4.0
(`docs/DATA_CARD.md`; dataset approval date/approver still TODO for the owner). 16 data checks:
`reports/phase1/data/validation.json`.

## Where things are

| Area | Code / files | Docs |
|---|---|---|
| Pipeline | `dvc.yaml` (15 stages), `configs/phase1.yaml` | `docs/DVC_STATUS.md` |
| M1–M4 | `src/green_building/models/{efficiency,prediction,anomaly,performance}/` (`model.py`, `train.py`, `test.py`) | `docs/model_cards/` |
| Recommendations | `src/green_building/recommendations/integrated.py` | model card |
| Serving | `api/app.py`, `api/v1/{routes,schemas,monitoring,mlops,pipeline_map}.py`, `serving/{registry,inference}.py` | README |
| Drift | `monitoring/{drift,compute,run,live,simulate}.py`, `reports/phase3/*thresholds.json` | `docs/DRIFT.md` |
| Versioning | `versioning.py`, `scripts/{promote,rollback,log_version_to_wandb}.py`, `reports/phase3/model_versions.json` | `docs/MODEL_VERSIONING.md` |
| Gates / tests | `configs/quality_gates.yaml` (36 gates), `quality_gates.py`, `tests/` | `docs/TESTING.md` |
| Tracking | `tracking/`, W&B Registry `gba-*` | `docs/TRACKING.md` |
| Governance | | `docs/GOVERNANCE.md`, `docs/INCIDENTS.md` |
| Site | see "Site modules" below; `/present` = Phase 1 page (`dashboard/present.*`, `demo.js`) | |
| Assistant (chatbot) | `assistant/{router,data,facts,llm,service}.py`, `api/v1/assistant.py`, `dashboard/js/assistant.js`; env `GROQ_API_KEY` (never logged/returned), `GROQ_MODEL` | `tests/unit/test_assistant.py` |
| Legacy | `legacy/` (React MLOps app in `legacy/frontend/`, old tests, old dashboard) | |

## Site modules (two sessions work in parallel; stay inside your files)

`dashboard/index.html` loads `site.js` (core: helpers, state, picker, charts, `registerTab`/`registerView`), then
`js/models.js`, `js/live.js`, `js/pipeline.js`, `js/mlops.js`, and `js/boot.js` (routing, footer) last. A module adds a
tab with `registerTab(key, label, order[, href])` and `registerView(key, fn, {top, picker})`; no core edit needed.

| Owner | Branch (worktree) | Frontend | Backend | Tests |
|---|---|---|---|---|
| live session | `platform-live` (main tree) | `js/models.js`, `js/live.js`, `js/recommendations.js`, `css/live.css` | `api/v1/live.py`, `src/green_building/live/`, `monitoring/simulate.py`, `api/demo.py` | `tests/unit/test_live*.py`, `tests/smoke/test_live*.py` |
| pipeline session | `platform-pipeline` (`../gba-pipeline`) | `js/pipeline.js`, `js/mlops.js`, `css/pipeline.css`, `dashboard/present.*` | `api/v1/platform.py`, `api/phase1_summary.py`, `api/v1/{mlops,pipeline_map}.py` | `tests/unit/test_platform*.py`, `test_mlops_api.py`, `test_pipeline_map.py` |
| shared (ask first) | | `site.js`, `site.css`, `js/boot.js`, `index.html` | `api/app.py`, `api/site.py` | `conftest.py` |

Tab order numbers: building 10, m1–m4 20–50, live tabs 55–69 (Recommendations 56), Phase 1/2/3 tabs 70/74/78 (`js/pipeline.js`
`PHASES`: every pipeline, MLOps and review page belongs to one phase's step list; no separate Pipeline/MLOps/Phase 1 tabs).

## Open questions / owner TODOs

- Dataset approval date + approver (`docs/DATA_CARD.md`); formal approvals in `docs/GOVERNANCE.md` are "pending".
- Units across sites for chilled/hot water (team decision). Ruff `target-version` py39 vs Python ≥3.10 (not fixed).
- 479 recommendations tie at the max priority, so the portfolio top 50 are one action (diversification not done).

## Now (2026-11-28; presentation Monday; feature freeze Sunday 16:00)

Owner's scope, in order: (1) M2 live tab: replay 2017 hour by hour, inference panel (pred_contribs reasons, accuracy in
words, likely range, recommendations), gradual multi-factor drift, rolling detection, verdict card with urgency
OK/Watch/Medium/High/Critical, quick retrain as candidate; (2) same for M3, M4, M1 (quick retrain M3 only);
(3) Recommendations tab; (4) versioning tab shows the real v1/v2 retrains as full-retrain evidence (no GitHub Actions
retrain). Pipeline tabs (A, reduced: `/present?section=`, data-validation + model-testing pages, "What this means") are the
pipeline session's. Report with a preview URL after (1) and (2).

- **live session:** stage 1 + 2 built on `platform-live`: live M1–M4 tabs (`live/`, `api/v1/live.py`, `js/live.js`;
  DRIFT.md §13, §13.1), M2 + M3 quick retrain, Recommendations tab (`js/recommendations.js`). `api/demo.py` fallbacks now 503.
  Recommendation energy is per meter in its own unit (`energy_by_meter`, `rank_in_meter`; DRIFT.md §13.1).
  `phase3-monitoring` was restored by the owner to before PR #28 (a revert commit): **no merges there until the owner says**,
  and bringing that work back needs a revert of the revert first.
- **main / production (2026-11-29):** `platform-live` merged into `main` (PRs #31, #32, CI green); Vercel production =
  https://green-building-assistant-ten.vercel.app (public; Prometheus job `green-building-api-vercel`). A Full retrain from
  production tags and commits to `main`. `phase3-monitoring` still holds the owner's revert (untouched).
- **pipeline session:** pipeline tab (13 steps) reviewed and fixed; Building dropdown limited to the 1,437 buildings with all four
  model outputs (`/api/v1/platform/coverage`). Merged into `platform-live`; both sessions push only `platform-live` (the pipeline
  session works on a temporary local branch, merged after each step).
