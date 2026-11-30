# Change log

Moved verbatim from CLAUDE.md on 2026-11-28 (CLAUDE.md is now kept short). Newest entries are at the end of
each section. Each working branch appends under its own heading to avoid merge conflicts.

## History (until 2026-11-28)

- 2026-11-09 — Pulled new BDG2 integrated parquet + feature splits from DagsHub (pointers copied
  from `feature/intervention-recommendation`).
- 2026-11-09 — Committed local Model 2 work (`f96bf9a`); merged intervention-recommendation,
  model3-energy-anomaly and model1-building-efficiency into `ritika_model2` (not pushed).
  Conflicts: `.gitignore` files unioned; `.dvc/config` kept HTTPS DagsHub URL.
- 2026-11-09 — Read-only audit + architecture written to the team doc (link above). No repo files changed.
- 2026-11-09 — Created this CLAUDE.md.
- 2026-11-10 — Finished the integrated pipeline on branch `phase1-integration` (the user called this "Phase 3").
  The anomaly stage had died partway (964 detectors, no outputs), so it was re-run: 1,514 detectors in 905 s.
  Then recommendations and W&B tracking ran (all runs logged). `dvc commit -f` wrote `dvc.lock` for all 11
  stages. It errored only on the unrelated, never-pulled `artifacts/models/model1`.
  Fixed `tests/smoke/test_phase1_smoke.py` client fixture: it now reloads `api.app`, because the integration
  test leaked `GBA_ROOT` paths into it. Nothing committed or pushed to Git or DVC.
- 2026-11-10 — Committed the integrated pipeline (`4cdb11f`) and pushed new branch `phase1-integration` to GitHub.
  DVC data/model outputs NOT pushed to DagsHub yet (`dvc.lock` points at local cache only).
- 2026-11-10 — `dvc push dvc.yaml` to DagsHub done (first attempts hit a DNS drop and low-RAM kills; final pass
  pushed 1,258 files). `dvc status -c dvc.yaml` → cache and remote in sync. Teammates: `dvc pull dvc.yaml`.
  Implementation report (team doc): https://claude.ai/artifact/BbdBmVwRyP2AkkAM1hpVt2
- 2026-11-10 — Phase 1 checklist gaps: `docs/DVC_STATUS.md` (remote status, 6 missing objects), W&B entity/project
  moved to `configs/phase1.yaml` `tracking.wandb` (entity null = TODO team; `WANDB_ENTITY` overrides) +
  `docs/TRACKING.md`, `docs/DATA_CARD.md` (approval/license TODOs for owner), README docs links, CI workflow
  (`pyproject.toml` now has a deps-only build section; legacy inference test skips without data).
  Tests: 83 passed / 50 skipped locally; clean CI simulation 76 passed / 56 skipped.
- 2026-11-10 — Units verified against BDG2 wiki via `analysis/units_check_kaggle.py`; M1 coverage sensitivity via
  `analysis/coverage_sensitivity.py` (scratch reruns, bootstrap 20, published M1 outputs untouched; baseline scenario
  reproduces 1,371 / 0.887 exactly). DATA_CARD units + limitations updated; config comment for
  `min_train_coverage` corrected (M1 only, days not hours). `dvc status`: `track` dep changed by the task-2 code
  edit; track not re-run (would create new W&B runs).
- 2026-11-10 — PR description draft (into `main`, not opened) saved at `docs/PR_phase1_into_main.md`; notes that
  irrigation's threshold sensitivity is immaterial (32 M1 series, 0 of 35 M4 models reliable).
- 2026-11-10 — Added the Phase 1 presentation page `/present` + read-only `/api/phase1/summary`, organised by the Phase 1
  checklist. Smoke test added; suite 84 passed / 50 skipped. Start: `.venv\Scripts\python.exe -m uvicorn src.green_building.api.app:app --port 8000`.
- 2026-11-10 — Presentation page reviewed in headless Chrome (light + dark): light is now the default regardless of OS theme,
  `#section` links work, DVC remote URL read with configparser (git can't parse `.dvc/config`), DVC checklist detail
  states the real reason, commit/registry cells no longer wrap.
- 2026-11-10 — Fresh-clone check (`dvc pull dvc.yaml data/raw/bdg2.dvc data/processed/bdg2_integrated.parquet.dvc`) pulls
  everything, but `dvc status` reports stages changed: `dvc.lock` hashed this machine's mixed working copy (177 tracked
  files are CRLF, incl. 2 stage sources and 9 report outs), while a clone checks out uniformly.
- 2026-11-10 — `/present`: Model 3 baselines labelled "Time-of-week MAD baseline" and "Raw z-score baseline" (display names
  for the metric keys `time_of_week (baseline)` / `zscore_raw (baseline)`; values unchanged).
- 2026-11-10 — Line endings normalised (owner-approved): `.gitattributes` (`* text=auto eol=lf`, binaries marked incl.
  `models/energy_prediction/xgboost_model.json`); 177 CRLF working files re-checked-out as LF; `git add --renormalize .`
  changed nothing (index was already LF). Parsed values of all 177 files compared before/after: identical (all 25
  `reports/phase1/` files). `dvc commit` (no reruns) updated 18 md5/size entries in `dvc.lock`; this also records the
  task-2 edit of `src/green_building/tracking` (track not re-run). `dvc status dvc.yaml` → only `track: always changed`.
- 2026-11-10 — CI had failed on every push since it was added: `setup-python` found no Python 3.9 for Ubuntu 26.04
  (`ubuntu-latest`). Runner pinned to `ubuntu-24.04`; no test changes.
- 2026-11-10 — Added the interactive "Try the models" part of `/present` (8 sections: building picker, live feature
  engineering with SHAP contributions, what-if, forecast explorer, anomaly thresholds, efficiency band cut-offs, M4
  change-point at a chosen temperature, recommendations). No retraining; smoke test asserts the live outputs reproduce
  the stored ones. Suite: 85 passed / 50 skipped.
- 2026-11-10 — Fresh-clone test after the LF fix still showed `recommendations`/`track` deps changed: the directory deps
  `src/green_building/{recommendations,tracking}` had been hashed with local `__pycache__/*.pyc` (15 and 9 files vs 8 and 6
  in Git). `.dvcignore` now ignores `__pycache__/` and `*.pyc`; `dvc commit -f recommendations track` (no rerun).
- 2026-11-10 — Fresh-clone test passes: clean Windows clone (autocrlf=true, empty cache) → `dvc pull` 1,591 files →
  `dvc status` only `track: always changed` (declared `always_changed`). `docs/DVC_STATUS.md` split into "Phase 1 pipeline:
  fully pushed and reproducible" and "Legacy artifacts (out of Phase 1 scope)"; PR draft DVC row, CI line and
  before-merge checklist updated.
- 2026-11-10 — Removed the gitlink `data/raw/building-data-genome-project-2` from Git (owner-approved; `git rm --cached`,
  local folder kept, now in `.gitignore`). It had no `.gitmodules`, so CI's checkout cleanup warned. Its 19 data files are
  md5-identical to DVC-tracked `data/raw/bdg2/`; upstream commit `9b97ccbe…` recorded in `docs/DATA_CARD.md`.
- 2026-11-10 — CLAUDE.md completed: LF writing rule, `gh` location, verified Phase 1 pull command, CI counts, owner TODOs,
  presentation start/URL.
- 2026-11-10 — Phase 2 Part 2 (owner-requested; Part 1 gates not done): model loader `serving/registry.py` with W&B Registry
  alias + local fallback and in-process caching; unit tests stub W&B (no network). `.gitignore`: `artifacts/models/registry/`.
- 2026-11-10 — Pydantic v2 schemas for `/api/v1` (`api/v1/schemas.py`): units in every description; validation of ranges,
  hourly naive timestamps, duplicates, leakage (readings after the issue time) and history (84 of 168 h observed, 168-h lags).
- 2026-11-10 — `/api/v1/predict/energy`, `/api/v1/score/anomaly`, `/api/v1/models` added to the FastAPI app (`api/v1/routes.py`,
  `serving/inference.py`); the Phase 1 feature code is called, not reimplemented. Existing read-only `/api/*` unchanged.
- 2026-11-10 — `scripts/promote.py` (move the Registry `production` alias to a version) with the gate hook `check_gates(model_name,
  metrics)`, which raises NotImplementedError until Part 1 exists; `main()` exits 2 with that message before touching W&B.
- 2026-11-10 — Parity/smoke tests `tests/smoke/test_v1_inference.py` (data-marked, skip without files): `/predict/energy` vs
  `predictions_h{1,24}.parquet`, `/score/anomaly` vs `anomaly_scores.parquet`, forecasts-supplied path equal. Suite: 132 passed, 50 skipped, 20 warnings in 43.93s.
- 2026-11-10 — `inference_api.py` (port 8002) marked deprecated in README, CLAUDE.md and its docstring; not deleted (legacy page
  still uses `/model2-legacy`). README "Running the Services" now has the real start command and the `/api/v1` routes.
- 2026-11-10 — Phase 2 work moved off `phase1-integration` (owner-requested): tag `backup/phase1-integration-before-split`, new branch
  `phase2-inference` at the old head, `phase1-integration` reset to `84cfe71` with `--force-with-lease` (remote was identical to local;
  nothing lost). CI workflow on this branch now also triggers on pushes to `phase2-inference`.
- 2026-11-10 — Parity tests now run in CI: committed fixture `tests/fixtures/v1_parity/` (4.9 MB: Bear_assembly_Angel's
  readings/weather for the test ranges, stored M2 predictions + M3 scores, gzipped `xgb_h{1,24}.json`, its detector + reduced
  index; md5s of all sources recorded and re-checked on unpack; generator `make_fixture.py`). `test_v1_inference.py` reads the
  DVC data when present and the fixture otherwise. Local: 133 passed, 50 skipped (7/7 with data and 7/7 with the data hidden).
- 2026-11-10 — `docs/TRACKING.md`: "Phase 2 parts (status)" table added (Part 1 gates not done, Part 2 done, Part 3 not recorded,
  Part 4 notes: authentication on the `/api/v1` endpoints); the "Serving from the Registry" section had been committed twice,
  one copy removed. No Part 4 notes existed before, so the table is where they live now.
- 2026-11-10 — Part 1 (model testing), branch `part1-model-testing`, Phase 0: macOS `.venv` recreated with uv + Python 3.11
  (the previous `.venv` was Python 3.14.3, outside `requires-python`; moved out of the repo, not deleted). `*.egg-info/` added
  to `.gitignore` (created by the install). Baseline without
  DVC data: 76 passed / 58 skipped / 0 failed. The committed junit's 50 skips are 35 Model 3 prototype tests
  (22 `tests/integration/test_anomaly_pipeline.py` + 13 `tests/smoke/test_anomaly_smoke.py`) + 15 ENB2012 (`tests/test_data.py`).
- 2026-11-10 — Part 1 Phase 1: the 50 always-skipping tests moved to `legacy/tests/` (+ `README.md` table). 35 Model 3
  prototype tests via `git mv` (`tests/{integration/test_anomaly_pipeline,smoke/test_anomaly_smoke}.py`; repo root now
  `parents[3]`; they import no project code and read `data/processed/anomaly/*`, which is in neither Git nor DVC). The 15
  ENB2012 tests split out of `tests/test_data.py` into `legacy/tests/test_data.py` (bodies unchanged; their DVC object is
  unreachable); its 13 synthetic tests stay. `test_phase1_smoke.py` (already `data`) and `test_model2_inference.py`
  (now `data`; its code is live, mounted at `/model2-legacy` by `api/app.py`) skip with "needs DVC data … run `dvc pull …`".
  `test_model2_inference` changed from a module-level skip to a `skipif` mark + lazy fixture, so its 2 tests are collected
  and carry the marker. Result without DVC data: 76 passed / 9 skipped (all `data`) / 0 failed.
- 2026-11-10 — Part 1 Phase 2: synthetic fixture moved from `tests/integration/test_phase1_pipeline.py` to `tests/conftest.py`
  (session-scoped build + module-scoped `pipeline` that sets `GBA_ROOT`; the 7 integration test bodies are unchanged and pass).
  Added `tests/models/test_model_level.py`: 18 tests over M1–M4 (loads + reproduces stored outputs, shape/range,
  beats baseline). The M2 leakage test refits on rebuilt samples and matches the saved model. Fixture values: M1 Spearman
  0.9947; M2 test MAE h1 1.2157 vs persistence 3.4401, h24 1.2300 vs 5.3907; M3 injected hour F1 0.3748 vs time-of-week
  0.3639; M4 electricity median test CV(RMSE) 0.0219 vs 1P 0.0468. Two full runs gave identical values. Added
  `tests/models/test_real_artifacts.py` (5 `data` tests; skip here; dry-run against the fixture via `GBA_ROOT` passes).
  No `src/` changes. Suite: 94 passed / 14 skipped (`data`) / 0 failed.
- 2026-11-10 — Part 1 Phase 3: quality gates. `configs/quality_gates.yaml` (14 gates; JSON paths as key lists; every
  `reference` generated from `git show a15aaf9:<file>`, identical to HEAD; tolerance 0.05 relative; 3 `known_exceptions`
  whose reasons cite docs/MODEL_LIMITATIONS.md and the metrics), new module `src/green_building/quality_gates.py` (loader,
  evaluator, exception-partition check, table; no existing src/ code changed), `tests/gates/test_quality_gates.py` (19 tests)
  and `tests/gates/test_gates_catch_regressions.py` (34 tests on copies in tmp_path; real files hashed before/after). All 14
  gates PASS on the committed files; gate tests also pass on Python 3.9. Suite: 147 passed / 14 skipped (`data`) / 0 failed.
- 2026-11-10 — Part 1 Phase 4: model cards in `docs/model_cards/` (M1_efficiency, M2_prediction, M3_anomaly,
  M4_performance, recommendations, M1_legacy_cbecs + README index), all with the same 9 sections; every number copied
  from a named repo file (metrics JSON, `configs/quality_gates.yaml`, `configs/phase1.yaml`, `docs/model1_README.md`,
  `docs/DATA_CARD.md`, `reports/phase1/tracking.json`). Linked from README.md (Documentation). `tests/test_model_cards.py`
  (14 tests): sections present and in order, gate ids exist, and each card lists all gates/exceptions of its model.
  `docs/MODEL_LIMITATIONS.md` unchanged. Suite: 161 passed / 14 skipped (`data`) / 0 failed.
- 2026-11-10 — Part 1 Phase 5: single command `scripts/run_quality_checks.py` (full pytest suite + gate table + verdict;
  exit code = pytest's, or 1 if only the gate evaluation failed; `--metrics-root`, `--junitxml` with automatic
  sanitizing), `Makefile` target `check`, CI step now runs the script and `part1-model-testing` was added to the push
  branches (nothing else in ci.yml changed). `docs/TESTING.md` (command, test groups, gates, exceptions, what to do on
  failure) + README "Testing & quality gates" section. `reports/phase1/tests/junit.xml` regenerated from the full suite on
  macOS without DVC data (sanitized). Verified: full command on Python 3.9.6 and 3.11.15 → ALL CHECKS PASSED, exit 0;
  `--metrics-root` on a worsened copy → FAILED, non-zero exit. `pyproject.toml`: `junit_family = "xunit1"`, because
  `record_property` (model-level tests) is not supported by the default xunit2 and warned. `/api/phase1/summary` reads
  the xunit1 file (175 tests, 161 passed, 14 skipped).
- 2026-11-10 — Open item 3 (Saakshi's part) done: pushed the four legacy CBECS Model 1 DVC pointers
  (`data/raw/model1_cbecs2018`, `data/interim/model1`, `data/processed/model1`, `artifacts/models/model1`) to DagsHub. Before:
  `dvc status` up to date, `dvc status -c` 13 entries `new`. `dvc push` → 13 files pushed; `dvc status -c` → "Cache and
  remote 'dagshub' are in sync." The first attempt failed 401 (DagsHub rejected the token; `/api/v1/user` 403). It succeeded
  after a 40-hex access token was set; `/api/v1/user` 200 as Saakshi-babu, repo permissions push: true.
  `docs/DVC_STATUS.md`: the Model 1 objects moved to their own "pushed" section, so `/present` now lists only the 2 ENB2012
  objects (Rvk1110) as pending.
- 2026-11-10 — Open item 4: PR text for Part 1 in `docs/PR_part1_model_testing.md` (not opened). `docs/PR_phase1_into_main.md`
  gained a Part 1 section; its DVC row, CI line, open question 5 and checklist were updated for the CBECS Model 1 push
  (ENB2012 still pending). Branch row for `part1-model-testing` added above.
- 2026-11-10 — Merged `origin/part1-model-testing` (6 commits, Saakshi's Part 1) into `phase2-inference`. Conflicts: ci.yml
  (push branches now main, phase1-integration, phase2-inference, part1-model-testing; test step = `run_quality_checks.py`),
  `.gitignore` (both additions kept), CLAUDE.md (both sides kept), `reports/phase1/tests/junit.xml` (Part 1's file taken; to be
  regenerated on Windows with data). `tests/test_model_cards.py` failed on Windows (`read_text()` → cp1252 on the UTF-8
  README); fixed with `encoding="utf-8"`, nothing else changed. Merged suite: 223 passed, 0 skipped with the DVC data, 14/14 gates PASS.
  DagsHub: `dvc pull` of the four CBECS Model 1 pointers fetched 13 files (`artifacts/models/model1/` has its 3 joblibs);
  Phase 1 pull "Everything is up to date"; `dvc status -c` → cache and remote in sync. CI on the merge (run 42862975214):
  209 passed, 14 skipped (`data`), ALL CHECKS PASSED.
- 2026-11-10 — Phase 2 Part 2 finished: `scripts/promote.py` `check_gates(model_name, metrics_root=None)` now evaluates the
  model's gates from `configs/quality_gates.yaml` via `quality_gates.evaluate_all` (+ the known-exception partition check for
  that model) and raises `GateFailure` on any failing gate, unreadable metrics or model without gates; `main()` prints
  `refused: …` and exits 2 before W&B, prints the gate table and moves the alias otherwise. `--metrics` (single JSON) replaced
  by `--metrics-root` (folder laid out like `reports/`, as in `run_quality_checks.py`). `tests/unit/test_promote.py`: all four
  collections pass on the committed metrics with the expected gate ids; a worsened copy of `reports/` is refused; W&B stubbed.
  `GET /api/v1/models` `quality_gates` now names the config and the promotion script. Live dry-run `gba-prediction v0` → 2/2
  PASS, alias already v0, nothing changed. `docs/TRACKING.md` "Promoting a version" + Part 1/2 rows marked done.
  `reports/phase1/tests/junit.xml` regenerated on Windows with the DVC data (`run_quality_checks.py --junitxml`, sanitized):
  228 passed, 0 skipped, ALL CHECKS PASSED. That option had crashed on Python 3.9 (`Path.write_text(newline=)` exists only
  from 3.10, so the file was left with its hostname and the verdict never printed); `sanitize_junit` now uses `open(...)`.
  CI (run 42863965969, no DVC data): 214 passed, 14 skipped (`data`), ALL CHECKS PASSED.
- 2026-11-11 — Audit fix: `reports/phase1/tracking_log.txt` line 1 carried the local netrc path; replaced by `<netrc>` (byte change in a
  console log, no metrics or report values changed). `tracking/track_phase1.py` now writes that log itself through a sanitizing tee
  (`sanitize()`: any `*/_netrc` or `*/.netrc` path → `<netrc>`, home directory → `~`), with `tests/unit/test_tracking_log.py`.
  `dvc commit -f track` refreshed the `src/green_building/tracking` dep hash in `dvc.lock` (no rerun; the stage is `always_changed`).
- 2026-11-11 — Audit fix F7: `GET /api/v1/models` and the `model`/`forecast_model` fields of the inference responses no longer carry
  absolute paths, git SHAs or the fallback reason. Public shape (`api/v1/schemas.py` `ModelInfo`): `name`, `version`, `source`
  (`registry`|`local`), `gates` (`status` pass/fail/unavailable, `passed`, `total`, `failed`, `reason`) evaluated from
  `configs/quality_gates.yaml` by `registry.gate_status()`; `registry.public_info()` builds it, `ModelSource` stays internal and
  the local-fallback reason goes to the log. Tests updated (`test_registry.py`, `test_v1_api.py`, incl. a no-absolute-path check).
- 2026-11-11 — Audit fix F6: `dashboard/README.md` no longer tells people to start the port-8002 API; it carries the one-process start
  command and the `/api/v1` route table from README.md, and documents `model2_phase1.html` as the legacy page served via `/model2-legacy`.
- 2026-11-11 — Audit fix F8: test counts are no longer hardcoded per group. `docs/TESTING.md` points to `reports/phase1/tests/junit.xml`
  (committed run), the CI log and `pytest --collect-only`, and records where the last numbers were measured; the Environment
  bullets above say the same. `junit.xml` regenerated on this Windows machine with the DVC data (`run_quality_checks.py --junitxml`):
  232 passed, 0 skipped, ALL CHECKS PASSED (the four tests added by the 2026-11-11 audit fixes raised it from 228). CI on the same
  branch: 218 passed, 14 skipped. `docs/PR_part1_model_testing.md` (161/14) describes PR #1 and was left as it is.
- 2026-11-11 — Audit fix F9: the stale copy of the Phase 1 PR draft `docs/PR_phase1_into_main.md` removed from `phase2-inference`
  (`git rm`; the draft lives only on `phase1-integration`). `/present` on this branch now lists the draft, its open questions and its
  before-merge checklist as "not available" (`phase1_summary.py` already handled the missing file; checked with `build_summary()`).
  The reference in `docs/PR_part1_model_testing.md` (PR #1's text) was left as it is.
- 2026-11-12 — Pulled `phase2-inference` (fast-forward, 11 commits: Part 4 Docker + CI/CD, PRs #2–#4). Opened PR #5
  `phase2-inference` → `main` (owner-requested; fast-forward of 95 commits, no conflicts; CI on the head green, run 43087290707:
  218 passed, 14 skipped, Python 3.12). It replaces the never-opened Phase 1 PR. Branch table, CI row, environment notes
  (Python `>=3.10` now required; local `.venv` still 3.9) and owner TODOs updated. No code changed.
- 2026-11-12 — Render deploy fixes (owner-requested): Render ignores docker-compose and nothing is mounted, and the image had no data or
  models (DVC on private DagsHub; anonymous object fetch → 401) and hardcoded port 8000. Added `render.yaml` and
  `deployment/docker/entrypoint.sh` (pull if missing, remove `.dvc/config.local` and `.dvc/cache` after, `--port ${PORT:-8000}`);
  Dockerfile copies `.dvc/config`, `.dvcignore` and the entrypoint, installs `.` instead of `.[dev]`, healthcheck on `$PORT` with a
  600 s start period; `.dockerignore` excludes `.dvc/config.local`; README "Deploying on Render". Checked: `dvc pull efficiency`
  in a Git-less copy with `core.no_scm` fetched 4 files; `sh -n` on the entrypoint. Measured local memory of the API process:
  175 MB after start, 664 MB after demo predict h1, ~1.0 GB peak after h24 + anomaly + change-point. Image not built (Docker off).
- 2026-11-12 — Vercel build failed with `FASTAPI_ENTRYPOINT_NOT_FOUND` (it found both `api/app.py` and the deprecated
  `inference_api.py`). Added `[tool.vercel] entrypoint = "src.green_building.api.app:app"` to `pyproject.toml`.
- 2026-11-12 — Vercel deployment (owner-requested; reduced data, because the function limit is 500 MB). Verified with a real
  `vercel build` (CLI 65.14.0, builder `@vercel/python` 31.0.1, uv 0.11.3) in WSL Ubuntu. A first version used a custom install
  command (`requirements-vercel.txt` + pruning); `vercel build` showed that a custom install command caps the function at 225 MB
  (bundle 446.9 MB → `LAMBDA_SIZE_EXCEEDED`). So the install is now Vercel's native one from `pyproject.toml`, and those files were
  removed before any commit. `pyproject.toml`: base deps serving-only, new `pipeline` extra (matplotlib, wandb, dvc), `dev` includes it;
  `xgboost-cpu==2.1.4` on Linux, `xgboost==2.1.4` elsewhere (resolved for Linux/macOS/Windows with `uv pip compile`).
  Dockerfile installs `.[pipeline]`. `vercel.json`: build command `python3 deployment/vercel/fetch_data.py` (10 DVC outs, 54.6 MB, md5
  from `dvc.lock`, HTTPS with `DAGSHUB_USER`/`DAGSHUB_TOKEN`). `.vercelignore` (data, venv, `.dvc/config.local`).
  Build result: total 488.15 MB; 225.26 MB bundled, the rest installed into `/tmp/_vc_deps` at cold start.
  Locally the builder targets manylinux 2.17 and force-bundles pandas/pyarrow (2_28-only wheels) → 277 MB → fails. On Vercel's
  build image it reads the image's glibc instead; for the local test, the cached builder copy was patched to glibc 2.34 (AL2023).
  The built `fastapi.func` (1,985 files), run under Vercel's `vercel_runtime` with system Python 3.12.3: cold start 11.4 s (runtime
  install 5.4 s), `/tmp` 316 MB. 200 on `/`, `/present`, `/docs`, dashboard, reports, overview, buildings, building, daily, efficiency,
  performance, recommendations, evaluation, phase1 summary, demo buildings/config/changepoint, v1 models.
  `POST /api/v1/predict/energy` = stored 490.6877 kWh (xgboost-cpu). 503 hourly/prediction/anomalies/demo predict/v1 score anomaly;
  404 demo anomaly.
  `app.py` maps `FileNotFoundError` to 503 "not available in this deployment" (was 500). 503 details no longer carry server paths:
  `registry.model_file` names only the file (directory logged), `api/v1/routes._serve` only the file name.
  Tests: `tests/unit/test_deploy_vercel.py` (4) + 2 no-path assertions in `test_v1_api.py`. `junit.xml` regenerated on this
  Windows machine with data: 236 passed, ALL CHECKS PASSED. Not yet deployed on vercel.com itself (needs the owner's account).
  Seen, not changed: `dvc status` shows `performance` dep `models/performance/analysis.py` changed by 9f842ee (lint, one line), no rerun.
- 2026-11-12 — Vercel: the first Preview deploy was blocked on Hobby ("commit author doesn't have permission"); commits carrying a
  `Co-Authored-By: Claude <noreply@anthropic.com>` line count as a second author. An empty commit without it deployed; the Preview
  build then needed `DAGSHUB_USER`/`DAGSHUB_TOKEN` enabled for the Preview environment and works (owner-confirmed).
  **No co-author lines on commits in this repo.**
- 2026-11-12 — Merged `origin/main` into `phase2-inference` (owner-requested; main had PR #5 at `dfc9e4a` and Saawan's PR #6). Conflicts:
  `deployment/docker/Dockerfile.api` kept from `phase2-inference` (owner's choice): `entrypoint.sh`, `dvc pull dvc.yaml` = all outputs and
  models, starts without credentials, `.[pipeline]`. PR #6's version ran `start.sh`, which pulls only 5 unified tables (no models/outputs)
  and exits without credentials. `deployment/docker/start.sh` is kept in the repo but unused. `.dockerignore` taken from main (adds
  `.dvc/tmp/`). Then PR #7 `phase2-inference` → `main`.
- 2026-11-12 — Vercel: per-building views returned 503 (large tables not shipped). Added `src/green_building/remote_data.py` (owner-requested
  "make anomalies and all work"): read-only access to DVC outputs that are missing locally, used only when `DAGSHUB_USER`/`DAGSHUB_TOKEN`
  are set (`GBA_REMOTE_DATA=0` disables it). The local file always wins. Files resolve via `dvc.lock` (+ `.dir` listings).
  DagsHub's DVC HTTP endpoint ignores `Range` (1 KB request returned all 322 MB in 34 s), so reads go through its S3 API
  (`https://dagshub.com/<owner>/<repo>.s3`, bucket `dvc`, SigV4 with the token as key and secret; 206 in 1.25 s; suffix ranges → 501).
  The first version (pyarrow dataset over a custom filesystem) was correct but slow: 49 s for one building's anomaly scores, 543 s for
  predictions. pyarrow issued many small reads at ~0.6–1 s each. `building_rows()` instead caches the footer and picks row groups by
  `building_id` statistics (all large tables are sorted by building, 2–9 MB row groups), then fetches their span in one request into a
  1 MiB-block LRU (96 MiB). Small files (detectors, index.json) are downloaded once to the temp dir. Wired into `app.py`
  (hourly, prediction, anomalies, health), `demo.py` (readings, stored prediction, anomaly, detector list) and
  `registry.model_file` (local source fallback). Measured on a Vercel-like copy (reduced data on disk) against DagsHub:
  first view 2.0–6.4 s, repeat 0.1 s. 33 responses (4 buildings × hourly ×2, prediction h1/h24, anomalies, demo predict, demo anomaly
  ×2, plus demo buildings) are identical to the local full-data run. `tests/unit/test_remote_data.py` (5, offline fake remote). Suite:
  241 passed, ALL CHECKS PASSED; ruff F clean. No new dependencies.
- 2026-11-12 — Branch `all-meters-site` (owner-approved training, from `phase2-inference` `d97e180`). Goal 1, all models on every
  meter: `models/prediction/train_meters.py` (7 meters + electricity ablation, DVC stage `prediction_meters`), M3 `--meter` (stage
  `anomaly_meters`), M1 `check_data` band (> 5× peer median) and solar `indicative`, M4 solar profile (indicative, never flagged),
  recommendations from every meter. Electricity M2 not retrained; electricity M3 detectors byte-identical (only post-processing:
  z-only hours capped at low, transition suppression kept because injected F1 rose 0.2938 → 0.3035). Per-meter M3 needed one
  fix (injection sample missing a meter → NaN cross-meter columns). Recommendations: M4 flags with a peer p75 of 0 are skipped
  (was ZeroDivisionError; gas 25, water 12). `docs/FEATURE_INVENTORY.md`, `docs/model_cards/{M2_prediction_meters,M3_anomaly_meters}.md`.
- 2026-11-12 — Per-meter serving: `/api/v1` `meter` (default electricity) + `other_readings` + extra weather fields; components
  `prediction_<m>`/`anomaly_<m>` = Registry `gba-prediction-<m>`/`gba-anomaly-<m>` (electricity's `gba-prediction`/`gba-anomaly`
  untouched). `scripts/meter_gates.py` generates the per-meter gates/known exceptions (33 gates in total; 9 per-meter known exceptions);
  `promote.py` accepts per-meter collections and refuses a meter with a known exception. W&B (`tracking/track_meters.py`,
  `reports/phase1/tracking_meters.json`): production → v0 for prediction chilledwater/steam/gas/water and anomaly
  chilledwater/steam/hotwater; the rest refused. Extra disk (DVC/DagsHub): 1.89 GB (prediction_meters outputs 617 MB + models
  29 MB, anomaly_meters outputs 255 MB + models 911 MB); pushed. Vercel still fetches electricity models only; the rest loads on
  demand through `remote_data.py`.
- 2026-11-12 — Goal 2 site: `dashboard/index.html` + `site.{css,js}` (5 views: Building, M1–M4, footer), `api/site.py`;
  the old page moved to `legacy/dashboard/index_phase1.html`; `/present` unchanged.
- 2026-11-12 — `dvc commit` without reruns: `prediction` (records the one-line lint change of `train.py` from 9f842ee; dvc.lock
  had two md5s for it, which `fetch_data.py` rejects), `anomaly` (non-electricity code path changed only), `track` (dep hashes).
  Suite on this Windows machine with DVC data: 349 passed, 0 skipped, 33/33 gates, ALL CHECKS PASSED (`junit.xml`).
- 2026-11-13 — Site, branch `all-meters-site` (owner's 8-item list): Prediction tab shows the per-meter feature ablation (current vs new
  features, test median nMAE change, gain share of the cross-meter/weather/metadata groups from `feature_importance_<m>_h<h>.csv`;
  electricity has no saved full model, so no gain shares). M2/M3/M4 metric tables by meter vs baselines; M4 RF drivers chart from
  `rf_driver_importance.csv` (validation permutation importance, drop in R²). Footer units for chilled/hot water = "kWh at checked
  sites, native elsewhere" (`kwh_sites`). Portfolio lists follow the fallback meter. Recommendation reasons name the meter: rerun of the
  `recommendations` stage (8.6 s); only `reason` changed (4,378 of 4,649 rows), all other columns identical; 6,127 sentences, 0 without a
  meter. `dvc commit -f recommendations track` (track not rerun), `dvc push recommendations`. Suite on this Windows machine with DVC data:
  349 passed, 0 skipped, ALL CHECKS PASSED (`junit.xml`).
- 2026-11-13 — Branch `site-model-tabs` (from `all-meters-site`): the four model tabs of `dashboard/site.js` redesigned (owner's list). Each tab:
  plain "What it does", "See it working" on the building/meter picked at the top (URL `#<tab>/<building>/<meter>`, default the
  portfolio's demo building), "How good is it" (≤ 3 sentences + bar charts by meter, model in `--accent`, simple guesses in
  `--guess` grey, technical name with a tooltip), "Technical details" collapsed (method, metric tables, gates, features incl. columns
  not used, model card); footer glossary. New read-only endpoints in `api/site.py`: `GET /api/site/m1/{id}` (peer intensities +
  2016 vs 2017 percentiles from efficiency.parquet) and `GET /api/site/m3/injection/{id}?type=` (the pipeline's `inject()` with the
  config seed on the building's 2017 H2 readings, scored by `serving.inference.score_anomaly` untouched vs planted; nothing stored).
  Checked with the reduced Vercel data + DagsHub reads: live forecast = stored (Eagle_education_Lino 2017-10-11 13:00, t+1 h
  197.0165, t+24 h 202.9843 kWh); live anomaly check of the default week reproduces 11/11 stored episodes; level-shift example
  flags 29 of 72 planted hours. M1 stability/band charts call no meter weak (no simple guess exists; the electricity gate bar is
  a reference line). M4 use split = stored heating/cooling shares + rest "not weather-driven" (stored baseload_share also excludes
  the weekend offset, so the three stored shares do not add to 100%). Top 50 recommendations by priority: all 50 are "Optimize HVAC
  schedules, including weekends" (tied at 0.889); diversification shown to the owner, not changed yet. Suite (macOS, no full DVC
  data): 311 passed, 22 skipped, ALL CHECKS PASSED; the 2 new site smoke tests (`data`) run against DagsHub: pass.
- 2026-11-13 — Site rebuilt on `all-meters-site` to the owner's exact spec (fast-forwarded from `site-model-tabs`, then 5 commits
  "Site rebuild 1/5 … 5/5"). One building + meter picker under the header for all tabs; footer once (data checks, split, W&B project,
  repository); tooltips on every metric. Building tab: 4 numbers, 5 suggested buildings (one per action and building; display order
  only, scores/ranks unchanged), efficiency sentence, last 2 weeks actual vs forecast with episodes, weather bar + flagged KPIs only,
  top 3 recommendations with evidence. Model tabs: 2 sentences, input→model→output diagram, see it working, exactly 2 numbers with bar
  charts across all meters, a weak-spots line, collapsed Technical details (gates without ids, features, columns not used, model card).
  Removed from the page: coverage/sites tables, where-to-look lists, most anomaly energy, RF drivers, seasonal naive, R², P/R/F1 tables,
  % buildings beating persistence, stability scatter, glossary, per-tab footers, gate ids, the Building-page "Run a forecast" panel.
  API: `/api/site/portfolio` adds `suggested`; `/api/site/m1` adds `check_data` + `check_data_total`; `/api/site/footer` adds
  `wandb_project` + `repository`. Commits by Saakshi-babu do not deploy on Ritika's Vercel Hobby project (author must have access).
- 2026-11-13 — Site picker on top of the site rebuild (owner-requested): the shared picker has Site / Usage / Building dropdowns (building list
  filtered by site and usage, grouped by usage, each entry lists its meters; the open building stays selected) plus the type-to-search box,
  and a meter tab for all 8 meters (meters the building has no BDG2 meter for are disabled, "no meter", tooltip says why).
  `dashboard/site.{js,css}` only. Earlier local versions of these two changes were made on the pre-rebuild site and not pushed
  (kept on branch `backup/all-meters-site-local-2026-11-13`).
- 2026-11-13 — W&B charts (owner-requested: no metric or prediction charts in W&B; metrics were only in the run summary). New
  `tracking/charts.py` (wandb.plot bar/line/scatter/histogram from committed metrics + row selections of stored outputs, no
  retraining), `track()` logs them for new runs, `tracking/log_charts.py` resumed the 19 existing runs (5 Phase 1 + 14 per-meter)
  and logged 5–26 charts each; counts written to `tracking.json` / `tracking_meters.json` (`charts`). Checked with the W&B API:
  26 `charts/*` tables on run 6wmyo776. `tests/unit/test_wandb_charts.py` (9). `dvc commit -f track` (dep hash; no rerun).
  `docs/TRACKING.md` "Charts". Backfill runs (a5h67tmi, jo4by29p) not touched. Suite with DVC data: 358 passed, ALL CHECKS PASSED (`junit.xml`).
- 2026-11-13 — The `charts/*` panels did not show on the W&B site: on the resumed runs W&B stored the tables but not the
  custom-chart panel settings (`_wandb.visualize` empty, checked with the API). Added `charts.as_images()` (matplotlib images of
  the same charts, `plots/*`), logged by `track()` and by `log_charts.py --images-only`; uploaded to all 19 runs (5–26 each; API:
  26 `plots/*` image files on 6wmyo776). Run `log_charts` with `PYTHONIOENCODING=utf-8` on Windows (W&B's console logger).
- 2026-11-13 — Model entry points (owner-requested "one training, one testing and one model script" per model; owner chose
  "add files only", nothing moved). Each of `models/{efficiency,prediction,anomaly,performance}/` now has `model.py` (the model:
  load/predict, re-exports the pipeline functions), `train.py` (existing for prediction/anomaly; new thin wrappers for efficiency
  -> `benchmark.run`, performance -> `analysis.run`; DVC commands unchanged) and `test.py` (read-only: saved model re-run on test
  buildings + test-split metrics recomputed from stored outputs, compared with the committed metrics.json; exit 1 on mismatch).
  Shared table `models/common/checks.py`; `models/README.md`. Measured with DVC data: prediction 46/46 match (3 buildings per
  horizon: max rel. diff 0; 1m55s), anomaly electricity and steam 30/30 (scores within 7.5e-9; only hours whose previous 24 h are
  stored are compared), efficiency 125/125 (all meters; 60 s), performance 44/44 (all 2,848 cards' test CV(RMSE) within 7.4e-8
  relative; RF test MAE/R² exact). `tests/unit/test_model_entry_points.py` (15). `dvc status` unchanged (stages depend on files,
  not folders).
- 2026-11-23 â€” `docs/PHASE_2_COMPLETE_TECHNICAL_REPORT.md` (Phase 2 technical report / viva guide, 1,641 lines) committed on
  `all-meters-site` after correcting its branch/deployment claims: it said `main` was integrated with `all-meters-site` (it is
  not; `main` = production, `all-meters-site` unmerged), called the Dockerfile multi-arch/multi-stage (single stage; `cd.yml`
  sets no `platforms`), and described `remote_data.py` and the restructured site as production (both only on
  `phase2-inference`/`all-meters-site`). A "Branch layout" table was added at the top. Other content unchanged.
- 2026-11-13 (committed 2026-11-23) â€” `scripts/train_variant.py` + `tests/unit/test_train_variant.py`: trains a hyperparameter
  variant of a per-meter M2 ("full" features, same data/split/seed) into `--out`; `--log` logs a W&B run (tag `variant`,
  `track(charts=False)`) and links it into `gba-prediction-<meter>` with no alias. W&B Registry checked 2026-11-23 (read-only):
  it was run with `--log` 4 times on 2026-11-13: `gba-prediction-water` v1 (depth6-lr0.1, run ik5nkv8i), v2 (depth10-lr0.03,
  ve1rrjs6); `gba-prediction-gas` v1 (depth6-lr0.1, 55q0e7wl), v2 (depth10-lr0.03, r2cavlgo). None has `production` (still v0
  for both), but v2 carries W&B's automatic `latest` alias, so `GBA_MODEL_ALIAS=latest` would serve a variant. No versions
  created or deleted.
- 2026-11-23 — Phase 3 Part A (drift), owner-requested. `phase3-monitoring` created from `all-meters-site` (owner: not from
  `main`; `all-meters-site` stays unmerged), `phase3-drift` from it. `monitoring/drift.py` (numpy/scipy only: PSI 10
  reference-quantile bins + 1e-4 epsilon, KS statistic + p-value with alerts on the statistic, error ratio, longest
  stuck/zero/missing runs), `compute.py` (T x B arrays, Monday weeks, reference = 2016 same weeks ±2 or whole year),
  `run.py` (calibrate -> generated `configs/monitoring.yaml` + `reports/phase3/{calibration,dq_thresholds}.json`;
  results -> `data/monitoring/drift_results.json` (DVC, 13.3 MB) + `reports/phase3/drift_summary.json`).
  `scripts/induce_drift.py`: heatwave / sensor_fault / new_equipment / schedule_change on a copy of 2017 H2
  (`data/monitoring/scenarios/`, DVC, 160 MB), M2 t+1 h re-run per changed series; parity re-run on real data = stored
  forecasts (max diff 0, 8 meters). Error metric changed during the work from a pooled error over 2016 means (90 % one
  chilledwater building with 2016 mean 1e-6) to median per-building nMAE. Gas (77.3) and solar (11.3) error-ratio
  thresholds are set by one outlier H1 week each and cannot fire. Per-building data-quality thresholds fire every real H2
  week (open: floor or alert-share calibration). Stages run with `dvc repro -s` (no upstream rerun; `dvc status` then
  only `track`). `GET /api/v1/monitoring` (own router; contract in `docs/DRIFT.md` §9, additive fields listed there);
  `deployment/vercel/fetch_data.py` (Part 4) fetches the results file. Tests `test_drift.py` (18),
  `test_monitoring_api.py` (5). Suite on this Windows machine with DVC data: 403 passed, ALL CHECKS PASSED (`junit.xml`).
- 2026-11-23 — Phase 3 Part A round 2 (owner-requested; PR #9 not merged). Data-quality runs floored at 24 h (H2 alerting
  building-weeks, rule A: electricity 2.4 %, chilledwater 3.7 %, steam 6.2 %, hotwater 8.2 %, gas 2.0 %, water 7.3 %,
  irrigation 10.8 %, solar 0). Rules A (largest normal H1 week × 1.05) and B (second-largest × 1.05) compared on the same
  values for every detector (`drift_summary.json` `rule_comparison`); A chosen and written as `rule: A`. New per-building
  level / schedule / own-error checks (≥ 10 valid H1 weeks) and a portfolio alert (N leave-one-week-out; in-sample N was 0
  under A and fired 183 of 208 meter-weeks). Stages `drift_calibrate` + `drift` merged into `drift` (values computed once);
  `reports/phase3/dq_thresholds.json` replaced by `building_thresholds.json` (both rules). Results file 13.3 → 6.4 MB
  (per-building alerts shared with the real data listed once). `docs/DRIFT.md`: why M2's 168-h rescaling hides lasting
  changes, rule comparison, per-building catches, §9 field list, §10 demo script. Only `drift` run (`dvc repro -s`, then
  `dvc commit -f drift` after a code-only change re-run from cached values); `dvc status` also shows `track` (dep
  `src/green_building/tracking` modified, not touched here). Tests `test_drift_building.py` (7). Suite on this Windows
  machine with DVC data: 410 passed, ALL CHECKS PASSED (`junit.xml`).
- 2026-11-24 — Drift wrap-up (owner: rule A final, no detector changes). `docs/DRIFT.md` "Known limitations" (high-variability
  meters: median level threshold electricity × 1.39 … gas × 614; solar; portfolio alert experimental and kept out of the
  alert feed; data-quality alert rates 2.0–10.8 % of H2 building-weeks; per-building false alarms; weekly resolution; one
  reference year). Slide figures `reports/phase3/figures/*.png` from `scripts/drift_figures.py` (read-only; electricity;
  example buildings picked by a stated rule: new_equipment Bull_education_Jeffery, schedule_change Bear_education_Wm).
  `track` stage left as it is (owner informs its owner). PR #9 merged into `phase3-monitoring` with a merge commit.
- 2026-11-24 — `scripts/drift_figures.py`: example buildings exclude those Model 1 bands `check_data` on any meter (119
  buildings, `efficiency.parquet`); selection rules otherwise unchanged. new_equipment example Bull_education_Jeffery
  (check_data, electricity) → Hog_office_Eloise (30 eligible of 44 caught in week 0; 5 of the 44 are check_data);
  schedule_change still Bear_education_Wm (median of 26 instead of 29). The sensor_fault building Lamb_assembly_Rosa is
  check_data (electricity) but is fixed by the scenario manifest, not picked by the script; left as it is. Only
  `scenario_new_equipment_level_vs_error.png` changed.
- 2026-11-25 — `scripts/drift_figures.py --part all_meters` (owner-requested; read-only, no detector/threshold/result change):
  `scenario_{heatwave,sensor_fault,new_equipment,schedule_change}_all_meters.png` (8 panels, one per meter; "not caught" /
  "not tested" labelled), `summary_grid.png` (meters x scenarios by speed of first non-portfolio alert) and
  `table_meter_scenario_results.png` (32 rows; real H2 false alarms per meter: pooled meter-weeks, per-building share of
  building-weeks). Example buildings by the same rules (check_data skipped); fallbacks when none was caught in week 0 or at
  all are named in the panels. Two seeded sensor_fault buildings (steam Hog_office_Guadalupe, hotwater Eagle_lodging_Blake)
  already read 0 in 99-100 % of hours before the fault, so only the missing weeks show. Electricity figures byte-identical.
  First Vercel preview of this change failed (log not readable here: no Vercel login); `.vercelignore` now excludes
  `/reports/phase3/figures/` (not served by the app) and the next preview passed. Bundle size is the likely cause, not confirmed.
- 2026-11-25 — Phase 3 Part A final gaps on `phase3-drift` (owner's 6 items; existing detectors, thresholds and alerts
  unchanged, every existing value of the served windows identical). (1) `POST /api/v1/monitoring/check` (`monitoring/live.py`):
  per-building + site checks on one caller-sent week, 2016 reference from `building_daily` (daily totals = hourly sums,
  so midnight starts) and `weather_hourly`; equals the batch values for 2 building-weeks (test, `data`); 0.11 s cold /
  0.02 s warm locally. `scripts/drift_live_demo.py` (sample of 60 buildings, in-memory copy, Model 2 re-run on changed
  series, 4–7 s; real data only read). (2) Site weather KS per site × feature, rule A (`reports/phase3/site_thresholds.json`):
  heatwave now caught on chilledwater (week 0) and steam (14 d) at meter level; solar still not (Bobcat 0.79 of its
  threshold); real H2 30 of 494 site-weeks (6.1 %), 14 of 26 weeks with any site alert. (3) Dead meter (fixed, ≥ 152 of
  168 h zero or missing): census `reports/phase3/dead_meters.csv`, 2016 1,286 of 3,053 building-meters with a dead week
  (218 dead all year), 2017 1,026 (129); both already-zero sensor_fault buildings (steam Hog_office_Guadalupe, hotwater
  Eagle_lodging_Blake) flagged in all 3 fault weeks (not attributable: real data dead too); gas sensor_fault 7 d → 0 d.
  (4) JSON log line per `/api/v1` request on stdout (`api/v1/request_log.py`, allow-listed fields, no bodies/headers/query).
  (5) `recommended_action` on every alert; `retrain_candidate` fires in 21–24 of 26 real H2 weeks on six meters (persistent
  level alerts), documented with alternatives (none separates). (6) `dvc repro -s drift` from cached values (only `drift`
  re-run; `dvc status` only `track`); `calibration.json` changed only in 5 solar full-year `week_of_max` labels (tied
  values); `drift_results.json` 6.4 → 15.1 MB, gzipped on Vercel (0.93 MB, `fetch_data.py` `GZIP`). Figures:
  summary grid, all-meter heatwave (pooled and strongest-site KS ÷ threshold), results table (site + dead-meter columns),
  sensor_fault all-meter status lines; electricity figures unchanged. DRIFT.md §2/3/5/7/9/10, new §11, Known limitations.
  Suite on this Windows machine with DVC data: 428 passed, ALL CHECKS PASSED (`junit.xml`).
- 2026-11-26 — `recommended_action` (owner decision): `retrain_candidate` only from the meter's pooled error-ratio alert 2 weeks
  in a row; a per-building level/schedule/error alert 3 weeks in a row is the new `investigate_building`. `dvc repro -s drift` from
  cached values: only `recommended_action` values changed (thresholds, calibration, census, every alert otherwise identical). Real
  H2: `retrain_candidate` 2 alerts (water 2017-12-25, irrigation 2017-09-04), none in any scenario; `investigate_building` 21–24 of
  26 weeks on six meters (electricity 2,152 alerts). DRIFT.md §2, §5, §9, §10, Known limitations (gas and solar cannot reach
  `retrain_candidate`).
- 2026-11-26 — Dead meters vs models (owner-requested, report only; no model changed): `scripts/dead_meters_in_models.py` →
  `reports/phase3/dead_meters_in_models.{json,csv}`. 66 building-meters dead in every 2016 week that report zeros (none
  electricity). Model 1 assesses all 66 (61 intensity 0; 63 `efficient`, 2 `uncertain`, 1 `typical`; 26 peer groups with 490 other
  building-meters). Per-meter Model 2 trains on 7 of them (h1 sample share: chilledwater 0.05 %, gas 0.52 %, hotwater 0.72 %,
  irrigation 9.1 %). Added to DRIFT.md Known limitations and the M1, M2 and M2-per-meter model cards.
- 2026-11-26 — Vercel bundle size after PR #12, measured with a real `vercel build` (CLI 65.14.0, `@vercel/python` 31.0.1, uv 0.11.3)
  in WSL, toolchain rebuilt and removed afterwards, builder patched to glibc 2.34 as on 2026-11-12: build completed, total
  **496.53 MB of 500 MB (3.47 MB left)**, function 225.25 MB, fetched data 54.7 MB (was 488.15 MB). Repo files shipped +3.92 MB
  since `d97e180` (`reports/phase3` +1.64, `reports/phase1` +1.59); the remaining ~4.4 MB is not attributed (no committed
  `uv.lock`). README §10 updated.
- 2026-11-26 — Phase 3 Person B (model versioning), branch `phase3-versioning`, Phase 1. `phase3-versioning` fast-forwarded to
  `origin/phase3-monitoring` `90823a3`. Version history `reports/phase3/model_versions.json` (one record per collection x version +
  append-only events; written only through `src/green_building/versioning.py`), backfilled read-only by
  `scripts/backfill_versions.py` from `tracking*.json`, `dvc.lock`, the committed metrics, `configs/quality_gates.yaml` and the W&B
  facts recorded in this change log (gba-prediction production = v0; gas/water `train_variant.py` v1/v2): 18 collections, 22
  records; unknown values null with a reason (`wandb_version` of gba-efficiency/-anomaly/-performance and the 7 refused per-meter
  collections, to be read from W&B once access works). `--check` re-derives the file from its sources. `GET /api/v1/versions?model=`
  (schemas `VersionsResponse` etc. appended to `api/v1/schemas.py`, route appended to `api/v1/routes.py`; no `sources`, no server
  paths). Contract: `docs/MODEL_VERSIONING.md`. Tests `tests/unit/test_versions.py` (15, offline). No W&B access on this Mac yet
  (no API key): nothing read from or written to W&B. macOS `.venv` updated to the pinned `wandb==0.31.0` (`uv pip install ".[dev]"`).
  `dvc pull` (download only) of `unified/meter_readings`, `unified/panel_hourly`, `data/monitoring/scenarios`, `data/outputs/prediction`
  for Phases 3-4. Checked CI-equivalent (`run_quality_checks.py -- -m "not data"`) on macOS: ALL CHECKS PASSED; the full-data run shows
  6 `test_site_api` failures (2 need `artifacts/models/phase1/anomaly`, not pulled; 4 depend on test order / API cache), unrelated to versioning.
- 2026-11-27 — Versioning Phase 2 (`phase3-versioning`). `scripts/promote.py` (+24/−1 lines; gates unchanged): new `--label`,
  `--reason`, `--by`; the version must be registered in `reports/phase3/model_versions.json` before the alias moves (else
  exit 2); after the move the history records the promotion (target production, old production archived, `promote` event
  with gate result and `dry_run`); a `--dry-run` that cannot read W&B reports the move from the history. New one-command
  `scripts/rollback.py --model … --reason … [--dry-run]` (target = production's `previous_version`; refuses with no
  production / no previous version / unknown W&B version; gates not re-run). Logic in `src/green_building/versioning.py`
  (`apply_promotion`, `rollback_target`, `apply_rollback`, `label_for`). `api/v1/request_log.py` (Person A's file, owner-approved,
  +7/−5 lines): log field `model_label` = our label (from the history by `(model, wandb_version)`; `v0` for local files).
  `tests/unit/test_promote.py` autouse fixture now uses a temporary history copy (+3/−1 lines); new
  `tests/unit/test_promote_rollback.py` (11, W&B stubbed). Everything dry-run until "W&B ready"; the committed history
  file was not written in this phase. Dry runs never write the committed history: without `GBA_VERSIONS_FILE` they read/write
  `reports/phase3/demo/model_versions_dryrun.json` (created from it by the first dry run; not created in this commit).
  `docs/MODEL_VERSIONING.md` §5–6.
- 2026-11-27 — Versioning Phase 3 (`phase3-versioning`, owner-approved training): Model 2 electricity v1 = v0 recipe
  (`train.py` sample/split/hyperparameters/seed) with the all-meter "full" features (`train_meters.build_design_x`; 68 / 67
  features at h1 / h24) on all 1,528 eligible buildings. New `scripts/train_m2_version.py` (`train`, `finalize`) +
  `tests/unit/test_train_m2_version.py` (4). This Mac: h24 4,202 s / peak RSS 5.15 GB, h1 10,101 s / 6.52 GB. Same test rows
  (2017 H2): t+1 h MAE v1 5.805 / v0 5.766 / persistence 7.077 kWh, median nMAE 0.05099 / 0.05071 / 0.06465; t+24 h MAE
  11.892 / 11.879 / 15.126, median nMAE 0.09756 / 0.09751 / 0.12517 (v1 not better than v0). v0 re-scored = stored
  predictions on every row (max diff 0.0 kWh). Gates on `--metrics-root reports/phase3/versions/v1`: 2/2 PASS. Registered in the
  committed `reports/phase3/model_versions.json` as `candidate` (`dry_run` false, `wandb_version` null: W&B access pending;
  `/api/v1` cannot serve the full-feature row). Model folder `artifacts/models/phase3/prediction/v1` tracked with `dvc add`
  (`v1.dvc`; no stage, so `dvc repro` never re-runs a 4-hour training), not pushed. Phase 1 models/reports md5 unchanged.
  `docs/MODEL_VERSIONING.md` §7. `test_promote_rollback.py`: the "committed history never written" test now compares the file's
  bytes at import with the end (it had assumed the last event is the backfill, which the real v1 `register` broke).
- 2026-11-27 — Versioning Phase 4 (`phase3-versioning`): Model 2 electricity v2 = v0's base features/recipe/seed trained on
  2016 + the `new_equipment` drifted weeks 2017-09-04 .. 2017-10-29 (synthetic, ×1.3 on 159 electricity buildings); early
  stopping on real 2017 H1; held out 2017-10-30 .. 2017-12-31 of the drifted copy (9 of 17 drifted weeks). `train_m2_version.py`
  `train --scenario --cutoff` (`apply_scenario` refuses scenarios that change the weather) + 4 tests. h24 95 s / 5.61 GB, h1
  142 s / 6.31 GB on this Mac. Held-out MAE kWh (v2 / v1 / v0 / persistence): drifted buildings t+1 h 6.803 / 6.799 / 6.758 /
  8.237, t+24 h 13.430 / 13.441 / 13.425 / 16.559; other buildings t+1 h 5.367 / 5.352 / 5.328 / 6.619, t+24 h 10.461 / 10.489 /
  10.466 / 13.489: v2 gains nothing. Mean nMAE of the other buildings is dominated by 53 Lamb buildings reading ≤ 0.0046 kWh in
  the held-out weeks. v0 recomputed on the drifted copy = stored (Phase 1 + scenario re-run), max diff 0.0. Gates 2/2 PASS
  (v2's `splits.test` = held-out drifted rows). `/api/v1` serves v2 unchanged (parity fixture, folder swapped). Registered in
  the committed history as `candidate` (`dry_run` false, W&B null). `dvc add` of `artifacts/models/phase3/prediction/v2`, not
  pushed. Phase 1, v1 and scenario md5 unchanged. `docs/MODEL_VERSIONING.md` §8.
- 2026-11-27 — Versioning Phase 5 (`phase3-versioning`): retrain gate rule C (owner decision) in new `configs/retrain_gates.yaml`
  + `src/green_building/retrain_gates.py`: per horizon and group (drifted / other buildings) on the held-out drifted rows,
  beat persistence and MAE ≤ 1 % worse than v0; applied by `promote.py` only to records with `trained_on.scenario`, result in
  the `promote` event (`retrain_gates`). The 33 quality gates unchanged. `promote.py`: `--version` optional with `--label`;
  a real promotion without a W&B version is refused. `serving/registry.py` (Ritika's file, owner-approved): opt-in
  `GBA_MODEL_SOURCE=history` serves `gba-prediction` from the folder of the history's production label (v0 → phase1,
  vN → `artifacts/models/phase3/prediction/vN`), `HistorySourceError` instead of any fallback; unset = unchanged (existing
  serving tests pass unchanged). `versioning.label_for` returns the production label in that mode. Tests
  `test_retrain_gates.py` (7), `test_registry_history.py` (8). Dry-run demo on `reports/phase3/demo/model_versions_dryrun.json`
  (now git-ignored): promote v2 (gates 2/2, rule C 4/4) → API serves v2 (Bear_assembly_Angel t+1 h 494.0355 kWh,
  `model_label` v2) → rollback → API serves v0 (490.6877 = stored, `model_label` v0). Committed history md5 unchanged.
  `docs/MODEL_VERSIONING.md` §9.
- 2026-11-27 — Versioning Phase 6 (`phase3-versioning`, wrap-up): `scripts/log_version_to_wandb.py` (logs v1/v2 like Phase 1 via
  `track()`, links into `gba-prediction` with no alias, reads the W&B version back read-only, fills `wandb_version` /
  `wandb_run_id` + a `log` event; refuses an already logged version) + `tests/unit/test_log_version_to_wandb.py` (W&B stubbed);
  `log` added to `versioning.ACTIONS` and the `/api/v1/versions` event schema. `scripts/versioning_demo_request.py` (demo
  request from the parity fixture) + test. Docs: `docs/MODEL_VERSIONING.md` status, §9 known limitations + real-run commands
  and expected output, §10 "Done when"; `docs/TRACKING.md` versions + W&B status; M2 model card "Versions". **Real W&B run
  pending:** Saakshi's W&B sign-up is blocked on W&B's side; to be run by Ritika with her own login (§9). Production stays v0.
- 2026-11-27 — Model 1 no-valid-readings rule (owner-approved model change): a building-meter dead in every 2016 week (fixed
  dead-meter rule, shared as `monitoring.compute.dead_all_year`; `run.year_weeks` moved there) or with intensity exactly 0 gets band
  `check_data` (`check_data_reason = no_valid_readings`) and is excluded from the peer groups. `efficiency` stage deps + meter_readings
  and the two monitoring modules. `dvc repro -s efficiency` then `-s recommendations`. Before → after: 71 excluded (all dead all year,
  63 intensity 0; the 66 of the dead-meter report included; 66 had been `efficient`); of the 490 other building-meters in those peer
  groups 480 changed percentile, 98 band, 9 Bobcat chilledwater no longer assessed (peer group < 10); electricity unchanged;
  `check_data` 133 → 183 series (too high 133 → 112, as peer medians rise). Recommendations 4,649 → 4,650 (M1 evidence 1,046 →
  1,045). 33/33 gates PASS (M1 gates are electricity-only). Site: check-data lists carry the reason (too high vs no data).
- 2026-11-27 — Vercel bundle (owner: urgent, 3.47 MB left). `uv.lock` committed (uv 0.11.3, 176 packages; Vercel log "Installing
  required dependencies from uv.lock"; CI step `uv lock --check`). Data, models and reports out of the bundle: `fetch_data.py` writes
  `deployment/vercel/runtime_manifest.json` (14 DVC files by md5, 159 `reports/` git files by sha256 + commit) and deletes `reports/`;
  new `src/green_building/runtime_files.py` downloads them at cold start into `/tmp/gba_runtime` (DagsHub DVC remote + DagsHub git
  mirror at the commit, branch fallback; gzip transfer; 16 + 64 parallel); `config.path()` and `repo_path()` point there only when
  the manifest exists; app middleware makes `/api` and `/reports` wait. `/models/` (legacy 6.2 MB, never loaded on Vercel) in
  `.vercelignore`. `lock_md5s()`/`remote_data._lock_outs()` read stage outs only (the not-rerun `track` stage lists an older md5 of
  `efficiency/metrics.json` as a dep, which made the build exit). Real `vercel build`: 496.53 → **427.16 MB** (72.84 MB headroom);
  emulated runtime with empty `/tmp`: cold start 10.8 s + first API request 8.2 s, 31/31 endpoints 200, 9 responses identical to
  local, `/tmp` 326 MB. `dvc commit -f ingest prediction_meters anomaly_meters drift_scenarios` (code-only deps). DagsHub lists
  the repo as public (GitHub is private); not changed.
- 2026-11-27 — Retraining policy + energy-impact ranking (owner-requested). `docs/DRIFT.md` §12 "When we retrain": (a) automatic
  `retrain_candidate` (error ratio 2 weeks in a row), (b) operator decision from `investigate_building` alerts, (c) quarterly
  (policy only, no scheduler in the repo); `retrain_candidate` never fires in a scenario because Model 2 rescales by the last 168 h,
  so the v2 demo is triggered by (b). `monitoring/compute.building_week` also returns `week_mean`/`ref_mean`; `run.py`
  `add_building_means` backfills cached values, `rank_by_energy` adds `energy_impact` (|week − same 2016 weeks| × 168 in the
  meter's unit, or the reference use when the week has too few readings; never across meters), `_basis`, `_rank` to every building
  alert and `windows[].top_by_energy_impact` (10), `energy_unit`, `buildings_alerting`. `dvc repro -s drift` from cached values:
  every existing field and value of `drift_results.json` identical, reports unchanged except the generated date in
  `configs/monitoring.yaml`; file 15.1 → 19.8 MB. `tests/unit/test_energy_ranking.py` (3). Contract: DRIFT.md §9 round 4.
- 2026-11-27 — Model 1 gates per meter (owner-requested; nothing retrained). `scripts/meter_gates.py` also generates M1 rank stability
  (2016-vs-2017 Spearman) and 2017 band agreement for every meter but electricity, with the electricity thresholds (0.90 / 0.85):
  3 gates (irrigation 0.944, steam 0.901, water 0.924 Spearman), 9 known exceptions (chilledwater, gas, hotwater both; steam,
  water, irrigation band agreement; no meter but electricity reaches 0.85); solar has no stability values (indicative).
  `quality_gates._m1_meter_partition` checks the split; known exceptions may now carry a threshold instead of a baseline
  (`test_config_is_complete`). 36/36 gates PASS. `gba-efficiency` promotion still uses only the meter-less M1 gates.
  M1 model card lists them. DagsHub public check (all 204 commits, every pushed ref): no tokens/keys/credential files; one personal
  path (Windows user folder in W&B's login line) in old `reports/phase1/tracking_log.txt` versions, still at the tips of
  `part1-model-testing` and tag `backup/phase1-integration-before-split`; history not rewritten (owner decision).
  `docs/DATA_CARD.md` "Public DagsHub repository", README §10 note, DRIFT.md §10 "warm the site" step.
- 2026-11-27 — License (owner): BDG2 is CC BY-SA 4.0. `docs/DATA_CARD.md` license field filled in, the License section's TODO replaced by
  the owner's confirmation and one line: derived data on DagsHub is shared under CC BY-SA 4.0 with attribution to Miller et al. 2020.
  No other file said CC BY 4.0 (README already said CC BY-SA 4.0). Old personal path in Git history left as it is (owner).
- 2026-11-27 — PR #14 (Saakshi, model versioning) reviewed and merged with `phase3-monitoring` (conflicts: `.gitignore`, CLAUDE.md; both
  sides kept). Review fixes: `/api/v1/models` reports history-mode files as `source: "history"` (was `local`; `ModelInfo.source` allows
  it); `versioning.history_file()` reads the committed history through `runtime_files.repo_path` (on Vercel the reports are runtime
  downloads since PR #15, so `/api/v1/versions` would have returned 503). `gba-efficiency` v0 backfill record regenerated
  (`backfill_versions.py`): its `data_md5` now lists `meter_readings` and the model files md5 changed `08fb536f…` → `47af8151…` with the
  2026-11-27 Model 1 change, so the local Model 1 files are no longer the W&B `gba-efficiency:v0` artifact (logged 2026-11-10); not
  re-logged (owner decision). New promotion rule (owner): champion vs challenger in `scripts/promote.py` (`champion_challenger()`):
  the challenger may not be worse than production on any gate metric on the same rows (`comparison_same_rows` of the version folder,
  else the same `metrics_test_set`); `--force-demo` promotes and records `promotion_type: "demo"` + `champion_challenger` in the event.
  Today v1 is worse on h1 and h24, v2 on h1 (5.5125 vs 5.4722 kWh), so the §9 demo uses `--force-demo`. `docs/MODEL_VERSIONING.md` §6,
  §9. `tests/unit/test_champion_challenger.py` (5).
- 2026-11-27 — Real W&B run of docs/MODEL_VERSIONING.md §9 (owner's login). `log_version_to_wandb.py`: gba-prediction v1 → W&B v1 (run
  0tnyirw2), v2 → W&B v2 (run e6q8d6jg), no alias. `promote.py --label v2 --force-demo`: 2/2 gates PASS, champion v0 vs v2: h1 WORSE (5.5125
  vs 5.4722 kWh, 2,085,369 same rows), h24 not worse; rule C 4/4 PASS; alias v0 → v2, event `promotion_type: demo`. API (fresh process,
  `GBA_MODEL_SOURCE` unset): `/api/v1/models` prediction v2 registry, Bear_assembly_Angel t+1 h 494.0355 kWh, `model_label` v2. `rollback.py`:
  alias v2 → v0. Final Registry: v0 `production`, v1 no alias, v2 `latest` (W&B's automatic alias; never serve `latest`); API serves v0
  (490.6877 kWh = stored v0 prediction, `model_version`/`model_label` v0). `reports/phase3/model_versions.json` holds the 2 log, the promote
  and the rollback events.
- 2026-11-27 — gba-efficiency v1 (owner-requested): the current Model 1 (dead-meter rule) logged and promoted normally. New
  `scripts/register_m1_version.py` (version folders `reports/phase3/versions/gba-efficiency/{v0,v1}`: gate files + `series.json`, v0 from
  commit `90823a3` via Git + DVC cache); `promote.py` `version_metrics_root()` (champion folders of other collections) and
  `series_sha256` in the same-rows key; `log_version_to_wandb.py` accepts gba-efficiency (checks the model-files md5);
  `backfill_versions.py` builds gba-efficiency v0 from `90823a3` (W&B v0, `peer_distributions.parquet` md5 = that dvc.lock) and keeps
  lifecycle fields set by promote/rollback (a re-run had reset an archived v0 to production). Gates 3/3 PASS; champion v0 vs v1 on the
  same 1,371 electricity series: 0.9582 / 0.8865 / 0.5141 both, all not worse (the rule changed non-electricity meters only). W&B v1
  (run btsuzfyq) → production, v0 archived (`promotion_type: normal`). `tests/unit/test_m1_versions.py` (3). MODEL_VERSIONING.md §4, §11.
- 2026-11-27 — Alias guard (owner-requested): `serving/registry.py` `alias()` raises `AliasNotAllowedError` for any `GBA_MODEL_ALIAS` other
  than `production` unless `GBA_ALLOW_NON_PRODUCTION_ALIAS=1`; `source()` logs it as an error and serves nothing (no fallback to production or
  local files). Reason: W&B's automatic `latest` sits on unpromoted candidates (gba-prediction v2). `tests/unit/test_registry_alias_guard.py`
  (9); `test_registry.py` alias test now sets the opt-in. Deploy configs set no alias (`.env.example` `production`). MODEL_VERSIONING.md §5,
  TRACKING.md.
- 2026-11-27 — Incident + fix: during a local test run (before PR #18 merged) `tests/unit/test_retrain_gates.py`
  `test_real_promotion_without_a_wandb_version_is_refused` ran a real `promote.py` on the committed history, in which v2 had just been logged
  as W&B v2, and moved **gba-prediction:production v0 → v2 in the real Registry** through this machine's netrc (`wandb.Api` ignores
  `WANDB_MODE`; CI has no credentials). Found after PR #19; restored with `promote.move_alias(gba-prediction, v0, production)`; the
  committed history already said v0 (the test wrote only a temp copy). API afterwards: v0 from the Registry, 490.6877 kWh. Fix:
  `move_alias` refuses a real move under `WANDB_MODE=disabled|offline`; `tests/conftest.py` autouse fixture makes `wandb.Api` raise;
  `tests/unit/test_promote_wandb_guard.py` (3). PR #18's description ("production v0") was wrong at merge time.
- 2026-11-27 — `docs/INCIDENTS.md` (owner-requested): blameless post-incident report of the accidental gba-prediction promotion (timeline
  from the session log, UTC: moved by the test run ending 10:22:50, restored 10:50:02, ~27 min; impact, root cause, detection, fix,
  prevention = PR #20 guards + PR #19 alias guard). Linked from README Documentation. Docs only.
- 2026-11-27 — `docs/INCIDENTS.md` Impact: Vercel logs for 10:22–10:50 UTC no longer retained (plan keeps ~1 h), so whether the site served v2
  is unknown (owner-checked). Prevention: check Vercel's runtime logs immediately after an incident. Docs only.
- 2026-11-27 — `docs/INCIDENTS.md` Impact: Render "not affected" (`render.yaml` `GBA_MODEL_SOURCE=local` + `WANDB_MODE=disabled` →
  `wandb_allowed()` False, never reads the alias); the repo does not show whether a Render service is deployed. Docs only.
- 2026-11-28 — Branch `phase3-live-drift` (owner-requested): site tab **MLOps** (`dashboard/site.js` `viewMlops`, `#mlops`) with an
  "Induce drift" panel (labelled "simulated drift"). Building and meter come from the picker, plus week, drift type and size. The drift
  is applied to a copy by the new `monitoring/simulate.py` (heatwave +°C, sensor fault stuck at 0 / missing for N days, new equipment
  +%, schedule change weekend = weekday). New public endpoints `GET /api/site/drift/{options,week/{id}}` return the original + drifted
  `POST /api/v1/monitoring/check` bodies, and the browser posts both (existing in-memory X-API-Key prompt). Before/after chart; alerts
  side by side with value vs threshold and `recommended_action` in plain words; "Monitoring over time" grid from
  `GET /api/v1/monitoring` (4 scenarios, 2017 H2, new alerts vs the real data). Default example from `scripts/pick_drift_demo.py`:
  Bear_assembly_Diana, electricity, 2017-09-04. Real week 0 alerts; heatwave 1, sensor fault 2, new equipment 1, schedule change 1.
  Headless Chrome at 1280 and 390 px: all four fire, no console errors (`index.html` empty favicon), no horizontal overflow. Tests
  `test_simulate_drift.py` (7), `tests/smoke/test_site_drift.py` (3, `data`). DRIFT.md §10 step 6b.
- 2026-11-28 — `.env` added to `.gitignore` (it was not ignored; only `.env.example` is meant to be in Git). Local `.env` created from
  `.env.example` with `GBA_API_KEY` set (not committed). Start the site with it: `uvicorn ... --env-file .env` (python-dotenv is in the venv).
  W&B login stays in `~/_netrc`, not in `.env`.
- 2026-11-28 — One site (owner-requested "combine them all"; owner chose the Site as the base). `dashboard/site.js` now holds the former React
  MLOps dashboard (`frontend/`) as MLOps sub-pages: Lifecycle, Pipeline, Drift (Induce drift + monitoring over time + new thresholds /
  false-alarm table), Versioning (production, dry-run rollback, versions, audit trail, gates), Model scores, Governance, System; every value
  from `GET /api/v1/mlops/*`, no numbers in the page. Routes `#mlops-<page>`; `#mlops` stays Drift. New "Phase 1" tab embeds `/present` in an
  iframe (own styles/scripts; a native port would clash with site.js globals). "MLOps Platform" link to the separate app removed. React
  `ModelDetailView` not ported (the M1–M4 tabs cover it). `frontend/` not moved to `legacy/` yet (another session has uncommitted work there).
  Checked in headless Chrome at 1280 px: all 9 views render, no console errors.
- 2026-11-28 — Site, MLOps: Lifecycle opens with the `/api/v1/mlops/overview` numbers (models in production, versions, gates, drift
  scenarios caught, production versions, last commit; its fixed "status"/"pipeline_health" strings are not shown). New MLOps page
  **Grafana**: the 4 provisioned boards embedded live (kiosk, 10 s refresh) when `GBA_GRAFANA_URL` is set, otherwise their panel lists +
  how to start the stack. `/api/v1/mlops/system` `grafana.dashboards` now read from `deployment/monitoring/grafana/dashboards/*.json`
  (title, uid, file, panels; fixed list as fallback). Docker not running here, so the live embed is untested.
- 2026-11-28 — Site MLOps -> **Pipeline** rebuilt as the whole pipeline in detail (owner: "the entire MLOps pipeline in detail"); the MLOps tab
  now opens on it. New read-only `GET /api/v1/mlops/pipeline-map` (`api/v1/pipeline_map.py`, included in `app.py`): all 15 DVC stages
  from `dvc.yaml`/`dvc.lock` (command, every input/output with size and file count, which stage produces/reads each, params from
  `configs/phase1.yaml`, results from the stage reports, the quality gates evaluated on its metrics: 34 of 36; the 2 legacy CBECS gates
  read files outside the DVC pipeline), the 35 stage-to-stage dependencies, and 8 steps after training (tracking, gates, registry and
  promotion, serving routes, drift monitoring, retraining policy, CI and CD steps from the workflows). Page: layered diagram of the DVC
  graph (click a stage for its details), the after-training loop, then every stage and step written out. Test `test_pipeline_map.py` (4).

## platform-live

- 2026-11-30 — Grafana API dashboard: request counts (selected range, since start, failed), requests by endpoint and
  requests per minute per job (laptop vs Vercel); the rate panels use 5-minute windows (1 minute showed 0 between clicks).
- 2026-11-30 — Prometheus: the docker-compose API container target (`api:8000`, never started in the monitoring setup)
  was labelled `environment="production"` and was always down; removed (the container publishes port 8000, which the
  `host.docker.internal:8000` target already scrapes). Production is the job `green-building-api-vercel`.
- 2026-11-30 — W&B runs get bar charts of their results (`compare/<horizon> <metric>`, one bar per version or baseline;
  `wandb_utils.summary_bar_charts`); the numbers are also logged once so the line panels are not empty. Added to the 10
  existing version runs by resuming them (efficiency-v1 has no grouped numbers, so no charts).
- 2026-11-30 — Registry page (Phase 3) shows Model 3 (gba-anomaly): versions, events, promotion and each retrain's
  injection test (precision, recall, F1, false alarms; same hours for every version). Only Models 2 and 1 were listed.
- 2026-11-30 — At the owner's request, gba-prediction v4 and its upload prediction-model:v4 were deleted from W&B (it was not
  production), its files moved to `legacy/prediction_v4_deleted_2026-11-30/`, and the history marks it (`delete` event,
  no W&B version), so the next Full retrain creates a new version.
- 2026-11-30 — Laptop Full retrain of Model 2 failed at "W&B log" (v5 and v6 on 2026-11-29): the laptop's retrain is
  byte-identical to v4, so W&B linked the run to the existing gba-prediction v4 and created no version. `full_retrain.py`
  now detects an identical registered version and sends that version through the gates and champion comparison.
- 2026-11-29 — First real Full retrain from the site (Model 2, GitHub Actions run 46289413196): trained, W&B gba-prediction v5
  logged, not promoted (t+24 h 11.9076 vs v0 11.8792 kWh), files on DagsHub; the commit step then failed (`KeyError: 'model'`,
  the Model 2 result has no `model` field), so v5 has no history record. Fixed: the message takes the model from the tag, and
  the run's artifact now also keeps the history and version reports.
- 2026-11-29 — Prometheus also scrapes the deployed site (job `green-building-api-vercel`, https://green-building-assistant-ten.vercel.app,
  public); the API-down alert is per job. Caveat: Vercel may run several function copies with separate counters.
- 2026-11-29 — Merged into `main` (PR #31, CI green); Vercel production deployed from `main`. Docker image (CD) fixed:
  `Dockerfile.api` builds the legacy React app from `legacy/frontend` (moved there 2026-11-28; the build looked for `frontend/`).
- 2026-11-29 — PR #30 (Assistant chatbot) merged into platform-live. `tests/unit/test_assistant.py`: explicit ids for the
  Groq error cases, because on Python 3.9 (this machine) pytest's automatic id of an `HTTPError` without a body raised
  KeyError and the whole file failed to collect (CI's 3.12 was not affected).
- 2026-11-29 — Vercel "data still loading": Vercel's Python runtime installs the dependencies into /tmp (`_vc_deps`,
  529 MB of 537 MB), leaving no room for the 85 MB of runtime files (ENOSPC). Cold start now deletes the libraries' test
  suites and pyarrow headers there (about 79 MB) first; quick-retrain candidates capped at 6 (11 MB each).
- 2026-11-29 — Full retrain works on the deployed site: on Vercel the button creates a `full-retrain/...` tag that runs
  `.github/workflows/full-retrain.yml` (same scripts, W&B, gates, promotion; commits the version record); the page shows
  the run's steps and result. The Vercel build serves a DVC-tracked production Model 2 vN (`served_versions`).
- 2026-11-29 — gba-anomaly production rolled back v1 -> v0 after the rehearsal (W&B alias and history), so the demo's
  Full retrain can promote; v0's W&B version (v0, run vnlnaz5s) recorded from a read-only W&B lookup (also in
  `backfill_versions.py` RECORDED). Model 3 version records keep `metrics` null (the API schema holds Model 2's MAE);
  F1 is in `m3_electricity.json` and the gates. v1's reports committed in reports/phase3/versions/gba-anomaly/v1.
- 2026-11-29 — `.gitignore`: Model 3 version detector folders (`artifacts/models/phase3/anomaly/`) are really ignored (the
  pattern had a trailing comment, which git treats as part of the pattern). Real Model 3 full-retrain rehearsal: v1
  promoted over v0 (F1 0.3111 vs 0.3035, same 622,855 hours), W&B gba-anomaly v1 (1,516 files, 1,119 MB), 929 s in total.
- 2026-11-29 — Model 3 full retrain: Anomalies tab card (`POST /api/v1/live/full-retrain` with `model: m3`) runs
  `scripts/full_retrain_m3.py`: `train_m3_version.py` refits every v0 building's detector (Phase 1 recipe) on real
  Model 2 residuals of 2016 + 2017 H1, scores v0 and the new version on the same Phase 1 injected 2017 H2 hours,
  registers the candidate (reports/phase3/versions/gba-anomaly/vN), logs it to W&B and promotes through the gates and
  a same-hours champion check (`promote.champion_challenger` reads `m3_electricity.json`). Dry run measured 814 s:
  F1 0.3111 vs v0 0.3035 on 622,855 hours (v0 reproduces its committed 0.3035), gates pass, promoted in the demo copy.
- 2026-11-29 — Anomalies tab: the replay resumes after a quick refit (it was paused for the refit and never restarted);
  the result card says the replay keeps the production detector and the refit is only compared.
- 2026-11-29 — gba-prediction production rolled back v4 -> v0 (W&B alias and history, `scripts/rollback.py`) at the
  owner's request, so the live tab's Full retrain can show a promotion in the demo; v4 stays registered (rolled_back).
- 2026-11-29 — gba-prediction v4 committed as production: the live tab's Full retrain (W&B v4) passed both gates and
  beat v0 on the same test rows (MAE t+1 h 5.7225 vs 5.7662, t+24 h 11.8495 vs 11.8792 kWh); v0 archived. Tests no longer
  assume production is v0: API tests read it from the history, promotion/rollback tests pin v0 in their temporary copy
  (`pin_v0_production` in `tests/unit/test_promote_rollback.py`).
- 2026-11-29 — Grafana drift mail as soon as High or Critical is reached: two rules (`gba-drift-high`, level 3;
  `gba-drift-critical`, level 4) checked every 10 s, so High -> Critical sends a second mail; the policy sends without a
  grouping wait (`group_wait 0s`) and groups per model, building and meter; `gba-drift-confirmed` is removed (`deleteRules`).
- 2026-11-29 — Prediction tab: the full retrain has its own card, always visible below the drift check (it was shown only
  after a quick retrain, so a meter-fault verdict, which offers no quick retrain, hid it).
- 2026-11-29 — Live-tab model runs count as inference on the Grafana "ML Application & Model Inference" board:
  `POST /api/v1/live/step` records `ml_prediction_requests_total` / `ml_prediction_duration_seconds` (horizon `live`,
  models `m1_efficiency` .. `m4_performance`) and `ml_prediction_errors_total` on failure (requested by the pipeline session).
- 2026-11-29 — Grafana mail alerts: `deployment/monitoring/grafana/provisioning/alerting/` (email contact point, policy, 4 rules: drift
  confirmed on a live tab, API down, 5xx rate above 5%, p95 latency above 10 s). SMTP settings and the recipient come from the
  local `.env` (`GBA_SMTP_USER`, `GBA_SMTP_PASSWORD`, `GBA_ALERT_EMAIL`) through `docker-compose.yml`; none in the repo.
  `POST /api/v1/live/step` sets `gba_live_drift_level` (0 OK .. 4 Critical); Prometheus also scrapes the laptop API
  (`host.docker.internal:8000`, job `green-building-api`); the datasource gets uid `Prometheus`, which the dashboards use.
- 2026-11-29 — Monitoring: `/metrics` exports `process_*` on Windows too (`PsutilProcessCollector` in `api/metrics.py`,
  only when prometheus_client's /proc collector is empty), so the "Docker Containers & Process Health" board has data with
  the local uvicorn. `ml_active_models` reads each model's production label from the version history at each scrape
  (was fixed at v0; M1 is v1). `tests/unit/test_api_metrics.py`. `deployment/monitoring/docker-compose.host-api.yml`
  starts Prometheus, node-exporter and Grafana without the api container (`Dockerfile.api` still builds `frontend/`,
  moved to `legacy/`, and fails); start uvicorn with `--host 0.0.0.0` so Prometheus reaches it.
- 2026-11-29 — Full retrain settings measured: learning rate 0.1 (v0 0.05), 2,500 rows per building, up to 600 trees, data
  2016 + 2017-01-01 .. 2017-06-01. Dry run vs v0 on the same test rows: t+1 h 5.7225 vs 5.7662 kWh, t+24 h 11.8495 vs
  11.8792 kWh, 2/2 gates pass, would promote; 419-585 s (slower when memory is short). Faster settings (1,500 rows, lr 0.2,
  continuing from v3) were worse at t+1 h. The comparison now also scores the current production version on the same rows.
  Owner decision: production rolled back v3 -> v0 (`rollback.py`, real W&B alias) so the demo retrain is compared with v0.
- 2026-11-29 — Added a full real-data Model 2 retrain from the live Prediction tab. It trains both electricity horizons on
  2016 plus 2017 H1, keeps 2017 H2 untouched, logs a candidate to W&B, and promotes only after configured quality gates
  and same-row champion comparisons pass. The authorized run logged W&B run `rwrdtmhg` and promoted v3 over v0: t+1 h
  MAE 5.7619 vs 5.7662 kWh; t+24 h 11.8026 vs 11.8792 kWh; 2/2 gates passed. The local app switches to the promoted
  version history after promotion; rollback remains available. Full run took 805 seconds on this machine. The UI now says
  several minutes rather than a few. Added an isolated `--no-wandb` trial mode; it does not change real version history,
  W&B or aliases.
- 2026-11-29 — Prediction tab flow: actual readings only until Play (forecasts from the first Play); Simulate drift turns the
  actual line orange (real reading dotted); the retrain is recommended only once drift is confirmed (High, not a meter
  fault); Quick retrain runs `scripts/quick_retrain.py` as a process (lines in the server terminal and a terminal box on the
  page; 6 settings compared, then the candidate); the replay then forecasts with the candidate (green). Measured: held-out
  18.8 % vs production 49.0 %; next 4 days 24.1 % vs 47.8 % (DRIFT.md §13).
- 2026-11-28 — `api/app.py`: the page and `/dashboard/*` scripts are sent with `Cache-Control: no-cache` (revalidated on
  every load), so a browser never keeps an older `live.js` after a deploy (the owner did not see the new Simulate drift
  button). Smoke test checks the header and that the served `live.js` has the button. Full suite 721 passed.
- 2026-11-28 — Live tabs: a **Simulate drift** button (controls bar and drift panel). The replay starts on the real data;
  the button injects the chosen scenario from the current replay hour (buffered hours after it are refetched), and becomes
  **Remove drift** (back to the real readings). Scenario buttons choose what goes wrong; they no longer start drift by themselves.
- 2026-11-28 — Navigation by course phase: the Pipeline, MLOps and Phase 1 top tabs are replaced by Phase 1 / Phase 2 /
  Phase 3 (`js/pipeline.js` `PHASES`, `phaseNav`), each with its own numbered steps per the owner's mapping. Shared pages get a
  second address (`#pipe-git` = CI/CD page in Phase 1, `#pipe-versioning` = registry page in Phase 3); the MLOps pages are
  "The whole platform" in Phase 3; the Phase 1 review is Phase 1's last step. Old `#pipe`, `#mlops` links redirect.
- 2026-11-28 — MLOps tab: the Drift sub-page removed at the owner's request (drift is shown on the live Prediction and
  Anomalies tabs); its code moved to `legacy/dashboard_mlops_drift_page_2026-11-28/`. Old `#mlops` links open the Pipeline
  map; the Lifecycle drift link and the Pipeline tab's drift note point to Prediction / Anomalies.
- 2026-11-28 — Recommender energy per meter (owner approved): `energy_by_meter` = one figure per meter in its own unit
  (`unit`: kWh / kWh (converted) / native units), share of that meter's annual use, `rank_in_meter`; never added or
  compared across meters. Tie-break = unit-free share. `energy_impact_kwh_yr` = electricity figure only. Recommendations
  stage re-run (`dvc repro -s recommendations`): 4,650 recommendations, 1,453 buildings, severities unchanged. Live API,
  suggestions and Recommendations tab show each meter's figure with its unit (DRIFT.md §13.1).
- 2026-11-28 — Stage 2: live Model 3, 4 and 1 tabs, each with its own drift measure against an alert line measured on the
  building's real 2017 H1 data (`live/models.py`, `live/anomaly.py`, `reports/phase3/live_m3_baseline.json` from
  `scripts/build_live_baselines.py`). Model 3 quick refit (candidate only; planted-spike check at 4 positions).
  Recommendations tab (`js/recommendations.js`, `GET /api/v1/live/recommendations`): tie-break by kWh-only energy, best
  per action. Found: stored `energy_impact_kwh_yr` mixes meter units (187 values > 1e7); shown only for kWh evidence.
  Fixed: live tabs shared element ids across hidden sections (switching tabs wired the new tab to the old one's
  elements); the loader lock blocked a new replay after a reset; banner claims tied to the verdict.
- 2026-11-28 — Site split into modules (`site.js` core + `js/{models,live,pipeline,mlops,boot}.js`, tabs register
  themselves); CLAUDE.md slimmed, history moved here.
- 2026-11-28 — Live Prediction tab (Model 2): `POST /api/v1/live/{step,retrain}`, `GET /api/v1/live/factors`; 15 gradual,
  seeded, combinable drift factors; verdict OK/Watch/Medium/High/Critical from the calibrated detectors at 4 daily
  checkpoints, with gauges; quick retrain = production + 80 trees on the building's last 21 days, a candidate in temp
  storage only. Measured on Fox_assembly_Dixie: timer pump +40 % → Medium at day 4, High at day 6; candidate 27.8 % vs
  production 54.6 % of use on 48 held-out hours. No-drift replay = stored forecasts (smoke test). `api/demo.py`: the
  predict / what-if / anomaly fallbacks that returned synthesized numbers now return 503.



## platform-pipeline


- 2026-11-28 — Pipeline tab (13 checkpoint steps, `js/pipeline.js`; base commit "feat: add pipeline checkpoint tabs") reviewed
  and fixed. One top-level tab "Pipeline" (order 70) with numbered steps inside, instead of 13 top-level tabs at 60–72 (clashed
  with the live tabs' 55–69). 13 doc/config links returned 404 (the site serves no `/docs/`): new read-only
  `GET /api/v1/platform/file?path=` (fixed allow-list: `docs/*.md`, `docs/model_cards/*.md`, `dvc.yaml`, `dvc.lock`, Docker
  and workflow files, two gate configs; anything else 404). "Open W&B project" pointed at the bare project name: tracking now
  returns `project_url`. Registry step now shows champion vs challenger (v0 vs v2: t+1 h worse, 5.5125 vs 5.4722 kWh on
  2,085,369 same rows) and retrain gate rule C (4/4 pass) from the promote event, version results, run links, all events; a
  note that v2's own metrics are on its drifted held-out weeks. Serving lists the app's real `/api/v1` routes (was the
  Prometheus endpoint list). Gate values rounded; tooltips for MAE, persistence, gates, alias, champion/challenger, parity.
  Features text corrected (`date_opened`: 21 values, none a usable date). `/present?section=<id>[&theme=]` renders one
  section without the side nav and reports its height to the parent frame. MLOps sub-page "Pipeline" renamed "Pipeline map".
  `tests/unit/test_platform.py` (18). Checked: 41 tests pass (platform, pipeline-map, MLOps API), ruff F clean; headless Chrome
  1280 px: all 13 steps render, each ends with "What this means", no error boxes. Not committed.
- 2026-11-28 — Building dropdown lists only buildings with enough data (owner's rule: all four model outputs on at least
  one meter). New `scripts/building_coverage.py` (read-only on data/models) → `reports/platform/building_coverage.json`,
  served by `GET /api/v1/platform/coverage`. A building-meter is complete with an M1 band other than check_data, M2 test
  predictions at t+1 h and t+24 h, an M3 detector and an M4 card. Result: 1,437 of 1,636 buildings listed (199 not);
  complete meters electricity 1,271/1,578, chilledwater 457/555, steam 299/370, hotwater 120/185, gas 142/177, water 107/146,
  irrigation 10/37, solar 4/5. `site.js` (shared; OK from the live session) `loadContext`/`renderPicker` only: the dropdown,
  search list and site/usage lists hold listed buildings; meters lacking an output are disabled with the missing outputs in
  the tooltip; an unlisted id opens the default building; an incomplete meter falls back to the first complete one. Live
  default Fox_assembly_Dixie and site default Cockatoo_lodging_Lynne are listed; Bear_assembly_Angel (no M1 band) is not.
  Tests +2 in `test_platform.py` (one `data`: committed file = fresh computation). Headless Chrome: 1,437 options. Not committed.
- 2026-11-28 — `api/app.py` (shared; owner-approved, live session informed): `efficiency()` and `performance()` read their
  parquet file again and nothing else. Since "Complete Phase 3 Part C MLOps dashboard" (0370dbc) a missing file made them
  build a row for every building with fixed values (band "typical", percentile 52, peer_n 48, test CV(RMSE) 0.1864, ...),
  shown as model results; now a missing file raises FileNotFoundError → 503 "This data is not available in this deployment."
  `tests/unit/test_app_missing_outputs.py` (4; fail on the old code). Full suite on this Windows machine with DVC data:
  719 passed, ALL CHECKS PASSED (`reports/phase1/tests/junit.xml` regenerated). Still building stand-in data when a file is
  missing, not changed (not approved): `buildings()`, `availability()`, the hourly prediction and anomaly views ("reconstructed").
- 2026-11-28 — Model testing page: live-tab tests (`tests/unit/test_live*`, `tests/smoke/test_live*`, 67 in the committed run) in their own "Live tabs" group with a description from their docstrings (were under "Drift monitoring"). Grouping text only; no test changed.

## platform-live-features

- 2026-11-29 — "Ask the assistant" chatbot: `src/green_building/assistant/` (deterministic intent router + building resolution, facts read only from the real M1–M4 / recommendations / daily / version-history files, Groq `openai/gpt-oss-20b` over urllib writes the answer, numbers checked against the facts), `POST /api/v1/assistant/chat`, floating panel `dashboard/js/assistant.js` + `css/assistant.css`; env `GROQ_API_KEY`, `GROQ_MODEL`; tests `tests/unit/test_assistant.py` (Groq mocked).

## platform-live

- 2026-11-30 — Full-retrain progress now syncs through local browser storage as well as the original tab session. Switching between browser tabs keeps the running state, log, and result visible; a second tab follows the same server job instead of enabling another retrain button.
