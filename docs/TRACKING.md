# Experiment tracking

**Weights & Biases (W&B) is the active experiment tracker.** It replaces MLflow; the replacement was
approved by the project owner. New runs go to W&B only.

## Configuration

| Setting | Where | Default |
|---|---|---|
| Entity | `configs/phase1.yaml` → `tracking.wandb.entity`; overridden by the `WANDB_ENTITY` env var | `null` = the logged-in account's default entity |
| Project | `configs/phase1.yaml` → `tracking.wandb.project` | `green-building-assistant` |
| Credentials | `WANDB_API_KEY` env var, or `wandb login` (netrc) | never stored in the repo |

> **TODO (team):** agree on the shared W&B team entity and set `tracking.wandb.entity`.
> The runs logged on 2026-11-10 stay where they are; they are not moved.

Code: `src/green_building/tracking/wandb_utils.py` (`wandb_settings`, `track`) and
`src/green_building/tracking/track_phase1.py` (the `track` DVC stage).

## How to run

```powershell
# log all components (efficiency, prediction, anomaly, performance, recommendations) + backfills
.venv\Scripts\python.exe -m src.green_building.tracking.track_phase1
# one component only
.venv\Scripts\python.exe -m src.green_building.tracking.track_phase1 --only prediction
# tracking off (tests, CI, offline work): every track() call returns {"status": "disabled"}
$env:WANDB_MODE = "disabled"
```

Tracking never fails the pipeline: an error is written into the run's status instead.

## What each run logs

| Item | Detail |
|---|---|
| Config | the component's section of `configs/phase1.yaml` |
| Git SHA | `git rev-parse HEAD` at logging time (`config.git_sha`) |
| DVC lineage | md5 of each input path as recorded in `dvc.lock` (`config.data_lineage`), plus a `<component>-data-lineage` dataset artifact holding `dvc_lineage.json` |
| Metrics | the component's `reports/phase1/<component>/metrics.json`, flattened into the run summary |
| Reports | report files as a `<component>-<job_type>-reports` evaluation artifact; figures as images |
| Model directory | `artifacts/models/phase1/<component>/` as a `<component>-model` artifact (aliases `latest`, `candidate`) |
| Charts | `charts/*` panels from `src/green_building/tracking/charts.py` (see below) |

### Charts

The run summary appears only in the Runs table, so every run also logs charts: `plots/*` images (matplotlib, shown as
media panels in the run and project workspace) and the same charts as interactive `wandb.plot` charts under `charts/`.
On runs that were resumed later (all runs logged before 2026-11-13) W&B keeps only the `charts/*` tables, not the
custom-chart panel settings, so there the `plots/*` images are what you see. They are built from
the committed metrics plus row selections from the stored outputs; nothing is recomputed or retrained.

| Run | Charts |
|---|---|
| prediction (and `prediction-<meter>`) | MAE/RMSE vs persistence, seasonal-naive and dummy per split and horizon; median per-building nMAE; top features (gain); feature ablation (per meter); test nMAE per building histogram; actual vs predicted lines for 3 test buildings (25th/50th/75th percentile of nMAE, 2017-10-02 to 2017-10-15; per meter: the 3 buildings with the most rows in a fixed sample); predicted-vs-actual scatter and residual histogram from 3,000 sampled test hours (seed 0) |
| anomaly (and `anomaly-<meter>`) | injected-anomaly hour-level F1/precision/recall vs the baselines; window detection rate by injected type; monthly flag rate; test episodes by type and severity; flag rates vs baselines; the test episode with the highest high-severity peak score: actual vs forecast, anomaly score, flagged-hours table |
| performance | median test CV(RMSE) vs 1P baseline, share beating it and cards per meter; electricity change-point forms; RF driver importance |
| efficiency | Spearman 2016 vs 2017, band agreement and series assessed per meter; band counts per meter |
| recommendations | counts by action, severity, model cited, meter, models per building |

New runs get the charts from `track()`. To add them to runs that already exist (resumes each run id from `tracking.json`
and `tracking_meters.json`; summary, artifacts and Registry links are unchanged):

```bash
python -m src.green_building.tracking.log_charts [--only prediction] [--dry-run] [--images-only]
```

Running it again logs the charts again (the panel shows the latest values; it adds table artifacts).

## Model registry

Each model artifact is linked to its registry collection with the **`:production`** alias:

| Component | Registry collection |
|---|---|
| Model 1 efficiency | `wandb-registry-model/gba-efficiency` |
| Model 2 prediction | `wandb-registry-model/gba-prediction` |
| Model 3 anomaly | `wandb-registry-model/gba-anomaly` |
| Model 4 performance | `wandb-registry-model/gba-performance` |

Recommendations are logged as a run (metrics + summary) but have no model artifact.
Backfill runs (the CBECS Model 1 and the original 1M-row Model 2) log their original numbers only;
they are not linked to the registry.

## Where run IDs live

`reports/phase1/tracking.json` holds the run ID, URL, registry link and model artifact for every run, plus the
git SHA and time of logging. The API serves it to the dashboard through `/api/evaluation`. `reports/phase1/tracking_log.txt` is the console log of the
last tracking run.

## History (read-only)

- `mlruns/`: the local MLflow store from the original Model 2 runs (`track_model2_mlflow.py`).
- `dvclive/` and `legacy/dvclive/dvc.yaml`: the earlier DVCLive experiment.

Both are kept unchanged as history. Nothing writes to them any more.

## Serving from the Registry (Phase 2, Part 2)

The inference service (`/api/v1`, `src/green_building/serving/registry.py`) loads models from the Registry
alias `gba-<component>:production` (`GBA_MODEL_ALIAS` may name another alias only together with `GBA_ALLOW_NON_PRODUCTION_ALIAS=1`; otherwise serving refuses with `AliasNotAllowedError`). Only the files a request needs are
downloaded, into the git-ignored `artifacts/models/registry/<component>/<version>/`, and reused afterwards.
When W&B cannot be used (`WANDB_MODE=disabled|offline`, `GBA_MODEL_SOURCE=local`, no credentials, network
or API errors, no artifact behind the alias) the local files under `artifacts/models/phase1/` are used; the reason
is logged as a warning by the service and `GET /api/v1/models` reports `source: local`. That endpoint returns, per
model, only the collection name, the Registry version, the source and the quality-gate status (no file paths).

### Promoting a version

```powershell
.venv\Scripts\python.exe scripts\promote.py --model gba-prediction --version v1 [--metrics-root <folder>] [--dry-run]
```

`check_gates()` evaluates the model's gates from `configs/quality_gates.yaml` (M1 → `gba-efficiency`, M2 →
`gba-prediction`, M3 → `gba-anomaly`, M4 → `gba-performance`) on the committed `reports/`, or on `--metrics-root`
for a candidate's metrics (same layout, same option as `run_quality_checks.py`), including the known-exception
partition check for that model. Any failing gate, unreadable metrics file or model without gates prints
`refused: …` and exits 2 before W&B is touched. When all gates pass the table is printed and the alias is moved
(`--dry-run` only reports the current and target versions). Checked live 2026-11-10: `--model gba-prediction
--version v0 --dry-run` → 2/2 gates PASS, `from_version v0 → to_version v0`, nothing changed.

## Model versions and W&B status (Phase 3, model versioning)

Every version of every Registry collection is recorded in `reports/phase3/model_versions.json` (contract and
commands: `docs/MODEL_VERSIONING.md`; served by `GET /api/v1/versions`). `gba-prediction` (electricity Model 2):

| Label | W&B version | Status | What it is |
|---|---|---|---|
| v0 | v0 (`production`, run `6wmyo776`) | production | Phase 1 model (`reports/phase1/tracking.json`) |
| v1 | not logged | candidate | all-meter "full" features, same recipe; not better than v0 (MODEL_VERSIONING §7) |
| v2 | not logged | candidate | v0's recipe retrained on the synthetic `new_equipment` drift; gains nothing over v0 (§8) |

**Real W&B run pending:** Saakshi's W&B sign-up is blocked on W&B's side; to be run by Ritika with her own login
(`docs/MODEL_VERSIONING.md` §9 "Real run": `scripts/log_version_to_wandb.py` for v1 and v2, promote v2, check the API,
roll back; production must end on v0). Dry-run evidence: §9. Nothing was read from or written to W&B on this branch.

* `scripts/log_version_to_wandb.py --model gba-prediction --label v1|v2` logs the version folder the same way the Phase
  1 models were logged (`track()`, `prediction-model` artifact), links it into `wandb-registry-model/gba-prediction`
  with **no alias**, reads its W&B version back (read-only) and writes it into the history. Refuses an already logged
  version.
* `scripts/promote.py` now also takes `--label` (and then `--version` may be left out), records every promotion in the
  history, and applies the retrain gate (`configs/retrain_gates.yaml`, rule C) to versions trained on a drift scenario.
  `scripts/rollback.py --model … --reason …` moves `production` back to the previous version with one command.
* W&B puts `latest` on the newest linked version (v2 after logging): never set `GBA_MODEL_ALIAS=latest`.

## Phase 2 parts (status)

| Part | Scope | Status |
|---|---|---|
| 1 | Tests and quality gates (`configs/quality_gates.yaml`, `scripts/run_quality_checks.py`, model cards; branch `part1-model-testing`) | Done; merged into `phase2-inference` 2026-11-10 |
| 2 | Model loader (Registry alias + local fallback), `/api/v1` inference service, `scripts/promote.py` gated by Part 1, parity tests (run in CI from `tests/fixtures/v1_parity/`) | Done on branch `phase2-inference` |
| 3 | Not recorded in the repo yet | — |
| 4 | Not started. Notes: authentication on the `/api/v1` endpoints (today they are open, like the read-only `/api/*`) | — |
