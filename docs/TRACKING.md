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
alias `gba-<component>:production` (`GBA_MODEL_ALIAS` overrides). Only the files a request needs are
downloaded, into the git-ignored `artifacts/models/registry/<component>/<version>/`, and reused afterwards.
When W&B cannot be used (`WANDB_MODE=disabled|offline`, `GBA_MODEL_SOURCE=local`, no credentials, network
or API errors, no artifact behind the alias) the local files under `artifacts/models/phase1/` are used and
the reason is reported by `GET /api/v1/models`. `scripts/promote.py` moves the alias; its `check_gates()`
refuses every promotion until the Phase 2 Part 1 quality gates exist.

## Serving from the Registry (Phase 2, Part 2)

The inference service (`/api/v1`, `src/green_building/serving/registry.py`) loads models from the Registry
alias `gba-<component>:production` (`GBA_MODEL_ALIAS` overrides). Only the files a request needs are
downloaded, into the git-ignored `artifacts/models/registry/<component>/<version>/`, and reused afterwards.
When W&B cannot be used (`WANDB_MODE=disabled|offline`, `GBA_MODEL_SOURCE=local`, no credentials, network
or API errors, no artifact behind the alias) the local files under `artifacts/models/phase1/` are used and
the reason is reported by `GET /api/v1/models`. `scripts/promote.py` moves the alias; its `check_gates()`
refuses every promotion until the Phase 2 Part 1 quality gates exist.
