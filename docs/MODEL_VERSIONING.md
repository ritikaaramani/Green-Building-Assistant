# Model versioning (Phase 3, Person B)

Status: Phase 3 of the versioning plan. The history, its backfill, `GET /api/v1/versions`, promotion with history,
the one-command rollback and Model 2 electricity v1 (candidate, section 7) exist; v2 is added in the next phase. Until W&B write access exists, promotions and rollbacks are run with `--dry-run` (section 6).

## 1. Why versioning matters

* **Reproducibility.** Each version records the data it was trained on (dataset, scenario, dates, md5 of the DVC
  inputs), the code (git SHA) and the W&B run, so it can be rebuilt and checked.
* **Rollback.** The production model is a pointer (the W&B Registry alias `production`). Keeping every earlier
  version and which one it replaced (`previous_version`) means a bad promotion is undone by moving the pointer back,
  without retraining.
* **Comparison.** Every Model 2 version carries the same metrics (MAE and median nMAE against persistence, per
  horizon) and says exactly which rows they come from (`metrics_test_set`), so versions are compared on equal terms.
* **Audit trail.** Promotions and rollbacks are appended to an event log with who, when, why and the gate result;
  nothing is overwritten.
* **Safe promotion.** A version reaches `production` only through `scripts/promote.py`, which runs that model's
  quality gates (`configs/quality_gates.yaml`) first and refuses on any failure.

## 2. Where the history lives

`reports/phase3/model_versions.json`, written only by scripts, never by hand:

| Writer | What it writes |
|---|---|
| `scripts/backfill_versions.py` | One record per version that existed before Phase 3 (from `reports/phase1/tracking*.json`, `dvc.lock`, the committed metrics and the facts recorded in CLAUDE.md). `--check` verifies the file still matches those sources. Re-running it replaces only its own records (`origin: "backfill"`). |
| `scripts/train_m2_version.py finalize` | A new Model 2 electricity version as `candidate` and a `register` event (local registration, `dry_run: false`, `wandb_version` null until it is logged). |
| `scripts/promote.py` | A promotion: the new production record, the old one archived, an event. |
| `scripts/rollback.py` | A rollback: production back to `previous_version`, an event. |

All of them go through `src/green_building/versioning.py`, which validates every record against the contract below
before writing. In the file each record also has `sources` (which file or record each value came from) and `origin`;
the API does not return those two.

## 3. Contract with the dashboard (Person C) {#contract}

`GET /api/v1/versions?model=<collection>` returns one collection; without `model`, every collection.
404 for an unknown collection, 503 when the history file is missing or empty. No server paths or secrets.

Example: the real response for `gba-prediction` today (`collections` shortened).

```json
{
  "model": "gba-prediction",
  "collections": ["gba-anomaly", "gba-anomaly-chilledwater", "gba-anomaly-gas", "..."],
  "production": {"gba-prediction": "v0"},
  "versions": [
    {
      "model": "gba-prediction",
      "component": "prediction",
      "meter": "electricity",
      "label": "v0",
      "wandb_version": "v0",
      "aliases": ["production"],
      "status": "production",
      "trained_on": {"dataset": "BDG2 unified tables (real data)", "scenario": null,
                     "date_range": ["2016-01-01", "2017-01-01"], "buildings": {"1": 1528, "24": 1528}},
      "data_md5": {"unified.buildings": "ac44c5bb5ba26cebc8112b14b0ba689a",
                   "unified.panel_hourly": "02ba63d09b9ca7130f9ce6d5d928f371.dir",
                   "model_files": "f8a39e1ce290cc3e77b432402144aa27.dir"},
      "git_sha": "eab08f9bf043ee2e5bcb87ecfe47f9e7d296ce2f",
      "wandb_run_id": "6wmyo776",
      "created_at": "2026-11-09T19:08:43+00:00",
      "promoted_at": null,
      "promoted_by": null,
      "promotion_reason": null,
      "rollback_reason": null,
      "previous_version": null,
      "metrics": {
        "1": {"mae": 5.766229121110321, "persistence_mae": 7.076504039618965, "mae_unit": "kWh",
              "median_nmae": 0.05070876702666283, "persistence_median_nmae": 0.06464877724647522},
        "24": {"mae": 11.87917485975286, "persistence_mae": 15.125744728261523, "mae_unit": "kWh",
               "median_nmae": 0.09750549495220184, "persistence_median_nmae": 0.12517040967941284}
      },
      "metrics_test_set": {"split": "test", "date_range": ["2017-07-01", "2018-01-01"],
                           "rows": {"1": 6158601, "24": 6135514}, "buildings": {"1": 1493, "24": 1492},
                           "description": "Phase 1 test split, eligible rows only (models.prediction.train.eligible); mae over all rows (kWh); median_nmae = median over buildings of MAE / the building's mean use"},
      "gates": {"status": "pass", "passed": 2, "total": 2, "failed": [], "reason": null},
      "dry_run": false,
      "notes": "Phase 1 model, trained on real data; the committed metrics and DVC outputs are this version's.",
      "nulls": {"promoted_at": "time of the first promotion is not recorded in the repo",
                "promoted_by": "not recorded in the repo",
                "promotion_reason": "not recorded; reports/phase1/tracking.json records the run linked at :production",
                "previous_version": "first version of the collection"}
    }
  ],
  "events": []
}
```

### Field rules

* Every record has every field. A field the history does not know is `null`, and `nulls[<field>]` says why
  (sub-fields as `nulls["trained_on.buildings"]`). Exceptions, null by nature until an event fills them:
  `promoted_at`, `promoted_by`, `promotion_reason`, `rollback_reason`, `previous_version`, `notes`.
* `model` = the W&B Registry collection (`gba-efficiency`, `gba-prediction`, `gba-anomaly`, `gba-performance`,
  `gba-prediction-<meter>`, `gba-anomaly-<meter>`); `component` = the key `/api/v1/models` uses for it.
* `label` is **our** name (v0, v1, v2, ...); `wandb_version` is what W&B calls the same version. W&B numbers versions
  itself, so the two can differ; show both. `(model, label)` is unique.
* `status` ∈ `production` (holds the `production` alias; at most one per collection) / `candidate` (registered, never
  promoted, or refused by the gates) / `archived` (was production, replaced by a promotion) / `rolled_back` (was
  production, demoted by a rollback).
* `aliases` = the Registry aliases as recorded. W&B also puts `latest` on the newest version of a collection by
  itself; it is listed where it was recorded (the `train_variant.py` v2 of gas and water).
* `trained_on` = `{dataset, scenario, date_range [start, end), buildings}`; `scenario` is a drift scenario name from
  docs/DRIFT.md or `null` for real data.
* `data_md5` = md5 (from `dvc.lock`, or of the new files) of each training input and of the model files, keyed by a
  dataset name (`unified.panel_hourly`, ..., `model_files`); `.dir` marks a DVC directory hash.
* `metrics` (Model 2 only) per horizon `"1"`, `"24"`: `mae` and `persistence_mae` in `mae_unit` (kWh; `null` when no
  series of the meter has a confirmed unit), `median_nmae` and `persistence_median_nmae`. For Models 1, 3 and 4
  `metrics` is `null` (their checks are in `gates`).
* `metrics_test_set` says which rows the metrics come from: `split`, `date_range`, rows and buildings per horizon.
  Two versions are comparable only when their `metrics_test_set` is the same.
* `gates` = `{status pass|fail|unavailable, passed, total, failed [gate ids], reason}`, same shape as
  `/api/v1/models`. For a per-meter collection a known exception counts as failed (that is why those were refused).
* `dry_run` = `true` when the W&B action behind the record was only simulated (until W&B write access exists).
* `production` (top level) maps each collection to the label of its production version, `null` when none.
* `events` = append-only, oldest first: `{at, action backfill|register|promote|rollback, model, by, reason, dry_run,
  ...}`; promote/rollback events also carry the versions moved from and to and the gate result. Filtered by `model`
  when one is asked for.

New fields will only be added, never removed or renamed; each addition will be listed in this section.

## 4. What the history holds today

From `scripts/backfill_versions.py` (nothing read from W&B: there is no W&B access on the machine that wrote it):

* 18 collections, 22 records: the four Phase 1 collections (v0, `production`), 14 per-meter collections (v0;
  `production` for prediction chilledwater, gas, steam, water and anomaly chilledwater, hotwater, steam, `candidate` for
  the seven that `promote.py` refused on a known exception) and the four unpromoted `train_variant.py` versions of
  `gba-prediction-gas` and `gba-prediction-water` (v1, v2, `candidate`).
* Since Phase 3 also `gba-prediction` v1 (`candidate`, section 7): 18 collections, 23 records; events: the backfill and the v1 `register`.
* `wandb_version` is `null` where the repo does not record it (gba-efficiency, gba-anomaly, gba-performance and the
  seven refused per-meter collections); it will be filled from a read-only W&B API call once W&B access works.

## 5. Serving and the `latest` alias

Serving resolves `production` (`serving/registry.py`; `GBA_MODEL_ALIAS` overrides it). W&B moves its automatic
`latest` alias to every newly linked version, so `GBA_MODEL_ALIAS=latest` would serve an unpromoted model (today the
gas and water v2 variants). Never set it to `latest`.

`/api/v1` request logs (`api/v1/request_log.py`) carry `model_version` = the W&B version served (`null` when local
files are served); match it to a record by `(model, wandb_version)`.

`/api/v1` request logs also carry `model_label`, our label of the version that answered (looked up in the history by
`(model, wandb_version)`; `v0` when local files are served, because local serving reads the Phase 1 files, which are v0
of every collection). It is left out when the version is not in the history.

## 6. Promote and roll back

```text
            register (candidate)            promote.py: gates pass               rollback.py
  new model ───────────────────► candidate ──────────────────────► production ─────────────────► rolled_back
                                     │        old production ─► archived           previous ─► production
                                     └── gates fail: refused (exit 2), nothing changes
```

**Promote** (gates exactly as in `configs/quality_gates.yaml`; unchanged):

```bash
python scripts/promote.py --model gba-prediction --version <W&B version> [--label v2] \
    --reason "why" --by NAME [--metrics-root FOLDER] [--dry-run]
```

1. The model's quality gates are evaluated (`check_gates`). Any failure: `refused: ...`, exit 2, nothing changes.
2. The version must be registered in the history (found by `--label`, else by its W&B version); otherwise exit 2.
3. The `production` alias is moved (`move_alias`; skipped with `--dry-run`).
4. The history is written: the target becomes `production` (`promoted_at`, `promoted_by`, `promotion_reason`, `gates`
   from step 1, `previous_version` = the label it replaces, `dry_run`), the old production record becomes
   `archived`, and a `promote` event is appended.

**Roll back** (one command):

```bash
python scripts/rollback.py --model gba-prediction --reason "why" [--by NAME] [--dry-run]
```

The target is the current production record's `previous_version`. Refused (exit 2, nothing changes) when the collection
has no production version, the production version has no previous version, or the previous version's W&B version is
unknown. Gates are not re-run: the target passed them when it was promoted (kept in its record), and a rollback must work
when the newer version's metrics are the problem. The history gets the current record `rolled_back` (with
`rollback_reason`), the previous record `production` again, and a `rollback` event.

**Events** (`events[]`, append-only): `promote` and `rollback` carry `at`, `model`, `label` and `wandb_version` (the
version that holds production afterwards), `from_label` and `from_wandb_version` (the one it replaced), `by`, `reason`,
`dry_run`, `wandb` (what the alias move did or would do: `from_version`, `to_version`) and `git_sha`; `promote` also
carries `gates`.

**Dry run.** `--dry-run` never moves a W&B alias. When W&B cannot be read at all (no API key), the reported move is
taken from the history and says so in `wandb`. A dry run never writes the committed history: it writes the demo copy
`reports/phase3/demo/model_versions_dryrun.json` (created from the committed file by the first dry run, then extended),
with `dry_run: true` on the records and the event, and prints which file it wrote. A real run writes
`reports/phase3/model_versions.json`; `GBA_VERSIONS_FILE` overrides both. Without `--dry-run`, a W&B failure stops the command
before the history is written.

## 7. Model 2 electricity v1 (candidate)

v1 = Model 2 electricity, t+1 h and t+24 h, with the all-meter "full" features of the per-meter ablation
(`train_meters.load_inputs(..., "full")` + `train_meters.build_design_x`: the other meters' lag and 24-h roll over
their 168-h mean, `has_*` flags, precipitation and its trace flag, wind sin/cos, metadata; 68 features at h1, 67 at
h24, against v0's 31 and 30), trained on all eligible electricity buildings (1,528) with v0's recipe unchanged
(`models.prediction.train`: `eligible`, `stratified_sample` 2,500 rows per building with seed 42+h, `fit_xgb` with
early stopping on 2017 H1 and the 0.999 target clip, same hyperparameters; train 2016, validation 2017 H1, test 2017 H2).

```bash
WANDB_MODE=disabled python scripts/train_m2_version.py train --label v1 --horizon 24   # then --horizon 1
python scripts/train_m2_version.py finalize --label v1 --notes "..."
```

| | t+24 h | t+1 h |
|---|---|---|
| fit time (this Mac, 10 CPUs) | 4,202 s | 10,101 s |
| peak RSS | 5.15 GB | 6.52 GB |
| best iteration | 93 | 327 |

Outputs: model `artifacts/models/phase3/prediction/v1/` (`xgb_h{1,24}.json`, `features_h{1,24}.json`; tracked with
`dvc add`, `v1.dvc`, not pushed), results `reports/phase3/versions/v1/m2_electricity_h{1,24}.json`, and a gate folder
`reports/phase3/versions/v1/` laid out like `reports/` (v1's `phase1/prediction/metrics.json` plus byte copies of the
other models' gate files) so `promote.py --metrics-root reports/phase3/versions/v1` evaluates v1. Phase 1 models,
outputs and reports are untouched (md5 of `artifacts/models/phase1/prediction` and of `reports/` outside `phase3`
equal before and after).

**Same test rows** (2017 H2, `eligible`; v0 re-scored from its saved model on the same design; it equals the stored
`predictions_h*.parquet` on every row, max difference 0.0 kWh at both horizons):

| horizon | rows / buildings | model | MAE kWh | median nMAE | mean nMAE |
|---|---|---|---|---|---|
| t+1 h | 6,158,601 / 1,493 | v1 | 5.805 | 0.05099 | 0.06362 |
| | | v0 | 5.766 | 0.05071 | 0.06328 |
| | | persistence | 7.077 | 0.06465 | 0.07659 |
| t+24 h | 6,135,514 / 1,492 | v1 | 11.892 | 0.09756 | 0.11844 |
| | | v0 | 11.879 | 0.09751 | 0.11853 |
| | | persistence | 15.126 | 0.12517 | 0.15144 |

v1 passes both Model 2 gates (2/2) but is not better than v0: slightly worse at t+1 h on all three measures, equal
within 0.1 % at t+24 h (mean nMAE marginally better). The all-meter features helped in the 500-building ablation; on all
buildings they do not.

**Status `candidate`, not production:** `/api/v1` builds the base electricity row (`m2.build_design`), so it cannot serve
v1 without API changes. `wandb_version` and `wandb_run_id` are null ("not logged yet: W&B access pending"); the
`register` event has `dry_run: false` because the registration is local and real, only W&B is pending.
