# Model versioning (Phase 3, Person B)

Status: complete except the real W&B run (Phase 6 of the versioning plan, branch `phase3-versioning`). The history,
its backfill, `GET /api/v1/versions`, promotion with history, the one-command rollback, Model 2 electricity v1 and v2
(candidates, sections 7 and 8), the retrain gate (rule C), opt-in history-driven serving, the promote-serve-rollback
demo (section 9, dry run) and the W&B logging script exist. Production is v0 for `gba-prediction`.

**Real W&B run pending:** Saakshi's W&B sign-up is blocked on W&B's side; to be run by Ritika with her own login
(section 9, "Real run"). Dry-run evidence: section 9. Until then v1 and v2 have `wandb_version: null` ("not logged
yet: W&B access pending").

**Dashboard:** `GET /api/v1/versions` serves every field of every record for every model (contract in section 3); the
UI is Person C's.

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
| `scripts/log_version_to_wandb.py` | A version's `wandb_version` and `wandb_run_id` after logging it to W&B, a `log` event. |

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
* `events` = append-only, oldest first: `{at, action backfill|register|promote|rollback|log, model, by, reason, dry_run,
  ...}`; promote/rollback events also carry the versions moved from and to and the gate result. Filtered by `model`
  when one is asked for.

New fields will only be added, never removed or renamed; each addition will be listed in this section.

Additions: `log` events (`scripts/log_version_to_wandb.py`: `label`, `wandb_version`, `wandb_run_id`, `registry`,
`by`, `dry_run` false, `git_sha`). `promote` events of a version trained on a drift scenario carry `retrain_gates` = `{status, failed, gates:
[{id, rule, description, metric, max_worse, checks: [{horizon, group, rows, mae, persistence, v0, limit,
worse_than_reference, passed}], passed}]}` (section 9).

## 4. What the history holds today

From `scripts/backfill_versions.py` (nothing read from W&B: there is no W&B access on the machine that wrote it):

* 18 collections, 22 records: the four Phase 1 collections (v0, `production`), 14 per-meter collections (v0;
  `production` for prediction chilledwater, gas, steam, water and anomaly chilledwater, hotwater, steam, `candidate` for
  the seven that `promote.py` refused on a known exception) and the four unpromoted `train_variant.py` versions of
  `gba-prediction-gas` and `gba-prediction-water` (v1, v2, `candidate`).
* Since Phase 3/4 also `gba-prediction` v1 and v2 (`candidate`, sections 7, 8): 18 collections, 24 records; events: the
  backfill and the `register` of v1 and v2.
* `wandb_version` is `null` where the repo does not record it (gba-anomaly, gba-performance and the seven refused
  per-meter collections); it will be filled from a read-only W&B API call once W&B access works.
* Since 2026-11-27 (real W&B run, section 9): gba-prediction v1, v2 logged (W&B v1, v2), v2 demo-promoted and rolled
  back, production v0. gba-efficiency v1 (section 11) registered, logged (W&B v1) and promoted normally; v0 `archived`
  (W&B v0, read from the Registry). 18 collections, 25 records.

## 5. Serving and the `latest` alias

Serving resolves `production` (`serving/registry.py`). `GBA_MODEL_ALIAS` set to any other alias is refused with `AliasNotAllowedError` (logged as an error, nothing served, no fallback) unless `GBA_ALLOW_NON_PRODUCTION_ALIAS=1` is also set. W&B moves its automatic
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
3. **Champion vs challenger** (owner rule, 2026-11-27): the new version (challenger) must not be worse than the current
   production version (champion) on any of its gate metrics, compared **on the same rows**. Worse on any one: `refused`,
   exit 2, nothing changes; `--force-demo` promotes anyway and records it as a demo promotion (below).
4. Versions trained on a drift scenario: retrain gate rule C (section 9).
5. The `production` alias is moved (`move_alias`; skipped with `--dry-run`).
6. The history is written: the target becomes `production` (`promoted_at`, `promoted_by`, `promotion_reason`, `gates`
   from step 1, `previous_version` = the label it replaces, `dry_run`), the old production record becomes
   `archived`, and a `promote` event is appended with `promotion_type` (`normal` | `demo`) and `champion_challenger`.

**Champion vs challenger in detail** (`scripts/promote.py` `champion_challenger()`):

* Same rows, in this order: (1) the challenger's version folder (`--metrics-root`) holds both versions on identical rows
  (`m2_electricity_h<h>.json` `splits.test.comparison_same_rows`, written by `scripts/train_m2_version.py`); (2) both
  records name the same test set (`metrics_test_set`), so the gate value of the challenger's metrics folder is compared
  with the champion's (`reports/` for v0, `reports/phase3/versions/vN` otherwise). Neither: the versions cannot be
  compared, refused (`--force-demo`: demo promotion with `champion_challenger.status: "not_comparable"`). A gate's own
  metric is never compared across different test sets: v2's gate MAE is measured on the drifted weeks, v0's on the
  Phase 1 test split.
* "Not worse" is exact: lower-is-better gates need challenger ≤ champion, higher-is-better ≥. No tolerance.
* Skipped when there is no production version or the target already is it.
* Result in the event: `champion_challenger` = `{status: pass|fail|not_comparable|skipped, champion, challenger, rule,
  checks: [{gate, metric, rows, challenger, champion, direction, worse}], failed}`; `promotion_type: "demo"` when
  `--force-demo` was needed, else `"normal"`.
* Today (committed metrics): v1 is worse than v0 on both horizons (test MAE 5.8046 vs 5.7662 kWh at t+1 h, 11.8916 vs
  11.8792 at t+24 h, same 6,158,601 / 6,135,514 rows); v2 is worse at t+1 h (5.5125 vs 5.4722 on the 2,085,369 drifted
  rows) and not worse at t+24 h (10.7617 vs 10.7657). So neither can be promoted normally; the v2 promotion of the
  section 9 demo is a `--force-demo` demo promotion.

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

## 8. Model 2 electricity v2 (candidate, synthetic drift)

**Why v2 exists.** Manual demo experiment. Person A's drift monitor raised level alerts for `new_equipment` (78 of 159
electricity buildings in week 0) but no `retrain_candidate`: Model 2 rescales every input by the building's last
168 h, so its error is +11 % in the first drifted week and then back to normal (docs/DRIFT.md §5, §8). v2 tests whether
retraining on the drifted data would have helped anyway. Drift code and thresholds are unchanged.

**The scenario** (`data/monitoring/scenarios/new_equipment/manifest.json`, `scripts/induce_drift.py`): from
2017-09-04 to the end of 2017 (17 Monday weeks), every consumption meter of 164 of 1,636 buildings is multiplied by
1.3; 159 of them have electricity (153 change; the other 6 read 0 or nothing in the period). Solar and the weather are
unchanged. Applied here by `train_m2_version.apply_scenario`: the 2017 H2 block of every meter is replaced by the
scenario's copy (docs/DRIFT.md §8), checked: every changed cell is ×1.3, from 2017-09-04, only affected buildings.

**v2 = v0 except the training rows.** v0's 31 / 30 base features, `stratified_sample` (2,500 per building, seed
42+h), `fit_xgb` with the same hyperparameters, early stopping on real 2017 H1. Training rows: 2016 + the first 8
drifted weeks (2017-09-04 .. 2017-10-29). Held out: the last 9 drifted weeks (2017-10-30 .. 2017-12-31), never used for
training or early stopping. A row's inputs are at least `h` hours older than its target, so no target after the cutoff
is seen in training.

```bash
WANDB_MODE=disabled python scripts/train_m2_version.py train --label v2 --horizon 24 --scenario new_equipment --cutoff 2017-10-30
WANDB_MODE=disabled python scripts/train_m2_version.py train --label v2 --horizon 1  --scenario new_equipment --cutoff 2017-10-30
python scripts/train_m2_version.py finalize --label v2 --notes "manual demo experiment; ..."
```

| | t+24 h | t+1 h |
|---|---|---|
| run time (this Mac) / peak RSS | 95 s / 5.61 GB | 142 s / 6.31 GB |
| best iteration (v0) | 88 (92) | 260 (424) |
| training rows / of them in the drift-period weeks (all buildings) | 3,851,235 / 557,634 | 3,852,836 / 556,917 |
| training buildings (v0) | 1,565 (1,528) | 1,565 (1,528) |

37 more training buildings than v0: they have eligible rows in the drift-period weeks but none in 2016.

**Same held-out rows** (drifted copy, 2017-10-30 .. 2017-12-31, `eligible`). v0 recomputed on the drifted copy equals
what is stored on every row: the Phase 1 predictions for unchanged series (h1 1,874,546 rows, h24 1,867,378; max
difference 0.0 kWh) and the scenario's re-run forecasts for the drifted series (h1 210,823 rows; max 0.0; the
scenario stores no t+24 h re-run).

| horizon | group (rows, buildings) | model | MAE kWh | median nMAE | mean nMAE |
|---|---|---|---|---|---|
| t+1 h | drifted (210,823, 147) | v2 | 6.803 | 0.04553 | 0.06331 |
| | | v1 | 6.799 | 0.04655 | 0.06324 |
| | | v0 | 6.758 | 0.04695 | 0.06291 |
| | | persistence | 8.237 | 0.05909 | 0.07072 |
| | other (1,874,546, 1,301) | v2 | 5.367 | 0.05003 | 1.718 |
| | | v1 | 5.352 | 0.04972 | 1.753 |
| | | v0 | 5.328 | 0.04932 | 2.047 |
| | | persistence | 6.619 | 0.06169 | 0.07266 |
| | all (2,085,369, 1,448) | v2 / v1 / v0 / persistence | 5.513 / 5.498 / 5.472 / 6.783 | 0.04993 / 0.04957 / 0.04911 / 0.06163 | 1.550 / 1.581 / 1.846 / 0.0725 |
| t+24 h | drifted (210,112, 146) | v2 | 13.430 | 0.09276 | 0.10634 |
| | | v1 | 13.441 | 0.09245 | 0.10636 |
| | | v0 | 13.425 | 0.09255 | 0.10638 |
| | | persistence | 16.559 | 0.11547 | 0.12965 |
| | other (1,867,378, 1,301) | v2 | 10.461 | 0.09731 | 22.49 |
| | | v1 | 10.489 | 0.09768 | 23.52 |
| | | v0 | 10.466 | 0.09703 | 24.45 |
| | | persistence | 13.489 | 0.12182 | 0.14579 |
| | all (2,077,490, 1,447) | v2 / v1 / v0 / persistence | 10.762 / 10.788 / 10.766 / 13.799 | 0.09703 / 0.09702 / 0.09682 / 0.12166 | 20.23 / 21.16 / 21.99 / 0.1442 |

Mean nMAE of the "other" group is dominated by 53 Lamb buildings whose real electricity reads at most 0.0046 kWh per hour
in the held-out weeks (mean < 0.01): any model error divided by that mean is huge, while persistence repeats the near-zero
value. Use MAE and median nMAE to compare the models there.

**Result: v2 gains nothing measurable.** On the drifted buildings it is 0.7 % worse than v0 in MAE at t+1 h (median
nMAE 3 % better) and equal within 0.1 % at t+24 h; on all other buildings it is 0.7 % worse (t+1 h) and 0.0 % (t+24 h).
This matches docs/DRIFT.md: by the held-out weeks (8+ weeks after the step) v0's 168-h rescaling has already absorbed
the +30 %. Every model beats persistence on every group.

**Gates** (`configs/quality_gates.yaml`, unchanged) on `--metrics-root reports/phase3/versions/v2`, where v2's
`splits.test` is the held-out drifted rows (the real 2017 H2 test split overlaps v2's training weeks): 2/2 PASS. h1 5.512
< persistence 6.783, h24 10.76 < 13.80; the regression reference (v0 5.766 / 11.88) was measured on the Phase 1 test
split, not on these rows.

**Serving.** v2 has v0's format and feature names, so `/api/v1` serves it unchanged. Checked with the parity fixture
(Bear_assembly_Angel, 3 hours × 2 horizons) and serving pointed at the v2 folder: HTTP 200, the same 31/30-feature row as
v0, a different prediction (e.g. t+1 h 2017-07-01 13:00: v0 490.69, v2 494.04 kWh); with v0 the API returns the stored
value exactly.

Outputs: `artifacts/models/phase3/prediction/v2/` (`dvc add`, `v2.dvc`, not pushed), `reports/phase3/versions/v2/`.
History: `candidate`, `trained_on.scenario = new_equipment`, `metrics_test_set.split = "held-out drifted weeks"`,
`wandb_version` null ("not logged yet: W&B access pending"), `register` event `dry_run: false`. Phase 1, v1 and scenario
files: md5 identical before and after.

## 9. Retrain gate (rule C) and the promote-serve-rollback demo

**Retrain gate.** `configs/retrain_gates.yaml` (evaluated by `src/green_building/retrain_gates.py`), owner decision
2026-11-27: per horizon, on the same held-out drifted rows, separately for the scenario's drifted buildings and all other
buildings, the version must beat persistence AND its MAE may be at most 1 % worse than v0's. `promote.py` applies it
only when the version's record has `trained_on.scenario` set, after the unchanged 33 quality gates, and needs
`--metrics-root` (the version folder, which holds `m2_electricity_h{1,24}.json`); any failed or unreadable check refuses
with exit 2 and nothing is written. Rule, numbers and result go into the `promote` event (`retrain_gates`). It is a
separate file because it reads per-version files that do not exist under `reports/`, so `run_quality_checks.py` and the
quality-gate tests never load it. v2: 4/4 PASS (h1 drifted +0.67 %, other +0.74 %; h24 drifted +0.04 %, other −0.05 %
vs v0; persistence beaten everywhere).

**History-driven serving (opt-in).** `GBA_MODEL_SOURCE=history` makes `serving/registry.py` read `gba-prediction`
(electricity Model 2 only) from the folder of the history's production label (`GBA_VERSIONS_FILE`): v0 →
`artifacts/models/phase1/prediction`, vN → `artifacts/models/phase3/prediction/vN`. No production label, a label that is
not vN, or a missing folder raise `HistorySourceError` (never a silent fallback to v0). The source is resolved once per
process, so restart the API after a promotion or rollback. `/api/v1/models` reports these files as `source: "history"`
(since 2026-11-27; it said `local` before); the request log's `model_label` is the history's production label. Unset or any other value: serving is unchanged. This is
for the dry-run demo; a real run serves from the W&B `production` alias as before.

`promote.py --label vN` may leave out `--version` (the record's W&B version is used); a real promotion of a version
without a W&B version is refused (exit 2) before W&B is touched.

### Demo script, dry run (no W&B; the committed history is never written)

```bash
export WANDB_MODE=disabled GBA_VERSIONS_FILE=reports/phase3/demo/model_versions_dryrun.json   # git-ignored
mkdir -p reports/phase3/demo && cp reports/phase3/model_versions.json "$GBA_VERSIONS_FILE"   # fresh demo copy
# 1. promote v2: the M2 quality gates + retrain gate rule C
python scripts/promote.py --model gba-prediction --label v2 --metrics-root reports/phase3/versions/v2 --dry-run --force-demo \
    --reason "demo: v2 retrained on the new_equipment drift; quality gates and retrain gate rule C pass on the held-out drifted weeks" --by Saakshi
# 2. serve: v2 is production in the demo copy
GBA_MODEL_SOURCE=history python -m uvicorn src.green_building.api.app:app --port 8000 &
curl -s "http://127.0.0.1:8000/api/v1/versions?model=gba-prediction"                      # production: v2
curl -s -X POST -H 'Content-Type: application/json' --data @predict_body.json http://127.0.0.1:8000/api/v1/predict/energy
kill %1                                                                                    # log line: "model_label":"v2"
# 3. roll back with one command
python scripts/rollback.py --model gba-prediction --dry-run --by Saakshi \
    --reason "v2 trained on synthetic new_equipment drift and gains nothing over v0 on held-out drifted weeks; production must be a real-data model"
# 4. serve again: v0
GBA_MODEL_SOURCE=history python -m uvicorn src.green_building.api.app:app --port 8000 &
curl -s "http://127.0.0.1:8000/api/v1/versions?model=gba-prediction"                      # production: v0
curl -s -X POST ... /api/v1/predict/energy                                                 # v0's stored value, "model_label":"v0"
kill %1
# 5. the audit trail
python -c "import json; print(json.dumps(json.load(open('$GBA_VERSIONS_FILE'))['events'][-2:], indent=1))"
```

`predict_body.json`: one `/api/v1/predict/energy` request (Bear_assembly_Angel, t+1 h for 2017-07-01 13:00, 401 hourly
readings + 48 weather hours from `tests/fixtures/v1_parity`).

Result of the run on 2026-11-27 (this Mac):

| Step | `production` | t+1 h prediction, Bear_assembly_Angel 2017-07-01 13:00 | `model_label` |
|---|---|---|---|
| after promote | v2 (v0 `archived`) | 494.0355 kWh | v2 |
| after rollback | v0 (v2 `rolled_back`, with the reason) | 490.6877 kWh = v0's stored prediction | v0 |

The demo copy holds a `promote` event (by Saakshi, reason, `gates` 2/2 pass, `retrain_gates` rule C 4/4 pass,
`from_label` v0, `dry_run` true) and then a `rollback` event (by Saakshi, the rollback reason, `from_label` v2, `label`
v0); v2's record has `previous_version` v0. The committed `reports/phase3/model_versions.json` was byte-identical before
and after (md5 `f3a6ab9e7a1dafcf08bec46af4b6a7d8`).

`predict_body.json` is written by `python scripts/versioning_demo_request.py predict_body.json`.

### Known limitations

* In history mode `GET /api/v1/models` (and the `model.gates` of a prediction response) still shows the gate status of
  the committed metrics (`reports/`, i.e. v0's), not of the version being served. The served version's gates are in its
  history record and in the `promote` event. Not changed.
* History mode is resolved once per API process: restart the API after a promotion or rollback.
* `/api/v1/models` reports history-mode files as `source: "history"` with `version` = the record's W&B version (`null`
  for v2 until it is logged); the label is in the request log (`model_label`) and in `/api/v1/versions`.
* On Vercel `GBA_MODEL_SOURCE` is not set. Instead the build (`deployment/vercel/fetch_data.py`) looks up the production
  gba-prediction label of the deployed commit's history: when it is a DVC-tracked vN (`artifacts/models/phase3/prediction/vN.dvc`),
  that folder goes into the runtime manifest (`served_versions`) and the API serves it from the history
  (`registry.deployed_version`). v0, or a git-tracked version such as v3/v4, serves v0 as before.

### Full retrain from the deployed site (GitHub Actions)

A Vercel function cannot train (minutes of work, gigabytes of data, no W&B client), so on Vercel `POST
/api/v1/live/full-retrain` creates the tag `full-retrain/<m2|m3>/<real|dry>/<job id>/<branch>` (GitHub API, Vercel env
`GBA_GITHUB_TOKEN`: fine-grained, this repository, Contents read/write + Actions read). The tag starts
`.github/workflows/full-retrain.yml`, which pulls the data from DagsHub, runs the same `scripts/full_retrain.py` /
`full_retrain_m3.py` (W&B, gates, champion vs challenger, promotion), stores a new Model 2 folder on DagsHub with `dvc
add`/`dvc push`, commits the version record to the branch under the account that pressed the button (Vercel redeploys
and then serves the new production version), and deletes the tag. The site polls `GET /api/v1/live/full-retrain/<job id>`,
which reads the run's steps and its `full-retrain-result` artifact. Repository secrets: `WANDB_API_KEY`,
`DAGSHUB_USER`, `DAGSHUB_TOKEN`. One run at a time (409 otherwise). Code: `src/green_building/live/remote_retrain.py`.

### Real run (with W&B; to be run by Ritika with her own login)

Not run yet: no W&B access on Saakshi's machine. Windows PowerShell from the repo root on `phase3-versioning` (or after
the PR is merged); on macOS/Linux use `.venv/bin/...` and `export`/`unset`. **Never put an API key in a file, a
command line or an environment file in the repo**; `wandb login` prompts for it and stores it in your own `~/_netrc`.

```powershell
# 1. your own W&B login (prompts for the key; it is not echoed or written into the repo)
.venv\Scripts\wandb.exe login
Remove-Item Env:WANDB_MODE, Env:GBA_VERSIONS_FILE, Env:GBA_MODEL_SOURCE -ErrorAction SilentlyContinue
# 2. the v1 and v2 model folders from DagsHub (after Saakshi's dvc push of exactly these two)
.venv\Scripts\dvc.exe pull artifacts/models/phase3/prediction/v1.dvc artifacts/models/phase3/prediction/v2.dvc
# 3. log both versions (one W&B run each, linked into gba-prediction WITHOUT an alias)
.venv\Scripts\python.exe scripts\log_version_to_wandb.py --model gba-prediction --label v1 --by Ritika
.venv\Scripts\python.exe scripts\log_version_to_wandb.py --model gba-prediction --label v2 --by Ritika
# 4. promote v2 (quality gates + retrain gate rule C, then the Registry alias moves)
.venv\Scripts\python.exe scripts\promote.py --model gba-prediction --label v2 --metrics-root reports/phase3/versions/v2 --force-demo `
    --reason "demo: v2 retrained on the new_equipment drift; quality gates and retrain gate rule C pass" --by Ritika
# 5. check the API (new process: it resolves gba-prediction:production from W&B)
.venv\Scripts\python.exe scripts\versioning_demo_request.py predict_body.json
.venv\Scripts\python.exe -m uvicorn src.green_building.api.app:app --port 8000      # second terminal
curl.exe -s http://127.0.0.1:8000/api/v1/models
curl.exe -s -X POST -H "Content-Type: application/json" --data "@predict_body.json" http://127.0.0.1:8000/api/v1/predict/energy
# stop the API (Ctrl+C)
# 6. roll back with one command
.venv\Scripts\python.exe scripts\rollback.py --model gba-prediction --by Ritika `
    --reason "v2 trained on synthetic new_equipment drift and gains nothing over v0 on held-out drifted weeks; production must be a real-data model"
# 7. check the API again (restart it), then: production must be v0
curl.exe -s "http://127.0.0.1:8000/api/v1/versions?model=gba-prediction"
# 8. commit reports/phase3/model_versions.json (it now holds the log, promote and rollback events)
```

What each step should print (W&B numbers the versions itself, so `vA` / `vB` are whatever it assigns; they are not
known in advance):

| Step | Expected output |
|---|---|
| 3 | JSON status with `"status": "logged"`, a `run_id` and `"registry": "wandb-registry-model/gba-prediction"`, then `history: gba-prediction v1 -> W&B vA (run …)` (v2: `vB`). Exit 0. A second run for the same label is refused (exit 2). Exit 1 means the run was logged but its version was not read back: fill `wandb_version` from the W&B UI |
| 4 | The M2 gate table (2 PASS, as in the dry run), the champion-vs-challenger table (h1 WORSE 5.5125 vs 5.4722, h24 not worse) and `DEMO promotion (--force-demo)`, the rule C table (4 PASS: +0.67 %, +0.74 %, +0.04 %, −0.05 % vs v0), `{"from_version": "v0", "to_version": "vB", "dry_run": false}`, `history: gba-prediction v2 -> production (dry_run=False) in reports/phase3/model_versions.json` |
| 5 | `/api/v1/models`: `prediction` with `"source": "registry"`, `"version": "vB"`; prediction `494.0355` kWh; request log line with `"model_version":"vB","model_label":"v2"` |
| 6 | `{"from_version": "vB", "to_version": "v0", "dry_run": false}`, `history: gba-prediction v2 -> rolled_back, v0 -> production (dry_run=False)` |
| 7 | `"production": {"gba-prediction": "v0"}`; a prediction returns `490.6877` kWh with `"model_version":"v0","model_label":"v0"` |

**Production must end on v0.** v2 is trained on synthetic drift; it is promoted only to demonstrate the gates, serving
and rollback. If anything fails between steps 4 and 6, run step 6 at once (rollback needs no gates).
`GBA_MODEL_ALIAS` must never be set to `latest` (W&B puts `latest` on v2 after step 3; section 5).

## 11. Model 1 (gba-efficiency) v1: dead or zero meters no longer ranked as efficient

Model 1 has no training script; a version is the committed state of the `efficiency` DVC stage. v1 is the state after
the 2026-11-27 rule (a building-meter dead in every 2016 week or with intensity 0 gets band `check_data` and leaves the
peer groups). v0 is the Phase 1 model in the Registry (`gba-efficiency:v0`, run krintimk, logged 2026-11-10; its
`peer_distributions.parquet` has the md5 of the model files in `dvc.lock` at commit `90823a3`, the last one before
the change).

```bash
python scripts/register_m1_version.py --label v1 --by Ritika     --reason "dead or zero meters no longer ranked as efficient; excluded from peer groups"
python scripts/log_version_to_wandb.py --model gba-efficiency --label v1 --by Ritika
python scripts/promote.py --model gba-efficiency --label v1 --metrics-root reports/phase3/versions/gba-efficiency/v1     --by Ritika --reason "dead or zero meters no longer ranked as efficient; excluded from peer groups"
```

* `register_m1_version.py` writes `reports/phase3/versions/gba-efficiency/<label>/` (byte copies of the gate files
  laid out like `reports/`, plus `series.json`) and, once, the same folder for v0 from commit `90823a3` (metrics from
  Git, `efficiency.parquet` from the DVC cache). `series.json` lists the electricity building-meters with a peer
  percentile: the rows of the three promotion gates. `metrics_test_set.series_sha256` (sha256 of the sorted ids) is
  part of the same-rows key in `promote.py`, so a version that ranks other buildings is not comparable.
* `log_version_to_wandb.py` checks that `artifacts/models/phase1/efficiency` has the md5 recorded for the version
  (`dvc pull efficiency` otherwise).
* Result of the real run (2026-11-27): gates 3/3 PASS; champion v0 vs challenger v1 on the same 1,371 electricity
  series: stability Spearman 0.9582 / 0.9582, band agreement 0.8865 / 0.8865, ENERGY STAR peer Spearman 0.5141 /
  0.5141, all "not worse". The rule changed non-electricity meters only, and the promotion gates are
  electricity-only, so the values are identical. W&B v1 (run btsuzfyq) promoted normally (`promotion_type: normal`);
  v0 archived. The non-electricity effect is in the per-meter M1 gates and in `reports/phase1/efficiency/metrics.json`.
* `backfill_versions.py` builds gba-efficiency v0 from commit `90823a3` (`V0_COMMIT`) and keeps the lifecycle fields
  (status, aliases, promotion and rollback fields) that `promote.py` / `rollback.py` set on a backfilled record.

## 10. Done when

| Criterion | Evidence |
|---|---|
| One version history, written only by scripts, validated against a contract | `reports/phase3/model_versions.json`, `src/green_building/versioning.py`; `tests/unit/test_versions.py`; commit `557e1d4` |
| Every existing version backfilled, nothing invented (unknowns null with a reason) | `scripts/backfill_versions.py --check` ("history up to date"); section 4; commit `557e1d4` |
| `GET /api/v1/versions` for the dashboard, every field for every model, no paths/secrets | `api/v1/routes.py`, `api/v1/schemas.py`, section 3; `tests/unit/test_versions.py`; commit `557e1d4` (UI: Person C) |
| Promotion only through the quality gates, recorded with who/why/gates | `scripts/promote.py`; `tests/unit/test_promote.py`, `test_promote_rollback.py`; commit `86bb156` |
| Rollback with one command | `scripts/rollback.py`; `tests/unit/test_promote_rollback.py`; commit `86bb156` |
| Request log names the version that answered | `api/v1/request_log.py` `model_label`; `tests/unit/test_promote_rollback.py`; commit `86bb156`; demo §9 |
| Dry runs never write the committed history | `versioning.read_file/write_file`, demo copy git-ignored; `test_committed_history_is_never_written_by_these_tests`; md5 `f3a6ab9e…` before/after the demo |
| v1: new features, same recipe, compared on the same rows, gated, registered | section 7, `reports/phase3/versions/v1/`, `v1.dvc`; `tests/unit/test_train_m2_version.py`; commit `c8ebcdf` |
| v2: retrained on drift, held-out drifted weeks, per-group comparison, registered | section 8, `reports/phase3/versions/v2/`, `v2.dvc`; same test file; commit `2fe95f7` |
| Retrain gate for drift-trained versions (rule C) | `configs/retrain_gates.yaml`, `retrain_gates.py`; `tests/unit/test_retrain_gates.py`; commit `1628e69` |
| Promote → serve → rollback demonstrated | section 9 dry-run table; opt-in `GBA_MODEL_SOURCE=history` (`serving/registry.py`); `tests/unit/test_registry_history.py`; commit `1628e69` |
| Versions logged to W&B and the history filled from W&B | `scripts/log_version_to_wandb.py`; `tests/unit/test_log_version_to_wandb.py` (W&B stubbed); Phase 6 commit. **Real run pending** (Ritika) |
| Phase 1 models, outputs and reports untouched | md5 checks in sections 7, 8 (`artifacts/models/phase1/prediction`, `reports/` outside `phase3`, `data/outputs/prediction`, scenarios) |
| Tests and CI need no W&B or network | every new test stubs W&B; `run_quality_checks.py -- -m "not data"` ALL CHECKS PASSED (Phase 6) |
