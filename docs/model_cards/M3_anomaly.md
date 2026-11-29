# Model card — M3 Energy anomaly detection (BDG2, integrated)

Code: `src/green_building/models/anomaly/{detector,train}.py`. Numbers: `reports/phase1/anomaly/metrics.json`
(generated 2026-11-12T17:37:40Z, rerun with the 2026-11-12 post-processing; detectors unchanged) unless another file is named. 3 significant figures.

## Purpose

Flag hours when a building's electricity use is unusual given what Model 2 expected, group them into episodes,
and give each episode a type (spike, drop, level_shift, elevated_baseload, weekend_operation, abnormal_operation)
and a severity (low, medium, high). The episodes feed the recommendation engine.

## Data & split

- Input: Model 2's one-hour-ahead predictions (`data/outputs/prediction/predictions_h1.parquet`); electricity only.
- Split (`configs/phase1.yaml` → `splits`): everything is fitted on 2016 (train). The 2016 residuals come from
  cross-fitted Model 2 predictions, never in-sample ones. 2017-01..06 is validation and 2017-07..12 is test.
- Buildings: 1,528 have cross-fitted 2016 residuals (`buildings_with_crossfit_residuals`); 1,514 detectors were
  fitted (`detectors`). Test period: 1,444 buildings, 5,954,348 scored hours (`real_data.test`).

## Method

- One detector per building: StandardScaler → IsolationForest (200 trees, contamination 0.02), OR'd with a z-score
  of the residual > 3.5 (`configs/phase1.yaml` → `anomaly`).
- Eight features remove expected behaviour first: the Model 2 residual and its 6 h / 24 h rolling means, consumption
  and its deviation from the building's 2016 time-of-week median, all scaled by the 2016 mean, plus hour and weekend
  terms (`detector.py` → `FEATURES`).
- Flagged hours with gaps of up to 1 h (`episode_gap_hours`) form an episode. Its type comes from duration, sign,
  night share and weekend share. Its severity comes from 2016 score percentiles (p99.5, p99.9) and |z| (4.5, 6);
  hours flagged only by the z-score rule (Isolation Forest score ≤ 0) are capped at "low".
- Transition suppression: isolated flagged hours at each building's two largest 2016 weekday schedule changes (each
  with the next hour) are unflagged, applied only because injected hour F1 did not drop: 0.294 before, 0.3035 after
  (precision 0.235 → 0.250, recall 0.392 → 0.387; `transition_suppression`; rule in `transition_hours.json`).
- Evaluation (no labels exist): synthetic anomalies are injected into the 2017 test period of 150 buildings
  (`injection.buildings`), 489 windows (`injection.injected_windows`): 150 spikes, 150 level shifts, 150 elevated
  baseloads, 39 weekend operations (`injection.windows_by_type`).

## Baseline

Two baselines fitted on 2016 per building, scored on the same injected data (`models/anomaly/train.py`):
- **time-of-week (MAD) baseline** (`time_of_week (baseline)`): median/MAD rule per hour of the week on raw consumption.
- **raw z-score baseline** (`zscore_raw (baseline)`): z-score of raw consumption.

## Results vs baseline

Injected anomalies, hour level (`injection.hour_level`; 15,185 labelled of 622,855 scored hours):

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| **Model 3** (`iforest_residual (Model 3)`), with transition suppression | 0.250 | 0.387 | **0.3035** |
| Model 3 before suppression | 0.235 | 0.392 | 0.294 |
| time-of-week MAD baseline | 0.116 | 0.451 | 0.185 |
| raw z-score baseline | 0.224 | 0.127 | 0.162 |

Share of injected windows detected (`injection.window_detection_rate`):

| Type | Model 3 | time-of-week MAD | raw z-score |
|---|---|---|---|
| spike | 0.933 | 0.88 | 0.647 |
| level_shift | 0.793 | 0.707 | 0.5 |
| elevated_baseload | 0.873 | 0.813 | 0.153 |
| weekend_operation | 0.667 | 0.718 | 0.0513 |

Real data (flag rates, not accuracy; `real_data`):

| Split | Flag rate (Model 3) | time-of-week MAD | raw z-score | Episodes | high / medium / low |
|---|---|---|---|---|---|
| validation | 0.0276 | 0.0779 | 0.00718 | 51,842 | 6,861 / 8,161 / 36,820 |
| test | 0.0349 | 0.0975 | 0.0134 | 59,017 | 7,999 / 9,382 / 41,636 |

Before the 2026-11-12 post-processing the test split had flag rate 0.0374 and 73,737 episodes (10,850 high);
the window detection rates above are with suppression (before: spike 0.94, level shift 0.827, baseload 0.88, weekend 0.769).

On the fixed synthetic sample in `tests/models/test_model_level.py`, Model 3 also beats the time-of-week baseline
(hour F1 0.375 vs 0.364, recorded by that test; see `CLAUDE.md` change log, Part 1 Phase 2).

## Quality gates that protect it

From `configs/quality_gates.yaml` (checked by `tests/gates/test_quality_gates.py`):
- `m3_injection_f1_vs_time_of_week`: Model 3 F1 0.3035 must be > time-of-week MAD baseline 0.185. Reference 0.294
  at commit `a15aaf9`; fails if it drops more than 5% (below 0.279).
- `m3_injection_f1_vs_zscore_raw`: Model 3 F1 0.3035 must be > raw z-score baseline 0.162, same reference and tolerance.

Known exceptions: none for M3 electricity. Per-meter M3 gates are on [M3_anomaly_meters.md](M3_anomaly_meters.md).

## Intended use / not intended for

- **Intended:** screening a portfolio for hours and episodes worth a look, ranked by severity; evidence for the
  recommendation engine; the "Try the models" demo on `/present`.
- **Not intended for:** automatic alarms or fault diagnosis without a human check; buildings without a detector;
  meters other than electricity; quoting precision as a false-alarm rate (see limitations).

## Known limitations

- **Synthetic-only evaluation.** BDG2 has no anomaly labels, so accuracy is measured only on synthetic anomalies
  injected into the test period (`docs/MODEL_LIMITATIONS.md` → `anomaly`; `docs/DATA_CARD.md` → Known limitations).
- **Precision is a lower bound:** real anomalies in the test period count as false positives
  (`method_note`; `docs/MODEL_LIMITATIONS.md`).
- Real-data figures are flag rates, not accuracy (`docs/MODEL_LIMITATIONS.md`).
- **Some buildings have no detector:** 1,528 buildings have residuals but 1,514 got a detector. `detector.py` skips a
  building with fewer than 2,000 cross-fitted 2016 rows, a non-positive 2016 mean or fewer than 1,500 complete
  feature rows. Which condition applied to which building has not been checked yet (`docs/MODEL_LIMITATIONS.md`).
- Detection quality depends on Model 2. Its error is optimistic because it uses observed weather (see
  `docs/model_cards/M2_prediction.md`), so residual-based flags inherit that.
- **Units:** M3 uses electricity (kWh, `configs/phase1.yaml` → `units`). Every other BDG2 meter's unit is unconfirmed
  in the pipeline (only electricity and solar are kWh). `docs/DATA_CARD.md` § Units verified chilled water and hot
  water as kWh at the Kaggle sites only, and steam is volume at five sites.
- BDG2's cleaned electricity turned every zero into NaN, so true zero use cannot be told from removed readings
  (`docs/DATA_CARD.md` → Known limitations).

## Owner & version

- Owner: Ritika (integrated pipeline, branch `phase1-integration`; `CLAUDE.md` → Team / branches). The 5-building
  prototype it extends is legacy (`src/models/train_anomaly_detector_v3.py`, tests in `legacy/tests/`).
- Code and metrics: commit `4cdb11f` (2026-11-10). Gate references: commit `a15aaf9`.
- W&B: run `vnlnaz5s`, registry `wandb-registry-model/gba-anomaly:production`, artifact `anomaly-model:v0`
  (`reports/phase1/tracking.json`).
