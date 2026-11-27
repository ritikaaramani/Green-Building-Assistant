# Model card — M2 Energy consumption prediction (BDG2, integrated)

Code: `src/green_building/models/prediction/train.py`. Numbers: `reports/phase1/prediction/metrics.json`
(generated 2026-11-09T17:53:25Z) unless another file is named. 3 significant figures.

## Purpose

Forecast each building's hourly electricity use one hour ahead (h1) and one day ahead (h24). The h1 residuals feed
Model 3 (anomalies); the h24 forecasts feed the recommendation engine's demand comparisons.

## Data & split

- 1,578 BDG2 buildings with electricity (`buildings_with_electricity`), hourly, kWh (`configs/phase1.yaml` → `units`).
- Split (`configs/phase1.yaml` → `splits`): train 2016, validation 2017-01..06 (early stopping only),
  test 2017-07..12 (scored once).
- Training sample: a stratified sample of up to 2,500 eligible 2016 rows per building (`rows_per_building`):
  h1 3,799,355 rows from 1,528 buildings, h24 3,797,829 rows from 1,528 buildings
  (`horizons.<h>.train_sample_rows`, `train_buildings`).
- Test: h1 6,158,601 rows in 1,493 buildings; h24 6,135,514 rows in 1,492 buildings (`splits.test`).

## Method

- XGBoost regressor on the ratio of the target to the building's past-week mean (`configs/phase1.yaml` →
  `prediction.xgb`: 600 trees max, depth 8, learning rate 0.05, early stopping 30 rounds on validation). Best
  iteration: h1 424, h24 92 (`best_iteration`).
- Features (31 for h1, 30 for h24, `feature_names`): lags and rolling statistics that end at t−h, calendar terms,
  site weather at the target hour and static building metadata. Top feature by gain share: h1 `lag_1h` 0.689,
  h24 `lag_24h` 0.318 (`top_features`).
- The training target is clipped at its 2016 99.9th percentile (h1 ratio 4.1, h24 4.76; `target_clip_ratio`).
- For Model 3, 2016 is predicted by two cross-fitted models (each trained on the other half-year), never in-sample
  (`crossfit_H1`, `crossfit_H2`).

## Baseline

Scored on exactly the same eligible rows (`splits.<split>.<baseline>`):
- **persistence**: the value h hours earlier (the main baseline, used by the quality gate);
- **seasonal naive**: the value 168 hours (one week) earlier;
- **dummy**: the 2016 training mean.

## Results vs baseline

Test split (2017-07..12), `horizons.<h>.splits.test`:

| Horizon | Model | MAE | RMSE | R² |
|---|---|---|---|---|
| h1 | **XGBoost** | **5.77** | 19.9 | 0.994 |
| h1 | persistence | 7.08 | 40.7 | 0.976 |
| h1 | seasonal naive | 17.2 | 121 | 0.788 |
| h1 | dummy | 145 | 263 | −4.11e-05 |
| h24 | **XGBoost** | **11.9** | 54.2 | 0.958 |
| h24 | persistence | 15.1 | 71.9 | 0.926 |
| h24 | seasonal naive | 17.3 | 124 | 0.779 |
| h24 | dummy | 145 | 264 | −4.29e-05 |

Per building on test (`splits.test.per_building`): XGBoost beats persistence MAE in 0.838 (h1) and 0.881 (h24) of
buildings; median CV(RMSE) XGBoost 0.0797 vs persistence 0.11 (h1), 0.154 vs 0.21 (h24).
Validation MAE: h1 5.52 vs persistence 6.82; h24 11.3 vs 14.3 (`splits.validation`).

On the fixed synthetic sample in `tests/models/test_model_level.py`, test MAE is below persistence for both horizons
(h1 1.22 vs 3.44, h24 1.23 vs 5.39; `CLAUDE.md` change log, Part 1 Phase 2). That test also proves no test hour
was used in fitting.

## Quality gates that protect it

From `configs/quality_gates.yaml`:
- `m2_h1_test_mae_vs_persistence`: h1 test MAE 5.77 must be < persistence 7.08. Reference 5.77 at commit `a15aaf9`;
  fails above 6.05 (5% tolerance).
- `m2_h24_test_mae_vs_persistence`: h24 test MAE 11.9 must be < persistence 15.1. Reference 11.9; fails above 12.5.

Known exceptions: none for M2.

## Intended use / not intended for

- **Intended:** hour- and day-ahead electricity expectations for BDG2 buildings, as the "expected" side of Model 3's
  residuals and the recommendation engine's demand comparisons; the live what-if demo on `/present`.
- **Not intended for:** operational forecasting with real weather forecasts (see limitations); other meters;
  buildings outside BDG2 without retraining; billing.

## Known limitations

- **Observed weather, not forecasts.** The model is given observed site weather at the target hour, so its error is
  optimistic compared with running on real weather forecasts (`docs/MODEL_LIMITATIONS.md` → `prediction`).
- It forecasts electricity only (`docs/MODEL_LIMITATIONS.md`).
- It is trained on a stratified sample of 2,500 rows per building from 2016, not every hour (`docs/MODEL_LIMITATIONS.md`).
- **Units:** electricity is kWh. Every other BDG2 meter's unit is unconfirmed in the pipeline (only electricity and
  solar are kWh; `configs/phase1.yaml` → `units`; `docs/DATA_CARD.md` § Units).
- BDG2's cleaned electricity turned every zero into NaN, so true zero use cannot be told from removed readings
  (`docs/DATA_CARD.md`).
- Weather gaps: `cloudCoverage` is 51.95% missing, `precipDepth1HR` 44.3%. Precipitation `-1` is a sentinel
  (`docs/DATA_CARD.md` → Known limitations).
- Rows are eligible only when the lags and baselines exist. Test eligible share of observed targets: h1 0.954,
  h24 0.95 (`splits.test.eligible_share_of_observed_targets`).
- **Dead meters:** none of the 66 building-meters that report zeros through all of 2016 is electricity (BDG2's
  cleaning turned electricity zeros into gaps), so this model's training is not affected (`scripts/dead_meters_in_models.py`, `reports/phase3/dead_meters_in_models.{json,csv}`; set = building-meters dead (≥ 152 of 168 h zero or missing) in every 2016 week that report zeros, not gaps;
  per-meter models: `M2_prediction_meters.md`).

## Owner & version

- Owner: Ritika (integrated pipeline, branch `phase1-integration`; earlier Model 2 on `ritika_model2`;
  `CLAUDE.md` → Team / branches). The earlier Model 2 (first 1M rows, 156 buildings) is legacy
  (`src/green_building/models/energy_prediction/`).
- Code and metrics: commit `4cdb11f` (2026-11-10). Gate references: commit `a15aaf9`.
- W&B: run `6wmyo776`, registry `wandb-registry-model/gba-prediction:production`, artifact `prediction-model:v0`
  (`reports/phase1/tracking.json`).

### Versions (Phase 3, `docs/MODEL_VERSIONING.md` §7–8)

| Label | Status | Trained on | Test rows (same for every model in the row) | MAE kWh t+1 h / t+24 h (persistence) |
|---|---|---|---|---|
| v0 | production (W&B v0) | real data, 2016, base features | Phase 1 test split 2017 H2 | 5.766 / 11.879 (7.077 / 15.126) |
| v1 | candidate, not logged to W&B | real data, 2016, all-meter "full" features (68 / 67) | same rows as v0 | 5.805 / 11.892 |
| v2 | candidate, not logged to W&B | 2016 + `new_equipment` drifted weeks 2017-09-04 .. 10-29 (synthetic), base features | held-out drifted weeks 2017-10-30 .. 12-31 | 5.513 / 10.762 (v0 on the same rows 5.472 / 10.766; persistence 6.783 / 13.799) |

v1 and v2 pass the M2 gates; v2 also passes the retrain gate rule C (no more than 1 % worse than v0 per group). Neither
is better than v0: v1 is slightly worse at t+1 h and equal at t+24 h; v2 gains nothing on the drifted buildings (t+1 h
6.803 vs v0 6.758, t+24 h 13.430 vs 13.425). Production stays v0. Real W&B logging of v1/v2 pending (Ritika, own login).

