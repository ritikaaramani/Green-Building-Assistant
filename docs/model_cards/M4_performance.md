# Model card — M4 Building performance analysis (BDG2, integrated)

Code: `src/green_building/models/performance/analysis.py`. Numbers: `reports/phase1/performance/metrics.json`
(generated 2026-11-09T17:11:30Z) unless another file is named. 3 significant figures.

## Purpose

Describe how each building × meter responds to outdoor temperature (baseload, heating and cooling slopes and balance
points, weekend offset), give weather-normalised annual use and schedule KPIs (night/day ratio, weekend/weekday
ratio, load factor), and flag high after-hours use, weekend operation, high baseload and weather sensitivity.
A Random Forest gives cross-building drivers of electricity intensity. The cards and flags feed recommendations.

## Data & split

- Daily totals per building × meter (`data/processed/unified/building_daily.parquet`). A day counts only with
  ≥ 20 of 24 observed hours (`configs/phase1.yaml` → `data.daily_min_hours`). Site daily mean temperature.
- Split (`configs/phase1.yaml` → `splits`): change points and the Random Forest are fitted on 2016; validation
  2017-01..06 decides reliability; test 2017-07..12 is reported.
- Cards per meter (`changepoint.<meter>.cards`): electricity 1,491, chilledwater 514, steam 330, gas 169,
  hotwater 168, water 137, irrigation 35. Random Forest: 400,000 training rows (`random_forest_drivers.train_rows`).

## Method

- Per building × meter: the best of 1P / 3P-heating / 3P-cooling / 5P change-point regressions by BIC, with a
  weekend offset and non-negative slopes, balance points searched over 8–26 °C (`configs/phase1.yaml` →
  `performance.balance_points_c`). Training values are winsorised at the 1st/99th percentile.
- A model is "reliable" when its validation CV(RMSE) ≤ 0.30. Only reliable models feed weather-based findings
  (`analysis.py` → `_finalise_cards`).
- Random Forest (200 trees, depth 18, min leaf 20; `performance.rf`) on log10 daily electricity per m² from weather,
  calendar and building metadata. Drivers are permutation importances on validation.

## Baseline

- Change points: **1P** = the 2016 weekday mean plus a weekend offset, no temperature term
  (`median_<split>_baseline_cvrmse`).
- Random Forest: the 2016 mean of the building's usage group (`random_forest_drivers.<split>.peer_mean_baseline`).

## Results vs baseline

Change-point models, test split (`changepoint.<meter>`):

| Meter | Cards | Median test CV(RMSE) | 1P baseline | Share of cards beating 1P | Share reliable (val ≤ 0.30) |
|---|---|---|---|---|---|
| electricity | 1,491 | **0.186** | 0.233 | 0.619 | 0.75 |
| chilledwater | 514 | **0.318** | 0.67 | 0.897 | 0.339 |
| steam | 330 | **0.356** | 0.723 | 0.818 | 0.615 |
| hotwater | 168 | **0.729** | 1.03 | 0.649 | 0.292 |
| gas | 169 | **0.84** | 1.1 | 0.74 | 0.0533 |
| water | 137 | 0.658 | 0.652 | 0.277 | 0.0365 |
| irrigation | 35 | 1.46 | 1.46 | 0.0857 | 0 |

Selected forms (`changepoint.<meter>.forms`): electricity 3PC 479, 3PH 450, 1P 299, 5P 263; water 1P 79 of 137;
irrigation 1P 27 of 35.

Random Forest drivers (`random_forest_drivers.test`, 266,126 rows, 1,504 buildings): MAE (log10) 0.306 vs peer-mean
baseline 0.519; R² 0.282 vs −0.0213. Top validation drivers: numberoffloors 0.248, log_sqm 0.241, yearbuilt 0.203
(`drivers_permutation_importance_validation`).

On the fixed synthetic sample in `tests/models/test_model_level.py`, the electricity median test CV(RMSE) is below 1P
(0.0219 vs 0.0468; `CLAUDE.md` change log, Part 1 Phase 2), and every stored card reproduces its test CV(RMSE).

## Quality gates that protect it

From `configs/quality_gates.yaml` (median test CV(RMSE) must be < 1P; regression limit = reference × 1.05, references
at commit `a15aaf9`):
- `m4_electricity_median_test_cvrmse_vs_1p`: 0.186 < 0.233 (limit 0.196)
- `m4_chilledwater_median_test_cvrmse_vs_1p`: 0.318 < 0.67 (limit 0.334)
- `m4_steam_median_test_cvrmse_vs_1p`: 0.356 < 0.723 (limit 0.374)
- `m4_hotwater_median_test_cvrmse_vs_1p`: 0.729 < 1.03 (limit 0.766)
- `m4_gas_median_test_cvrmse_vs_1p`: 0.84 < 1.1 (limit 0.882)

Known exceptions (`known_exceptions`; `tests/gates/test_quality_gates.py` fails if either starts beating 1P, or a gated
meter stops):
- `m4_water_median_test_cvrmse_vs_1p`: water 0.658 vs 1P 0.652, does **not** beat 1P.
- `m4_irrigation_median_test_cvrmse_vs_1p`: irrigation 1.46 vs 1P 1.46 (equal), does **not** beat 1P.

## Intended use / not intended for

- **Intended:** describing temperature response and schedules per building; weather-normalised comparison of the same
  building over time; evidence for recommendations (only reliable models for weather-based findings).
- **Not intended for:** water or irrigation weather analysis (they do not beat 1P); causal claims from the Random
  Forest drivers; cross-site comparison of non-electric meters (units unconfirmed).

## Known limitations

- **Water and irrigation don't beat 1P.** Change-point models are weak where consumption barely depends on
  temperature (`docs/MODEL_LIMITATIONS.md` → `performance`; values above).
- Only models with validation CV(RMSE) ≤ 0.30 feed weather-based findings. That is 0.0533 of gas and 0 of irrigation
  cards (`share_reliable_val_cvrmse_le_0.30`).
- Building metadata partly identifies individual buildings, so the Random Forest driver importances are
  cross-building associations, not causes (`docs/MODEL_LIMITATIONS.md`).
- **Units are unconfirmed for every meter except electricity and solar** (`configs/phase1.yaml` → `units`).
  `docs/DATA_CARD.md` § Units verified chilled water and hot water as kWh at the Kaggle sites only. Steam is volume
  (not energy) at five sites and unknown at Moose. Gas, water and irrigation are unverified. Non-electric meters are
  compared only within a site.
- A daily total needs 20 of 24 observed hours, so buildings with sparse data get fewer days or no card
  (`docs/DATA_CARD.md` → Known limitations).
- Weather gaps and the precipitation `-1` sentinel (`docs/DATA_CARD.md`). M4 uses the daily mean temperature.

## Owner & version

- Owner: Ritika (integrated pipeline, branch `phase1-integration`; `CLAUDE.md` → Team / branches).
- Code and metrics: commit `4cdb11f` (2026-11-10). Gate references: commit `a15aaf9`.
- W&B: run `d3cajdbb`, registry `wandb-registry-model/gba-performance:production`, artifact `performance-model:v0`
  (`reports/phase1/tracking.json`).
