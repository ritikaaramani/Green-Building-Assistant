# Model card — M2 per-meter energy prediction (BDG2, seven non-electricity meters)

Code: `src/green_building/models/prediction/train_meters.py` (DVC stage `prediction_meters`). Numbers:
`reports/phase1/prediction_meters/metrics.json` (generated 2026-11-12) unless another file is named; 4 decimals for
normalised errors. Electricity's published Model 2 is a separate card ([M2_prediction.md](M2_prediction.md)) and is
not changed by this model.

## Purpose

Forecast each building's hourly use one hour (h1) and one day (h24) ahead for chilledwater, steam, hotwater, gas,
water, irrigation and solar (generation), one XGBoost per meter × horizon. The h1 residuals feed the per-meter
Model 3 ([M3_anomaly_meters.md](M3_anomaly_meters.md)); the h24 forecasts feed the recommendation engine's
demand comparisons for meters whose unit allows it.

## Data & split

- BDG2 meters as in `docs/DATA_CARD.md`; same split as electricity (`configs/phase1.yaml` → `splits`): train 2016,
  validation 2017-01..06 (early stopping only), test 2017-07..12.
- Same stratified training sample (up to 2,500 eligible 2016 rows per building, `prediction.rows_per_building`).
  Training rows (h1): chilledwater 1,252,103 · steam 818,723 · gas 406,309 · hotwater 385,946 · water 308,808 ·
  irrigation 51,004 · solar 10,000 (`meters.<m>.horizons.1.full.train_sample_rows`).
- Units: normalised errors for every series; kWh errors only where the unit is confirmed: chilledwater at
  Bobcat, Bull, Cockatoo, Crow, Eagle, Fox, Hog, Moose, Panther, Peacock and hotwater at its verified sites
  (`kwh_sites`, from `reports/phase1/data/units_check_kaggle.csv`). Meters are never summed.

## Method

- Same target normalisation (ratio to the series' own past-168-hour mean), sampling and XGBoost settings as the
  electricity model (`configs/phase1.yaml` → `prediction.xgb`).
- "full" feature set (published): electricity's features plus each other meter of the same building (value at the
  issue time and 24-h mean, each over that meter's own 168-h mean; missing meters stay NaN), precipitation
  (1 h, 6 h, trace flag), wind direction as sin/cos, metadata with ≥ 10 % coverage plus missing flags, and the
  building's meter set. Solar adds a past-only clear-sky envelope and its product with 1 − cloudCoverage/8.
  59–68 features (`n_features`); list in `features_h<h>.json` next to each model and `docs/FEATURE_INVENTORY.md`.
- "base" feature set (electricity's exact features) is fitted on the same rows for the ablation only.

## Baseline

Scored on the same eligible rows: **persistence** (value h hours earlier; used by the gates) and **seasonal naive**
(value 168 hours earlier). Metric: median over test buildings of per-building nMAE (MAE ÷ that building's mean).

## Results vs baseline

Test, "full" feature set (`meters.<m>.horizons.<h>.full.splits.test`):

| Meter | h | Test buildings | Model nMAE | Persistence | Seasonal naive | Beats persistence | Share of buildings beating persistence |
|---|---|---|---|---|---|---|---|
| chilledwater | 1 | 537 | 0.0998 | 0.1091 | 0.3507 | yes | 0.66 |
| chilledwater | 24 | 537 | 0.2201 | 0.2402 | 0.3529 | yes | 0.67 |
| gas | 1 | 165 | 0.3392 | 0.3950 | 0.5750 | yes | 0.70 |
| gas | 24 | 165 | 0.5128 | 0.6074 | 0.5735 | yes | 0.66 |
| hotwater | 1 | 173 | 0.2716 | 0.2643 | 0.5376 | **no** | 0.46 |
| hotwater | 24 | 173 | 0.4139 | 0.3797 | 0.5361 | **no** | 0.32 |
| irrigation | 1 | 22 | 1.1349 | 1.0238 | 1.2116 | **no** | 0.32 |
| irrigation | 24 | 22 | 1.6967 | 1.5542 | 1.0619 | **no** (also loses to seasonal naive) | 0.23 |
| solar | 1 | 4 | 0.1928 | 0.3460 | 0.4042 | yes | 0.75 |
| solar | 24 | 4 | 0.3389 | 0.3076 | 0.3971 | **no** | 0.50 |
| steam | 1 | 343 | 0.1372 | 0.1417 | 0.3645 | yes | 0.63 |
| steam | 24 | 343 | 0.2356 | 0.2696 | 0.3644 | yes | 0.80 |
| water | 1 | 127 | 0.5212 | 0.6127 | 0.7295 | yes | 0.81 |
| water | 24 | 127 | 0.5867 | 0.6919 | 0.7256 | yes | 0.78 |

kWh-confirmed series, pooled test MAE in kWh (`kwh_confirmed`): chilledwater h1 5,978.71 vs persistence 5,906.22
(**worse** pooled, although the per-building median is better: the pooled figure is dominated by a few very large
plants), h24 12,873.26 vs 12,911.21; hotwater h1 11,917.07 vs 12,833.79, h24 16,333.21 vs 16,703.53.

Ablation, test median nMAE base → full (`ablation`; electricity on a fixed sample of 500 buildings, reports only):

| Meter | h1 base → full | h24 base → full |
|---|---|---|
| electricity | 0.0525 → 0.0519 (−1.1 %) | 0.1142 → 0.1047 (−8.3 %) |
| chilledwater | 0.0994 → 0.0998 (+0.4 %) | 0.2237 → 0.2201 (−1.6 %) |
| steam | 0.1385 → 0.1372 (−0.9 %) | 0.2378 → 0.2356 (−0.9 %) |
| hotwater | 0.2726 → 0.2716 (−0.4 %) | 0.4228 → 0.4139 (−2.1 %) |
| gas | 0.3424 → 0.3392 (−0.9 %) | 0.5288 → 0.5128 (−3.0 %) |
| water | 0.5199 → 0.5212 (+0.3 %) | 0.5837 → 0.5867 (+0.5 %) |
| irrigation | 1.1738 → 1.1349 (−3.3 %) | 1.5894 → 1.6967 (+6.8 %) |
| solar | 0.1843 → 0.1928 (+4.6 %) | 0.3423 → 0.3389 (−1.0 %) |

The new features help most at h24; at h1 the differences are within ±1 % except irrigation and solar (few
buildings). The published electricity model keeps its original features.

## Quality gates that protect it

Generated by `scripts/meter_gates.py` into `configs/quality_gates.yaml` (gate if the model beats persistence on
test, known exception otherwise; reference = value of this first run, 5 % tolerance):
- `m2_chilledwater_h1_test_nmae_vs_persistence`, `m2_chilledwater_h24_test_nmae_vs_persistence`
- `m2_steam_h1_test_nmae_vs_persistence`, `m2_steam_h24_test_nmae_vs_persistence`
- `m2_gas_h1_test_nmae_vs_persistence`, `m2_gas_h24_test_nmae_vs_persistence`
- `m2_water_h1_test_nmae_vs_persistence`, `m2_water_h24_test_nmae_vs_persistence`
- `m2_solar_h1_test_nmae_vs_persistence`

Known exceptions (do not beat persistence; the models are kept and shown as weak, never promoted):
`m2_hotwater_h1_test_nmae_vs_persistence`, `m2_hotwater_h24_test_nmae_vs_persistence`,
`m2_irrigation_h1_test_nmae_vs_persistence`, `m2_irrigation_h24_test_nmae_vs_persistence`,
`m2_solar_h24_test_nmae_vs_persistence`.

## Intended use / not intended for

- **Intended:** expected values for the per-meter Model 3 residuals and the recommendation engine; per-meter
  `/api/v1/predict/energy` (`meter` parameter) for chilledwater, steam, gas, water (both horizons) and solar h1.
- **Not intended for:** hotwater and irrigation forecasts (persistence is better), solar day-ahead, cross-site
  comparison of native-unit values, billing, or operational use with weather forecasts.

## Known limitations

- Observed weather at the target hour, not forecasts (as for electricity): errors are optimistic.
- Units of steam, gas, water and irrigation are unconfirmed (`docs/DATA_CARD.md` § Units); their errors are
  normalised only. Solar is 4 test buildings at one site (Bobcat) and is generation, labelled indicative.
- Small meters have site-confounded features: the top h24 gain feature is `has_water` for hotwater and
  `x_water_roll24` for solar (`top_features`), which reflect which site a building is at rather than physics.
- Irrigation is 22 test buildings at one site and highly seasonal; no forecast here is useful.
- Pooled kWh MAE and median per-building nMAE can disagree (chilledwater h1 above), so both are reported.
- **Meters dead all of 2016 that report zeros barely enter training.** Of the 66 such building-meters (`scripts/dead_meters_in_models.py`, `reports/phase3/dead_meters_in_models.{json,csv}`; set = building-meters dead (≥ 152 of 168 h zero or missing) in every 2016 week that report zeros, not gaps),
  59 give no training row: a row needs a past-168-h mean above `EPS_SCALE` (1e-3), which a zero series never has.
  7 contribute rows from short non-zero stretches, and 98–100 % of their eligible rows have a target of 0. Their share
  of the h1 training sample: chilledwater 1 building, 620 of 1,252,103 rows (0.05 %); gas 1, 2,121 of 406,309
  (0.52 %); hotwater 3, 2,785 of 385,946 (0.72 %); irrigation 2, 4,635 of 51,004 (9.1 %); steam and water 0 (h24
  within 0.1 points of these). Not changed (report only). Irrigation is the one meter where it matters.

## Owner & version

- Owner: Ritika (branch `all-meters-site`; `CLAUDE.md` → Team / branches).
- Code and metrics: generated 2026-11-12 by DVC stage `prediction_meters` (`dvc.lock`).
- W&B: one run per meter, models linked to `wandb-registry-model/gba-prediction-<meter>` without the production alias;
  run ids and promotion status in `reports/phase1/tracking_meters.json`. Only meters whose gates all pass are promoted.
