# Feature inventory (BDG2)

Every column of the three BDG2 inputs, and for each: which model uses it and as what, or why it is not used.
Coverage figures are measured on `data/processed/unified/buildings.parquet` (1,636 buildings) and
`weather_hourly.parquet` (19 sites × 17,544 h = 333,336 site-hours; weather coverage below is the share of those site-hours); see `docs/DATA_CARD.md` for the full data description.

Model names: **M1** efficiency benchmark (`models/efficiency/benchmark.py`), **M2** prediction
(`models/prediction/train.py` for electricity, `train_meters.py` for the other meters), **M3** anomaly
(`models/anomaly/`), **M4** performance (`models/performance/analysis.py`), **Rec** recommendations
(`recommendations/integrated.py`). "M2 base" = the feature set of the published electricity model;
"M2 full" = base + the additional features of `train_meters.py` (used by the non-electricity models and
compared with base in the per-meter ablation).

## 1. Meter files (`meters/cleaned/*.csv`, wide: `timestamp` + one column per building)

| Meter | Series | Unit | Used by |
|---|---|---|---|
| electricity | 1,578 | kWh | M1 (intensity per m²), M2 (target, own lags), M3 (residual detectors), M4 (change-point, KPIs, RF target), Rec; M2 full of other meters (cross-meter lags) |
| chilledwater | 555 | kWh at the 10 sites in `reports/phase1/data/units_check_kaggle.csv`, else unconfirmed | M1, M2 (per-meter model), M3, M4, Rec; cross-meter lags |
| steam | 370 | volume where checked (Bull, Cockatoo, Eagle, Hog, Peacock), else unknown | M1, M2, M3, M4, Rec; cross-meter lags |
| hotwater | 185 | kWh at the 7 sites in the units check, else unconfirmed | M1, M2, M3, M4, Rec; cross-meter lags |
| gas | 177 | unconfirmed | M1, M2, M3, M4, Rec; cross-meter lags |
| water | 146 | unconfirmed (volume) | M1, M2, M3, M4, Rec; cross-meter lags |
| irrigation | 37 | unconfirmed (volume) | M1, M2, M3, M4, Rec; cross-meter lags |
| solar | 5 (all Bobcat) | kWh | Generation, not consumption: M2 (own model, labelled indicative), M1/M4 as generation per m² labelled "indicative only"; never added to consumption |
| `timestamp` | — | site-local hour | Time index of every model |

Rules that apply everywhere: meters are never summed across types (each meter is its own column and its own
model), missing readings stay NaN (never zero), and comparisons of a unit-unconfirmed meter stay within one site
(M1 peer groups are site × usage). M2 errors are reported in kWh only for confirmed-kWh series; otherwise only
normalised errors (MAE / series mean, CV(RMSE)).

## 2. Metadata (`metadata/metadata.csv`, 32 columns)

| Column | Coverage | Used by (as what) | Not used because |
|---|---|---|---|
| building_id | 100 % | key everywhere | — |
| site_id | 100 % | M1 peer group (site × usage); M2 `site_code`; M4 RF `site_code`; weather join | — |
| building_id_kaggle | 88.6 % | — | Identifier of the Kaggle copy only; no information about the building |
| site_id_kaggle | 97.7 % | units check (`analysis/units_check_kaggle.py`) only | Identifier; duplicates `site_id` |
| primaryspaceusage | 98.7 % | M1 peer group; M2 `usage_code`; M4 peer thresholds + RF `usage_code` | — |
| sub_primaryspaceusage | 98.7 % | M2 full `sub_primaryspaceusage_code` | Too fine for M1 peer groups (104 values; most groups would fall below the minimum peer count) |
| sqm | 100 % | M1 intensity denominator; M2 `log_sqm`; M4 per-m² normalisation + RF `log_sqm`; M2 full `occupants_per_100sqm` | — |
| sqft | 100 % | — | Same quantity as `sqm` (unit conversion) |
| lat | 85.5 % | M2 `lat` (+ `missing_lat` in full); M4 RF `lat` | — |
| lng | 85.5 % | M2 full `lng` | Missing at Gator, Bobcat, Swan, Eagle, so no sun position for solar (all solar is Bobcat) |
| timezone | 100 % | — | Timestamps are already site-local; with 6 values it is a coarser copy of `site_id` |
| electricity … gas (8 meter flags) | 100 % | `has_*` in `buildings.parquet`: M2 full `has_<meter>` (meter set of the building); Rec `hvac_available`; `metadata_flag_*` in data checks | — |
| industry | 35.4 % | M2 full `industry_code` (missing → its own code) | — |
| subindustry | 35.4 % | — | Same coverage as `industry`, 12 values; adds no new buildings and splits small groups further |
| heatingtype | 13.1 % | M2 full `heatingtype_code` + `missing_heatingtype`; Rec `hvac_available` | — |
| yearbuilt | 49.9 % | M2 `yearbuilt` (+ `missing_yearbuilt` in full); M4 RF | — |
| date_opened | 1.3 % (21 values, none a parseable number) | — | Below the 10 % coverage threshold of `train_meters.py` |
| numberoffloors | 27.0 % | M2 `numberoffloors` (+ `missing_numberoffloors` in full); M4 RF | — |
| occupants | 14.1 % | M2 full `occupants_per_100sqm` + `missing_occupants` | — |
| energystarscore | 163 non-empty, 54 numeric (3.3 %, Hog only) | M1 external check only (Spearman vs peer percentile; gate `m1_energystar_peer_beats_global`) | Never a feature or a label: it is an efficiency outcome of the same buildings |
| eui | 17.9 % numeric (Hog, Panther) | — | **Leakage**: energy use intensity is computed from the consumption M1 benchmarks and M2 predicts |
| site_eui | 9.8 % (Hog) | — | **Leakage** (same reason) |
| source_eui | 9.8 % (Hog) | — | **Leakage** (same reason) |
| leed_level | 1.0 % (Panther) | — | 16 buildings, below the coverage threshold; a certification, not a measurement |
| rating | 11.2 % (5 UK/IE sites) | M1 external check only (letter vs peer percentile, known exception in `configs/quality_gates.yaml`) | Never a feature or a label; meaning unconfirmed (DATA_CARD) |

Missing-flag rule (M2 full): every metadata feature that is missing for some buildings gets a `missing_<col>`
flag, so a NaN is never mistaken for a value (XGBoost also handles the NaN itself).

## 3. Weather (`weather/weather.csv`, 10 columns, per site and hour)

| Column | Coverage | Used by (as what) | Not used because |
|---|---|---|---|
| timestamp, site_id | 100 % | join key (site, local hour) | — |
| airTemperature | 99.3 % | M2 (+ `temp_roll_mean_24h`); M4 daily `temp_mean_c`, `hdd`, `cdd` (change-point driver, RF); M3 indirectly via M2 residuals | — |
| dewTemperature | 99.3 % | M2; M4 RF `dew_mean_c` | — |
| cloudCoverage | 48.1 % | M2; solar `solar_envelope_x_clear` (clear-sky fraction 1 − okta/8) | — |
| seaLvlPressure | 92.9 % | M2 | — |
| windSpeed | 99.2 % | M2 | — |
| windDirection | 95.4 % | M2 full `wind_dir_sin`, `wind_dir_cos` | Not in M2 base: a raw angle has a wrap-around at 0/360° |
| precipDepth1HR | 55.7 % | M2 full; the 12,313 `-1` trace sentinels become `precip_trace` = 1 with the depth set to NaN (unified stage), so they are never read as −1 mm or 0 mm | — |
| precipDepth6HR | 4.4 % | M2 full (`-1` set to NaN the same way) | Sparse; kept because XGBoost treats NaN as its own branch |

All weather values are **observed**, not forecasts: M2's errors therefore assume perfect weather knowledge
at the target hour (stated on the site and in the model cards).

## 4. Derived features (not BDG2 columns)

| Feature | Model | Definition |
|---|---|---|
| `lag_{k}h`, `roll_{mean,std,max}_24h` | M2 | own meter, past only (`shift ≥ h`), divided by the series' past-168-h mean |
| `log_scale` | M2 | log10 of that 168-h mean |
| calendar (10) | M2, M3 (`hour_sin/cos`, `is_weekend`), M4 (weekend, day of week, month, day of year) | from the target timestamp |
| `x_<meter>_lag`, `x_<meter>_roll24` | M2 full | every other meter of the same building at the issue time and its 24-h mean, each over **that** meter's own 168-h mean (units never mixed) |
| `solar_envelope`, `solar_envelope_x_clear` | M2 full, solar only | max of its own 24/48/168-h lags (past clear-sky proxy) and its product with 1 − cloudCoverage/8 |
| M3 features | M3 | `r_norm`, `r_roll6`, `r_roll24` (M2 residual / 2016 mean), `x_norm`, `tow_dev` (deviation from the 2016 time-of-week median) |
| M4 KPIs | M4, Rec | night/day ratio, weekend/weekday ratio, load factor, baseload p5 and ratio (2016 hourly) |
