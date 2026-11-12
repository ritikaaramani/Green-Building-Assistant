# Phase 1 architecture and methods

The measured results are in `reports/phase1_completion_report.md`. This file covers how the system is built.

```
data/raw/bdg2 (DVC)                                   configs/phase1.yaml (paths, splits, params)
   │  ingest ─ panel ─ daily ─ validate                       │
   ▼                                                          ▼
data/processed/unified/  ──►  M1 efficiency  ──┐
  buildings, meter_readings,  M2 prediction ───┼─► M3 anomaly (uses M2 residuals)
  weather_hourly, panel_hourly,  M4 performance┘          │
  meter_availability, building_daily                     ▼
                                     recommendations.integrated ──► data/outputs/recommendations
                                                          │
                     api/app.py (FastAPI, read-only) ◄────┘ ──► dashboard/index.html (8 views)
                     tracking/track_phase1.py ──► Weights & Biases (runs, artifacts, Registry)
```

## Rules enforced in code

| Rule | Where |
|---|---|
| Meters are never summed across units | Each meter is its own column. Units are in `configs/phase1.yaml:units`. The `panel_units_never_summed` contract checks this. |
| Missing readings are never zero | `obs_status` (0 missing, 1 observed, 2 removed by BDG2 cleaning). A daily total requires at least 20 of 24 observed hours. The `missing_not_zero_filled` contract checks this. |
| One chronological split | `configs/phase1.yaml:splits`: train 2016, validation 2017-01..06, test 2017-07..12 (half-open intervals). |
| Fitting uses train only | Peer distributions, scalers, forests, thresholds, change-points and RF are all fitted on 2016. Validation is used only for early stopping and reliability gates. Test results are reported once. |
| No feature leakage | `features/timeseries.lag(k≥1)` and `past_rolling(end_shift≥1)` raise an error for windows that would include the target hour. |
| No invented labels | M1 reports peer percentiles, not classes from labels. ENERGY STAR and letter ratings are used only as external checks. |

## Unified tables (`data/processed/unified`)

- `buildings.parquet`: BDG2 metadata with numeric fields parsed, plus `has_<meter>` (column present in the meter file) and `metadata_flag_<meter>`.
- `meter_readings/meter_type=<m>/`: long format, one row per building × hour × installed meter. Columns: `value` (BDG2-cleaned), `raw_value` and `obs_status`. Validated row by row against `bdg2_integrated.parquet`.
- `weather_hourly.parquet`: complete site × hour grid. Precipitation `-1` is turned into NaN plus a `precip_trace` flag, and `weather_observed` marks real observations.
- `meter_availability.parquet`: coverage per building × meter × split.
- `panel_hourly/site_id=<s>/`: building × hour, with meters as columns plus `has_*`/`obs_*` flags and weather.
- `building_daily.parquet`: coverage-gated daily totals per meter, `*_per_sqm`, daily temperature, and HDD/CDD at an 18 °C base.

## Models

**M1 Efficiency (peer benchmark)** — `models/efficiency/benchmark.py`
- Intensity is 2016 consumption per m² per year. Days are winsorised at p1/p99 and months are averaged with equal weight, so seasonal gaps don't bias the result. At least 9 months with 10 or more valid days each are required.
- Peers (a group needs at least 10 buildings, and 2016 train coverage must be at least 50%):
  - Electricity uses the same usage type across all sites.
  - Meters with unconfirmed units use the same site and usage where that group has at least 10 buildings, otherwise the same site.
- Percentile is the share of peers with higher intensity (100 = least intensive). Bands are split at tertiles.
- Confidence is the share of 200 bootstrap resamples (days resampled within months) that land in the same band. Confidence of 0.9 or more is high and 0.7 or more is medium. Below 0.7 the band is reported as `uncertain`.
- Evaluation:
  - Rank stability between 2016 and 2017.
  - Agreement between 2017 and 2016 bands.
  - External validity against ENERGY STAR and letter ratings, compared with a no-peer baseline.

**M2 Prediction (XGBoost)** — `models/prediction/train.py`
- Electricity forecasts at t+1h and t+24h.
- The target is normalised by the mean of the past 168 hours, so a single global model covers buildings from 1 kWh to 10 MWh.
- Features:
  - Lags of the target (t+1h: 1, 2, 3, 24 and 168 h back; t+24h: 24, 25, 48 and 168 h back).
  - Past rolling statistics.
  - Calendar features.
  - Observed site weather at the target hour (optimistic compared with a real forecast).
  - Static building metadata.
- Training uses a stratified sample of 2,500 rows per building from 2016, across all eligible buildings. Early stopping uses 2017 H1.
- Baselines: Dummy (train mean), persistence and seasonal-naive (168 h back).
- For M3, 2016 residuals are produced out of sample by cross-fitting on half-years.

**M3 Anomaly** — `models/anomaly/{detector,train}.py`
- Each building gets a StandardScaler, then an IsolationForest (200 trees, contamination 0.02), combined with a z-score test (|z| > 3.5). The inputs are M2 residuals, rolling residuals and time-of-week deviation.
- Severity comes from the building's 2016 score quantiles (p99.5 and p99.9).
- Flagged hours are merged into episodes, each typed as drop, spike, level_shift, elevated_baseload, weekend_operation or abnormal_operation.
- Evaluation injects synthetic anomalies into the test period: spike, level shift, elevated baseload and weekend operation. It compares the detector against two baselines, a raw z-score and a time-of-week MAD.

**M4 Performance** — `models/performance/analysis.py`
- Each building × meter gets a change-point model of daily consumption against daily mean temperature. The form (1P, 3P heating, 3P cooling or 5P, all with a weekend offset) is chosen by BIC, and slopes cannot be negative.
- Out-of-period checks on validation and test: CV(RMSE), NMBE and R², compared with a 1P baseline.
- Weather-normalised annual use, plus the shares from heating, cooling and baseload.
- Schedule KPIs: night/day ratio, weekend/weekday ratio, load factor and baseload ratio.
- A KPI is flagged when it exceeds the 75th percentile of its peers (meter × usage).
- RF drivers: a Random Forest on log10 daily electricity per m² against weather, calendar and metadata, ranked by permutation importance on validation. Building metadata partly identifies individual buildings, so read the importances as cross-building associations, not causes.

**Recommendations** — `recommendations/integrated.py`
- Evidence from M1 (inefficient band), M2+M4 (day-ahead forecast more than 1.2× the weather-normalised expectation over the last 28 test days), M3 (medium or high test episodes by type) and M4 (KPI flags, weather sensitivity on reliable models) becomes conditions, which the existing catalogue/ranker maps to actions.
- Priority = 0.6 × catalogue score + 0.4 × evidence strength. The catalogue score is labelled as an assumption.
- Each recommendation lists its evidence sentences, the model outputs that triggered it, a severity and a confidence. No energy savings are claimed.
- Actions that need occupancy controls are excluded, because BDG2 doesn't record them.

## Tracking

`tracking/wandb_utils.track` is the single tracker. Each run logs:
- the config and git SHA;
- the DVC md5 lineage from `dvc.lock`;
- metrics, report files and the model directory as a `model` artifact, linked to `wandb-registry-model/gba-{efficiency,prediction,anomaly,performance}`.

Credentials come from `WANDB_API_KEY` or `wandb login`, and `WANDB_MODE=disabled` turns tracking off. MLflow (`mlruns/`, `track_model2_mlflow.py`) and DVCLive (`dvclive/`, `legacy/dvclive/dvc.yaml`) are kept as read-only history.
