# Drift detection and monitoring (Phase 3, Part A)

Branch `phase3-drift`. Code: `src/green_building/monitoring/{drift,compute,run}.py`, `scripts/induce_drift.py`,
`src/green_building/api/v1/monitoring.py`. Thresholds: `configs/monitoring.yaml` (generated). Results:
`data/monitoring/drift_results.json` (DVC). Reports: `reports/phase3/{calibration,dq_thresholds,drift_summary}.json`.

```bash
dvc repro drift              # = drift_scenarios -> drift_calibrate -> drift (needs the DVC data: dvc pull dvc.yaml)
```

## 1. What drift is, in plain language

A model learns how the world looked in its training data (here: 2016). Drift means the world it is now used in looks
different, so its forecasts may no longer be trustworthy.

| Kind | What changes | Example in this project | How we see it |
|---|---|---|---|
| **Data drift** | The *inputs* look different | A heatwave: temperatures the model rarely saw in that season | PSI and KS on each input feature |
| **Concept drift** | The *relationship* between inputs and consumption changes | A building installs new equipment: same weather, same hour, 30 % more use | The model's error grows (error ratio); the inputs alone may look normal |
| **Prediction drift** | The model's *outputs* look different | Forecasts shifted upwards across many buildings | PSI of Model 2's forecasts |
| **Data quality** | The *measurements* break | A meter stuck at 0, then sending nothing | Per-building runs of stuck, zero or missing hours |

Data drift does not have to hurt the model (it may extrapolate fine); concept drift always does, but is only visible
once actual readings come in and the error can be measured.

## 2. The detectors

All detectors run per meter type (electricity, chilled water, ...) on **weekly windows**: 25 Monday-aligned weeks of
2017 H1 (validation, 2017-01-02 .. 2017-06-25) and 26 of 2017 H2 (test, 2017-07-03 .. 2017-12-31). Values are pooled
over all building-hours of that meter with an observed reading.

**Reference = 2016 training data from the same calendar weeks ±2 weeks** (shifted by 364 days so weekdays line up).
Comparing one week with the whole of 2016 would call every summer week "drifted" just because it is summer; the
full-year comparison is reported next to it (section 6) to show how large that effect is.

Features (Model 2's main inputs): air temperature, dew point, wind speed, cloud cover, the meter's own consumption, its
lags 1 h / 24 h / 168 h, hour of day and day of week. Consumption and lags are divided by the building's own 2016 mean
so buildings of different size (and, for the non-electric meters, different units) can be pooled.

* **PSI (Population Stability Index)**: cut the reference into 10 equal-count bins (deciles), count what share of the
  current week falls into each bin, and add up `(current − reference) × ln(current / reference)` over the bins.
  0 = identical; bigger = more different. Empty bins get a share of 0.0001 so the logarithm stays finite.
* **KS (Kolmogorov-Smirnov) statistic**: the largest vertical gap between the two cumulative distributions (0 = the
  same, 1 = no overlap). We alert on the statistic, not on the p-value: with ~10⁵ values per week the p-value is below
  0.05 for differences far too small to matter (a test in `tests/unit/test_drift.py` shows a 0.02-standard-deviation
  shift with p < 0.05). The statistic measures *how big* the difference is and does not shrink with sample size.
* **Prediction PSI**: PSI of Model 2's t+1 h forecasts (divided by the 2016 mean), against Model 2's cross-fitted
  forecasts for the same 2016 weeks.
* **Error ratio**: Model 2's t+1 h error in the week divided by its error over the whole 2017 H2 test period
  (1.0 = as good as on the test set; 1.5 = 50 % worse). The error is the **median over buildings of the per-building
  nMAE** (mean absolute error / mean reading over the same rows; a building needs ≥ 24 forecast hours in the window).
  That is the per-meter metric Model 2 is already judged by. A first version pooled the errors divided by each
  building's 2016 mean. It was unusable: one chilledwater building with a 2016 mean of 0.000001 made up 90 % of the
  pooled error. The price of the median: a drift that hits only a minority of buildings moves it little (section 5).
* **Data-quality monitors (per building)**: the longest run in the week of hours that are *stuck* at one non-zero value,
  *zero*, or *missing*.

## 3. How each threshold was set

All numbers: `configs/monitoring.yaml` (thresholds) and `reports/phase3/calibration.json` (largest and median normal
value, and the week of the largest, for every threshold).

* **PSI: not calibrated.** The industry rule of thumb (from credit scoring / model-risk practice): below 0.1 no
  meaningful shift, 0.1–0.25 moderate, 0.25 and above significant. Used for each feature's `status` and the alert
  severity.
* **KS statistic (per meter × feature), prediction PSI and error ratio (per meter): calibrated.** Computed on every one
  of the 25 normal 2017 H1 weeks (real data, nothing induced); the threshold is the largest normal value + 5 %. So by
  construction no normal H1 week alerts. 2017 H2 is never used to set a threshold, which makes the real H2 weeks an
  honest false-alarm test.
* **Data quality (per building): calibrated per building.** A single value per meter cannot work: every meter has
  buildings that were stuck, zero or missing for a whole week somewhere in 2017 H1, which would set the threshold to
  169 h, longer than a week. Instead each building's threshold is its own longest normal run + 1 h. A building that was
  already broken for a full normal week (threshold 169 h) therefore cannot alert; how many there are is in
  `configs/monitoring.yaml` (`buildings_threshold_over_168`).

## 4. The four induced scenarios

`scripts/induce_drift.py` (DVC stage `drift_scenarios`) changes a **copy** of the 2017 H2 data. The real tables in
`data/processed/unified` are only read. Then Model 2 is re-run on each copy with the pipeline's own `build_design` and
the saved models. A parity check re-runs Model 2 on the *real* data first (2 buildings per meter, one test week) and
reproduces the stored forecasts exactly (max difference 0 on all 8 meters, `manifest.json`), so any difference in a
scenario comes from the drift.

| Scenario | Kind | Start | What changes |
|---|---|---|---|
| `heatwave` | data drift | 2017-07-17 (3 weeks) | +4 °C air temperature at every site; dew point unchanged |
| `sensor_fault` | data quality | 2017-08-14 | one building per meter reads 0 for a week, then nothing for two weeks, then real data again. The building is drawn among those with no missing hour in 2017 H1 and in the fault period. Water, irrigation and solar have no such building, so no fault was induced there |
| `new_equipment` | concept drift | 2017-09-04 (to the end) | +30 % on every consumption meter of 10 % of buildings (164 of 1,636; solar unchanged) |
| `schedule_change` | concept drift | 2017-10-02 (to the end) | weekend hours of 10 % of buildings (another sample of 164) set to the same hour's Monday–Friday mean of that week |

## 5. Results

From `reports/phase3/drift_summary.json` (all numbers below are copied from it). "Attributable" = the alert does not
also fire on the real data in the same week and meter (`also_in_none: false`). Delays are in weeks, because the
windows are weekly (0 d = caught in the week the drift starts). "M2 error" = median per-building nMAE on the series the
scenario changed, drifted copy vs real data, over the same buildings and hours.

### Normal weeks: false alarms

* **2017 H1 (the 25 calibration weeks): 0 alerts from the calibrated detectors on every meter.** This holds by
  construction (the thresholds sit just above these weeks), so it is a check, not evidence.
* **2017 H2, real data, never used for calibration: the headline false-alarm rate.** Weeks (of 26) with at least one
  alert per detector:

| Meter | data drift (KS) | prediction drift | performance drift | data quality: weeks / alerts / buildings |
|---|---|---|---|---|
| electricity | 3 | 0 | 0 | 26 / 2,133 / 792 |
| chilledwater | 9 | 3 | 1 | 26 / 2,108 / 436 |
| steam | 1 | 0 | 0 | 26 / 1,212 / 302 |
| hotwater | 3 | 0 | 0 | 26 / 805 / 138 |
| gas | 0 | 0 | 0 | 26 / 505 / 114 |
| water | 1 | 2 | 2 | 26 / 591 / 122 |
| irrigation | 2 | 0 | 2 | 26 / 121 / 24 |
| solar | 5 | 0 | 0 | 5 / 5 / 3 |

  The KS, prediction-PSI and error-ratio detectors stay quiet on most real H2 weeks (0–9 of 26). **The per-building
  data-quality monitors fire every week:** a building whose 2017 H1 was complete gets a missing-run threshold of 1 h,
  so any single missing hour in H2 alerts. As calibrated they are too sensitive for an alert feed (open question below).
* **The standard PSI bands alone would alert almost every normal week.** Weeks with any feature PSI ≥ 0.1 / ≥ 0.25:

| Meter | 2017 H1 (25 weeks) | 2017 H2 (26 weeks) |
|---|---|---|
| electricity | 21 / 13 | 22 / 7 |
| chilledwater | 24 / 12 | 24 / 10 |
| steam | 25 / 19 | 26 / 25 |
| hotwater | 23 / 17 | 25 / 18 |
| gas | 25 / 25 | 26 / 24 |
| water | 25 / 22 | 26 / 23 |
| irrigation | 25 / 24 | 26 / 25 |
| solar | 25 / 25 | 26 / 26 |

  One week of weather never looks like five weeks of last year's weather, and PSI on 10⁵ autocorrelated hourly values
  is large even then. That is why PSI sets the `status` and the severity here but does not raise alerts. The bands come
  from credit scoring, where a "window" is a large population of independent applicants, not one week of a time series.

### Scenarios: which detectors fired, when, and what it did to Model 2

**heatwave** (start 2017-07-17)

| Meter | Fired | First alert | Delay | M2 error, first week / 3 weeks |
|---|---|---|---|---|
| electricity | data drift (air temperature) | 2017-07-17 | 0 d | +0.5 % / +1.0 % |
| chilledwater | not detected | — | — | +2.1 % / +3.3 % |
| steam | not detected | — | — | +1.9 % / −0.0 % |
| hotwater | data drift (air temperature) | 2017-07-17 | 0 d | +0.5 % / +0.1 % |
| gas | data drift (air temperature) | 2017-07-24 | 7 d | +0.9 % / +0.1 % |
| water | data drift (air temperature) | 2017-07-24 | 7 d | +9.1 % / +8.9 % |
| irrigation | data drift (air temperature) | 2017-07-24 | 7 d | +7.7 % / +2.5 % |
| solar | not detected | — | — | +12.7 % / +14.6 % |

In the first week the air-temperature KS jumps on every meter (electricity 0.024 → 0.283, steam 0.043 → 0.368).
For chilledwater (0.272 vs threshold 0.289), steam (0.368 vs 0.386) and solar (0.426 vs 0.536) it stays just below a
threshold that normal H1 weather had already pushed up. Model 2's t+1 h forecast hardly suffers (+1 % electricity),
because it leans on the last hours' consumption.

**sensor_fault** (start 2017-08-14)

| Meter (building) | Fired | First alert | Delay | Check that caught it |
|---|---|---|---|---|
| electricity (Lamb_assembly_Rosa) | data quality only | 2017-08-14 | 0 d | zero run 168 h (threshold 1 h), then missing 168 h ×2 |
| chilledwater (Fox_education_Kim) | data quality only | 2017-08-14 | 0 d | zero run 168 h (threshold 12 h), then missing |
| steam (Hog_office_Guadalupe) | data quality only | 2017-08-21 | 7 d | missing 168 h (the zero week also fires, but the real data has a zero run there too, so it is not attributable) |
| hotwater (Eagle_lodging_Blake) | data quality only | 2017-08-21 | 7 d | missing 168 h (its zero-run threshold is 169 h: it read 0 for a full normal week) |
| gas (Lamb_assembly_Dudley) | data quality only | 2017-08-21 | 7 d | missing 168 h (zero-run threshold 169 h) |
| water, irrigation, solar | no fault induced | | | no building with complete H1 + fault-period data |

**None of the pooled detectors (KS, prediction PSI, error ratio) fired on any meter.** One building out of hundreds
does not move a population distribution or the median error. The per-building monitors catch the fault in 5 of 5
meters, in the first week (zeros) or the second (missing). Model 2's error on the faulty building cannot be measured:
its readings are 0 (nMAE undefined) or absent.

**new_equipment** (start 2017-09-04): detected on 2 of 8 meters, late.

| Meter | Fired | First alert | Delay | M2 error, first week / to year end |
|---|---|---|---|---|
| electricity | not detected | — | — | +11.2 % / +0.1 % |
| chilledwater | data drift (consumption, lag 1 h) | 2017-09-18 | 14 d | +0.3 % / +0.8 % |
| steam | prediction drift | 2017-11-06 | 63 d | +12.5 % / −0.3 % |
| hotwater, gas, water, irrigation | not detected | — | — | −0.1 … +7.2 % / ≈ 0 % |

Model 2 absorbs a level change by itself: its inputs are divided by the building's own past-168-hour mean, so after
one week the +30 % is the "new normal" (+11 % error on electricity in the first week, +0.1 % over the period). The
pooled detectors see 10 % of buildings shifting by 30 %, which is well inside week-to-week variation. A per-building
level check would be needed to see it.

**schedule_change** (start 2017-10-02): **not detected.** No data-drift, prediction-drift or performance alert on
any meter. The attributable data-quality alerts on electricity (one building, 2017-10-16), steam (one building, from
2017-10-30) and irrigation (one building, from 2017-10-02) are side effects of how the scenario was built: weekends
were filled with weekday means, which lengthened stuck/zero runs in those buildings. They do not detect the schedule
change itself. Model 2's error on the changed series *falls* (−3 % electricity, −9 % to −15 % on the other meters),
because the filled weekends are smoother than real ones. The scenario makes forecasting easier, not harder.

### Summary

| Scenario | Caught by | Typical delay | M2 error increase (affected series) |
|---|---|---|---|
| none (real H2) | false alarms: KS 0–9, prediction 0–3, performance 0–2 of 26 weeks per meter; data quality every week | — | — |
| heatwave | data drift on 5 of 8 meters | 0–7 d | +0.5 % … +15 % (largest on solar, water) |
| sensor_fault | data quality on 5 of 5 faulted meters; no pooled detector | 0–7 d | not measurable |
| new_equipment | 2 of 8 meters (data drift +14 d, prediction drift +63 d) | 14–63 d | first week up to +12.5 %, then ≈ 0 |
| schedule_change | not detected | — | negative (−3 % … −15 %) |

## 6. Same-weeks reference vs whole-year reference

The same pipeline with the whole of 2016 as reference (thresholds recalibrated on H1 the same way,
`configs/monitoring.yaml` `full_year`):

* **Normal-week values are much larger.** Steam, largest H1 value: air-temperature KS 0.57 (same-weeks reference 0.37),
  consumption KS 0.50 (0.27), prediction PSI 1.52 (0.47).
* **More false alarms in H2:** data-drift weeks electricity 9 (vs 3), hotwater 13 (3), water 11 (1), irrigation 6 (2);
  prediction-drift weeks electricity 2 (0). H1 is winter and spring, so its thresholds do not cover summer weeks,
  which then look "drifted" against the year.
* **The heatwave is caught on all 8 meters in week 0** (same-weeks: 5 of 8, 0–7 d). A +4 °C July sits at the edge of
  the whole-year distribution, beyond anything in the winter/spring calibration weeks. This is partly the same
  seasonal effect that causes the false alarms, not better detection.
* new_equipment: not detected on any meter (same-weeks: 2). sensor_fault and schedule_change: unchanged (data quality
  does not use a reference).

## Open questions

1. **Data-quality thresholds are too tight for an alert feed** (every real H2 week alerts, 24–792 buildings per
   meter). Options: a minimum run length (a floor), or calibrating per meter on the share of building-weeks that may
   alert. Either needs a decision, because "just above the largest normal value" gives 1 h for a building that was
   complete in H1.
2. **Gas and solar error ratio thresholds are unusable** (77.3 and 11.3). Gas: one normal week (2017-01-16) had a
   median nMAE 73.6 × the H2 level (median normal week 0.93). Solar: 5 buildings, winter. As calibrated, these two
   performance detectors cannot fire.
3. Hour of day and day of week are listed as inputs, but a week always has the same calendar, so their drift is ≈ 0 by
   construction. Their small KS thresholds (0.004–0.113) come from the share of missing hours.

## 7. Why drift is computed in batch, not per request on Vercel

* **It needs history, not one request.** Every detector compares a whole week (~10⁵ building-hours per meter) with a
  2016 reference of ~10⁶ values. A single API request carries a few days of one building; drift is a property of the
  population over a window.
* **The data does not fit.** The readings and the stored forecasts are ~1 GB (`meter_readings` 255 MB, forecasts
  735 MB for electricity alone); a Vercel function bundle is limited to 500 MB in total and cold-starts in seconds.
* **Time.** One full run takes minutes per meter (KS on 200k-value samples, 51 weeks × 10 features × 5 scenarios × 8
  meters); a Vercel request must answer in seconds.
* **It only changes when data changes.** The results change when a new week of data arrives, not per request, so
  computing them once (`dvc repro drift`) and serving a ~MB JSON file is both cheaper and reproducible (the file is
  versioned in DVC with the code and thresholds that made it).

`drift.py` itself uses only numpy and scipy, so a future scheduled job could run it anywhere; the API only reads the
result (`GET /api/v1/monitoring`).

## 8. Hand-off for Person B: drifted datasets for retraining (v2)

`data/monitoring/scenarios/<scenario>/` (DVC, stage `drift_scenarios`; `dvc pull data/monitoring/scenarios`):

| File | Content |
|---|---|
| `meter_readings.parquet` | 2017-07-01 .. 2017-12-31, **all** meters and buildings, long: `building_id, meter_type, timestamp, value` (same units as `data/processed/unified/meter_readings`); drifted where the scenario says |
| `weather_hourly.parquet` | 2017-07-01 .. 2017-12-31, same columns as `unified/weather_hourly.parquet` (only `heatwave` changes it) |
| `predictions_h1.parquet` | Model 2 t+1 h forecasts re-made on the drifted copy for every series whose inputs changed, from the drift start: `building_id, meter_type, timestamp, actual, xgboost`. All other forecasts are unchanged from `data/outputs/prediction*/predictions_h1.parquet` |
| `manifest.json` | start/end, exact change, affected buildings per meter, seed, parity check |

Each file holds only 2017 H2. For retraining, take the real 2016 + 2017 H1 history and append the scenario's H2:

```python
import pandas as pd
import pyarrow.dataset as ds

SC = "data/monitoring/scenarios/new_equipment"
real = ds.dataset("data/processed/unified/meter_readings", format="parquet", partitioning="hive").to_table(
    columns=["building_id", "meter_type", "timestamp", "value"]).to_pandas()
real["meter_type"] = real["meter_type"].astype(str)
drifted = pd.read_parquet(f"{SC}/meter_readings.parquet")
readings = pd.concat([real[real["timestamp"] < "2017-07-01"], drifted], ignore_index=True)

weather = pd.read_parquet("data/processed/unified/weather_hourly.parquet")
weather = pd.concat([weather[weather["timestamp"] < "2017-07-01"], pd.read_parquet(f"{SC}/weather_hourly.parquet")],
                    ignore_index=True)
```

Then pivot one meter to the T × B frame the training code expects (`readings[readings.meter_type == m].pivot(index=
"timestamp", columns="building_id", values="value")`) and call `models.prediction.train.build_design` /
`train_meters.build_design_x` as in `scripts/induce_drift.py::rerun`. A v2 trained on drifted data should be split in
time (e.g. train up to the drift start + some weeks, test on the rest), not on the 2016/2017 split, because the drift
is in 2017 H2.

## 9. Contract with the dashboard (Person C) {#contract}

`GET /api/v1/monitoring?scenario=<none|heatwave|sensor_fault|new_equipment|schedule_change>&meter=<meter>` (defaults
`none`, `electricity`) returns one scenario for one meter:

```json
{
  "reference": "2016 train, same calendar weeks ±2",
  "scenario": "none",
  "drift_start": null,
  "windows": [
    {
      "week_start": "2017-07-03",
      "meter": "electricity",
      "features": [
        {"name": "airTemperature", "psi": 0.04, "ks_stat": 0.03, "ks_p": 0.21, "status": "ok", "ks_threshold": 0.41}
      ],
      "prediction_psi": 0.02,
      "error_ratio": 1.05,
      "error": 0.163,
      "data_quality": [
        {"building_id": "Bear_assembly_Angel", "check": "stuck_value", "hours": 168, "threshold": 25}
      ],
      "alerts": [
        {"type": "data_drift", "feature": "airTemperature", "severity": "moderate",
         "message": "Air temperature has shifted from the same weeks of 2016 (KS 0.45 above 0.41; PSI 0.18).",
         "also_in_none": false}
      ]
    }
  ],
  "summary": {
    "detected": true,
    "first_alert_week": "2017-07-17",
    "delay_days": 0,
    "detectors_fired": ["data_drift", "performance_drift"],
    "max_error_ratio": 1.42,
    "max_error_increase_vs_none": 0.31
  },
  "thresholds": {
    "psi_moderate": 0.1,
    "psi_significant": 0.25,
    "ks_stat": 0.5,
    "error_ratio": 1.25,
    "stuck_hours": 24,
    "zero_run_hours": 24,
    "missing_run_hours": 24,
    "ks_stat_by_feature": {"airTemperature": 0.41},
    "prediction_psi": 0.6,
    "data_quality_per_building": true
  }
}
```

The values above are an example. Field rules (agreed): `scenario` ∈ none, heatwave, sensor_fault, new_equipment,
schedule_change; `drift_start` = the scenario's start date, `null` for none; feature `status` ∈ ok / moderate /
significant (PSI bands); alert `type` ∈ data_drift / prediction_drift / performance_drift / data_quality; threshold
values come from `configs/monitoring.yaml`.

**Additions to the agreed format (all optional, nothing removed or renamed).** Thresholds here are per meter × feature
(KS) and per building (data quality), which one number cannot express. The agreed keys keep one number each, and the
extra keys carry the detail:

* `features[].ks_threshold`: the KS threshold for that feature. The alert compares against this value.
  `thresholds.ks_stat` is the largest of them.
* `data_quality[].threshold`: that building's threshold. `thresholds.stuck_hours` / `zero_run_hours` /
  `missing_run_hours` are the median over the meter's buildings.
* `thresholds.ks_stat_by_feature`, `thresholds.prediction_psi`, `thresholds.data_quality_per_building`.
* `alerts[].also_in_none` (scenarios only): the same alert fires in the real data that week, so the scenario did not
  cause it. `summary` counts only alerts with `also_in_none: false`.
* `alerts[].building_id` (data-quality alerts); `windows[].error` (the error the ratio is built from);
  `summary.max_error_increase_vs_none` (largest weekly Model 2 error relative to the same week of the real data, − 1).
* Windows: `none` holds the 25 H1 weeks (the calibration weeks) and the 26 H2 weeks; scenarios hold the 26 H2 weeks.
  The H1 weeks are identical in every scenario because the drift is induced in H2 only.

File layout: `{"generated", "contract", "thresholds_config", "scenarios": {<name>: {"reference", "scenario",
"drift_start", "windows" (all meters), "by_meter": {<meter>: {"summary", "thresholds"}}}}}`. The endpoint picks the
meter's windows, summary and thresholds.
