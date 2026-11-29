# Drift detection and monitoring (Phase 3, Part A)

Branch `phase3-drift`. Code: `src/green_building/monitoring/{drift,compute,run,live}.py`, `scripts/induce_drift.py`,
`scripts/drift_live_demo.py`, `src/green_building/api/v1/{monitoring,request_log}.py`. Thresholds: `configs/monitoring.yaml`
(generated). Results: `data/monitoring/drift_results.json` (DVC). Reports: `reports/phase3/{calibration,building_thresholds,
site_thresholds,live_reference,drift_summary}.json` and `reports/phase3/dead_meters.csv`. Slide figures:
`reports/phase3/figures/*.png` (`python scripts/drift_figures.py`, needs the DVC data): electricity figures plus, for all 8
meters, `scenario_*_all_meters.png`, `summary_grid.png` and `table_meter_scenario_results.png` (`--part electricity|all_meters`).

```bash
dvc repro drift              # = drift_scenarios -> drift (needs the DVC data: dvc pull dvc.yaml)
```

`drift` computes every detector value once (`python -m src.green_building.monitoring.run --rule A`, ~25 min on this
machine), calibrates both rules on the same values, compares them and writes the chosen rule's results.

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
2017 H1 (validation, 2017-01-02 .. 2017-06-25) and 26 of 2017 H2 (test, 2017-07-03 .. 2017-12-31).

**Reference = 2016 training data from the same calendar weeks ±2 weeks** (shifted by 364 days so weekdays line up).
Comparing one week with the whole of 2016 would call every summer week "drifted" just because it is summer; the
full-year comparison is reported next to it (section 6) to show how large that effect is.

### Pooled detectors (one value per meter and week)

Values are pooled over all building-hours of the meter with an observed reading. Features (Model 2's main inputs):
air temperature, dew point, wind speed, cloud cover, the meter's own consumption, its lags 1 h / 24 h / 168 h, hour of
day and day of week. Consumption and lags are divided by the building's own 2016 mean so buildings of different size
(and, for the non-electric meters, different units) can be pooled.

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
  A first version pooled the errors divided by each building's 2016 mean; one chilledwater building with a 2016 mean
  of 0.000001 made up 90 % of it. The price of the median: a drift that hits only a minority of buildings moves it little.

### Per-building detectors (one value per building and week)

A pooled distribution hides a change in 10 % of the buildings; these look at each building on its own.

* **Data quality**: the longest run in the week of hours that are *stuck* at one non-zero value, *zero*, or *missing*.
* **Level**: `log(this week's mean / the building's mean over the same 2016 weeks ±2)`. 0 = same as last year,
  +0.26 = 30 % more, −0.26 = 23 % less. Both directions alert. Needs ≥ 50 % observed hours in the week and in the reference.
* **Schedule**: the building's weekend/weekday ratio this week minus the same ratio in the 2016 weeks. An office
  that uses 20 % of its weekday energy at weekends has a ratio of 0.2; running it as on weekdays makes it 1.0 (+0.8).
  A difference rather than a ratio, because a building that is off at weekends has a ratio of 0. Needs ≥ 24 weekend and
  ≥ 60 weekday hours.
* **Building error ratio**: the building's Model 2 nMAE this week / the building's own nMAE over 2017 H1.

### Site weather (one value per site, weather feature and week)

The pooled KS mixes the hours of every site a meter has buildings at, so a change at a few sites is diluted (the
heatwave on chilledwater: 11 sites, pooled KS 0.95 of its threshold in the first week). The site check computes the
KS statistic of each site's own 168 hourly values against the same site's hours in the same 2016 weeks ±2, for air
temperature, dew point, wind speed and cloud cover (19 sites × 4 features). An alert at a site applies to **every
meter with a building at that site** (`alerts[].scope == "site"`, `site_id`, `feature`); the same site alert is
therefore listed under each of those meters. Weather is not metered, so this check has no unit or meter problem.

### Dead meter (fixed rule, not learned)

A building-meter is **dead** in a week when it is zero or missing in more than 90 % of the week's hours (≥ 152 of 168).
The rule is fixed on purpose: the learned data-quality thresholds come from each building's own normal weeks, so a
meter that was already broken all through 2017 H1 gets a 169 h threshold and can never alert. Zero and missing are
counted together, but never treated as a reading of 0 anywhere else.

### What to do with an alert: `recommended_action`

Every alert (served file and `POST /api/v1/monitoring/check`) carries one of four actions (owner decision
2026-11-26). "In a row" = the same alert (same meter, and for building alerts the same building and check) in
consecutive weekly windows, this week included.

| Action | Rule | Why |
|---|---|---|
| `check_meter` | any `data_quality` alert: stuck / zero / missing run, dead meter, data-quality portfolio count | the measurement is suspect; fix the meter before trusting or retraining anything |
| `retrain_candidate` | the meter's pooled **error-ratio** alert (`scope: meter`, `performance_drift`) **2 weeks in a row** | a **model problem**: Model 2, shared by every building of the meter, is worse than in every normal week, twice running |
| `investigate_building` | one building's level, schedule or own-error alert **3 weeks in a row** | an **operational problem**: that building changed lastingly. One building's change is not a reason to retrain a model shared by the whole meter |
| `monitor` | everything else: input KS, prediction PSI, site weather, an error-ratio alert in its first week, a building alert in its first or second week, every portfolio alert except the data-quality one | worth watching, not a reason to act by itself |

`retrain_candidate` is the automatic retraining trigger; each names a meter (its `meter` field), i.e. that meter's
Model 2. The two other ways a retraining starts (operator decision, quarterly schedule) are in section 12. `investigate_building` names a building (`building_id`) for the energy manager. Weather drift
is `monitor` on purpose: Model 2 takes the weather as an input, so a hot week is not a reason to retrain unless its
error rises too. A single `POST /api/v1/monitoring/check` window has no previous weeks and computes no pooled error
ratio, so it returns neither `retrain_candidate` nor `investigate_building`. **Gas and solar cannot reach
`retrain_candidate`**: their error-ratio thresholds (77.3 and 11.3, Known limitations) are set by one outlier normal
week and the alert cannot fire.

### Portfolio alert (one per meter, week and per-building check)

Fires when more buildings of a meter fire the same per-building check in one week than they normally do (N, below).

## 3. How each threshold was set

All numbers: `configs/monitoring.yaml` (thresholds), `reports/phase3/calibration.json` (largest, second-largest and
median normal value, and their weeks, for every pooled threshold) and `reports/phase3/building_thresholds.json`
(every building's thresholds under both rules).

Normal weeks = the 25 weeks of 2017 H1, real data, nothing induced. 2017 H2 is never used to set a threshold, so the
real H2 weeks are an honest false-alarm test.

* **PSI: not calibrated.** The industry rule of thumb (from credit scoring / model-risk practice): below 0.1 no
  meaningful shift, 0.1–0.25 moderate, 0.25 and above significant. Used for each feature's `status` and the alert
  severity only (section 5 shows why it cannot raise alerts).
* **Every other detector: calibrated on the normal weeks with one rule, applied the same way everywhere** (pooled per
  meter × feature, per building for the per-building checks). Two rules were compared on exactly the same values:

  | Rule | Threshold | Normal H1 weeks that alert |
  |---|---|---|
  | **A (chosen)** | largest normal week × 1.05 | none, by construction |
  | B | second-largest normal week × 1.05 | the largest week of each detector (one outlier week cannot set the threshold) |

  The comparison and the reasons for A are in section 5.
* **Data quality: never below 24 h.** The run threshold is the building's own normal run (rule A: longest, rule B:
  second-longest) + 1 h, but at least 24 h (owner decision). Without the floor a building that was complete in H1 had
  a 1 h threshold and every single missing hour alerted. A building that was already broken for a full normal week
  gets 169 h and cannot alert.
* **Level, schedule, building error: per building**, from the building's own normal weeks. A building needs ≥ 10 valid
  normal weeks, otherwise it is not monitored by that check (electricity: level 1,337 of 1,578 buildings monitored,
  schedule 1,338, error 1,498; all meters in `configs/monitoring.yaml` `building_checks_summary`).
* **Portfolio N: the rule applied to the 25 weekly counts of firing buildings, counted leave-one-week-out**: week i
  is checked against per-building thresholds calibrated on the other 24 weeks. Counting in-sample would always give
  0 under rule A, because each building's threshold sits above all of its own calibration weeks; N would be 0 and one
  building would raise a portfolio alert (it did in a first version: 183 of 208 meter-weeks). Electricity N (rule A):
  level 98, schedule 150, error 99, data quality 156 buildings.
* **Site weather: rule A per site and feature** on the site's 25 normal H1 weeks (`reports/phase3/site_thresholds.json`,
  both rules). Air-temperature thresholds range from 0.44 (Fox) to 0.71 (Crow, Moose); Bobcat, the only solar site, 0.54.
* **Dead meter: not calibrated** (> 90 % of the week's hours, `configs/monitoring.yaml` `dead_meter_min_hours: 152`).
* **Streaks for the actions**: `retrain_candidate` 2 weeks in a row (`retrain_persist_weeks`), `investigate_building`
  3 weeks in a row (`investigate_persist_weeks`); fixed (owner decision), not calibrated.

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
also fire on the real data in the same week (same meter, and for per-building alerts the same building and check:
`also_in_none: false`). Delays are in days but move in steps of 7, because the windows are weekly (0 d = caught in the
week the drift starts). "M2 error" = median per-building nMAE on the series the scenario changed, drifted copy vs
real data, over the same buildings and hours.

### Rule A vs rule B

**Meter-level detection** (a pooled detector or a portfolio alert; days from the drift start, — = not detected):

| Meter | heatwave A / B | sensor_fault A / B | new_equipment A / B | schedule_change A / B |
|---|---|---|---|---|
| electricity | 0 / 0 | — / — | — / 0 (error ratio) | — / — |
| chilledwater | — / 0 | — / — | 14 / 14 | — / — |
| steam | — / 0 (error ratio) | — / — | 63 / 7 | 35 (portfolio) / — |
| hotwater | 0 / 0 | — / — | — / 0 | — / 0 (portfolio) |
| gas | 7 / 0 | 7 (portfolio) / — | — / — | — / — |
| water | 7 / 0 | no fault | — / — | — / — |
| irrigation | 0 (portfolio; KS 7) / 0 | no fault | — / — | 49 (portfolio) / — |
| solar | — / — | no fault | — / — | — / — |
| **pairs detected** | **5 / 7** | **1 / 0** | **2 / 4** | **2 / 1** |

**False alarms on the real 2017 H2 weeks** (26 weeks per meter; not used for calibration):

| | Rule A | Rule B | B vs A |
|---|---|---|---|
| Pooled detectors (KS + prediction PSI + error ratio), meter-weeks alerting, of 624 | 34 | 68 | × 2.0 |
| Portfolio, meter-weeks alerting, of 208 | 74 | 78 | × 1.05 |
| Data quality, building-weeks alerting | 2,822 | 3,359 | × 1.19 |
| Level, building-weeks alerting | 5,720 | 8,443 | × 1.48 |
| Schedule, building-weeks alerting | 2,401 | 4,865 | × 2.03 |
| Building error, building-weeks alerting | 3,544 | 5,922 | × 1.67 |
| Normal H1 weeks with any alert, per meter | 0 | 12–25 of 25 (solar 3) | |

Per meter (rule A), H2 weeks of 26 with an alert: KS / prediction PSI / error ratio / portfolio:
electricity 3 / 0 / 0 / 23, chilledwater 9 / 3 / 1 / 4, steam 1 / 0 / 0 / 19, hotwater 3 / 0 / 0 / 18,
gas 0 / 0 / 0 / 0, water 1 / 2 / 2 / 6, irrigation 2 / 0 / 2 / 4, solar 5 / 0 / 0 / 0
(rule B: electricity 6 / 1 / 0 / 24, chilledwater 10 / 3 / 1 / 5, steam 7 / 1 / 7 / 20, hotwater 5 / 0 / 0 / 15,
gas 3 / 0 / 0 / 2, water 3 / 3 / 3 / 6, irrigation 5 / 0 / 2 / 6, solar 8 / 0 / 0 / 0).

**Recommendation: rule A, applied to every detector** (`configs/monitoring.yaml` `rule: A`). Rule B detects 12
meter-scenario pairs instead of 10 and catches new_equipment sooner on steam (7 d vs 63 d), but doubles the pooled
false alarms (34 → 68 meter-weeks) and raises every per-building false-alarm count by 19–103 %. What B gains is the
heatwave on chilledwater and steam, where Model 2's error rose by only 2.1 % and 1.9 % in the first week, and
new_equipment on electricity and hotwater, where the error was back to normal (+0.1 %, +0.0 %) over the period
("Why Model 2's error hides lasting changes" below). The portfolio alert, which costs most false alarms, is barely affected by the rule.

**Gas and solar are kept** under both rules. Their error-ratio thresholds stay unusable: gas 77.3 (A) / 26.4 (B),
solar 11.3 / 4.5, against a median normal week of about 1. Gas has one H1 week (2017-01-16) at 73.6 and another
(2017-03-13) at 25.1, so removing the single largest week does not help. Solar has 5 buildings.

### Data-quality monitors with the 24 h floor (real 2017 H2)

| Meter | building-weeks observed | alerting, rule A | alerting, rule B |
|---|---|---|---|
| electricity | 38,571 | 922 (2.4 %) | 1,098 (2.8 %) |
| chilledwater | 14,083 | 517 (3.7 %) | 567 (4.0 %) |
| steam | 8,879 | 547 (6.2 %) | 636 (7.2 %) |
| hotwater | 4,679 | 383 (8.2 %) | 471 (10.1 %) |
| gas | 4,548 | 90 (2.0 %) | 133 (2.9 %) |
| water | 3,667 | 267 (7.3 %) | 316 (8.6 %) |
| irrigation | 893 | 96 (10.8 %) | 138 (15.5 %) |
| solar | 104 | 0 | 0 |

Before the floor (round 1): 2,133 alerts on electricity. Every meter except solar still has some building alerting in
every H2 week (data-quality weeks 25–26 of 26), so a meter-level "data quality" flag is always on; the per-building
list is the useful output. sensor_fault is still caught on 5 of 5 faulted meters (first week for the zero run on
electricity and chilledwater, second week for the missing run on steam, hotwater and gas); steam's zero week is not
attributable because the real data has a zero run there too.

### Normal weeks: why PSI does not raise alerts

Weeks with any feature PSI ≥ 0.1 / ≥ 0.25 (H1 of 25, H2 of 26): electricity 21 / 13, 22 / 7; chilledwater 24 / 12,
24 / 10; steam 25 / 19, 26 / 25; hotwater 23 / 17, 25 / 18; gas 25 / 25, 26 / 24; water 25 / 22, 26 / 23;
irrigation 25 / 24, 26 / 25; solar 25 / 25, 26 / 26. One week of weather never looks like five weeks of last year's
weather, and PSI on 10⁵ autocorrelated hourly values is large even then. The bands come from credit scoring, where a
window is a large population of independent applicants, not one week of a time series.

### Per-building checks: affected buildings caught vs unaffected buildings alerting (rule A)

"Caught" = the building fires an attributable alert of that check during the drift period. "Unaffected alerting" =
buildings the scenario did not touch that fire the check at least once in the same weeks (real alerts, not caused by
the scenario). "Weekly rate" = share of buildings firing in an average week of the drift period, affected vs
unaffected: this is what a live monitor sees, because it cannot subtract the real data.

**new_equipment** (+30 % from 2017-09-04, 10 % of buildings)

| Meter | level: caught | level: unaffected alerting | level: weekly rate affected / unaffected | median delay |
|---|---|---|---|---|
| electricity | 78 / 159 | 549 / 1,419 | 36.3 % / 9.5 % | 0 d |
| chilledwater | 5 / 54 | 211 / 501 | 4.1 % / 7.3 % | 84 d |
| steam | 14 / 37 | 134 / 333 | 11.6 % / 8.6 % | 18 d |
| hotwater | 2 / 15 | 47 / 170 | 4.7 % / 5.6 % | 46 d |
| gas | 2 / 18 | 23 / 159 | 4.6 % / 1.8 % | 52 d |
| water | 5 / 16 | 62 / 130 | 14.3 % / 6.7 % | 63 d |
| irrigation | 1 / 5 | 4 / 32 | 3.5 % / 1.7 % | 84 d |

The level check sees the +30 % clearly on electricity only. A 30 % step is a log change of 0.26; the median
per-building level threshold is 0.33 on electricity (× 1.39) and 0.79–6.4 on the other meters (× 2.2 to × 610),
because those buildings' use already differs that much from the same weeks of 2016 in a normal week. The schedule
and data-quality checks catch 0 affected buildings, as they should (the schedule did not change).

**schedule_change** (weekends = weekday mean, from 2017-10-02, 10 % of buildings)

| Meter | schedule: caught | schedule: unaffected alerting | schedule: weekly rate affected / unaffected | median delay | any check: caught |
|---|---|---|---|---|---|
| electricity | 38 / 156 | 387 / 1,422 | 17.7 % / 3.6 % | 0 d | 58 / 156 |
| chilledwater | 4 / 60 | 147 / 495 | 3.1 % / 4.0 % | 10 d | 16 / 60 |
| steam | 0 / 39 | 101 / 331 | 0.6 % / 4.4 % | — | 4 / 39 |
| hotwater | 1 / 20 | 44 / 165 | 1.9 % / 3.8 % | 77 d | 3 / 20 |
| gas | 3 / 21 | 38 / 156 | 9.9 % / 4.7 % | 0 d | 4 / 21 |
| water | 4 / 12 | 34 / 134 | 33.3 % / 2.5 % | 0 d | 6 / 12 |
| irrigation | 0 / 8 | 2 / 29 | 0 % / 1.1 % | — | 1 / 8 |

The schedule check separates affected from unaffected buildings on electricity (17.7 % vs 3.6 % a week) and water
(33.3 % vs 2.5 %). On chilledwater, steam and hotwater the affected buildings fire it *less* often than the others:
these meters (heating and cooling plants) barely differ between weekdays and weekends, so setting weekends to the
weekday mean changes little, and smooths the week.

**sensor_fault**: data quality catches 5 / 5 faulted buildings (0 d electricity, chilledwater; 7 d steam, hotwater,
gas). Level, schedule and building error catch 0 / 5: a meter reading 0 or nothing has no level or error to compare.
Unaffected buildings firing data quality in the same 3 weeks: 34 / 1,577 electricity, 16 / 554 chilledwater, 20 / 369
steam, 31 / 184 hotwater, 9 / 176 gas.
The electricity building, Lamb_assembly_Rosa, was drawn by the scenario's fixed seed (20170702); Model 1 flags it "check data" (intensity far above its peers), which does not affect this demonstration because the injected fault replaces its readings and the data-quality check looks only at runs of zero, stuck or missing hours.

**heatwave** affects every building of every meter (weather), so there is no unaffected group; the per-building
error check fires attributably on 6 / 1,578 electricity, 3 / 370 steam, 1 / 185 hotwater, 1 / 177 gas, 9 / 146 water
and 1 / 37 irrigation buildings, and level and schedule on none.

**Portfolio alerts** (attributable, rule A): heatwave irrigation 0 d (error); sensor_fault gas 7 d (data quality);
new_equipment steam 63 d (level); schedule_change steam 35 d, irrigation 49 d. On electricity the portfolio level
check never fires attributably, because it already fires in 23 of 26 real H2 weeks: up to 288 electricity buildings
a week differ from the same weeks of 2016 by more than their H1 weeks did (N = 98). Whether that is a real
change between 2016 and 2017 H2 or a seasonal effect the winter/spring calibration weeks do not cover cannot be told
from the data (open question 2).

### Model 2's error on the affected series

| Scenario | first week | whole drift period |
|---|---|---|
| heatwave (3 weeks) | +0.5 % electricity … +12.7 % solar | +1.0 % electricity, +3.3 % chilledwater, +8.9 % water, +14.6 % solar, +2.5 % irrigation, ≈ 0 others |
| sensor_fault | not measurable (readings 0 or missing) | |
| new_equipment | +11.2 % electricity, +12.5 % steam, +7.2 % irrigation, +4.9 % gas | −0.3 % … +0.8 % on every meter |
| schedule_change | −3.3 % electricity … −25.3 % gas (irrigation +15.6 %) | −3.4 % electricity … −15.2 % gas |

### Summary (rule A)

| Scenario | Caught at meter level | Caught per building | M2 error (affected series) |
|---|---|---|---|
| none (real H2) | false alarms: pooled 34 of 624 meter-weeks, portfolio 74 of 208, site weather 30 of 494 site-weeks | data quality 2.0–10.8 % of building-weeks per meter; dead meters 6.5–76.7 % (real broken meters) | — |
| heatwave | 7 of 8 meters (KS or site weather), 0–14 d: chilledwater now in week 0 (site weather), steam 14 d (site weather); **not solar** | building error on 21 buildings | +1 % … +15 % |
| sensor_fault | gas only (portfolio, 7 d); **no pooled detector** | **data quality 5 of 5, 0–7 d; dead meter 5 of 5 flagged in all 3 fault weeks** (3 attributable, gas now week 0) | not measurable |
| new_equipment | chilledwater 14 d (KS), steam 63 d (prediction PSI + portfolio) | level: 78 of 159 electricity buildings (week 0); 1–14 per other meter | +11 % first week, then ≈ 0 |
| schedule_change | steam 35 d, irrigation 49 d (portfolio) | schedule: 38 of 156 electricity, 4 of 12 water, 3 of 21 gas; little elsewhere | negative (−3 % … −15 %) |

Still undetected at meter level (pooled, portfolio or site weather): heatwave on solar; new_equipment on electricity,
hotwater, gas, water, irrigation and solar (solar is not changed); schedule_change on six meters. Solar raises no
alert in any scenario. Per meter and counting the per-building checks, every tested meter-scenario pair is caught
except the heatwave on solar (`reports/phase3/figures/summary_grid.png`).

### Site weather, dead meters and recommended actions (added 2026-11-25)

The existing detectors, thresholds and alerts did not change (every value of the served windows is identical; only
fields were added). What the new checks add, rule A:

**Site weather.** Real H2: 30 of 494 site-weeks alert (6.1 %); some site alerts in 14 of 26 weeks. By feature: dew
point 20, air temperature 7, wind 3, cloud cover 3. Per meter, H2 weeks with a site alert at one of its sites:
electricity 14, chilledwater 13, hotwater 9, gas 8, steam 7, water 7, solar 5, irrigation 2 (of 26). H1: 0 by
construction. Heatwave (+4 °C at all 19 sites), sites with an attributable air-temperature alert: week 1 Bear, Swan;
week 2 Bear, Gator, Lamb, Panther, Swan; week 3 Bear, Bull, Gator, Panther, Swan; at most 5 of 19 sites in any week.

| Meter | heatwave before | heatwave now | how |
|---|---|---|---|
| chilledwater | not caught | **week 0** | site weather (Swan) |
| steam | week 0, building error only | week 0; site weather 14 d | meter-level now caught by site weather |
| solar | not caught | **not caught** | Bobcat's air-temperature KS reaches 0.43, 0.79 of its threshold 0.54 (week 1) |

**Dead meters in the real data** (`reports/phase3/dead_meters.csv`: one row per building-meter and year with dead
weeks, first/last dead week, dead all year, no reading all year). Weeks fully inside the year (2016: 51, 2017: 52).

| Meter | building-meters | 2016: with a dead week | 2016: dead all year (no reading at all) | 2016: dead building-weeks | 2017: with a dead week | 2017: dead all year (no reading at all) | 2017: dead building-weeks |
|---|---|---|---|---|---|---|---|
| electricity | 1,578 | 438 | 47 (46) | 7,100 of 80,478 (8.8%) | 274 | 33 (31) | 5,058 of 82,056 (6.2%) |
| chilledwater | 555 | 321 | 49 (34) | 5,762 of 28,305 (20.4%) | 229 | 16 (7) | 3,949 of 28,860 (13.7%) |
| steam | 370 | 197 | 39 (33) | 3,656 of 18,870 (19.4%) | 131 | 25 (19) | 2,907 of 19,240 (15.1%) |
| hotwater | 185 | 126 | 28 (17) | 2,912 of 9,435 (30.9%) | 117 | 9 (2) | 2,390 of 9,620 (24.8%) |
| gas | 177 | 81 | 14 (7) | 1,408 of 9,027 (15.6%) | 132 | 7 (0) | 2,089 of 9,204 (22.7%) |
| water | 146 | 82 | 21 (3) | 1,956 of 7,446 (26.3%) | 103 | 19 (2) | 1,738 of 7,592 (22.9%) |
| irrigation | 37 | 37 | 19 (0) | 1,320 of 1,887 (70.0%) | 35 | 19 (1) | 1,385 of 1,924 (72.0%) |
| solar | 5 | 4 | 1 (1) | 76 of 255 (29.8%) | 5 | 1 (1) | 92 of 260 (35.4%) |
| **all** | **3,053** | **1,286** | **218 (141)** | **24,190 of 155,703** | **1,026** | **129 (63)** | **19,608 of 158,756** |

Irrigation is mostly zero outside the watering season, so 70 % of its building-weeks are "dead" by this rule; a dead
irrigation meter in winter is usually not broken.

**The sensor_fault buildings** (`drift_summary.json` `sensor_fault_dead_meter`), dead-meter flag in the three fault
weeks (2017-08-14, -21, -28):

| Meter | Building | flagged dead in the fault weeks | real 2017 weeks dead (of 51) | attributable to the fault |
|---|---|---|---|---|
| electricity | Lamb_assembly_Rosa | 3 of 3 | 0 | 3 weeks |
| chilledwater | Fox_education_Kim | 3 of 3 | 0 | 3 weeks |
| gas | Lamb_assembly_Dudley | 3 of 3 | 21 (none in the fault weeks) | 3 weeks; first alert now week 0 (was 7 d) |
| steam | Hog_office_Guadalupe | 3 of 3 | 13 (incl. the fault weeks: dead 2017-06-26 … 2017-09-25) | 0: already dead in the real data |
| hotwater | Eagle_lodging_Blake | 3 of 3 | 51 (zero in every week of 2016 and 2017) | 0: already dead in the real data |

The two buildings that already read zero are now flagged in every fault week; before, their learned zero-run
threshold (169 h) could not fire. Because the real meter is just as dead in those weeks, the flag is real, not caused
by the scenario.

**Recommended actions** (rule of section 2; `drift_summary.json` `false_alarms.H2_headline.<action>_weeks|_alerts`
and `scenarios.<name>.actions`). Real 2017 H2, weeks with the action (of 26) / alerts:

| Meter | check_meter | monitor | investigate_building | retrain_candidate |
|---|---|---|---|---|
| electricity | 26 / 3,442 | 26 / 4,357 | 24 / 2,152 | 0 / 0 |
| chilledwater | 26 / 2,090 | 26 / 1,448 | 24 / 356 | 0 / 0 |
| steam | 26 / 2,100 | 26 / 1,166 | 24 / 624 | 0 / 0 |
| hotwater | 26 / 1,668 | 26 / 572 | 24 / 218 | 0 / 0 |
| gas | 26 / 796 | 26 / 303 | 21 / 70 | 0 / 0 |
| water | 26 / 1,097 | 26 / 501 | 24 / 47 | 1 / 1 |
| irrigation | 26 / 784 | 20 / 64 | 1 / 3 | 1 / 1 |
| solar | 26 / 35 | 6 / 13 | 0 / 0 | 0 / 0 |

Normal H1 weeks: `check_meter` in 25 of 25 on every meter (dead meters are a fixed rule), every other action 0.
The two real `retrain_candidate` alerts: water 2017-12-25 (error ratio 2.97 after 2.00 on 2017-12-18; threshold
1.87) and irrigation 2017-09-04 (1.61 after 3.09; threshold 1.58). Chilledwater's error ratio fired once
(2017-11-20, 1.99), not twice in a row. 1,681 of electricity's 2,152 `investigate_building` alerts are level alerts:
buildings whose 2017 H2 use differs from 2016 week after week.

Scenarios, attributable alerts from the drift start (first day / weeks / alerts / buildings named):

| Scenario | Meter | check_meter | monitor | investigate_building | retrain_candidate |
|---|---|---|---|---|---|
| heatwave | electricity | — | 0 d / 4 / 20 / 7 | — | — |
| | chilledwater | — | 0 d / 3 / 6 / 0 (site alerts) | — | — |
| | steam | — | 0 d / 2 / 4 / 3 | — | — |
| | hotwater | — | 0 d / 3 / 5 / 1 | — | — |
| | gas | — | 7 d / 2 / 5 / 1 | — | — |
| | water | — | 0 d / 4 / 16 / 10 | — | — |
| | irrigation | — | 0 d / 3 / 6 / 1 | — | — |
| sensor_fault | electricity, chilledwater, gas | 0 d / 3 / 6 / 1 each | — | — | — |
| | steam, hotwater | 7 d / 2 / 2 / 1 each | — | — | — |
| new_equipment | electricity | — | 0 d / 17 / 251 / 78 | 0 d / 17 / 592 / 63 | — |
| | chilledwater | — | 0 d / 6 / 13 / 5 | — | — |
| | steam | — | 0 d / 12 / 30 / 12 | 0 d / 9 / 13 / 7 | — |
| | hotwater | — | 84 d / 3 / 3 / 3 | 7 d / 2 / 2 / 1 | — |
| | gas | — | 7 d / 3 / 3 / 2 | — | — |
| | water | — | 28 d / 9 / 11 / 5 | 14 d / 8 / 8 / 3 | — |
| | irrigation | — | 0 d / 2 / 2 / 2 | — | — |
| schedule_change | electricity | 14 d / 1 / 1 / 1 | 0 d / 13 / 148 / 56 | 7 d / 12 / 269 / 38 | — |
| | chilledwater | — | 0 d / 12 / 24 / 15 | 14 d / 8 / 9 / 3 | — |
| | steam | — | 7 d / 4 / 7 / 4 | — | — |
| | hotwater | — | 70 d / 3 / 4 / 3 | 77 d / 1 / 1 / 1 | — |
| | gas | — | 0 d / 5 / 8 / 4 | 14 d / 11 / 20 / 2 | — |
| | water | — | 0 d / 5 / 16 / 6 | 14 d / 11 / 48 / 6 | — |
| | irrigation | 0 d / 12 / 13 / 1 | — | — | — |

Solar: nothing in any scenario. **No scenario produces a `retrain_candidate` on any meter**: the pooled error ratio
never fires two weeks running in an induced drift, because Model 2 rescales by the last 168 hours and its error is
back to normal after one week ("Why Model 2's error hides lasting changes" below). The lasting changes show up as
`investigate_building` instead, on the buildings that changed (an `investigate_building` "weeks" count includes
weeks in which the change continues).

### Why Model 2's error hides lasting changes, and why levels are watched directly

Model 2 does not forecast kilowatt-hours directly. For every forecast it first divides the building's recent
readings by the building's **average over the last 168 hours** (one week), forecasts that scaled shape, and multiplies
back by the same average. That is what lets one model serve a small office and a hospital.

The consequence for monitoring: when a building permanently starts using 30 % more (new equipment), the first week's
forecasts are made with a weekly average that still comes from the old level, so they are too low and the error
rises (+11.2 % on electricity, +12.5 % on steam in the first week). One week later the 168-hour average already
contains only new-level readings. The model now scales everything by the new level and is as accurate as before
(+0.1 % electricity over the whole period). The model has **corrected itself**, and so its error looks normal again,
although the building is using 30 % more energy than before, every week, until the end of the year.

So the error ratio, the usual sign of concept drift, answers *"can Model 2 still forecast the next hour?"*. For
lasting level changes the answer is yes after one week, which is good for forecasting but means the error cannot
tell anyone that consumption has changed. The schedule change shows the same thing in another form: the error *fell*
(−3 % … −15 %), because a building that runs its weekends like weekdays is easier to forecast.

That is why the consumption level itself is monitored: the **level check** compares each building's weekly use with
the same weeks of the previous year, which does not adapt, so a +30 % step stays visible for as long as it lasts
(electricity: 36 % of the affected buildings fire it in an average week, against 9.5 % of the others). The **schedule
check** does the same for the weekend/weekday pattern. For the energy manager these are the useful alarms: a building
that suddenly uses 30 % more is worth a visit even if the forecast is fine.

## 6. Same-weeks reference vs whole-year reference

The same pooled detectors with the whole of 2016 as reference (thresholds calibrated on H1 the same way with rule A,
`configs/monitoring.yaml` `full_year`; the per-building checks use the same-weeks reference only):

* **Normal-week values are much larger.** Steam, largest H1 value: air-temperature KS 0.57 (same-weeks reference 0.37),
  consumption KS 0.50 (0.27), prediction PSI 1.52 (0.47).
* **More false alarms in H2** (weeks of 26, KS): electricity 9 (same-weeks 3), hotwater 13 (3), water 11 (1),
  irrigation 6 (2); prediction PSI electricity 2 (0). Chilledwater has fewer (5 vs 9). H1 is winter and spring, so its
  thresholds do not cover summer weeks, which then look "drifted" against the year.
* **The heatwave is caught on all 8 meters in week 0** (same-weeks: 5 of 8, 0–7 d). A +4 °C July sits at the edge of
  the whole-year distribution, beyond anything in the winter/spring calibration weeks. This is partly the same
  seasonal effect that causes the false alarms, not better detection.
* new_equipment: not detected by a pooled detector on any meter (same-weeks: 2).

## Known limitations

Rule A is final for this phase; nothing below is fixed by changing a threshold rule (section 5 compares A and B).

* **`retrain_candidate` almost never fires, and never in a scenario.** It needs the meter's pooled error ratio two
  weeks in a row: on real H2 that happened once on water and once on irrigation, and in none of the 27 tested
  meter-scenario pairs (Model 2's rescaling hides lasting changes from its error after one week). **Gas and solar
  cannot reach it at all**: their error-ratio thresholds are 77.3 and 11.3 (one outlier normal week each), which no
  week crosses. A retraining decision for those two meters has to come from elsewhere (e.g. the
  `investigate_building` count, or a scheduled retrain).
* **`investigate_building` fires on most real H2 weeks** (21–24 of 26 on six meters; 2,152 electricity alerts,
  1,681 of them level). It names buildings whose use differs lastingly from the same weeks of 2016, which is real
  but needs ranking (e.g. by kWh) before it goes to a person.
* **Dead meters are frequent in the real data**: 6.2 % of electricity building-weeks in 2017, up to 72 % on
  irrigation (seasonal zeros). The flag is a fixed rule and is right about the readings; whether the meter is broken
  or the equipment is off needs a person. 63 building-meters sent no reading at all in 2017; they are flagged every week.
* **Meters dead all of 2016 that report zeros are inside Model 1 and, slightly, Model 2** (`scripts/dead_meters_in_models.py`, `reports/phase3/dead_meters_in_models.{json,csv}`; set = building-meters dead (≥ 152 of 168 h zero or missing) in every 2016 week that report zeros, not gaps). There are 66
  such building-meters (chilledwater 15, water 16, irrigation 13, hotwater 10, gas 7, steam 5). **Model 1** ranked
  all 66 (zeros are valid daily totals: 61 had intensity exactly 0; 63 `efficient`, 2 `uncertain`, 1 `typical`, in 26
  peer groups with 490 other building-meters). **Fixed 2026-11-27**: Model 1 now bands every meter dead all of 2016 or
  with intensity 0 (71, these 66 included) `check_data` (reason `no_valid_readings`) and keeps it out of the peer
  groups (`docs/model_cards/M1_efficiency.md`). **Model 2** (per meter) takes training rows from
  only 7 of them (59 fail the past-168-h mean > 1e-3 rule). Their share of the h1 sample: chilledwater 0.05 %,
  gas 0.52 %, hotwater 0.72 %, irrigation 9.1 %, steam and water 0. Electricity has none. Model 2: report only,
  unchanged; noted as limitations in `docs/model_cards/M1_efficiency.md`, `M2_prediction.md` and
  `M2_prediction_meters.md`.
* **Site weather alerts on real weeks**: 30 of 494 H2 site-weeks (6.1 %), mostly dew point (20). One year of
  same-week reference makes a humid or calm week look drifted. Site alerts are `monitor` only.
* **High-variability meters.** Thresholds are set by the largest normal week, so a meter whose normal weeks already
  vary a lot gets thresholds that only large changes cross. Median per-building level threshold (rule A, weekly use ÷
  the same 2016 weeks): electricity × 1.39, steam × 2.2, chilledwater × 3.0, water × 4.2, hotwater × 5.1, irrigation
  × 8.6, gas × 610. A +30 % step is therefore visible per building on electricity (78 of 159 affected buildings) and
  hardly elsewhere (1–14 per meter). Gas's error-ratio threshold is 77.3 (one normal week at 73.6), so its
  performance detector cannot fire. The pooled detectors are also weaker where one week of a few hundred buildings
  is noisy: on chilledwater and steam the pooled air-temperature KS stays just under the threshold; the site weather
  check now catches the heatwave there (week 0 and 14 d).
* **Solar.** 5 buildings at one site, 21.7 % of readings missing, and generation, not consumption. No scenario raises
  a solar alert; the heatwave stays at 0.79 of Bobcat's site threshold. Its thresholds are too wide to mean anything: error ratio 11.3, level × 257, and per-building
  checks run on 3 of the 5 buildings (fewer than 10 valid normal weeks for the others). Solar results are reported
  for completeness only.
* **Portfolio alert: experimental, not part of the alert feed.** It counts buildings that fire a per-building check
  and alerts above N (leave-one-week-out on H1). On the real 2017 H2 weeks it fires in 74 of 208 meter-weeks,
  including the electricity level check in 23 of 26 weeks (up to 288 buildings against N = 98), steam 19 and hotwater
  18. It caught 5 meter-scenario pairs, each also caught by a per-building check in the same or an earlier week. The dashboard
  should show it as context ("N buildings changed this week") and never as an alert; `alerts[].scope == "portfolio"`
  identifies it in the JSON.
* **Data-quality alert rates.** With the 24 h minimum, 2.0 % (gas) to 10.8 % (irrigation) of real H2 building-weeks
  alert (electricity 2.4 %: 922 building-weeks, about 35 buildings a week). These are real gaps, zeros and stuck
  meters, not model errors, but every meter except solar has at least one alerting building in nearly every week,
  so a meter-level "data quality" flag is always on. The useful output is the per-building list, ranked or grouped
  by building. A building that was already broken for a whole normal H1 week has a 169 h threshold and can never alert.
* **Per-building false alarms.** Real H2 building-weeks alerting (rule A): level 5,720, building error 3,544,
  schedule 2,401. A week of one building is noisy; these checks name candidates to look at, they do not prove drift.
* **Weekly resolution.** Every delay is a multiple of 7 days, and a drift that starts mid-week shows partly in two
  weeks.
* **One year of reference.** "Same weeks of 2016" is a single earlier year. A building that changed between 2016 and
  2017 looks drifted all of 2017, and the calibration weeks (winter and spring 2017) do not cover summer and autumn.

## Open questions

1. **Per-building false alarms are high on the real H2 weeks** (rule A): level 5,720, building error 3,544, data
   quality 2,822, schedule 2,401 building-weeks. As an alert feed for the energy manager they need ranking (e.g. by
   kWh), not one alert each.
2. **Electricity, steam and hotwater portfolio level alerts fire on most real H2 weeks** (23, 19 and 18 of 26).
   Real 2017 H2 differs from 2016 more than 2017 H1 did. Either buildings changed between 2016 and 2017 H2 (real
   drift, which the dashboard should show), or the H1 calibration weeks do not cover the summer/autumn variation. A
   calibration on a full normal year would separate the two; there is none (2016 is the reference, 2017 H2 the test).
3. **Gas and solar error-ratio thresholds are unusable under both rules** (gas 77.3 / 26.4, solar 11.3 / 4.5).
4. Hour of day and day of week are listed as inputs, but a week always has the same calendar, so their drift is ≈ 0 by
   construction. Their small KS thresholds come from the share of missing hours.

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

**The exception: `POST /api/v1/monitoring/check`** runs the per-building and site checks on one building-week sent
by the caller (`monitoring/live.py`). It needs no history beyond what Vercel already ships: the 2016 reference level
and weekend/weekday ratio come from `unified/building_daily.parquet` (daily totals and observed hours, which equal the
hourly sums exactly, so the window must start at midnight), the site reference from `unified/weather_hourly.parquet`,
the thresholds from `reports/phase3/{building,site}_thresholds.json`, `live_reference.json` (each building's 2017 H1
Model 2 error) and `configs/monitoring.yaml`. Measured locally: 0.11 s for the first request, 0.02 s after. The
pooled detectors and the portfolio alert need every building of the meter and are not computed there. A test
(`tests/unit/test_monitoring_check.py`, needs the DVC data) checks that the endpoint reproduces the batch values for
two building-weeks (electricity, and the steam sensor_fault building) within 1e-3.

On Vercel `drift_results.json` (15.1 MB) is stored gzipped (0.93 MB; `deployment/vercel/fetch_data.py` `GZIP`, md5
checked before compressing); the API reads `drift_results.json.gz` when the plain file is absent.

## 8. Hand-off for Person B: drifted datasets for retraining (v2)

When a retraining starts, and why the v2 demo starts from an operator decision: section 12.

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
  "scenario": "new_equipment",
  "drift_start": "2017-09-04",
  "windows": [
    {
      "week_start": "2017-09-04",
      "meter": "steam",
      "buildings_observed": 349,
      "features": [
        {"name": "airTemperature", "psi": 0.04, "ks_stat": 0.03, "ks_p": 0.21, "status": "ok", "ks_threshold": 0.41}
      ],
      "prediction_psi": 0.02,
      "error_ratio": 1.05,
      "error": 0.163,
      "data_quality": [
        {"building_id": "Bear_assembly_Angel", "check": "stuck_value", "hours": 168, "threshold": 25}
      ],
      "buildings_firing": {"level": 35, "schedule": 12, "error": 20, "data_quality": 9},
      "building_alerts_shared_with_none": 40,
      "alerts": [
        {"type": "data_drift", "scope": "meter", "feature": "airTemperature", "severity": "moderate",
         "message": "Air temperature has shifted from the same weeks of 2016 (KS 0.45 above 0.41; PSI 0.18).",
         "also_in_none": false},
        {"type": "data_drift", "scope": "building", "check": "level", "building_id": "Hog_office_Lisa",
         "feature": null, "severity": "moderate", "value": 0.27, "threshold": 0.21,
         "message": "Hog_office_Lisa: weekly use 1.31 x the same weeks of 2016 (threshold x1.23 or /1.23).",
         "also_in_none": false},
        {"type": "data_drift", "scope": "portfolio", "check": "level", "feature": null, "severity": "significant",
         "value": 35, "threshold": 30, "message": "35 steam buildings fire the level check this week (normal at most 30).",
         "also_in_none": false}
      ]
    }
  ],
  "summary": {
    "detected": true,
    "first_alert_week": "2017-09-04",
    "delay_days": 0,
    "detectors_fired": ["data_drift", "prediction_drift"],
    "checks_fired": ["building:level", "meter:prediction_drift", "portfolio:level"],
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
    "data_quality_per_building": true,
    "dq_min_run_hours": 24,
    "building_checks": {"level": {"median": 0.79, "buildings_monitored": 317}},
    "portfolio": {"level": 30, "schedule": 62, "error": 43, "data_quality": 67}
  }
}
```

The values above are an example. Field rules (agreed): `scenario` ∈ none, heatwave, sensor_fault, new_equipment,
schedule_change; `drift_start` = the scenario's start date, `null` for none; feature `status` ∈ ok / moderate /
significant (PSI bands); alert `type` ∈ data_drift / prediction_drift / performance_drift / data_quality; threshold
values come from `configs/monitoring.yaml`.

**Every field added to the agreed format (all additions; nothing removed or renamed).**

Round 1:

* `features[].ks_threshold`: the KS threshold for that feature; the alert compares against it. `thresholds.ks_stat`
  is the largest of them.
* `data_quality[].threshold`: that building's threshold. `thresholds.stuck_hours` / `zero_run_hours` /
  `missing_run_hours` are the median over the meter's buildings.
* `thresholds.ks_stat_by_feature`, `thresholds.prediction_psi`, `thresholds.data_quality_per_building`.
* `alerts[].also_in_none` (scenarios only): the same alert fires in the real data that week (same meter; for
  per-building alerts the same building and check), so the scenario did not cause it. `summary` counts only alerts
  with `also_in_none: false`.
* `alerts[].building_id` (per-building alerts); `windows[].error` (the error the ratio is built from);
  `summary.max_error_increase_vs_none` (largest weekly Model 2 error relative to the same week of the real data, − 1).

Round 2 (this change):

* `windows[].buildings_observed`: buildings of the meter with at least one reading that week.
* `windows[].buildings_firing`: `{level, schedule, error, data_quality}` = how many buildings fire each
  per-building check that week (what the portfolio alert compares with `thresholds.portfolio`).
* `windows[].building_alerts_shared_with_none` (scenarios only): number of per-building alerts left out of this
  window's `alerts` because they are identical to the real data's (`also_in_none: true`); they are listed once, in
  the `none` window of the same week. Pooled and portfolio alerts are always listed.
* `alerts[].scope` ∈ `meter` (pooled detectors) / `building` (one building) / `portfolio` (count of buildings). **Portfolio alerts are experimental: show them as context, not in the alert feed** (Known limitations).
* `alerts[].check` (building and portfolio alerts) ∈ `stuck_value`, `zero_run`, `missing_run` (type data_quality),
  `level`, `schedule` (type data_drift), `error` (type performance_drift); for portfolio also `data_quality`.
* `alerts[].value`, `alerts[].threshold` (building and portfolio alerts): the measured value and its threshold
  (level: |log ratio|, schedule: change of the weekend/weekday ratio, error: ratio to own H1 error, data quality:
  hours, portfolio: number of buildings).
* `summary.checks_fired`: `"<scope>:<check, feature or type>"` for every attributable alert kind.
* `thresholds.dq_min_run_hours` (24), `thresholds.building_checks` (`{level|schedule|error: {median,
  buildings_monitored}}`), `thresholds.portfolio` (N per check).
* File level: `"rule"` (`A`). Per-building thresholds themselves are in `reports/phase3/building_thresholds.json`,
  not in the served file.

Round 3 (2026-11-25):

* `alerts[].recommended_action` ∈ `check_meter` / `monitor` / `investigate_building` / `retrain_candidate` on every
  alert (rule in section 2; `investigate_building` added 2026-11-26, when `retrain_candidate` was narrowed to the
  meter's error ratio 2 weeks in a row). A `POST /api/v1/monitoring/check` response only carries `check_meter` or
  `monitor`.
* `alerts[].scope` gains `site`: site weather alerts, with `check: "site_weather"`, `site_id`, `feature`, `value` (KS)
  and `threshold`; listed under every meter with a building at the site.
* `alerts[].check` gains `dead_meter` (type `data_quality`, scope `building`; `value` = zero-or-missing hours,
  `threshold` = 152). Dead-meter alerts also appear in `windows[].data_quality` with `check: "dead_meter"`.
* `windows[].site_weather`: per weather feature, the meter's site furthest above its threshold:
  `{"airTemperature": {"site_id": "Swan", "ks_over_threshold": 1.24}, ...}` (`null` when no site has a value).
* `windows[].site_alerts`: number of site alerts in the window; `windows[].dead_meters`: buildings of the meter
  that are dead that week (all of them, also in scenario windows).
* `building_alerts_shared_with_none` now also counts site alerts identical to the real data's (they are listed once,
  under `none`).
* `thresholds.site_weather_ks` (`{site: {feature: threshold}}` for the meter's sites) and
  `thresholds.dead_meter_min_hours` (152).
* File size 6.4 → 15.1 MB (19,257 dead-meter alerts, 6.2 MB); served gzipped on Vercel (section 7).

Round 4 (2026-11-27), ranking by energy impact, so the dashboard shows the top 10 per meter instead of hundreds:

* `windows[].top_by_energy_impact`: the 10 buildings of the meter-week with the most energy at stake, largest
  first, one row per building: `{"rank", "building_id", "energy_impact", "energy_impact_basis", "checks",
  "recommended_actions"}`. Ranked over all of the week's per-building alerts, including those listed only under
  `none` (`also_in_none`). Show this list per meter; the full `alerts` list stays for drill-down.
* `alerts[].energy_impact`, `alerts[].energy_impact_basis`, `alerts[].energy_impact_rank` on every per-building
  alert (all checks of one building share the value): energy at stake this week, in `windows[].energy_unit` per week.
  * `basis: "change"`: |this week's use − the same 2016 weeks' use (±2)|, both over hours with readings (≥ 50 %
    observed); more and less use count alike.
  * `basis: "unmeasured"`: the 2016 reference use, when this week has too few readings for a mean (dead or missing
    meter): energy no longer measured. Missing hours are never read as zero.
  * `null` (and no rank) when the building has no 2016 reference for these weeks.
* `windows[].energy_unit`: `kWh` for electricity and solar, `native` for the other meters (unit unconfirmed;
  `docs/DATA_CARD.md`). Impacts are ranked within one meter only and never added across meters.
* `windows[].buildings_alerting`: number of buildings with at least one per-building alert that week (the length of
  the list the top 10 is taken from).
* Measured (real 2017 H2, buildings with a per-building alert per week, median / max): electricity 318 / 560,
  chilledwater 90 / 305, steam 122 / 200, hotwater 76 / 106, gas 32 / 66, water 38 / 123, irrigation 26 / 33,
  solar 1 / 2. Of the real 2017 per-building alerts, 23,931 have basis `change`, 4,800 `unmeasured` and 5,016 no
  reference (not ranked). All other fields and values of the file are unchanged (checked against the previous file).
* What the ranking shows: energy at stake, not drift strength. Under new_equipment (+30 % in 159 electricity
  buildings) the affected buildings' level alerts rank in the top quarter (median rank at the 25th percentile of the
  week's alerting buildings, median 7,706 kWh/week at stake), but at most 1 of them reaches an electricity top 10:
  large real buildings with lasting changes dominate it (real H2 median of the #10: 58,426 kWh/week). To review one
  scenario, filter `alerts` on `also_in_none: false`, then sort by `energy_impact`.

**`POST /api/v1/monitoring/check`** (live check of one building-meter week). Request: `building_id`, `meter`
(default electricity), `window_start` (midnight, 2017-01-01 or later), `readings` (`[{timestamp, kwh}]`, at most 168,
missing or null hours stay missing), optional `weather` (`[{timestamp, airTemperature, dewTemperature, windSpeed,
cloudCoverage}]`, needed for the site check) and `forecasts` (`[{timestamp, kwh}]` Model 2 t+1 h, needed for the error
check). Same validation as the other `/api/v1` routes (hourly naive timestamps, no duplicates, nothing outside the
window: 422). Response:

```json
{
  "building_id": "Hog_office_Eloise", "meter": "electricity", "site_id": "Hog",
  "window_start": "2017-09-04T00:00:00", "window_end": "2017-09-10T23:00:00", "rule": "A",
  "reference": {"from": "2016-08-22", "to": "2016-09-25", "note": "same calendar weeks of 2016 +-2 weeks"},
  "scores": {"level_ratio": 1.341, "level_threshold_ratio": 1.1063, "schedule_change": -0.0109, "schedule_threshold": 0.034,
             "error_ratio": null, "error_threshold": 1.2361, "error_note": "not computed: send Model 2 t+1 h forecasts for the window",
             "stuck_hours": 0, "zero_run_hours": 0, "missing_run_hours": 0, "dq_thresholds_hours": {"stuck_value": 24, "zero_run": 24, "missing_run": 24},
             "dead_hours": 0, "dead_meter_min_hours": 152,
             "site_weather_ks": {"airTemperature": 0.3524, "dewTemperature": 0.4845, "windSpeed": 0.1905, "cloudCoverage": 0.1224},
             "site_weather_thresholds": {"airTemperature": 0.6713, "dewTemperature": 0.6661, "windSpeed": 0.345, "cloudCoverage": 0.6179},
             "site_weather_note": null},
  "alerts": [{"type": "data_drift", "scope": "building", "check": "level", "building_id": "Hog_office_Eloise",
              "feature": null, "severity": "moderate", "value": 0.2934, "threshold": 0.101,
              "message": "Hog_office_Eloise: weekly use 1.34 x the same weeks of 2016 (threshold x1.11 or /1.11).",
              "recommended_action": "monitor"}],
  "not_computed": "pooled meter-level detectors and the portfolio alert (they need every building of the meter)"
}
```

(Real response: Hog_office_Eloise's electricity readings of 2017-09-04 … 09-10 × 1.3 with the site weather, no
forecasts.) Errors: 404 unknown building or no thresholds for that meter, 422 invalid input, 503
reference files missing.

Windows: `none` holds the 25 H1 weeks (the calibration weeks) and the 26 H2 weeks; scenarios hold the 26 H2 weeks.
The H1 weeks are identical in every scenario because the drift is induced in H2 only.

File layout: `{"generated", "contract", "thresholds_config", "rule", "scenarios": {<name>: {"reference", "scenario",
"drift_start", "windows" (all meters), "by_meter": {<meter>: {"summary", "thresholds"}}}}}`. The endpoint picks the
meter's windows, summary and thresholds. Size: 6.4 MB (13.3 MB in round 1, before shared per-building alerts were
listed once).

## 10. Demo script (2 minutes)

Start: `.venv\Scripts\python.exe -m uvicorn src.green_building.api.app:app --port 8000`, then open the URLs below
(or `/docs`).

**Warm the site a few minutes before presenting.** On Vercel a cold start takes ~11 s and the first `/api` request
then waits ~8 s while the data files download (README section 10); each building's first hourly, prediction or
anomaly view adds 2–6 s of DagsHub reads. So 2–5 minutes before the demo, open the site, `/present`,
`/api/v1/monitoring?meter=electricity` and the buildings you will show; repeat views of a warm function take
0.01–0.6 s. Locally, the first request of each kind also loads its tables once.

1. **(0:00) The problem.** "Model 2 was trained on 2016. We check every week whether 2017 still looks like 2016,
   per meter, against the same weeks of 2016, so summer is compared with summer."
2. **(0:15) Normal weeks.** `/api/v1/monitoring?scenario=none&meter=electricity`. "25 normal H1 weeks set every
   threshold (largest week + 5 %), so they raise no alert. The real H2 weeks are the honest test: KS alerts in 3 of 26
   weeks, prediction and error 0. Data quality lists the 2.4 % of building-weeks with a meter stuck, zero or missing
   for 24 h or more."
3. **(0:35) Heatwave.** `scenario=heatwave&meter=electricity`. "+4 °C from 17 July: the temperature KS fires in
   week 0. Model 2's error rises only 1 %: it leans on the last hours' consumption."
4. **(0:55) Broken meter.** `scenario=sensor_fault&meter=electricity`. "One building reads 0 for a week. No pooled
   detector moves; one building among 1,578 changes no distribution. The per-building monitor names
   Lamb_assembly_Rosa in week 0: zero for 168 h, threshold 24 h."
5. **(1:15) New equipment.** `scenario=new_equipment&meter=electricity`. "+30 % in 10 % of buildings. Model 2's
   error goes up 11 % in the first week and then back to normal, because it rescales by the last week's average: it
   corrects itself and hides the change. So we watch the level against last year: 78 of the 159 buildings fire in
   week 0, and in an average week 36 % of affected buildings fire against 9.5 % of the others."
6. **(1:30) Live check, one building.** `POST /api/v1/monitoring/check` in `/docs` with the example body (one
   week of Hog_office_Eloise × 1.3): "the same per-building and site checks, on a week the caller sends, answered
   in a fraction of a second on Vercel: weekly use 1.34 x last year, threshold 1.11, action `monitor` (it becomes
   `investigate_building` after three weeks in a row; only the meter's own error two weeks running is a retrain
   trigger)."
   Or from the terminal, on a copy of real data, never touching it (4–7 s on this machine):
   `python scripts/drift_live_demo.py --scenario heatwave --size 4 --meter electricity --weeks 3` (site weather
   alerts for Bear, Gator, Lamb, Bull in weeks 1–3) or `--scenario sensor_fault --size 7 --meter gas --weeks 3`
   (`[CHECK METER] … dead meter, zero or missing in 168 of 168 hours` from week 1).
6b. **(1:40) On the site: MLOps tab → Induce drift** (`/#mlops`; the same live check, clicked instead of typed).
   It opens on the suggested example, Bear_assembly_Diana, electricity, week of 4 September 2017. That example is
   picked by `scripts/pick_drift_demo.py`: not "check data" on any meter, no alert on the real week, and every drift
   type at its default size raises one. Pick New equipment, size 30 %, "Run the drift check" (the site asks for the
   API key once). "The real week raises no alert; with +30 % the level check fires: weekly use 1.31 x the same weeks
   of 2016, threshold x1.11, action: keep watching." Switch to Heatwave (+4 °C: site weather alert), Sensor fault
   (stuck at 0 or missing: data-quality and dead-meter alerts, action: check the meter) and Schedule change
   (weekend = weekday: schedule alert). Everything is labelled "simulated drift"; the drift is applied to a copy in
   `monitoring/simulate.py`, never to the data. Below it, "Monitoring over time" shows, for the meter in the
   picker, the weeks of 2017 H2 in which each batch scenario raised alerts the real data does not, with the drift
   start outlined: monitoring, not one check.
7. **(1:45) Honest limits.** "Not caught at meter level: the heatwave on solar (site weather now catches chilledwater and steam), new
   equipment on six meters, the schedule change on six meters. The schedule check finds 38 of 156 electricity
   buildings. Portfolio level alerts fire in most real H2 weeks on electricity, steam and hotwater: 2017 H2 differs
   from 2016, and that is open."

## 11. Monitoring the live API

Every `/api/v1` request writes one JSON line to stdout (`src/green_building/api/v1/request_log.py`, a middleware in
`api/app.py`); Vercel collects stdout into the deployment's runtime logs.

Format (the line `tests/unit/test_api_request_log.py` checks, with a stubbed model; time and latency vary):

```json
{"event":"api_v1_request","ts":"<UTC, ms>","method":"POST","endpoint":"/api/v1/predict/energy","status":200,
 "latency_ms":<ms>,"building_id":"Bear_assembly_Jose","meter":"electricity","horizon":1,"model":"gba-prediction",
 "model_version":"v7","prediction":123.4568,"unit":"kWh"}
```

Always: `event`, `ts` (UTC), `method`, `endpoint` (path only), `status`, `latency_ms`. Added by the route when known:
`building_id`, `meter`, `horizon`, `model`, `model_version`, `prediction` (predict), `flagged_hours` (score/anomaly),
`alerts` (monitoring/check), `scenario` (GET monitoring). Fields outside this list are dropped. Never logged:
request or response bodies, query strings, headers (incl. `Authorization`), client addresses, environment or
paths. A request that fails validation (422) is logged with status and latency only. Test:
`tests/unit/test_api_request_log.py`.

Search in Vercel: `"event":"api_v1_request"`, then filter by `status` or `endpoint`.

## 12. When we retrain {#retrain}

Model 2 (one model per meter) is retrained in three cases. Every retrained version goes through the same gate before
it is served: `scripts/promote.py` runs the model's Part 1 quality gates and moves the Registry `production` alias
only when they all pass.

| | Trigger | Who decides | Signal in the alert output |
|---|---|---|---|
| (a) automatic | the meter's pooled error-ratio alert **2 weeks in a row** | the rule (section 2) | `recommended_action: "retrain_candidate"`, `scope: "meter"`, names the meter |
| (b) operator decision | many buildings of one meter with lasting changes, e.g. lasting level changes after new equipment | the energy manager / model owner, from the `investigate_building` alerts | `recommended_action: "investigate_building"` on building alerts; `windows[].top_by_energy_impact` ranks the buildings by energy at stake |
| (c) scheduled | every quarter, whatever the alerts say | calendar | none |

**(a) Automatic.** A model problem: Model 2 is worse than in every normal 2017 H1 week, twice running, on the
meter as a whole. Real 2017 H2: 2 alerts (water 2017-12-25, irrigation 2017-09-04). Gas and solar cannot reach it
(their thresholds are set by one outlier normal week, Known limitations).

**`retrain_candidate` never fired in any of the four scenarios, because Model 2 corrects itself.** It rescales every
forecast by the building's last 168 hours, so after a lasting change its error rises in the first week (+11.2 %
electricity, +12.5 % steam under new_equipment) and is back to normal one week later, before the second week the
rule needs ("Why Model 2's error hides lasting changes", section 5). The model still forecasts well; what changed is
the buildings' consumption, which the level and schedule checks see and the error does not.

**(b) Operator decision.** A lasting change on many buildings is a reason to retrain even when the error is fine:
the model was trained on 2016 behaviour, and its recommendations, baselines and peer comparisons describe buildings
that no longer behave that way. Signal: `investigate_building` (a building's level, schedule or own-error alert 3
weeks in a row) on a large part of one meter. Under new_equipment, electricity has `investigate_building` alerts from
the first day, in 17 weeks, 592 alerts naming 63 buildings (section 5). The decision is a person's: the rule cannot
tell a portfolio-wide retrofit (retrain) from many unrelated building changes (investigate the buildings). The
ranking by energy impact (section 9) puts the buildings that matter most at the top of that review.
**The v2 demo is triggered by (b)**: the operator sees the new_equipment `investigate_building` alerts and retrains
Model 2 on the drifted data (section 8), because (a) never fires in the scenarios.

**(c) Scheduled.** Every quarter, retrain each meter's Model 2 on the data up to the end of the quarter, so slow
changes that stay below every threshold do not accumulate. This is the policy; no scheduler exists in the repo yet.
The training code and split are unchanged (2016 train today); a scheduled run needs a time split that ends at the
quarter (section 8) and must pass `scripts/promote.py` like (a) and (b).

## 13. Live replay: gradual drift, verdict and quick retrain (site Prediction tab)

`POST /api/v1/live/step` replays the stored 2017 data hour by hour as if it were live (`src/green_building/live/`). The
server is stateless: the page holds the clock and the drift settings and asks for the next few hours.

**Simulated drift** (`live/factors.py`, `GET /api/v1/live/factors`) is applied to a copy, never to the data. Each factor
has an intensity, an onset and a ramp (sudden, or reaching full strength over hours to weeks). Factors can be combined.
Random parts come from a seeded stream indexed by absolute hour, so any window recomputes identically.

| Group | Factor | Kind |
|---|---|---|
| Weather | Warming trend, heatwave, cold snap, humidity rise | Data drift. Energy follows the building's own Model 4 card; humidity changes inputs only. |
| Occupancy and schedule | Longer operating hours, weekend use creeping up, new night shift | Concept drift |
| Equipment degradation | Base load creeping up, HVAC losing efficiency (stronger slope per degree-day) | Concept drift |
| New load | Equipment added: on a timer, cycling at random, in busy hours, or heat-driven | Concept drift |
| Usage change | Building repurposed: housing profile or round the clock, with the same daily total | Concept drift |
| Sensor and meter | Calibration bias, noise, stuck value, dropouts | Data quality |

The building's normal pattern (busy days and hours, night base load, busiest day) is learned from its real readings in
the 28 days before the first onset.

**Verdict.** The calibrated detectors run unchanged (`monitoring/live.check_week`, rule A): per-building data quality,
level, schedule and own forecast-error ratio, plus site weather KS. Each run covers the 168 h ending at four
checkpoints: now, and 24, 48 and 72 h ago.

| Urgency | When |
|---|---|
| OK | No alert |
| Watch | Weather, level or schedule alerts, but forecast error is within normal ("inputs changed but the model is coping") |
| Medium | The forecast-error alert fires now (error ratio ≥ the building's calibrated threshold) |
| High | The error alert has fired at all four checkpoints (72 h), or error ≥ 2× its threshold |
| Critical | The meter itself is failing (stuck, zero run, missing run, dead week), or error ≥ 3× its threshold |

The page also shows every detector's value against its alert line, so drift can be seen building up before an alert.

**What we found on the default building** (Fox_assembly_Dixie, electricity, July 2017; factors at 60 % of their range,
48 h ramp):
- Model 2 copes with most gradual, structured changes. It rescales to the last 168 h and leans on the last hours (§3),
  so the error alert stays quiet for the weather, schedule, base-load, HVAC and repurposing factors.
- Only loads it cannot anticipate push it to Medium/High: random cycling, noise, or a pump on a 3-hour timer.
- A stuck meter is Critical at once.
- The level detector's alert line for this building is 1.30× the same weeks of 2016, so a 24 % base-load rise stays
  under it (the gauge shows 0.84 of the line).

**Quick retrain** (`POST /api/v1/live/retrain`) starts `python scripts/quick_retrain.py` as a separate process; its
lines are printed in the server terminal and streamed to the page (`GET /api/v1/live/retrain/{job_id}`). On Vercel (no
process can outlive the request) it runs in-process and returns the same lines. The script continues boosting the
production Model 2 on this building's last 21 days: 6 settings (learning rate x depth, early stopping) are compared on
the last 72 training hours, the best number of trees is added, and both models are scored on the 48 h it did not see.
The page offers it only once the drift is confirmed (High: above the line at all four daily checks, or 2x the line;
never for a meter fault). After it finishes, the replay continues with the candidate's forecasts (`candidate`,
`candidate_from` in `POST /step`; this replay only). Measured on the default demo (timer pump +40 % from 2017-07-06,
retrain up to 2017-07-14 00:00): held-out error 18.8 % of use for the candidate, 49.0 % for production, 62.3 % for
repeating the last hour; over the next 4 replayed days 24.1 % vs 47.8 % for production. Script run about 17 s
(cold start, data load and 7 fits). For random cycling the candidate is not better, and the page says so.

The result is a candidate in temporary server storage. It never goes to the W&B Registry or the `production` alias, and a
model trained on simulated drift is never promoted.

### 13.1 Models 3, 4 and 1 on the live replay (`live/models.py`, `live/anomaly.py`)

The same replay and drift factors feed every model. Each model has its own drift measure and an alert line measured
on the building's own **real** 2017 H1 data (never the drifted copy). The urgency scale is the same as Model 2's:
- **Critical:** a meter fault, or ≥ 3× the line.
- **High:** over the line at all four checkpoints (72 h), or ≥ 2×.
- **Medium:** over the line now.
- **Watch:** ≥ 0.75× the line, or only the inputs changed.
- **OK:** none of the above.

| Model | Drift measure (last 7 days unless noted) | Alert line |
|---|---|---|
| 3 anomaly | Share of hours flagged by the building's stored detector, scoring the replay's own Model 2 forecasts | 95th percentile of the building's weekly flag rate in 2017 H1 (`reports/phase3/live_m3_baseline.json`, from the stored scores by `scripts/build_live_baselines.py`) |
| 4 performance | Weather-adjusted gap: use vs the 2016 change-point model at the temperatures that happened | 95th percentile of the building's weekly gap in 2017 H1 |
| 1 efficiency | Peer percentile at the current rate (2016 intensity × last 28 days / same weekdays of 2016) vs the 2016 rating | 95th percentile of that movement in 2017 H1; an alert also needs a band change |

Measured on Fox_assembly_Dixie (electricity), drift from 2017-07-06:

| Drift | Model 3 | Model 4 | Model 1 |
|---|---|---|---|
| Timer pump, +40 % | Critical by day 6 (46 % of hours flagged; the line is 7.7 %) | High by day 18 (gap 41 %; the line is 39 %) | Watch: the rank moves, the band stays "efficient" |
| HVAC losing efficiency | High by day 18 (11 % flagged) | Watch (28 %) | Watch |
| Stuck meter | Critical (meter fault) | Critical | Critical |

**Quick retrain** is offered for Models 2 and 3 only.

For Model 3, the quick retrain refits the building's detector with the production recipe on its last 28 days. It then
compares both detectors on the last 48 hours neither was fitted on: the share of hours flagged, and how many of four
planted 3-hour spikes (+60 % of average use, one at a time) each still catches.

Results with the timer pump:
- At day 6, production flags 65 % of hours and the refit 29 %; both catch 4 of 4 spikes.
- By day 14, the refit catches 3 of 4, and the page says it may have learned a real problem as normal.

The page also warns that refitting on drift is right for a lasting change and wrong for a fault.

**Recommendations tab.** It shows the stored recommendations, ordered by:
1. priority;
2. energy at stake as a share of that meter's own normalised annual use (unit-free); with a meter filter, that meter's
   own figure (ranked within the meter);
3. number of models agreeing.

The portfolio view shows the best recommendation for each action, because 479 of them share the top priority score.

Finding (before 2026-11-28): `energy_impact_kwh_yr` was the largest single evidence quantity across meters, so it
compared different meters (187 values above 10 million, many from Eagle chilled water). Fixed in the recommender
(owner approved, stage re-run 2026-11-28): every recommendation stores `energy_by_meter`, one figure per meter (the
largest evidence item of that meter, never summed) in that meter's own unit with a `unit` field ("kWh" for
electricity/solar, "kWh (converted)" for chilled/hot water at the Kaggle-checked sites, "native units" otherwise),
its share of that meter's annual use, and `rank_in_meter` (ranked only against the same meter).
`energy_impact_kwh_yr` now holds the electricity figure only. Recommendation count, severities and buildings are
unchanged (4,650; 1,453 buildings). Measured per meter (recommendations with a figure, median, max per year):
electricity 2,759, 1,903 kWh, 1.09e7 kWh; chilled water 959, 148,516, 1.23e10 kWh (converted); hot water 262,
1.77e6, 2.21e9 kWh (converted); steam 608, 4,906, 6.01e7 native; gas 293, 5,767, 5.84e7 native; water 232,
18,831, 3.04e7 native; irrigation 26, 1.04e5, 6.35e6 native. The converted chilled/hot water maxima are not
plausible for one building, so the site-conversion question in CLAUDE.md stays open.
