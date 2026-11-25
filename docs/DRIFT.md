# Drift detection and monitoring (Phase 3, Part A)

Branch `phase3-drift`. Code: `src/green_building/monitoring/{drift,compute,run}.py`, `scripts/induce_drift.py`,
`src/green_building/api/v1/monitoring.py`. Thresholds: `configs/monitoring.yaml` (generated). Results:
`data/monitoring/drift_results.json` (DVC). Reports: `reports/phase3/{calibration,building_thresholds,drift_summary}.json`. Slide figures:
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
| none (real H2) | false alarms: pooled 34 of 624 meter-weeks, portfolio 74 of 208 | data quality 2.0–10.8 % of building-weeks per meter | — |
| heatwave | 5 of 8 meters (KS), 0–7 d; not chilledwater, steam, solar | building error on 21 buildings | +1 % … +15 % |
| sensor_fault | gas only (portfolio, 7 d); **no pooled detector** | **data quality 5 of 5, 0–7 d** | not measurable |
| new_equipment | chilledwater 14 d (KS), steam 63 d (prediction PSI + portfolio) | level: 78 of 159 electricity buildings (week 0); 1–14 per other meter | +11 % first week, then ≈ 0 |
| schedule_change | steam 35 d, irrigation 49 d (portfolio) | schedule: 38 of 156 electricity, 4 of 12 water, 3 of 21 gas; little elsewhere | negative (−3 % … −15 %) |

Still undetected at meter level: heatwave on chilledwater, steam and solar; new_equipment on electricity, hotwater,
gas, water, irrigation and solar (solar is not changed); schedule_change on six meters. Solar raises no alert in any
scenario.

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

* **High-variability meters.** Thresholds are set by the largest normal week, so a meter whose normal weeks already
  vary a lot gets thresholds that only large changes cross. Median per-building level threshold (rule A, weekly use ÷
  the same 2016 weeks): electricity × 1.39, steam × 2.2, chilledwater × 3.0, water × 4.2, hotwater × 5.1, irrigation
  × 8.6, gas × 610. A +30 % step is therefore visible per building on electricity (78 of 159 affected buildings) and
  hardly elsewhere (1–14 per meter). Gas's error-ratio threshold is 77.3 (one normal week at 73.6), so its
  performance detector cannot fire. The pooled detectors are also weaker where one week of a few hundred buildings
  is noisy: the heatwave is missed on chilledwater and steam, where the air-temperature KS stays just under the
  threshold.
* **Solar.** 5 buildings at one site, 21.7 % of readings missing, and generation, not consumption. No scenario raises
  a solar alert. Its thresholds are too wide to mean anything: error ratio 11.3, level × 257, and per-building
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

Windows: `none` holds the 25 H1 weeks (the calibration weeks) and the 26 H2 weeks; scenarios hold the 26 H2 weeks.
The H1 weeks are identical in every scenario because the drift is induced in H2 only.

File layout: `{"generated", "contract", "thresholds_config", "rule", "scenarios": {<name>: {"reference", "scenario",
"drift_start", "windows" (all meters), "by_meter": {<meter>: {"summary", "thresholds"}}}}}`. The endpoint picks the
meter's windows, summary and thresholds. Size: 6.4 MB (13.3 MB in round 1, before shared per-building alerts were
listed once).

## 10. Demo script (2 minutes)

Start: `.venv\Scripts\python.exe -m uvicorn src.green_building.api.app:app --port 8000`, then open the URLs below
(or `/docs`).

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
6. **(1:40) Honest limits.** "Not caught at meter level: the heatwave on chilledwater, steam and solar, new
   equipment on six meters, the schedule change on six meters. The schedule check finds 38 of 156 electricity
   buildings. Portfolio level alerts fire in most real H2 weeks on electricity, steam and hotwater: 2017 H2 differs
   from 2016, and that is open."
