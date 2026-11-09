# Unified BDG2 dataset report (Phase 1)

Generated 2026-11-09T16:29:42 UTC from `data/processed/unified/` (validated against `bdg2_integrated.parquet`: 53,561,832 rows, 0 mismatches; see `reports/phase1/data/validation.json`).

## 1. Meter availability and coverage

| Meter | Unit | Installed series | Sites | Mean observed % | Removed by BDG2 cleaning % | Temp. corr. (median building) | Peak month | Weekend/weekday |
|---|---|---|---|---|---|---|---|---|
| electricity | kWh | 1578 | 19 | 91.07 | 4.19 | 0.007 | 2 | 0.83 |
| chilledwater | unconfirmed (BDG2 native) | 555 | 11 | 92.22 | 0.82 | 0.807 | 7 | 0.824 |
| steam | unconfirmed (BDG2 native) | 370 | 6 | 87.82 | 0.92 | -0.825 | 1 | 0.955 |
| hotwater | unconfirmed (BDG2 native) | 185 | 8 | 92.58 | 1.22 | -0.615 | 1 | 0.956 |
| gas | unconfirmed (BDG2 native) | 177 | 5 | 95.22 | 1.43 | -0.445 | 2 | 0.501 |
| water | unconfirmed (BDG2 native) | 146 | 3 | 93.05 | 1.16 | -0.02 | 10 | 0.518 |
| irrigation | unconfirmed (BDG2 native) | 37 | 1 | 88.1 | 1.19 | 0.017 | 11 | 0.798 |
| solar | kWh | 5 | 1 | 78.28 | 1.59 |  | 6 | 1.03 |

Buildings by number of installed meters: {1: 759, 2: 383, 3: 452, 4: 39, 5: 2, 6: 1}.

![availability](figures/01_meter_availability_by_site.png)

![coverage](figures/02_observed_share_by_month.png)

## 2. Consumption distributions (native units; meters are never combined)

| Meter | Valid daily totals | Zero days % | Median | 95th pct | Max |
|---|---|---|---|---|---|
| electricity | 1,045,550 | 0.0 | 1481.6 | 13530.0 | 176935.0 |
| chilledwater | 369,714 | 13.26 | 9744.6 | 5379246.4 | 212220884.3 |
| steam | 235,059 | 7.61 | 1965.6 | 43615.5 | 119319447.7 |
| hotwater | 123,882 | 24.14 | 30920.6 | 5286763.1 | 44986409.4 |
| gas | 122,497 | 20.81 | 320.1 | 91954.8 | 592466.6 |
| water | 98,811 | 20.47 | 1514.2 | 45387.1 | 940236.5 |
| irrigation | 23,487 | 60.13 | 0.0 | 35464.2 | 192298.8 |
| solar | 2,883 | 19.15 | 93.7 | 3532.4 | 6094.8 |

![distributions](figures/03_daily_total_distributions.png)

## 3. Building usage and energy intensity

Electricity intensity (kWh/m²/yr, 2016 mean daily intensity × 365) by primary space usage:

| Usage | Buildings | Median kWh/m²/yr |
|---|---|---|
| Parking | 22 | 14.1 |
| Services | 9 | 31.0 |
| Religious worship | 3 | 52.5 |
| Lodging/residential | 148 | 89.0 |
| Education | 596 | 109.3 |
| Warehouse/storage | 13 | 113.2 |
| Entertainment/public assembly | 195 | 121.9 |
| Office | 288 | 123.8 |
| Manufacturing/industrial | 11 | 136.3 |
| Other | 26 | 146.0 |
| Retail | 11 | 148.4 |
| Public services | 164 | 159.8 |
| Healthcare | 27 | 175.1 |
| Technology/science | 7 | 179.5 |
| Food sales and service | 6 | 230.2 |
| Utility | 4 | 1058.1 |

![usage](figures/04_electricity_intensity_by_usage.png)

## 4. Site-level differences

Median building electricity intensity by site (kWh/m²/yr): Lamb 39.9, Bear 86.1, Wolf 89.3, Bobcat 93.6, Bull 94.0, Peacock 101.5, Cockatoo 103.4, Hog 109.1, Fox 118.3, Moose 121.1, Shrew 143.2, Robin 143.8, Eagle 148.4, Rat 152.7, Panther 154.6, Gator 182.6, Mouse 196.7, Crow 254.7.

![sites](figures/05_electricity_intensity_by_site.png)

## 5. Weather and consumption

Chilled water rises with temperature; steam, hot water and gas fall with it; electricity is comparatively flat. This is why Model 4 fits per-meter heating and cooling change points rather than one model for all meters.

![weather](figures/06_weather_sensitivity_by_meter.png)

Weather missingness (%): airTemperature 0.69, dewTemperature 0.75, cloudCoverage 51.95, precipDepth1HR 44.3, seaLvlPressure 7.14, windSpeed 0.82.

## 6. Temporal and seasonal patterns

![temporal](figures/07_hourly_and_seasonal_profiles.png)

## 7. Implications for the models

- Scales differ by orders of magnitude between buildings, so prediction and anomaly models work on per-building normalised values.
- Coverage varies by meter and over time, so every model filters on `meter_availability` coverage and reports it.
- BDG2 cleaning removed zero readings for electricity; these hours are status 2 (`obs_*`), not consumption.
- Only electricity is present in all 19 sites; multi-meter analysis (Models 1 and 4) covers the subset that has each meter.
