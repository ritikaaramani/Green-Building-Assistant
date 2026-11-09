# AI-Based Green Building Assistant
## Data Pipeline Handover Document

**Project:** AI-Based Green Building Assistant (MLOps)  
**Dataset:** Building Data Genome Project 2 (BDG2)  
**Repository:** https://github.com/ritikaaramani/Green-Building-Assistant  
**Purpose:** Handover of shared dataset integration, exploratory data analysis, feature engineering and baseline evaluation.

---

# 1. Introduction

This document describes the data preparation and preliminary analysis completed for the AI-Based Green Building Assistant project.

The purpose of this work was to create a common data foundation for the project's four major components:

1. Building Efficiency
2. Energy Prediction
3. Energy Anomaly Detection
4. Green Intervention Recommendation

The BDG2 dataset contains energy consumption measurements from multiple buildings, along with building metadata and weather information.

The initial work focused on integrating these sources, understanding data quality, identifying consumption patterns, creating predictive features and establishing baseline forecasting results.

The resulting processed data is intended to be shared across all four components, with additional component-specific preprocessing where necessary.

# 2. Dataset Acquisition and Integration

## 2.1 Dataset overview

The project uses the Building Data Genome Project 2 (BDG2) dataset.

The dataset includes energy consumption measurements from different building meters, building metadata and weather observations.

The eight meter types used in the integration are:

- Electricity
- Chilled water
- Gas
- Hot water
- Irrigation
- Solar
- Steam
- Water

Additional information was obtained from building metadata and weather records.

## 2.2 Dataset integration process

The original dataset contained separate files for different meter types.

The following integration steps were performed:

1. Inspected the individual cleaned meter CSV files.
2. Identified common identifiers, including timestamps and building IDs.
3. Integrated the different meter types into a common dataset.
4. Incorporated building metadata using building identifiers.
5. Incorporated weather information using timestamps and site identifiers.
6. Validated the resulting integrated dataset.
7. Stored the integrated data in Parquet format.

DuckDB was used to process large datasets efficiently without loading the entire dataset into pandas memory.

## 2.3 Integrated dataset summary

| Property | Result |
|---|---:|
| Total records | 53,561,832 |
| Buildings | 1,636 |
| Sites | 19 |
| Meter types | 8 |
| Columns | 43 |
| Time period | 2016–2017 |
| Duplicate records for timestamp, building ID and meter type | 0 |
| Storage format | Parquet |

**Integrated dataset location:**

`data/processed/bdg2_integrated.parquet`

This is the primary processed dataset and the common starting point for all project components.

# 3. Exploratory Data Analysis (EDA)

EDA was performed to understand the dataset's quality, consumption patterns, missing values, building characteristics and weather relationships.

## 3.1 Missing-value analysis

Missing consumption values were calculated separately for all eight meter types.

| Meter type | Missing percentage |
|---|---:|
| Chilled water | 7.77% |
| Electricity | 8.93% |
| Gas | 4.77% |
| Hot water | 7.42% |
| Irrigation | 11.89% |
| Solar | 21.72% |
| Steam | 12.18% |
| Water | 6.94% |

Key observations:

- Solar had the highest missing percentage at 21.72%.
- Gas had the lowest missing percentage at 4.77%.
- Missing values were not uniformly distributed across meter types.
- No negative consumption readings were identified in the initial analysis.

Missing values were analysed but were not universally imputed or removed.

**Generated visualisations:**

- `reports/figures/missing_consumption_by_meter.png`
- `reports/figures/zero_median_consumption_by_meter.png`

## 3.2 Consumption distribution analysis

Consumption statistics were examined using:

- Mean
- Median
- 95th percentile
- 99th percentile
- Maximum

The distributions were found to be highly skewed for several meter types.

Zero readings were also common for some meters.

A zero median indicates that at least half of the valid observations are zero; it does not automatically indicate a faulty meter.

Extreme readings were not automatically removed because they may represent genuine consumption patterns or data-quality issues requiring investigation.

## 3.3 Building-level analysis

Building-level consumption summaries were generated and connected with metadata.

The analysis considered:

- Building usage category
- Floor area
- Number of floors
- Year built
- Occupant information
- Average electricity consumption

Electricity consumption was available for 1,572 buildings.

Electricity intensity was calculated using:

`consumption_per_sqm = average_consumption / sqm`

This provides an hourly average consumption intensity based on the available electricity observations. It should not be described as an official annual Energy Use Intensity (EUI) measure.

The analysis showed differences in electricity intensity between building usage categories.

**Generated visualisations:**

- `reports/figures/electricity_by_building_usage.png`
- `reports/figures/electricity_intensity_by_usage.png`

## 3.4 Time-based electricity analysis

Monthly electricity consumption was analysed across 2016 and 2017.

The analysis included:

- Monthly average electricity consumption.
- Monthly median electricity consumption.
- Year-over-year monthly comparisons.
- Building-level consumption distribution.

Key observations:

- August showed relatively high average electricity consumption in both years.
- December showed relatively low average electricity consumption.
- 2016 had higher average consumption than 2017 in 11 out of 12 months.
- October 2017 was slightly higher than October 2016.

These are exploratory observations and do not establish the reasons for the changes.

**Generated visualisations:**

- `reports/figures/monthly_electricity_trends.png`
- `reports/figures/yearly_electricity_comparison.png`
- `reports/figures/building_electricity_distribution.png`
- `reports/figures/log_electricity_distribution.png`

## 3.5 Weather and electricity analysis

Weather data was aggregated with electricity consumption at the site-hour level.

The resulting analysis dataset contained approximately 333,336 rows and 11 columns.

Pearson correlations were calculated between average electricity consumption and weather variables.

| Weather variable | Pooled correlation |
|---|---:|
| Dew temperature | -0.121 |
| Cloud coverage | -0.103 |
| Air temperature | -0.101 |
| Precipitation (6-hour) | -0.084 |
| Sea-level pressure | -0.036 |
| Wind speed | -0.016 |
| Wind direction | +0.049 |
| Precipitation (1-hour) | +0.052 |

An important finding was that weather–electricity relationships varied considerably across sites.

For example, air temperature had a positive correlation with electricity consumption at several sites, while some sites showed weak or negative correlations.

Therefore, pooled correlations should not be treated as representative of every individual building or site.

### Weather missingness

Some weather variables had substantial missingness:

| Variable | Missing percentage |
|---|---:|
| Precipitation (6-hour) | 94.55% |
| Cloud coverage | 51.95% |
| Precipitation (1-hour) | 40.61% |
| Sea-level pressure | 7.14% |
| Wind direction | 4.55% |
| Wind speed | 0.82% |
| Dew temperature | 0.75% |
| Air temperature | 0.69% |

The initial analysis suggests prioritising air temperature, dew temperature and wind speed as candidate weather features.

Cloud coverage and precipitation require further investigation before deciding how to handle their missing values.

Precipitation (6-hour) is a candidate for exclusion because of its very high missingness.

These are preliminary feature-selection observations, not final decisions.

**Generated visualisations and reports:**

- `reports/figures/weather_electricity_correlation.png`
- `reports/figures/site_weather_electricity_correlation.png`
- `reports/site_weather_missingness.csv`
- `reports/weather_missingness_summary.csv`
- `reports/site_weather_correlations.csv`

## 3.6 Outlier investigation: steam consumption

An unusual steam consumption pattern was investigated for:

`Hog_education_Robert`

The building had extremely high readings before June 17, 2016, followed by a sudden decrease.

Selected observations:

| Timestamp | Steam consumption |
|---|---:|
| 2016-06-16 21:00 | 4,193,854.92 |
| 2016-06-16 22:00 | 902,577.96 |
| 2016-06-16 23:00 | 417.24 |

The same readings were found in the original cleaned steam dataset, confirming that the behaviour was not introduced during integration.

Other buildings at the same site did not exhibit the same transition.

This suggests a building-specific data anomaly. Its underlying cause has not been confirmed.

The readings were retained rather than automatically deleted.

# 4. Feature Engineering

## 4.1 Electricity-specific dataset

A separate electricity dataset was created from the integrated dataset.

The target variable was defined as:

`target = electricity consumption`

The initial feature dataset contained:

| Property | Result |
|---|---:|
| Records | 27,684,432 |
| Buildings | 1,578 |
| Missing target values | 2,471,853 |
| Missing target percentage | 8.93% |
| Time period | January 2016 – December 2017 |

## 4.2 Feature categories

The following features were created.

### A. Building features

- `building_id`
- `site_id`
- `primaryspaceusage`
- `sqm`
- `yearbuilt`
- `numberoffloors`
- `occupants`

### B. Weather features

- `airTemperature`
- `dewTemperature`
- `cloudCoverage`
- `windSpeed`
- `seaLvlPressure`

### C. Time features

- `hour`
- `day`
- `month`
- `day_of_week`
- `is_weekend`

### D. Cyclical time features

To represent the cyclical nature of time, the following features were generated:

- `hour_sin`
- `hour_cos`
- `month_sin`
- `month_cos`

### E. Lag features

Historical electricity consumption was used to create:

- `lag_1h`
- `lag_24h`
- `lag_168h`

These represent previous-row consumption values at offsets of 1, 24 and 168 rows within each building's time-ordered data.

### F. Rolling features

Two rolling averages were created:

- `rolling_mean_24h`
- `rolling_mean_168h`

These calculate average historical consumption over the preceding 24 and 168 rows, excluding the current row.

## 4.3 Generated feature files

The following files were created:

| File | Purpose |
|---|---|
| `data/processed/features/electricity_features.parquet` | Initial electricity feature dataset |
| `data/processed/features/electricity_features_lagged.parquet` | Dataset with historical lag features |
| `data/processed/features/electricity_features_rolling.parquet` | Dataset with lag and rolling features |

The rolling feature dataset contains 28 columns.

# 5. Train, Validation and Test Splitting

A chronological split was used instead of a random split to preserve the time order of electricity consumption.

The data was divided as follows:

| Dataset | Time period | Records |
|---|---|---:|
| Training | January–December 2016 | 12,426,523 |
| Validation | January–June 2017 | 6,327,174 |
| Testing | July–December 2017 | 6,458,882 |
| **Total** | **2016–2017** | **25,212,579** |

The split boundaries were:

**Training:**

`timestamp < 2017-01-01`

**Validation:**

`2017-01-01 <= timestamp < 2017-07-01`

**Testing:**

`2017-07-01 <= timestamp < 2018-01-01`

Only records with a non-null target were included in these splits.

## Generated files

- `data/processed/features/train.parquet`
- `data/processed/features/validation.parquet`
- `data/processed/features/test.parquet`

These files can be used by the Energy Prediction component after the feature and evaluation limitations described below have been addressed.

# 6. Baseline Model Evaluation

Before developing advanced prediction models, three simple historical baselines were evaluated.

The purpose was to establish a reference performance level for future machine-learning models.

The baselines predict electricity consumption using historical readings.

| Baseline | MAE | RMSE |
|---|---:|---:|
| Previous hour (`lag_1h`) | 6.720 | 69.888 |
| Previous day (`lag_24h`) | 14.095 | 83.757 |
| Previous week (`lag_168h`) | 15.867 | 110.723 |

The previous-hour baseline performed best among the three.

MAE and RMSE are error metrics, where lower values indicate better predictive performance.

RMSE is more sensitive to large errors than MAE.

The relatively large difference between MAE and RMSE suggests that some predictions have substantially larger errors than others.

**Generated files:**

- `reports/baseline_results.csv`
- `reports/figures/baseline_comparison.png`

**Important:** The three baseline results were calculated using different non-null validation subsets. For a fair comparison with future ML models, all baselines should be reevaluated on the same validation records.

No Random Forest or XGBoost training results are included in this handover.

# 7. Technology and Tools Used

| Tool / Technology | Purpose |
|---|---|
| Python | Data processing and analysis |
| Pandas | Data manipulation and inspection |
| NumPy | Numerical operations |
| DuckDB | Large-scale Parquet and SQL processing |
| Matplotlib | Visualisation |
| Seaborn | Statistical visualisation |
| PyArrow | Parquet data handling |
| Jupyter Notebook | EDA and feature engineering |
| Git and GitHub | Version control and collaboration |
| DVC | Dataset versioning |
| DagsHub | Remote DVC storage and collaboration |
| MLflow | Planned experiment tracking |

DuckDB was configured with a 2 GB memory limit and four threads for large-data processing.

# 8. File and Directory Reference

The following paths represent the project's current known data organisation.

```text
Green-Building-Assistant/
│
├── data/
│   ├── raw/
│   │   └── bdg2/
│   │       └── meters/
│   │           └── cleaned/
│   │
│   └── processed/
│       ├── bdg2_integrated.parquet
│       │
│       └── features/
│           ├── electricity_features.parquet
│           ├── electricity_features_lagged.parquet
│           ├── electricity_features_rolling.parquet
│           ├── train.parquet
│           ├── validation.parquet
│           └── test.parquet
│
├── notebooks/
│   └── 01_bdg2_eda.ipynb
│
├── reports/
│   ├── baseline_results.csv
│   ├── site_weather_missingness.csv
│   ├── weather_missingness_summary.csv
│   ├── site_weather_correlations.csv
│   │
│   └── figures/
│       ├── missing_consumption_by_meter.png
│       ├── zero_median_consumption_by_meter.png
│       ├── electricity_by_building_usage.png
│       ├── electricity_intensity_by_usage.png
│       ├── monthly_electricity_trends.png
│       ├── yearly_electricity_comparison.png
│       ├── building_electricity_distribution.png
│       ├── log_electricity_distribution.png
│       ├── weather_electricity_correlation.png
│       ├── site_weather_electricity_correlation.png
│       └── baseline_comparison.png
│
├── src/
├── tests/
└── notebooks/
```

Note: This is a reference structure. Check the actual repository before assuming every listed file exists in the latest Git commit.

# 9. Known Limitations and Required Improvements

The existing pipeline is a strong starting point, but the following limitations must be considered before final model development.

## 9.1 Lag feature continuity

Lag features were calculated using previous rows within each building.

A previous row is not necessarily the previous consecutive hour if timestamps are missing.

**Required improvement:** Validate timestamp continuity or create timestamp-based joins for exact historical offsets.

## 9.2 Rolling window coverage

Rolling averages use preceding rows and exclude the current observation.

However, the average may be calculated using fewer than 24 or 168 valid historical readings because null values are ignored.

**Required improvement:** Introduce minimum historical observation requirements and validate time-window coverage.

## 9.3 Missing feature values

The feature datasets still contain missing weather and historical values.

Missing target records were excluded from train, validation and test datasets, but missing feature values were not universally handled.

**Required improvement:** Decide on imputation, feature exclusion or model-specific missing-value handling using training data only.

## 9.4 Forecasting evaluation

Historical lag features were computed before the chronological split.

For one-step-ahead forecasting, using actual previous readings can be appropriate when those readings would be available at prediction time.

However, this does not automatically represent a multi-month forecasting scenario.

**Required improvement:** Clearly define whether the prediction task is one-step-ahead or multi-step forecasting and evaluate accordingly.

## 9.5 Baseline comparison

Different baselines were evaluated on different non-null subsets.

**Required improvement:** Recalculate their results on a common validation subset before comparing against advanced models.

## 9.6 Outlier treatment

Some extreme values may be genuine readings, while others may be data-quality issues.

**Required improvement:** Investigate extreme readings and document treatment decisions rather than deleting them indiscriminately.

## 9.7 Weather relationships

Pooled weather correlations may hide site-specific relationships.

**Required improvement:** Consider site information in model development and evaluate weather feature usefulness across sites.

## 9.8 Data versioning and reproducibility

The project uses DVC and DagsHub for dataset versioning.

**Required improvement:** Ensure the latest integrated and feature datasets are tracked correctly, shared with the team and reproducible from the documented pipeline.

# 10. Instructions for Team Members

The integrated dataset and common analysis should be reused rather than independently recreated by each member.

Each component owner is responsible for its own additional preprocessing, model development, evaluation and outputs.

## Member 1 – Building Efficiency

**Objective:** Analyse building energy efficiency and identify inefficient buildings.

Use:

- `data/processed/bdg2_integrated.parquet`
- Building metadata
- Electricity consumption
- Existing electricity intensity analysis

Suggested tasks:

1. Calculate building-level energy consumption.
2. Analyse consumption per square metre.
3. Compare efficiency across building usage categories.
4. Develop an efficiency scoring approach.
5. Identify buildings with potentially poor energy performance.
6. Produce visualisations and structured efficiency outputs.

Suggested output fields:

- `building_id`
- `efficiency_score`
- `efficiency_status`
- `average_consumption`
- `consumption_per_sqm`

Do not treat the exploratory electricity intensity calculation as a final official EUI metric without defining its units and aggregation period.

## Member 2 – Energy Prediction

**Objective:** Develop machine-learning models to predict electricity consumption.

Use:

- `electricity_features_rolling.parquet`
- `train.parquet`
- `validation.parquet`
- `test.parquet`
- `reports/baseline_results.csv`

Suggested tasks:

1. Validate lag and rolling features.
2. Define the forecasting horizon.
3. Establish consistent missing-value handling.
4. Train Random Forest and XGBoost models.
5. Compare models against the historical baselines.
6. Evaluate using MAE, RMSE and other relevant metrics.
7. Track experiments using MLflow.
8. Save the best model and its configuration.

Suggested output fields:

- `building_id`
- `timestamp`
- `predicted_consumption`
- `actual_consumption` (when available)
- `model_version`

Avoid using future information during training and evaluation.

## Member 3 – Energy Anomaly Detection

**Objective:** Identify unusual energy consumption patterns.

Use:

- `data/processed/bdg2_integrated.parquet`
- Historical meter readings
- EDA findings
- Outlier investigation results

Suggested tasks:

1. Select the relevant energy meter types.
2. Investigate consumption distributions.
3. Develop an anomaly detection approach, such as Isolation Forest.
4. Detect unusual consumption spikes and patterns.
5. Distinguish possible data-quality issues from potential operational anomalies.
6. Evaluate and visualise anomaly results.
7. Generate structured anomaly outputs.

Suggested output fields:

- `building_id`
- `timestamp`
- `meter_type`
- `anomaly_score`
- `is_anomaly`
- `anomaly_description`

Do not assume every extreme consumption reading represents a real operational fault.

## You – Green Intervention Recommendation

**Objective:** Recommend suitable energy-saving interventions using information from the other three components.

Existing implementation includes:

- Intervention catalogue.
- Weighted priority ranking.
- Recommendation explanations.
- Unit tests.

Known files:

```text
src/green_building/recommendations/
    __init__.py
    catalog.py
    ranker.py
    explain.py

tests/unit/
    test_recommendations.py
```

Suggested tasks:

1. Improve the intervention catalogue.
2. Define the conditions under which each intervention applies.
3. Refine weighted priority scoring.
4. Integrate building efficiency scores.
5. Integrate predicted consumption.
6. Integrate anomaly information.
7. Generate ranked interventions with explanations.
8. Validate recommendations using sample and real component outputs.

Suggested output fields:

- `building_id`
- `intervention`
- `priority_score`
- `expected_benefit`
- `explanation`

The recommendation system should eventually use the outputs of all three other components rather than relying only on manually supplied sample values.

# 11. Team Integration Guidelines

To avoid incompatible implementations, the four members should agree on common data and output conventions.

1. Use `building_id` as the common building identifier.
2. Use consistent timestamp formats.
3. Document energy units for every meter type.
4. Use consistent building-level aggregation periods.
5. Agree on missing-value conventions.
6. Store model outputs in agreed formats, preferably Parquet or CSV where appropriate.
7. Keep component-specific code in separate modules.
8. Use Git branches and pull requests for individual development.
9. Track large datasets using DVC rather than committing large data files directly to Git.
10. Perform integration testing before final project evaluation.

The common dataset is the shared foundation; each component may create its own derived features or processed datasets.

# 12. Current Project Progress

| Activity | Status |
|---|---|
| BDG2 dataset acquisition | Completed |
| Raw dataset inspection | Completed |
| Meter dataset integration | Completed |
| Building metadata integration | Completed |
| Weather integration | Completed |
| Integrated Parquet dataset | Completed |
| Missing-value analysis | Completed |
| Consumption distribution analysis | Completed |
| Building-level analysis | Completed |
| Time-based electricity analysis | Completed |
| Weather correlation analysis | Completed |
| Outlier investigation | Initial investigation completed |
| Electricity feature engineering | Initial version completed |
| Chronological data splitting | Completed |
| Baseline forecasting evaluation | Completed |
| Lag and rolling feature validation | Pending |
| Final missing-value strategy | Pending |
| Advanced prediction models | Pending |
| Anomaly detection model | Pending |
| Final efficiency scoring | Pending |
| Recommendation integration | In progress |
| End-to-end testing | Pending |

# 13. Conclusion

The shared data preparation phase has established a common integrated dataset from BDG2, along with substantial exploratory analysis, initial electricity feature engineering, chronological data splits and baseline forecasting results.

This work provides a foundation for the four independent project components.

The next stage is for each member to develop their assigned component using the shared dataset and agreed interfaces, followed by integration into a unified Green Building Assistant.

**Handover principle:** Reuse the existing integrated dataset and analysis. Improve identified limitations where necessary, but avoid duplicating the entire data preparation process independently for each component.
