# v1 inference parity fixture

Lets `tests/smoke/test_v1_inference.py` run without the DVC data (CI, fresh clones): one building, the
inputs the parity requests send, the outputs the Phase 1 pipeline stored for those hours, and the exact
model files. When the full DVC data is present the tests read that instead and this directory is unused.

| File | Content | Source |
|---|---|---|
| `sample.json` | building row + category lists, hourly readings and weather for the test ranges, expected Model 2 predictions at the three target hours, expected Model 3 scores/flags/severities over the 72-h window, the stored t+1h forecasts for that window, md5 of every source file, generating commit and date | `data/processed/unified/{buildings,weather_hourly}.parquet`, `meter_readings/`, `data/outputs/prediction/predictions_h{1,24}.parquet`, `data/outputs/anomaly/anomaly_scores.parquet` |
| `xgb_h1.json.gz`, `xgb_h24.json.gz` | the Model 2 files, gzipped byte-for-byte (unpacked md5 is checked against `sample.json`) | `artifacts/models/phase1/prediction/` |
| `detectors/<building>.joblib` | that building's Model 3 detector, unchanged | `artifacts/models/phase1/anomaly/detectors/` |
| `detectors/index.json` | the detector index with `buildings` reduced to the sample building; `features` and `config` unchanged | same |

Every value is copied from the pipeline outputs; nothing is recomputed. Static features are encoded through
a buildings table rebuilt from the category lists (`loader.buildings_frame`), because
`features.timeseries.building_static` codes `primaryspaceusage` and `site_id` over the whole table.

Regenerate after a pipeline rerun (needs `dvc pull dvc.yaml`), then check that the tests still pass with and
without the data:

```powershell
.venv\Scripts\python.exe -m tests.fixtures.v1_parity.make_fixture
```

Size: about 5 MB in total.
