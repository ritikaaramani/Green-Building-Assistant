# Models

Each of the four integrated models has the same three entry points:

| Folder | `model.py` (the model) | `train.py` (training) | `test.py` (testing on the test split) |
|---|---|---|---|
| `efficiency/` (Model 1) | peer benchmark: 2016 peer distributions, percentile, bands | builds the peer distributions and scores every building (code in `benchmark.py`, DVC stage `efficiency`) | re-scores 2016 and 2017 with the model code; stability and band agreement vs `metrics.json` |
| `prediction/` (Model 2) | XGBoost t+1h / t+24h: load, build features, predict kWh | trains both horizons (DVC stage `prediction`; per-meter models: `train_meters.py`) | re-predicts 3 test buildings with the saved model; test MAE/RMSE/R² vs the baselines |
| `anomaly/` (Model 3) | per-building Isolation Forest + z-score detector (`detector.py`) | fits every building's detector and evaluates with injected anomalies (DVC stage `anomaly`; `--meter <m>` for the other meters) | re-scores 3 test buildings with the saved detectors; test flag rates and episodes |
| `performance/` (Model 4) | change-point model per building x meter + Random Forest drivers | fits the change-point cards and the RF (code in `analysis.py`, DVC stage `performance`) | test CV(RMSE) of every card from its stored parameters; RF test MAE/R² |

```bash
python -m src.green_building.models.prediction.test          # all four work the same way
python -m src.green_building.models.anomaly.test --meter steam
```

The `test.py` scripts are read-only: they load the saved models and the stored outputs (`dvc pull dvc.yaml`), recompute the
test-split results and compare them with the committed `reports/phase1/**/metrics.json`. They print a table, end with
`ALL MATCH` or `N MISMATCH(ES)` and exit 1 on a mismatch. They never retrain or write reports. The `train.py` scripts retrain
and overwrite the published outputs; run them only to retrain (normally through `dvc repro <stage>`).

Other files: `efficiency/model1_*.py` is the legacy CBECS 2018 Model 1 (a separate dataset, see `docs/model1_README.md`);
`energy_prediction/` is the original Model 2 (deprecated, still mounted at `/model2-legacy`); `common/checks.py` is the
comparison table the `test.py` scripts share.
