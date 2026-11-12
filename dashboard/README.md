# Dashboard

Everything is served by one process from the repository root:

```powershell
# API + dashboard + Phase 1 presentation (one process)
.venv\Scripts\python.exe -m uvicorn src.green_building.api.app:app --port 8000
```

| URL | What |
|---|---|
| http://127.0.0.1:8000/ | Dashboard over the Phase 1 outputs (`index.html`) |
| http://127.0.0.1:8000/present | Phase 1 presentation and the interactive "Try the models" demo (`present.html`, `demo.js`) |
| http://127.0.0.1:8000/docs | OpenAPI reference for every endpoint |
| `POST /api/v1/predict/energy` | Model 2 electricity forecast (t+1h or t+24h) from hourly readings and weather you send |
| `POST /api/v1/score/anomaly` | Model 3 anomaly scores, flags and episodes for a window of hours |
| `GET /api/v1/models` | Per model: name, W&B Registry version, source (`registry` or `local`) and quality-gate status |

Models are loaded from the W&B Registry (`gba-*:production`) when W&B is reachable, otherwise from
`artifacts/models/phase1/` (`dvc pull dvc.yaml`); see `docs/TRACKING.md`. Set `WANDB_MODE=disabled` to force local files.
The pages are read-only over `data/outputs/`; nothing here retrains a model or modifies a dataset.

## Legacy page: `model2_phase1.html`

The original Model 2 demo page calls the **deprecated** inference API
(`src/green_building/models/energy_prediction/inference_api.py`, once started on its own on port 8002). It is no
longer started separately: the main app mounts it at `/model2-legacy`, so the page works at
http://127.0.0.1:8000/dashboard/model2_phase1.html without a second process. New work uses `/api/v1/predict/energy`,
which serves the Phase 1 Model 2 trained on all buildings with the training feature code.

The legacy demo uses the original `xgboost_model.json`, `dummy_regressor.pkl`, `feature_columns.json` and the processed
feature/target Parquet files (`dvc pull data/processed/bdg2.dvc`). That model was trained on a deterministic
1,000,000-row sample from 2016 covering 156 of 1,578 buildings; predictions use only the selected engineered row at the
prediction timestamp, and the actual next-hour consumption is shown when available.

Verified example (legacy model):

- Building: `Panther_education_Janis`
- Prediction timestamp: `2016-06-26 16:00:00`
- XGBoost prediction: `28.074270`
- Actual next-hour consumption: `22.762400`
- Absolute error: `5.311870`
- Training schema match: yes, 18 transformed columns
