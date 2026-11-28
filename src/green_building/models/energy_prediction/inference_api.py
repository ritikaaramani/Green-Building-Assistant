"""Minimal local inference API for the original Model 2 demo (port 8002, mounted at /model2-legacy).

DEPRECATED since 2026-11-10: superseded by POST /api/v1/predict/energy (src/green_building/api/v1), which serves the
Phase 1 Model 2 trained on all buildings with the training feature code. Kept unchanged for dashboard/model2_phase1.html;
to be moved to legacy/ in a later phase. Do not add features here.
"""

from __future__ import annotations

from typing import Any, Optional
import json
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from xgboost import XGBRegressor

from src.green_building.api.auth import require_api_key


ROOT = Path(__file__).resolve().parents[4]
FEATURES_PATH = ROOT / "data/processed/bdg2/features/features.parquet"
TARGET_PATH = ROOT / "data/processed/bdg2/features/target.parquet"
MODEL_PATH = ROOT / "models/energy_prediction/xgboost_model.json"
DUMMY_PATH = ROOT / "models/energy_prediction/dummy_regressor.pkl"
COLUMNS_PATH = ROOT / "models/energy_prediction/feature_columns.json"
KEY_COLUMNS = ["building_id", "prediction_timestamp"]
NUMERIC_COLUMNS = [
    "hour", "day_of_week", "month", "is_weekend", "electricity_lag_1h",
    "electricity_lag_24h", "electricity_rolling_mean_24h", "electricity_rolling_std_24h",
    "sqm", "airTemperature", "cloudCoverage", "dewTemperature", "precipDepth1HR",
    "seaLvlPressure", "windDirection", "windSpeed",
]


def _load_model() -> tuple[XGBRegressor, Any, list[str]]:
    model = XGBRegressor()
    model.load_model(MODEL_PATH)
    dummy = pd.read_pickle(DUMMY_PATH)
    feature_columns = json.loads(COLUMNS_PATH.read_text(encoding="utf-8"))
    if model.n_features_in_ != len(feature_columns):
        raise RuntimeError("Saved model and feature_columns.json have incompatible schemas.")
    return model, dummy, feature_columns


MODEL, DUMMY, TRANSFORMED_COLUMNS = _load_model()
FEATURE_DATASET = ds.dataset(FEATURES_PATH, format="parquet")
TARGET_DATASET = ds.dataset(TARGET_PATH, format="parquet")

app = FastAPI(title="Green Building Assistant Phase 1 Demo")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


BUILDINGS_CACHE_PATH = ROOT / "models/energy_prediction/available_buildings.json"


def _available_buildings() -> list[str]:
    if BUILDINGS_CACHE_PATH.exists():
        try:
            return json.loads(BUILDINGS_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    values: set[str] = set()
    for batch in FEATURE_DATASET.scanner(columns=["building_id"], batch_size=250_000).to_batches():
        values.update(batch.column("building_id").to_pylist())
    sorted_buildings = sorted(values)
    try:
        BUILDINGS_CACHE_PATH.write_text(json.dumps(sorted_buildings), encoding="utf-8")
    except Exception:
        pass
    return sorted_buildings


def _row(building_id: str, timestamp: str) -> pd.DataFrame:
    parsed = pd.Timestamp(timestamp)
    table = FEATURE_DATASET.to_table(
        columns=[*KEY_COLUMNS, *NUMERIC_COLUMNS, "primaryspaceusage"],
        filter=(ds.field("building_id") == building_id) & (ds.field("prediction_timestamp") == parsed.to_datetime64()),
    )
    frame = table.to_pandas()
    if frame.empty:
        raise HTTPException(status_code=404, detail="No engineered feature row exists for that building and timestamp.")
    return frame.iloc[[0]].copy()


def _encoded_input(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce").copy()
    usage_series = frame["primaryspaceusage"].fillna("Missing").astype(str)
    encoded_columns = [column for column in TRANSFORMED_COLUMNS if column.startswith("primaryspaceusage_")]
    for column in encoded_columns:
        category = column.removeprefix("primaryspaceusage_")
        result[column] = (usage_series == category).astype(float)
    result = result.reindex(columns=TRANSFORMED_COLUMNS)
    if list(result.columns) != TRANSFORMED_COLUMNS:
        raise RuntimeError("Inference feature schema does not match training schema.")
    return result


def _actual(building_id: str, timestamp: str) -> Optional[float]:
    parsed = pd.Timestamp(timestamp)
    table = TARGET_DATASET.to_table(
        columns=[*KEY_COLUMNS, "target_electricity_t_plus_1h"],
        filter=(ds.field("building_id") == building_id) & (ds.field("prediction_timestamp") == parsed.to_datetime64()),
    )
    if not table.num_rows:
        return None
    value = table.column("target_electricity_t_plus_1h")[0].as_py()
    return None if value is None else float(value)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "feature_columns": len(TRANSFORMED_COLUMNS), "model": str(MODEL_PATH)}


@app.get("/buildings")
def buildings() -> dict[str, list[str]]:
    return {"buildings": _available_buildings()}


@app.get("/dates")
def dates(building_id: str = Query(..., min_length=1)) -> dict[str, list[str]]:
    table = FEATURE_DATASET.to_table(columns=["prediction_timestamp"], filter=ds.field("building_id") == building_id)
    if not table.num_rows:
        raise HTTPException(status_code=404, detail="Building is not available in the engineered dataset.")
    ts = pd.to_datetime(table.column("prediction_timestamp").to_pylist())
    unique_dates = sorted(list(set(ts.strftime("%Y-%m-%d"))))
    return {"dates": unique_dates}


@app.get("/timestamps")
def timestamps(building_id: str = Query(..., min_length=1)) -> dict[str, list[str]]:
    table = FEATURE_DATASET.to_table(columns=[*KEY_COLUMNS], filter=ds.field("building_id") == building_id)
    if not table.num_rows:
        raise HTTPException(status_code=404, detail="Building is not available in the engineered dataset.")
    return {"timestamps": [pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S") for value in table.column("prediction_timestamp").to_pylist()]}


@app.get("/predict_range", dependencies=[Depends(require_api_key)])
def predict_range(
    building_id: str = Query(..., min_length=1),
    date: Optional[str] = Query(None),
    hours: int = Query(24, ge=1, le=168),
) -> dict[str, Any]:
    filt = ds.field("building_id") == building_id
    if date:
        start_ts = pd.Timestamp(f"{date} 00:00:00")
        end_ts = start_ts + pd.Timedelta(hours=hours)
        filt = filt & (ds.field("prediction_timestamp") >= start_ts.to_datetime64()) & (ds.field("prediction_timestamp") < end_ts.to_datetime64())

    feature_table = FEATURE_DATASET.to_table(
        columns=[*KEY_COLUMNS, *NUMERIC_COLUMNS, "primaryspaceusage"],
        filter=filt,
    )
    if not feature_table.num_rows:
        raise HTTPException(status_code=404, detail="No feature data found for the selected building and range.")

    features_df = feature_table.to_pandas().sort_values("prediction_timestamp").head(hours)

    target_table = TARGET_DATASET.to_table(
        columns=[*KEY_COLUMNS, "target_electricity_t_plus_1h"],
        filter=filt,
    )
    targets_df = target_table.to_pandas()
    target_map = dict(zip(targets_df["prediction_timestamp"], targets_df["target_electricity_t_plus_1h"]))

    encoded = _encoded_input(features_df)
    xgb_preds = MODEL.predict(encoded)
    dummy_preds = DUMMY.predict(encoded)

    series = []
    total_abs_error = 0.0
    error_count = 0

    for idx, (_, row_data) in enumerate(features_df.iterrows()):
        ts = row_data["prediction_timestamp"]
        ts_str = pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
        target_ts_str = (pd.Timestamp(ts) + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
        pred_val = float(xgb_preds[idx])
        dummy_val = float(dummy_preds[idx])
        actual_val = target_map.get(ts)
        actual_float = None if pd.isna(actual_val) or actual_val is None else float(actual_val)
        abs_err = None if actual_float is None else abs(pred_val - actual_float)

        if abs_err is not None:
            total_abs_error += abs_err
            error_count += 1

        series.append({
            "prediction_timestamp": ts_str,
            "target_timestamp": target_ts_str,
            "xgboost_prediction": round(pred_val, 3),
            "dummy_prediction": round(dummy_val, 3),
            "actual_next_hour": None if actual_float is None else round(actual_float, 3),
            "absolute_error": None if abs_err is None else round(abs_err, 3),
        })

    avg_mae = round(total_abs_error / error_count, 3) if error_count > 0 else None

    return {
        "building_id": building_id,
        "date": date,
        "hours_requested": hours,
        "data_points": len(series),
        "mean_absolute_error": avg_mae,
        "series": series,
    }


@app.get("/predict", dependencies=[Depends(require_api_key)])
def predict(building_id: str = Query(..., min_length=1), timestamp: str = Query(..., min_length=1)) -> dict[str, Any]:
    try:
        frame = _row(building_id, timestamp)
        features = _encoded_input(frame)
        xgb_prediction = float(MODEL.predict(features)[0])
        dummy_prediction = float(DUMMY.predict(features)[0])
        actual = _actual(building_id, timestamp)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "building_id": building_id,
        "prediction_timestamp": pd.Timestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S"),
        "target_timestamp": (pd.Timestamp(timestamp) + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
        "xgboost_prediction": xgb_prediction,
        "dummy_prediction": dummy_prediction,
        "actual_next_hour": actual,
        "absolute_error": None if actual is None else abs(xgb_prediction - actual),
        "feature_columns": list(features.columns),
        "feature_schema_matches_training": list(features.columns) == TRANSFORMED_COLUMNS,
        "unit_note": "Original dataset energy units; standardization has not been confirmed.",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)