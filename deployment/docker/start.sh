#!/bin/sh
set -eu

echo "Configuring DagsHub authentication..."

: "${DAGSHUB_USER:?DAGSHUB_USER is required}"
: "${DAGSHUB_TOKEN:?DAGSHUB_TOKEN is required}"

dvc remote modify --local dagshub user "$DAGSHUB_USER"
dvc remote modify --local dagshub password "$DAGSHUB_TOKEN"
dvc remote modify --local dagshub auth basic

echo "Pulling unified building datasets from DagsHub..."

dvc pull -r dagshub \
  data/processed/unified/buildings.parquet \
  data/processed/unified/meter_readings \
  data/processed/unified/weather_hourly.parquet \
  data/processed/unified/panel_hourly \
  data/processed/unified/building_daily.parquet

echo "Starting Green Building Assistant API..."

RELOAD_ARGS=""
if [ "${UVICORN_RELOAD:-0}" = "1" ] || [ "${DEBUG:-0}" = "1" ]; then
  RELOAD_ARGS="--reload --reload-dir src"
fi

exec uvicorn src.green_building.api.app:app \
  --host 0.0.0.0 \
  --port "${PORT:-8000}" \
  $RELOAD_ARGS
