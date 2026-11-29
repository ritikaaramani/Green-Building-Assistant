#!/bin/sh
# Container start for the Green Building Assistant API.
#
# 1. If the Phase 1 pipeline outputs are not in the container (no bind mount, e.g. on Render) and
#    DagsHub credentials are set, pull them from the DVC remote (private repo: anonymous reads get 401).
#    About 2.7 GB (data/processed/unified, data/outputs, artifacts/models/phase1); skipped when present.
# 2. Start uvicorn on $PORT (Render sets it; default 8000).
#
# Env: DAGSHUB_USER, DAGSHUB_TOKEN (DagsHub access token) - only needed when the data is absent.
#      GBA_SKIP_DVC_PULL=1 - never pull (serve whatever is mounted).
set -eu

cd /app
MARKERS="data/processed/unified/buildings.parquet artifacts/models/phase1/prediction/xgb_h1.json artifacts/models/phase1/anomaly/detectors/index.json"

missing=0
for f in $MARKERS; do
  [ -e "$f" ] || missing=1
done

if [ "$missing" = "1" ] && [ "${GBA_SKIP_DVC_PULL:-0}" != "1" ]; then
  if [ -n "${DAGSHUB_USER:-}" ] && [ -n "${DAGSHUB_TOKEN:-}" ]; then
    echo "[entrypoint] pipeline outputs missing; pulling from DagsHub (dvc pull dvc.yaml)..."
    start=$(date +%s)
    dvc config --local core.no_scm true
    dvc remote modify --local dagshub auth basic
    dvc remote modify --local dagshub user "$DAGSHUB_USER"
    dvc remote modify --local dagshub password "$DAGSHUB_TOKEN"
    # A failed pull is not fatal: the API still starts and reports missing outputs on /api/health.
    if dvc pull dvc.yaml --jobs 4; then
      echo "[entrypoint] dvc pull done in $(( $(date +%s) - start )) s"
    else
      echo "[entrypoint] WARNING: dvc pull failed; starting without (some) data"
    fi
    rm -f .dvc/config.local   # do not leave the token on disk
    rm -rf .dvc/cache         # the workspace copies are enough; halves disk use
  else
    echo "[entrypoint] pipeline outputs missing and DAGSHUB_USER/DAGSHUB_TOKEN not set;"
    echo "[entrypoint] starting anyway: /api/health will say 'incomplete', /api/v1 returns 503."
  fi
fi

RELOAD_ARGS=""
if [ "${UVICORN_RELOAD:-0}" = "1" ] || [ "${DEBUG:-0}" = "1" ]; then
  RELOAD_ARGS="--reload --reload-dir src"
fi

exec uvicorn src.green_building.api.app:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" $RELOAD_ARGS
