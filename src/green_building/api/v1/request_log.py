"""Structured JSON log line per /api/v1 request, written to stdout (Vercel collects stdout into its runtime logs).

One line per request: {"event": "api_v1_request", "ts", "method", "endpoint", "status", "latency_ms", ...} plus what
the route adds with `note()`: building_id, meter, horizon, model, model_version, model_label (our version label from
reports/phase3/model_versions.json), prediction (or the number of flagged hours / alerts). Never logged: request or
response bodies, query strings, headers, client addresses, environment or credentials. A route only notes fields from the validated request and from its own result.
"""
from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
from datetime import datetime, timezone
from typing import Any, Optional

from starlette.requests import Request

LOGGER = logging.getLogger("gba.api.v1.requests")
PREFIX = "/api/v1"
ALLOWED = {"building_id", "meter", "horizon", "model", "model_version", "model_label", "prediction", "unit", "scenario",
           "flagged_hours", "alerts", "error"}
_fields: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("gba_v1_log_fields", default=None)


class _StdoutHandler(logging.Handler):
    """Writes to the current sys.stdout at emit time (so test capture and Vercel both see it)."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            print(record.getMessage(), file=sys.stdout, flush=True)
        except Exception:  # pragma: no cover - logging must never break a request
            self.handleError(record)


if not any(isinstance(h, _StdoutHandler) for h in LOGGER.handlers):
    LOGGER.addHandler(_StdoutHandler())
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False


def note(**fields: Any) -> None:
    """Add fields to the current request's log line (only names in ALLOWED; None values are skipped)."""
    d = _fields.get()
    if d is None:
        return
    for k, v in fields.items():
        if k in ALLOWED and v is not None:
            d[k] = v


def note_model(info: Optional[dict], prefix: str = "model") -> None:
    if info:
        from src.green_building.versioning import label_for
        note(**{prefix: info.get("name"), f"{prefix}_version": info.get("version"),
                f"{prefix}_label": label_for(info.get("name"), info.get("version"), info.get("source"))})


async def middleware(request: Request, call_next):
    if not request.url.path.startswith(PREFIX):
        return await call_next(request)
    fields: dict = {}
    token = _fields.set(fields)
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        _fields.reset(token)
        rec = {"event": "api_v1_request", "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "method": request.method, "endpoint": request.url.path, "status": status,
               "latency_ms": round((time.perf_counter() - t0) * 1000, 1), **fields}
        LOGGER.info(json.dumps(rec, default=str, separators=(",", ":")))
