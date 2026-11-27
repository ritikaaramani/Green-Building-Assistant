"""
Prometheus Metrics Instrumentation for Green Building Assistant API.

Collects real-time metrics for:
1. HTTP API Performance: request counts, latencies (histograms), active requests, status codes
2. ML Application Performance: model inference requests, prediction durations, model prediction errors, active models
3. System Health: uptime, process memory
"""
from __future__ import annotations

import re
import time
from typing import Any, Callable
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from fastapi import APIRouter

try:
    from prometheus_client import (
        Counter,
        Gauge,
        Histogram,
        generate_latest,
        CONTENT_TYPE_LATEST,
    )
    HAS_PROMETHEUS = True
except ImportError:
    HAS_PROMETHEUS = False
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"

    # Dummy metric classes to ensure zero runtime errors if prometheus_client is absent
    class _DummyMetric:
        def __init__(self, *args, **kwargs): pass
        def labels(self, *args, **kwargs): return self
        def inc(self, *args, **kwargs): pass
        def dec(self, *args, **kwargs): pass
        def set(self, *args, **kwargs): pass
        def observe(self, *args, **kwargs): pass

    Counter = _DummyMetric  # type: ignore
    Gauge = _DummyMetric    # type: ignore
    Histogram = _DummyMetric  # type: ignore

    def generate_latest():  # type: ignore
        return b"# prometheus_client is not installed\n"


# -----------------------------------------------------------------------------
# Metric Definitions
# -----------------------------------------------------------------------------

# 1. Standard HTTP API Metrics
HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total count of HTTP requests processed by endpoint and status code.",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

HTTP_REQUESTS_IN_PROGRESS = Gauge(
    "http_requests_in_progress",
    "Number of HTTP requests currently being processed.",
    ["method", "endpoint"],
)

# 2. ML Application Metrics
ML_PREDICTIONS_TOTAL = Counter(
    "ml_prediction_requests_total",
    "Total machine learning prediction invocations by model, horizon, and outcome.",
    ["model", "horizon", "status"],
)

ML_PREDICTION_DURATION_SECONDS = Histogram(
    "ml_prediction_duration_seconds",
    "Inference execution duration in seconds for ML models.",
    ["model", "horizon"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

ML_PREDICTION_ERRORS_TOTAL = Counter(
    "ml_prediction_errors_total",
    "Count of prediction/scoring failures by model and error category.",
    ["model", "error_type"],
)

ML_COUNTERFACTUAL_REQUESTS_TOTAL = Counter(
    "ml_counterfactual_simulations_total",
    "Count of what-if counterfactual scenario simulations evaluated.",
    ["status"],
)

ML_ACTIVE_MODELS = Gauge(
    "ml_active_models",
    "Active registered models in deployment.",
    ["model", "alias", "version"],
)

# Initialize model gauges
ML_ACTIVE_MODELS.labels(model="m1_efficiency", alias="production", version="v0").set(1)
ML_ACTIVE_MODELS.labels(model="m2_prediction", alias="production", version="v0").set(1)
ML_ACTIVE_MODELS.labels(model="m3_anomaly", alias="production", version="v0").set(1)
ML_ACTIVE_MODELS.labels(model="m4_performance", alias="production", version="v0").set(1)


# -----------------------------------------------------------------------------
# Path Normalization (Prevent Cardinality Explosion)
# -----------------------------------------------------------------------------
_PATH_PATTERNS = [
    (re.compile(r"^/api/building/[^/]+/hourly"), "/api/building/{id}/hourly"),
    (re.compile(r"^/api/building/[^/]+/daily"), "/api/building/{id}/daily"),
    (re.compile(r"^/api/building/[^/]+/prediction"), "/api/building/{id}/prediction"),
    (re.compile(r"^/api/building/[^/]+/anomalies"), "/api/building/{id}/anomalies"),
    (re.compile(r"^/api/building/[^/]+$"), "/api/building/{id}"),
    (re.compile(r"^/api/site/series/[^/]+"), "/api/site/series/{id}"),
    (re.compile(r"^/api/site/card/[^/]+/[^/]+"), "/api/site/card/{model}/{id}"),
    (re.compile(r"^/api/v1/mlops/models/[^/]+"), "/api/v1/mlops/models/{id}"),
]


def normalize_endpoint_path(path: str) -> str:
    """Group parameterized IDs into stable endpoint templates."""
    for pattern, normalized in _PATH_PATTERNS:
        if pattern.match(path):
            return normalized
    return path


# -----------------------------------------------------------------------------
# Prometheus ASGI Middleware
# -----------------------------------------------------------------------------
class PrometheusMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        endpoint = normalize_endpoint_path(request.url.path)
        method = request.method

        # Skip recording Prometheus scrape endpoint itself to avoid recursion
        if endpoint == "/metrics":
            return await call_next(request)

        HTTP_REQUESTS_IN_PROGRESS.labels(method=method, endpoint=endpoint).inc()
        start_time = time.perf_counter()
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        except Exception:
            status_code = 500
            raise
        finally:
            duration = time.perf_counter() - start_time
            HTTP_REQUEST_DURATION_SECONDS.labels(method=method, endpoint=endpoint).observe(duration)
            HTTP_REQUESTS_TOTAL.labels(method=method, endpoint=endpoint, status_code=str(status_code)).inc()
            HTTP_REQUESTS_IN_PROGRESS.labels(method=method, endpoint=endpoint).dec()


# -----------------------------------------------------------------------------
# Metrics Router (/metrics)
# -----------------------------------------------------------------------------
metrics_router = APIRouter(tags=["metrics"])


@metrics_router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Exposes Prometheus scrapable metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# -----------------------------------------------------------------------------
# ML Measurement Instrumentation Helpers
# -----------------------------------------------------------------------------
def record_ml_prediction(model: str, horizon: int | str, duration_sec: float, success: bool = True) -> None:
    """Record an ML prediction execution with duration and status."""
    status = "success" if success else "failure"
    ML_PREDICTIONS_TOTAL.labels(model=model, horizon=str(horizon), status=status).inc()
    ML_PREDICTION_DURATION_SECONDS.labels(model=model, horizon=str(horizon)).observe(duration_sec)


def record_ml_error(model: str, error_type: str) -> None:
    """Record an ML scoring or prediction error."""
    ML_PREDICTION_ERRORS_TOTAL.labels(model=model, error_type=error_type).inc()


def record_counterfactual(success: bool = True) -> None:
    """Record a what-if counterfactual scenario simulation."""
    ML_COUNTERFACTUAL_REQUESTS_TOTAL.labels(status="success" if success else "failure").inc()
