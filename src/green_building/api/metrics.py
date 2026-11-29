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
from typing import Callable

from fastapi import APIRouter
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

try:
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        Counter,
        Gauge,
        Histogram,
        generate_latest,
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

# The production version of each model's electricity collection, read from the version history
# (reports/phase3/model_versions.json) at each scrape, so a promotion or rollback shows without a restart.
ACTIVE_MODEL_COLLECTIONS = {
    "m1_efficiency": "gba-efficiency",
    "m2_prediction": "gba-prediction",
    "m3_anomaly": "gba-anomaly",
    "m4_performance": "gba-performance",
}
_active_models_seen = {"key": None}


def refresh_active_models(history: dict | None = None) -> None:
    """Set ml_active_models{model, alias="production", version} from the history; keep the last values on any error."""
    if not HAS_PROMETHEUS:
        return
    try:
        from src.green_building import versioning

        if history is None:
            path = versioning.history_file()
            key = (str(path), path.stat().st_mtime_ns)
            if key == _active_models_seen["key"]:
                return
            history = versioning.load(path)
        else:
            key = None
        labels = {}
        for name, collection in ACTIVE_MODEL_COLLECTIONS.items():
            rec = versioning.production(history, collection)
            if rec:
                labels[name] = rec["label"]
    except Exception:  # noqa: BLE001 - /metrics must keep answering when the history cannot be read
        return
    ML_ACTIVE_MODELS.clear()
    for name, label in labels.items():
        ML_ACTIVE_MODELS.labels(model=name, alias="production", version=label).set(1)
    _active_models_seen["key"] = key


# -----------------------------------------------------------------------------
# Process metrics on Windows
# -----------------------------------------------------------------------------
# prometheus_client's built-in process collector reads /proc, so it exports nothing on Windows (the local
# uvicorn); the "Docker Containers & Process Health" Grafana board then shows "No data". This collector
# exports the same process_* names from psutil, and is registered only where the built-in one is empty.
class PsutilProcessCollector:
    """process_* metrics (memory, CPU, start time, open handles) of one process, read through psutil."""

    def __init__(self, process) -> None:
        self._process = process

    def collect(self):
        from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

        p = self._process
        with p.oneshot():
            mem, cpu, started = p.memory_info(), p.cpu_times(), p.create_time()
            handles = p.num_handles() if hasattr(p, "num_handles") else p.num_fds()
        yield GaugeMetricFamily("process_virtual_memory_bytes", "Virtual memory size in bytes.", value=mem.vms)
        yield GaugeMetricFamily("process_resident_memory_bytes", "Resident memory size in bytes.", value=mem.rss)
        yield GaugeMetricFamily("process_start_time_seconds",
                                "Start time of the process since unix epoch in seconds.", value=started)
        yield CounterMetricFamily("process_cpu_seconds_total", "Total user and system CPU time spent in seconds.",
                                  value=cpu.user + cpu.system)
        yield GaugeMetricFamily("process_open_fds", "Number of open file descriptors (open handles on Windows).",
                                value=handles)


_PSUTIL_COLLECTOR = None


def register_process_metrics_fallback():
    """Register PsutilProcessCollector when the built-in process collector exports nothing (Windows).

    Returns the registered collector, or None when it is not needed or psutil is not installed.
    """
    global _PSUTIL_COLLECTOR
    if not HAS_PROMETHEUS or _PSUTIL_COLLECTOR is not None:
        return _PSUTIL_COLLECTOR
    from prometheus_client import PROCESS_COLLECTOR, REGISTRY

    if list(PROCESS_COLLECTOR.collect()):
        return None  # Linux: the built-in collector already exports process_*
    try:
        import psutil
    except ImportError:
        return None
    collector = PsutilProcessCollector(psutil.Process())
    REGISTRY.register(collector)
    _PSUTIL_COLLECTOR = collector
    return collector


register_process_metrics_fallback()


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
    refresh_active_models()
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
