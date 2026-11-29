"""/metrics exports the process_* metrics the "Docker Containers & Process Health" Grafana board charts."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

prometheus_client = pytest.importorskip("prometheus_client")

from src.green_building.api import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BOARD = ROOT / "deployment" / "monitoring" / "grafana" / "dashboards" / "docker_containers.json"


class _FakeProcess:
    @contextmanager
    def oneshot(self):
        yield

    def memory_info(self):
        return SimpleNamespace(rss=100 * 2**20, vms=300 * 2**20)

    def cpu_times(self):
        return SimpleNamespace(user=1.5, system=0.5)

    def create_time(self):
        return 1_700_000_000.0

    def num_handles(self):
        return 42


def _board_metric_names():
    exprs = [t["expr"] for p in json.loads(BOARD.read_text(encoding="utf-8"))["panels"] for t in p.get("targets", [])]
    return {m for e in exprs for m in re.findall(r"\b(process_[a-z_]+)\b", e)}


def test_psutil_collector_exports_the_board_metrics():
    registry = prometheus_client.CollectorRegistry()
    registry.register(metrics.PsutilProcessCollector(_FakeProcess()))
    out = prometheus_client.generate_latest(registry).decode()
    assert "process_resident_memory_bytes 1.048576e+08" in out
    assert "process_virtual_memory_bytes 3.145728e+08" in out
    assert "process_cpu_seconds_total 2.0" in out
    assert "process_start_time_seconds 1.7e+09" in out
    assert "process_open_fds 42.0" in out
    names = _board_metric_names()
    assert names, "the board has no process_* queries"
    for name in names:
        assert re.search(rf"^{name} ", out, re.M), f"{name} is charted by the board but not exported"


def test_default_registry_has_process_metrics():
    # Linux: prometheus_client's own collector; Windows: the psutil fallback (psutil comes with dvc).
    if not list(prometheus_client.PROCESS_COLLECTOR.collect()):
        pytest.importorskip("psutil")
    out = metrics.generate_latest().decode()
    for name in _board_metric_names():
        assert re.search(rf"^{name} ", out, re.M), name


def _active(out):
    return dict(re.findall(r'^ml_active_models\{alias="production",model="([a-z0-9_]+)",version="([^"]+)"\} 1\.0$', out, re.M))


def test_active_models_follow_the_history():
    rec = lambda model, label, status: {"model": model, "label": label, "status": status}  # noqa: E731
    history = {"versions": [rec("gba-prediction", "v0", "archived"), rec("gba-prediction", "v4", "production"),
                            rec("gba-efficiency", "v1", "production"), rec("gba-anomaly", "v0", "production")]}
    try:
        metrics.refresh_active_models(history)
        assert _active(metrics.generate_latest().decode()) == {
            "m2_prediction": "v4", "m1_efficiency": "v1", "m3_anomaly": "v0"}   # no production record: no series
    finally:
        metrics._active_models_seen["key"] = None
        metrics.refresh_active_models()                                        # back to the committed history


def test_active_models_match_the_committed_history():
    from src.green_building import versioning

    metrics._active_models_seen["key"] = None
    metrics.refresh_active_models()
    history = versioning.load()
    expected = {name: versioning.production(history, coll)["label"]
                for name, coll in metrics.ACTIVE_MODEL_COLLECTIONS.items() if versioning.production(history, coll)}
    assert expected, "the history has no production versions"
    assert _active(metrics.generate_latest().decode()) == expected
