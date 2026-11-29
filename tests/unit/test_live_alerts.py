"""Live-tab alerts: POST /api/v1/live/step publishes its verdict as gba_live_drift_level for Prometheus, and the Grafana
alerting files mail through settings from the local environment only (no address or password in the repository)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
ALERTING = ROOT / "deployment" / "monitoring" / "grafana" / "provisioning" / "alerting"
KEY = {"X-API-Key": "test-key"}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.green_building.api.app import app
    os.environ["GBA_API_KEY"] = "test-key"
    return TestClient(app)


def test_a_live_verdict_is_published_as_a_metric(client, monkeypatch):
    pytest.importorskip("prometheus_client")
    from src.green_building.live import step as S
    monkeypatch.setattr(S, "step", lambda *a, **k: {"verdict": {"urgency": "High"}, "series": []})
    body = {"model": "m2", "building_id": "Test_building_X", "meter": "electricity", "sim_time": "2017-07-10T00:00", "hours": 1,
            "drift": {"factors": [{"key": "equipment_added", "intensity": 40, "onset": "2017-07-06T00:00"}]}}
    assert client.post("/api/v1/live/step", json=body, headers=KEY).status_code == 200
    text = client.get("/metrics").text
    line = next(x for x in text.splitlines() if x.startswith("gba_live_drift_level{") and "Test_building_X" in x)
    assert 'simulated="yes"' in line and line.endswith(" 3.0")


def test_alert_files_mail_through_the_environment_only():
    files = {p.name: p.read_text(encoding="utf-8") for p in ALERTING.glob("*.yml")}
    assert set(files) == {"contact-points.yml", "policies.yml", "rules.yml"}
    for text in files.values():
        yaml.safe_load(text)
        assert "@" not in text.replace("${GBA_ALERT_EMAIL}", "")      # no address written in the repository
        assert "$$" not in text                                       # Grafana alerting does not unescape $$
    doc = yaml.safe_load(files["rules.yml"])
    rules = [r for g in doc["groups"] for r in g["rules"]]
    assert {r["uid"] for r in rules} == {"gba-drift-high", "gba-drift-critical", "gba-api-down", "gba-api-5xx", "gba-api-slow"}
    assert doc["deleteRules"] == [{"orgId": 1, "uid": "gba-drift-confirmed"}]
    cond = {r["uid"]: r["data"][1]["model"]["conditions"][0]["evaluator"] for r in rules}
    # level 3 = High only, level 4 = Critical only (each its own mail)
    assert cond["gba-drift-high"] == {"type": "within_range", "params": [2.5, 3.5]}
    assert cond["gba-drift-critical"] == {"type": "gt", "params": [3.5]}
    urgency = next(g for g in doc["groups"] if g["name"] == "gba-live-urgency")
    assert urgency["interval"] == "10s" and all(r["for"] == "0s" for r in urgency["rules"])
    policy = yaml.safe_load(files["policies.yml"])["policies"][0]
    assert policy["group_wait"] == "0s" and "building_id" in policy["group_by"]
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "GF_SMTP_PASSWORD=${GBA_SMTP_PASSWORD:-}" in compose and "GBA_ALERT_EMAIL=${GBA_ALERT_EMAIL" in compose


def _count(text: str, model: str, status: str) -> float:
    pre = "ml_prediction_requests_total{"
    return sum(float(x.rsplit(" ", 1)[1]) for x in text.splitlines()
               if x.startswith(pre) and f'model="{model}"' in x and 'horizon="live"' in x and f'status="{status}"' in x)


def test_live_runs_count_as_model_inference(client, monkeypatch):
    pytest.importorskip("prometheus_client")
    from src.green_building.live import step as S
    body = {"model": "m3", "building_id": "Test_building_Y", "meter": "electricity", "sim_time": "2017-07-10T00:00", "hours": 1}
    before = client.get("/metrics").text
    monkeypatch.setattr(S, "step", lambda *a, **k: {"verdict": {"urgency": "OK"}, "series": []})
    assert client.post("/api/v1/live/step", json=body, headers=KEY).status_code == 200

    def broken(*a, **k):
        raise S.StepError(422, "not enough readings")
    monkeypatch.setattr(S, "step", broken)
    assert client.post("/api/v1/live/step", json=body, headers=KEY).status_code == 422
    after = client.get("/metrics").text
    assert _count(after, "m3_anomaly", "success") == _count(before, "m3_anomaly", "success") + 1
    assert _count(after, "m3_anomaly", "failure") == _count(before, "m3_anomaly", "failure") + 1
