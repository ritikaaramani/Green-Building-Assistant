"""Site endpoints (api/site.py) on the real outputs: portfolio lists, building bundle, series grid, model tabs, footer,
and the "Run a forecast" request bodies reproducing the stored Model 2 prediction through /api/v1."""
from __future__ import annotations

import pytest

from src.green_building.config import load_config, path

CFG = load_config()
_NEED = [path("outputs", CFG) / "recommendations" / "recommendations.parquet", path("models", CFG) / "prediction" / "xgb_h1.json",
         path("outputs", CFG) / "prediction" / "predictions_h1.parquet", path("unified", CFG) / "panel_hourly"]
pytestmark = [pytest.mark.data, pytest.mark.skipif(not all(p.exists() for p in _NEED),
                                                   reason="needs DVC data (run `dvc pull dvc.yaml`)")]
B = "Bear_assembly_Angel"


@pytest.fixture(scope="module")
def client(monkeypatch_module):
    from fastapi.testclient import TestClient

    from src.green_building.api.app import app
    monkeypatch_module.setenv("GBA_API_KEY", "gba-test-only-not-a-secret")
    return TestClient(app, headers={"X-API-Key": "gba-test-only-not-a-secret"})


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    mp.setenv("WANDB_MODE", "disabled")
    mp.setenv("GBA_MODEL_SOURCE", "local")
    yield mp
    mp.undo()


def test_portfolio_lists(client):
    p = client.get("/api/site/portfolio").json()
    assert p["strip"]["buildings"] == 1636 and p["default_building"]
    ratios = [r["ratio"] for r in p["least_efficient"]]
    assert ratios == sorted(ratios, reverse=True)
    assert all(r["ratio"] <= 5 for r in p["least_efficient"]) or p["check_data_total"] == 0
    exc = [r["excess"] for r in p["anomaly_energy"]]
    assert exc == sorted(exc, reverse=True) and all(e > 0 for e in exc)
    assert client.get("/api/site/portfolio?meter=nope").status_code == 422


def test_building_bundle_and_series(client):
    b = client.get(f"/api/site/building/{B}").json()
    assert isinstance(b["metadata"]["yearbuilt"], (int, type(None)))
    assert {m["meter"] for m in b["meters"]} >= {"electricity"} and b["meters"][0]["unit"] == "kWh"
    s = client.get(f"/api/site/series/{B}?start=2017-10-01&days=7&horizon=24").json()
    assert len(s["rows"]) == 7 * 24 and s["rows"][0]["timestamp"] == "2017-10-01 00:00"  # full grid from the start hour
    assert s["prediction_available"] and any(r["xgboost"] is not None for r in s["rows"])
    assert all(e["end"] >= s["start"] for e in s["episodes"])


def test_forecast_input_reproduces_stored_prediction(client):
    for h in (1, 24):
        fi = client.get(f"/api/site/forecast-input/{B}?target=2017-10-11 13:00&horizon={h}").json()
        r = client.post("/api/v1/predict/energy", json=fi["predict"])
        assert r.status_code == 200, r.text
        assert abs(r.json()["prediction_kwh"] - fi["stored"]["prediction_kwh"]) < 1e-3
    a = client.post("/api/v1/score/anomaly", json=fi["anomaly"])
    assert a.status_code == 200 and a.json()["hours_scored"] == 48


def test_model_tabs_and_footer(client):
    for k in ("m1", "m2", "m3", "m4"):
        t = client.get(f"/api/site/model/{k}").json()
        assert t["features"]["used"] and t["gates"] and t["model_card"].startswith("/model-cards/")
        assert all(g["passed"] or g["known_exception"] for g in t["gates"])
    f = client.get("/api/site/footer").json()
    assert len(f["checks"]) == 16 and all(c["passed"] for c in f["checks"])
    assert client.get("/api/site/model/m9").status_code == 404


def test_m1_view_peers_and_stability(client):
    bid = client.get("/api/site/portfolio").json()["default_building"]
    d = client.get(f"/api/site/m1/{bid}?meter=electricity").json()
    e = d["building"]
    assert e["building_id"] == bid and len(d["peers"]) == e["peer_n"] >= 10   # the whole peer group, this building included
    assert bid in {p["building_id"] for p in d["peers"]} and {p["band_raw"] for p in d["peers"]} <= {"efficient", "typical", "inefficient"}
    assert len(d["stability"]) > 1000 and all(0 <= x <= 100 and 0 <= y <= 100 for x, y in d["stability"])
    assert client.get(f"/api/site/m1/{B}?meter=electricity").json()["building"] is None   # not assessed: no peers, scatter still there
    assert client.get(f"/api/site/m1/{bid}?meter=nope").status_code == 422


def test_m3_injection_worked_example(client):
    bid = client.get("/api/site/portfolio").json()["default_building"]
    d = client.get(f"/api/site/m3/injection/{bid}?type=level_shift").json()
    assert d["type"] == "level_shift" and d["planted_hours"] == 72 and 0 <= d["caught_hours"] <= 72
    rows = d["rows"]
    assert len(rows) == 168 and sum(r["planted"] for r in rows) == 72
    for r in rows:   # only the planted hours change, by the factor of models/anomaly/train.py inject()
        if r["original"] is not None:
            assert abs(r["injected"] - r["original"] * (1.4 if r["planted"] else 1)) < 1e-6 * max(1, r["original"])
    assert d["after"]["flagged"] >= d["caught_hours"] and len(d["after"]["hours"]) == 168
    assert client.get(f"/api/site/m3/injection/{bid}?type=nope").status_code == 422


def test_suggested_buildings_one_per_action(client):
    p = client.get("/api/site/portfolio").json()
    s = p["suggested"]
    assert len(s) == 5 and len({x["action"] for x in s}) == 5 and len({x["building_id"] for x in s}) == 5
    assert [x["priority"] for x in s] == sorted((x["priority"] for x in s), reverse=True)
    f = client.get("/api/site/footer").json()
    assert f["repository"].startswith("https://github.com/") and (f["wandb_project"] or "").startswith("https://wandb.ai/")
