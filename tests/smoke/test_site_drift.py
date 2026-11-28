"""MLOps tab "Induce drift" (api/site.py /api/site/drift/*) on the real data: the request bodies are valid
POST /api/v1/monitoring/check bodies, missing hours are sent as null, and the default example follows its rule
(no alert on the real week; every drift type at its default size and first mode raises at least one; the heatwave
changes energy use through the building's Model 4 card). Every other mode returns valid bodies."""
from __future__ import annotations

import pytest

from src.green_building.config import load_config, path

CFG = load_config()
_NEED = [path("unified", CFG) / "panel_hourly", path("unified", CFG) / "weather_hourly.parquet",
         path("unified", CFG) / "building_daily.parquet", path("outputs", CFG) / "efficiency" / "efficiency.parquet"]
pytestmark = [pytest.mark.data, pytest.mark.skipif(not all(p.exists() for p in _NEED),
                                                   reason="needs DVC data (run `dvc pull dvc.yaml`)")]


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from src.green_building.api.app import app
    return TestClient(app)


def test_options(client):
    o = client.get("/api/site/drift/options").json()
    assert o["label"] == "simulated drift" and o["default"]["week"] in o["weeks"] and len(o["weeks"]) == 52
    assert set(o["kinds"]) == {"heatwave", "sensor_fault", "new_equipment", "schedule_change"}


def test_default_example_follows_its_rule(client):
    import pandas as pd

    d0 = client.get("/api/site/drift/options").json()["default"]
    eff = pd.read_parquet(path("outputs", CFG) / "efficiency" / "efficiency.parquet", columns=["building_id", "efficiency_band"])
    assert not ((eff["building_id"] == d0["building_id"]) & (eff["efficiency_band"] == "check_data")).any()
    o = client.get("/api/site/drift/options").json()
    real_checked = False
    for kind in o["kinds"]:
        for i, mode in enumerate(o["modes"][kind]):
            r = client.get(f"/api/site/drift/week/{d0['building_id']}",
                           params={"meter": d0["meter"], "week": d0["week"], "type": kind, "mode": mode})
            assert r.status_code == 200, r.text
            d = r.json()
            assert d["label"] == "simulated drift" and len(d["rows"]) == 168 and d["drift"]["mode"] == mode
            drifted = client.post("/api/v1/monitoring/check", json=d["drifted"])
            assert drifted.status_code == 200, drifted.text
            if not real_checked:
                real = client.post("/api/v1/monitoring/check", json=d["original"])
                assert real.status_code == 200 and real.json()["alerts"] == [], real.text
                real_checked = True
            if i == 0:
                assert drifted.json()["alerts"], f"{kind} ({mode}) raised no alert"
            if kind == "heatwave":
                assert any(abs(x["drifted"] - x["original"]) > 1e-9 for x in d["rows"]), "heatwave left energy unchanged"
                assert d["drift"]["notes"] and "Model 4 card" in d["drift"]["notes"][0]
            if mode == "missing":
                days = int(d["drift"]["size"])
                assert all(x["kwh"] is None for x in d["drifted"]["readings"][168 - 24 * days:])


def test_bad_inputs(client):
    b = client.get("/api/site/drift/options").json()["default"]["building_id"]
    assert client.get(f"/api/site/drift/week/{b}", params={"week": "2017-09-05"}).status_code == 422      # not a Monday
    assert client.get(f"/api/site/drift/week/{b}", params={"week": "2016-09-05"}).status_code == 422      # not 2017
    assert client.get(f"/api/site/drift/week/{b}", params={"week": "2017-09-04", "type": "flood"}).status_code == 422
    assert client.get(f"/api/site/drift/week/{b}", params={"week": "2017-09-04", "type": "heatwave", "size": 99}).status_code == 422
    assert client.get("/api/site/drift/week/Nope_x_y", params={"week": "2017-09-04"}).status_code == 404
