"""Live Prediction tab (POST /api/v1/live/step, /api/v1/live/retrain) on the real data: the replay without drift equals
the real readings and the pipeline's stored Model 2 forecasts, the default demo drift escalates the verdict, every
meter runs, the API key is required, and quick retrain returns a candidate that is never production."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.green_building.config import load_config, path

CFG = load_config()
_NEED = [path("unified", CFG) / "panel_hourly", path("unified", CFG) / "weather_hourly.parquet",
         path("unified", CFG) / "building_daily.parquet", path("outputs", CFG) / "prediction" / "predictions_h1.parquet",
         path("outputs", CFG) / "recommendations" / "recommendations.parquet"]
pytestmark = [pytest.mark.data, pytest.mark.skipif(not all(p.exists() for p in _NEED),
                                                   reason="needs DVC data (run `dvc pull dvc.yaml`)")]
KEY = {"X-API-Key": "test-key"}


@pytest.fixture(scope="module")
def client():
    import os

    from fastapi.testclient import TestClient

    from src.green_building.api.app import app
    os.environ["GBA_API_KEY"] = "test-key"
    return TestClient(app)


@pytest.fixture(scope="module")
def default(client):
    return client.get("/api/v1/live/factors").json()["default"]


def step(client, default, sim_time, hours=6, drift=None, building=None, meter="electricity", model="m2"):
    body = {"model": model, "building_id": building or default["building_id"], "meter": meter, "sim_time": sim_time, "hours": hours, "drift": drift}
    r = client.post("/api/v1/live/step", json=body, headers=KEY)
    assert r.status_code == 200, r.text
    return r.json()


def test_key_required(client, default):
    r = client.post("/api/v1/live/step", json={"building_id": default["building_id"], "sim_time": "2017-07-10T00:00"})
    assert r.status_code == 401


def test_no_drift_replays_the_real_data_and_the_stored_forecasts(client, default):
    r = step(client, default, "2017-10-11T00:00", 24)
    assert r["labels"]["replay"] == "Replaying 2017 data as if live" and r["labels"]["drift"] is None
    stored = pd.read_parquet(path("outputs", CFG) / "prediction" / "predictions_h1.parquet",
                             filters=[("building_id", "==", default["building_id"])])
    stored = stored.set_index("timestamp")
    matched = 0
    for s in r["series"]:
        t = pd.Timestamp(s["t"])
        if t in stored.index and s["forecast"] is not None:
            assert s["forecast"] == pytest.approx(float(stored.at[t, "xgboost"]), abs=1e-2)
            assert s["original"] == pytest.approx(float(stored.at[t, "actual"]), abs=1e-3)
            matched += 1
    assert matched >= 20
    assert len(r["panels"]) >= 20 and all(p["reasons"] for p in r["panels"])
    assert r["verdict"]["urgency"] in ("OK", "Watch")


def test_default_drift_escalates_and_retrain_helps(client, default):
    d = default["drift"]
    later = pd.Timestamp(d["factors"][0]["onset"]) + pd.Timedelta(days=6)
    v = step(client, default, f"{later:%Y-%m-%dT%H:00}", 1, d)
    assert v["labels"]["drift"] == "simulated drift" and v["verdict"]["urgency"] in ("Medium", "High", "Critical")
    assert v["verdict"]["retrain_offered"] and v["verdict"]["gauges"]
    r = client.post("/api/v1/live/retrain", json={"building_id": default["building_id"], "latest": f"{later:%Y-%m-%dT%H:00}", "drift": d,
                                                  "wait": True}, headers=KEY)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["status"] == "done" and any("choosing settings" in x for x in j["log"]) and any("tree" in x for x in j["log"])
    c = j["result"]
    assert c["status"] == "candidate" and c["trained_on"]["simulated_drift"] is True
    assert "never promoted" in c["promotion"] and "not the model registry" in c["stored"]
    assert c["mae"]["candidate"] < c["mae"]["production"]


@pytest.mark.parametrize("meter", ["chilledwater", "steam", "hotwater", "gas", "water", "irrigation", "solar"])
def test_every_meter_runs(client, default, meter):
    from src.green_building.live import step as S
    t = S._buildings()
    b = t[t[f"has_{meter}"].astype(bool)].index
    for bid in b[:5]:                    # first building with enough readings in the 4 weeks before
        r = client.post("/api/v1/live/step", json={"building_id": bid, "meter": meter, "sim_time": "2017-08-01T00:00", "hours": 6},
                        headers=KEY)
        if r.status_code == 200:
            assert r.json()["meter"] == meter and len(r.json()["series"]) == 6
            return
        assert r.status_code in (404, 422), r.text
    pytest.fail(f"no {meter} building could be replayed")


def test_bad_input(client, default):
    bad = client.post("/api/v1/live/step", json={"building_id": default["building_id"], "sim_time": "2017-07-10T00:00",
                                                 "drift": {"factors": [{"key": "flood"}]}}, headers=KEY)
    assert bad.status_code == 422 and "unknown drift factor" in bad.json()["detail"]
    assert client.post("/api/v1/live/step", json={"building_id": "nope", "sim_time": "2017-07-10T00:00"}, headers=KEY).status_code == 404


@pytest.mark.parametrize("model", ["m1", "m3", "m4"])
def test_other_models_replay_and_escalate(client, default, model):
    calm = step(client, default, "2017-07-05T00:00", 6, None, model=model)
    blk = calm.get("model_inference") or calm.get("anomaly")
    assert blk["available"] and calm["verdict"]["urgency"] in ("OK", "Watch")
    assert calm["verdict"]["gauges"][0]["threshold"]                    # an alert line measured on real data
    stuck = {"factors": [{"key": "stuck", "onset": "2017-07-06T00:00", "ramp_hours": 0}]}
    assert step(client, default, "2017-07-12T00:00", 6, stuck, model=model)["verdict"]["urgency"] == "Critical"
    assert not step(client, default, "2017-07-12T00:00", 6, stuck, model=model)["verdict"]["retrain_offered"]


def test_model4_timer_pump_reaches_high(client, default):
    v = step(client, default, "2017-07-24T00:00", 6, default["drift"], model="m4")
    assert v["verdict"]["urgency"] in ("High", "Critical") and v["model_inference"]["days"]


def test_model3_flags_drift_and_refit_is_a_candidate(client, default):
    d = default["drift"]
    v = step(client, default, "2017-07-12T00:00", 6, d, model="m3")
    assert v["verdict"]["urgency"] in ("Medium", "High", "Critical") and v["verdict"]["retrain_offered"]
    assert any(s.get("flag") for s in v["series"]) and v["anomaly"]["episodes"]
    r = client.post("/api/v1/live/retrain", json={"model": "m3", "building_id": default["building_id"], "latest": "2017-07-12T00:00",
                                                  "drift": d, "wait": True}, headers=KEY)
    assert r.status_code == 200, r.text
    c = r.json()["result"]
    assert c["status"] == "candidate" and "not the model registry" in c["stored"]
    assert c["flag_rate"]["candidate"] < c["flag_rate"]["production"] and c["planted_spikes"]["planted"] == 4
    assert client.post("/api/v1/live/retrain", json={"model": "m4", "building_id": default["building_id"],
                                                     "latest": "2017-07-12T00:00"}, headers=KEY).status_code == 422


def test_recommendations_endpoint(client):
    j = client.get("/api/v1/live/recommendations?limit=5").json()
    assert j["total"] == j["total_all"] > 0 and len(j["rows"]) == 5
    assert len({r["action_id"] for r in j["best_per_action"]}) == len(j["best_per_action"])
    units = {"electricity": {"kWh"}, "solar": {"kWh"}, "chilledwater": {"kWh (converted)", "native units"},
             "hotwater": {"kWh (converted)", "native units"}}
    for r in j["rows"] + j["best_per_action"]:          # one figure per meter, in that meter's unit
        ms = [x["meter"] for x in r["energy_by_meter"]]
        assert len(ms) == len(set(ms))
        for x in r["energy_by_meter"]:
            assert x["unit"] in units.get(x["meter"], {"native units"}) and x["rank_in_meter"] >= 1
    st = client.get("/api/v1/live/recommendations?meter=steam&limit=50").json()["rows"]
    top = [r for r in st if r["priority_score"] == st[0]["priority_score"]]
    v = [next((x["value"] for x in r["energy_by_meter"] if x["meter"] == "steam"), -1) for r in top]
    assert v == sorted(v, reverse=True)                 # ranked within steam only
    p = [r["priority_score"] for r in j["rows"]]
    assert p == sorted(p, reverse=True)
    b = client.get("/api/v1/live/recommendations?building_id=Fox_assembly_Dixie").json()
    assert all(r["building_id"] == "Fox_assembly_Dixie" for r in b["rows"]) and b["best_per_action"] == []


def test_site_scripts_are_never_served_stale_and_have_the_drift_button(client):
    r = client.get("/dashboard/js/live.js")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    assert 'id="lv-inject"' in r.text and "Simulate drift" in r.text
    assert client.get("/").headers["cache-control"] == "no-cache"


def test_quick_retrain_runs_the_script_as_a_job_and_the_replay_uses_the_candidate(client, default):
    """The button's path: POST starts `python scripts/quick_retrain.py` as a separate process (its lines are returned
    by the job endpoint, as printed in the server terminal); the candidate then forecasts the rest of the replay."""
    import time
    d = default["drift"]
    later = pd.Timestamp(d["factors"][0]["onset"]) + pd.Timedelta(days=6)
    j = client.post("/api/v1/live/retrain", json={"building_id": default["building_id"], "latest": f"{later:%Y-%m-%dT%H:00}", "drift": d},
                    headers=KEY).json()
    assert j["status"] == "running" and j["command"].startswith("python scripts/quick_retrain.py --model m2")
    t0, lines = time.time(), []
    while True:
        k = client.get(f"/api/v1/live/retrain/{j['job_id']}?since={len(lines)}").json()
        lines += k["log"]
        if k["status"] != "running" or time.time() - t0 > 300:
            break
        time.sleep(0.5)
    assert k["status"] == "done", (k.get("error"), lines[-5:])
    assert any("choosing settings" in x for x in lines) and any("saved candidate" in x for x in lines)
    cid = k["result"]["candidate_id"]
    nxt = later + pd.Timedelta(hours=1)
    body = {"building_id": default["building_id"], "meter": "electricity", "sim_time": f"{nxt:%Y-%m-%dT%H:00}", "hours": 48, "drift": d}
    prod = client.post("/api/v1/live/step", json=body, headers=KEY).json()
    cand = client.post("/api/v1/live/step", json={**body, "candidate": cid, "candidate_from": f"{nxt:%Y-%m-%dT%H:00}"}, headers=KEY).json()
    assert {s["forecast_by"] for s in cand["series"]} == {"retrained"} and cand["forecast_model"]["candidate_id"] == cid

    def err(o):
        y = np.array([s["drifted"] for s in o["series"]], float)
        f = np.array([np.nan if s["forecast"] is None else s["forecast"] for s in o["series"]], float)
        ok = np.isfinite(y) & np.isfinite(f)
        return np.mean(np.abs(y[ok] - f[ok]))
    assert err(cand) < err(prod)                         # the retrained forecasts follow the drifted readings better
    assert client.get("/api/v1/live/retrain/nope").status_code == 404
    bad = client.post("/api/v1/live/step", json={**body, "candidate": "live-000000000000"}, headers=KEY)
    assert bad.status_code == 409
