"""POST /api/v1/monitoring/check: input validation (CI) and parity with the batch detector values (needs DVC data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.green_building.config import ROOT, load_config, path


@pytest.fixture
def client():
    from src.green_building.api.app import app
    return TestClient(app)


def _body(start="2017-10-02T00:00:00", hours=168, **kw):
    t0 = pd.Timestamp(start)
    return {"building_id": "Bear_education_Wm", "meter": "electricity", "window_start": start,
            "readings": [{"timestamp": (t0 + pd.Timedelta(hours=h)).isoformat(), "kwh": 100.0} for h in range(hours)], **kw}


@pytest.mark.parametrize("body,msg", [
    (_body(start="2017-10-02T06:00:00"), "midnight"),
    (_body(start="2016-10-03T00:00:00"), "2017-01-01 or later"),
    (_body(hours=169), "outside the window"),
    ({**_body(), "weather": [{"timestamp": "2017-10-09T00:00:00", "airTemperature": 10}]}, "weather: 1 hour(s) outside"),
])
def test_validation(client, body, msg):
    r = client.post("/api/v1/monitoring/check", json=body)
    assert r.status_code == 422 and msg in r.text


DATA = (path("unified", load_config()) / "building_daily.parquet").exists() and \
    (ROOT / "reports" / "phase3" / "live_reference.json").exists()


@pytest.mark.data
@pytest.mark.skipif(not DATA, reason="needs DVC data (dvc pull dvc.yaml) and the drift outputs")
@pytest.mark.parametrize("building,meter,week", [("Bear_education_Wm", "electricity", "2017-10-09"),
                                                  ("Hog_office_Guadalupe", "steam", "2017-08-21")])
def test_live_check_equals_batch_values(client, building, meter, week):
    from src.green_building.monitoring import compute as c
    cfg = load_config()
    w = pd.Timestamp(week)
    md = c.load_meter(meter, cfg, [building])
    bv = c.building_week(md, w, c.h1_building_nmae(md))
    site = str(md.sites[0])
    sv = c.site_week(c.load_site_weather(cfg), w, [site])[site]
    a = md.t(w)
    wx = pd.read_parquet(path("unified", cfg) / "weather_hourly.parquet", filters=[("site_id", "=", site)])
    wx = wx[(wx["timestamp"] >= w) & (wx["timestamp"] < w + pd.Timedelta(days=7))]
    ts = md.index[a:a + 168]
    body = {"building_id": building, "meter": meter, "window_start": w.isoformat(),
            "readings": [{"timestamp": t.isoformat(), "kwh": None if not np.isfinite(v) else float(v)} for t, v in zip(ts, md.y[a:a + 168, 0])],
            "forecasts": [{"timestamp": t.isoformat(), "kwh": float(v)} for t, v in zip(ts, md.pred[a:a + 168, 0]) if np.isfinite(v)],
            "weather": [{"timestamp": r.timestamp.isoformat(), **{f: (None if pd.isna(getattr(r, f)) else float(getattr(r, f)))
                                                                  for f in c.WEATHER_FEATURES}} for r in wx.itertuples()]}
    r = client.post("/api/v1/monitoring/check", json=body)
    assert r.status_code == 200, r.text
    s = r.json()["scores"]
    close = lambda x, y: (x is None and not np.isfinite(y)) or abs(x - y) < 1e-3  # noqa: E731
    assert close(s["level_ratio"], float(np.exp(bv["level"][0])))
    assert close(s["schedule_change"], float(bv["schedule"][0]))
    assert close(s["error_ratio"], float(bv["error"][0]))
    assert (s["stuck_hours"], s["zero_run_hours"], s["missing_run_hours"], s["dead_hours"]) == \
        tuple(int(bv[k][0]) for k in ("stuck_value", "zero_run", "missing_run", "dead_hours"))
    for f, v in sv.items():
        assert close(s["site_weather_ks"][f], v)
