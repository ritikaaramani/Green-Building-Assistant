"""Request validation of the v1 inference schemas: ranges, hourly alignment, duplicates, leakage, history."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from src.green_building.api.v1 import schemas as S

T = datetime(2017, 7, 1, 13)
H = timedelta(hours=1)


def readings(end: datetime, n: int = 200, kwh=10.0, missing=()):
    return [{"timestamp": end - i * H, "kwh": None if i in missing else kwh} for i in range(n)]


def weather(end: datetime, n: int = 24):
    return [{"timestamp": end - i * H, "airTemperature": 20.0, "dewTemperature": 10.0, "cloudCoverage": 2, "windSpeed": 3.0, "seaLvlPressure": 1010.0} for i in range(n)]


def req(**over):
    base = dict(building_id="Bear_assembly_Jose", horizon_hours=1, target_timestamp=T, readings=readings(T - H), weather=weather(T))
    base.update(over)
    return base


def err(model, payload) -> str:
    with pytest.raises(ValidationError) as e:
        model(**payload)
    return str(e.value)


# ------------------------------------------------------------------ predict/energy
def test_valid_request_and_issue_time():
    r = S.EnergyPredictRequest(**req())
    assert r.issued_at == T - H and len(r.readings) == 200
    r24 = S.EnergyPredictRequest(**req(horizon_hours=24, readings=readings(T - 24 * H)))
    assert r24.issued_at == T - 24 * H


def test_gaps_are_allowed_when_enough_hours_are_observed():
    r = S.EnergyPredictRequest(**req(readings=readings(T - H, n=168, missing=range(0, 80))))
    assert sum(x.kwh is None for x in r.readings) == 80


@pytest.mark.parametrize("payload, expected", [
    (req(readings=[{"timestamp": T - H, "kwh": -1.0}] + readings(T - 2 * H)), "greater than or equal to 0"),
    (req(readings=readings(T)), "after the issue time 2017-07-01 12:00"),
    (req(horizon_hours=24, readings=readings(T - H)), "after the issue time 2017-06-30 13:00"),
    (req(readings=readings(T - H, n=50)), "only 50 observed reading(s) in the 168-hour window"),
    (req(readings=readings(T - H, n=168, missing=range(0, 100))), "only 68 observed reading(s)"),
    (req(target_timestamp=datetime(2017, 7, 1, 13, 30)), "must be on the hour"),
    (req(target_timestamp=datetime(2017, 7, 1, 13, tzinfo=timezone.utc)), "site-local and naive"),
    (req(readings=readings(T - H) + readings(T - H, n=1)), "readings: duplicate timestamps"),
    (req(weather=weather(T - H)), "weather must include the target hour 2017-07-01 13:00"),
    (req(horizon_hours=6), "horizon_hours"),
    (req(readings=[]), "at least 1 item"),
    (req(unexpected=1), "Extra inputs are not permitted"),
    (req(weather=[{"timestamp": T, "windSpeed": -2}]), "greater than or equal to 0"),
])
def test_invalid_predict_requests_say_what_is_wrong(payload, expected):
    assert expected in err(S.EnergyPredictRequest, payload)


# ------------------------------------------------------------------ score/anomaly
START = datetime(2017, 9, 10)
END = START + 71 * H


def areq(**over):
    base = dict(building_id="Bear_assembly_Jose", window_start=START, window_end=END,
                readings=readings(END, n=72 + 192), weather=weather(END, n=72 + 47))
    base.update(over)
    return base


def test_valid_anomaly_request_with_weather_or_forecasts():
    S.AnomalyScoreRequest(**areq())
    fc = [{"timestamp": START - 24 * H + i * H, "kwh": 9.5} for i in range(96)]
    r = S.AnomalyScoreRequest(**areq(weather=None, forecasts=fc, zscore_threshold=4.0, episode_gap_hours=2))
    assert r.zscore_threshold == 4.0 and r.weather is None


@pytest.mark.parametrize("payload, expected", [
    (areq(window_end=START - H), "is before window_start"),
    (areq(window_end=START + 800 * H, readings=readings(START + 800 * H, n=801 + 192), weather=weather(START + 800 * H, n=850)), "at most 744 hours"),
    (areq(readings=readings(END, n=72 + 100)), "must start at or before 2017-09-02 00:00"),
    (areq(readings=readings(START - 2 * H, n=300)), "before window_start"),
    (areq(weather=None), "weather is required when forecasts are not supplied"),
    (areq(weather=weather(END, n=72)), "must cover at least 2017-09-09 00:00"),
    (areq(weather=None, forecasts=[{"timestamp": START - 30 * H, "kwh": 1.0}]), "forecasts contain no hour inside the window"),
    (areq(zscore_threshold=0.5), "greater than or equal to 1"),
    (areq(episode_gap_hours=48), "less than or equal to 24"),
    (areq(forecasts=[{"timestamp": START, "kwh": -3}]), "greater than or equal to 0"),
])
def test_invalid_anomaly_requests_say_what_is_wrong(payload, expected):
    assert expected in err(S.AnomalyScoreRequest, payload)
