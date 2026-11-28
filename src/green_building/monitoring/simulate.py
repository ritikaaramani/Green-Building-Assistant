"""Simulated drift on a copy of one building-meter week (the site's "Induce drift" panel, MLOps tab).

The four drift types mirror the batch scenarios of scripts/induce_drift.py, applied to one 168-hour week with a size the
user picks:

* heatwave         airTemperature + `size` °C in every hour of the week (dew point unchanged; readings unchanged, as in
                   the batch scenario: the change is in the weather the models see).
* sensor_fault     the first `size` days of the week read 0 (`mode="zero"`, a sensor stuck at 0) or nothing
                   (`mode="missing"`, readings lost). Missing hours are NaN, never 0.
* new_equipment    every reading × (1 + `size`/100). Missing hours stay missing.
* schedule_change  every weekend hour becomes the mean of the same hour on that week's Monday-Friday (weekend use =
                   weekday use); no size. Hours without any weekday reading keep their value.

Pure functions on copies: the inputs are never modified.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

WEEK_H = 168
KINDS = ("heatwave", "sensor_fault", "new_equipment", "schedule_change")
FAULT_MODES = ("zero", "missing")
# size: (default, min, max, unit) per kind; schedule_change has no size
SIZES = {"heatwave": (4.0, 0.5, 15.0, "°C"), "sensor_fault": (7.0, 1.0, 7.0, "days"), "new_equipment": (30.0, 1.0, 300.0, "%")}
AIR_MAX_C = 60.0   # WeatherHour.airTemperature upper bound of the API schema


class SimulationError(ValueError):
    pass


@dataclass(frozen=True)
class Drift:
    kind: str
    size: Optional[float] = None
    mode: str = "zero"

    def checked(self) -> "Drift":
        if self.kind not in KINDS:
            raise SimulationError(f"drift type must be one of {', '.join(KINDS)}")
        if self.kind == "schedule_change":
            return Drift(self.kind, None, self.mode)
        default, lo, hi, unit = SIZES[self.kind]
        size = default if self.size is None else float(self.size)
        if not np.isfinite(size) or not lo <= size <= hi:
            raise SimulationError(f"{self.kind} size must be between {lo:g} and {hi:g} {unit}")
        if self.kind == "sensor_fault":
            if self.mode not in FAULT_MODES:
                raise SimulationError(f"sensor fault mode must be one of {', '.join(FAULT_MODES)}")
            size = float(int(round(size)))
        return Drift(self.kind, size, self.mode)

    def describe(self) -> str:
        if self.kind == "heatwave":
            return f"Heatwave: outdoor air temperature +{self.size:g} °C in every hour of the week (readings unchanged)."
        if self.kind == "sensor_fault":
            what = "read 0 (sensor stuck at 0)" if self.mode == "zero" else "have no reading (data lost)"
            return f"Sensor fault: the first {int(self.size)} day(s) of the week {what}."
        if self.kind == "new_equipment":
            return f"New equipment: every hour uses {self.size:g} % more."
        return "Schedule change: weekend hours use as much as the same hour on that week's weekdays."


def week_index(start: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), periods=WEEK_H, freq="h")


def heatwave(weather: pd.DataFrame, delta_c: float) -> pd.DataFrame:
    out = weather.copy()
    if "airTemperature" in out:
        out["airTemperature"] = (out["airTemperature"].astype("float64") + delta_c).clip(upper=AIR_MAX_C)
    return out


def sensor_fault(readings: np.ndarray, days: int, mode: str = "zero") -> np.ndarray:
    out = np.array(readings, dtype="float64", copy=True)
    out[: int(days) * 24] = 0.0 if mode == "zero" else np.nan
    return out


def new_equipment(readings: np.ndarray, pct: float) -> np.ndarray:
    return np.array(readings, dtype="float64", copy=True) * (1.0 + pct / 100.0)


def schedule_change(readings: np.ndarray, start: pd.Timestamp) -> np.ndarray:
    """Weekend hours := mean of the same hour of the day on that week's Monday-Friday (ignoring missing hours)."""
    idx = week_index(start)
    out = np.array(readings, dtype="float64", copy=True)
    dow, hour = idx.dayofweek.to_numpy(), idx.hour.to_numpy()
    week = (idx - pd.to_timedelta(idx.dayofweek, unit="D")).normalize().to_numpy()
    for wk in np.unique(week):
        for h in range(24):
            days = (week == wk) & (hour == h)
            wkday = np.asarray(readings, dtype="float64")[days & (dow < 5)]
            wkday = wkday[np.isfinite(wkday)]
            if wkday.size:
                out[days & (dow >= 5)] = wkday.mean()
    return out


def apply(drift: Drift, start: pd.Timestamp, readings: np.ndarray, weather: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Drifted copies of one week's readings (168 values, NaN = missing) and site weather (hourly rows)."""
    d = drift.checked()
    readings = np.asarray(readings, dtype="float64")
    if readings.shape != (WEEK_H,):
        raise SimulationError(f"expected {WEEK_H} hourly readings, got {readings.shape[0]}")
    if d.kind == "heatwave":
        return readings.copy(), heatwave(weather, d.size)
    w = weather.copy()
    if d.kind == "sensor_fault":
        return sensor_fault(readings, int(d.size), d.mode), w
    if d.kind == "new_equipment":
        return new_equipment(readings, d.size), w
    return schedule_change(readings, start), w
