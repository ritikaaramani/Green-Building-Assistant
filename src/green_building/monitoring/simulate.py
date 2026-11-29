"""Simulated drift on a copy of one building-meter week (the site's "Induce drift" panel, MLOps tab).

Each drift type changes the SHAPE of the week the way a real building would, using the building's own data:

* heatwave         Outdoor air warms up over the first 2 days, most in the afternoon (peak +`size` °C at 15:00, 40 % of
                   that at 03:00); some days are hotter than others (60-100 % of the peak, the hottest day reaches
                   it). Energy responds through the building's own Model 4 change-point card (daily use vs
                   daily mean temperature, fitted on 2016): the extra (or saved) daily energy is spread over that day's
                   hours by how much warmer each hour got and how busy the building is at that hour. A building whose
                   card has no cooling or heating slope (1P) shows the temperature change only, and the notes say so.
* sensor_fault     The meter fails for the last `size` days of the week: `flatline` (stuck at its last value), `zero`
                   (reads 0), `missing` (no data, NaN, never 0), `spikes` (about 1 hour in 8 reads 3-6 times too
                   high) or `calibration` (reads 5 % higher every day of the fault).
* new_equipment    Adds `size` % of the week's energy as a new load with its own pattern: `cycling` (a compressor-like
                   unit on for 1-3 h and off for 1-4 h, day and night, different every day), `operating_hours` (in
                   the building's busy hours on its busy days, ramping at both ends, 70-130 % from day to day) or
                   `weather` (a new cooling unit: in proportion to degrees above 18 °C). Optional phase-in over
                   `ramp_days` days instead of all at once.
* schedule_change  `later` (on busy days the evening ramp-down moves `size` hours later; the gap repeats that day's own
                   last busy hours), `earlier` (the morning ramp-up moves earlier, the gap repeats that day's first
                   busy hours) or `quiet_days` (the week's quiet days move `size` % of the way to its busiest real day).
                   Busy days (>= 60 % of the busiest day) and busy hours come from the week's own readings, so a
                   building that is busy at the weekend and quiet on Monday is handled as such.

Pure functions on copies: the inputs are never modified. Missing readings stay missing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

WEEK_H = 168
KINDS = ("heatwave", "sensor_fault", "new_equipment", "schedule_change")
MODES = {"heatwave": ("afternoon_peak",),
         "sensor_fault": ("flatline", "zero", "missing", "spikes", "calibration"),
         "new_equipment": ("cycling", "operating_hours", "weather"),
         "schedule_change": ("later", "earlier", "quiet_days")}
FAULT_MODES = MODES["sensor_fault"]
# size: (default, min, max, unit) per kind, or per "kind:mode" where the unit differs by mode
SIZES = {"heatwave": (6.0, 0.5, 15.0, "°C"),
         "sensor_fault": (3.0, 1.0, 7.0, "days"),
         "new_equipment": (25.0, 1.0, 300.0, "% of the week's energy"),
         "schedule_change:later": (3.0, 1.0, 8.0, "hours"),
         "schedule_change:earlier": (3.0, 1.0, 8.0, "hours"),
         "schedule_change:quiet_days": (100.0, 10.0, 100.0, "%")}
RAMP_MAX = 6                 # new_equipment phase-in, days
AIR_MAX_C = 60.0             # WeatherHour.airTemperature upper bound of the API schema
HEAT_PEAK_HOUR, HEAT_NIGHT_SHARE, HEAT_BUILDUP_DAYS = 15, 0.4, 2
CALIBRATION_PER_DAY = 0.05
SPIKE_EVERY_H, SPIKE_RANGE = 8, (3.0, 6.0)
COOLING_BASE_C = 18.0
SEED = 20171
CYCLE_ON_H, CYCLE_OFF_H = (1, 3), (1, 4)      # cycling load: on and off blocks, hours
DAY_VARIATION = (0.7, 1.3)                    # busy-hours load: day-to-day factor
HEAT_DAY_RANGE = (0.6, 1.0)                   # heatwave: how hot each day gets, share of the peak


class SimulationError(ValueError):
    pass


def size_spec(kind: str, mode: Optional[str] = None) -> tuple:
    return SIZES.get(f"{kind}:{mode}") or SIZES[kind]


@dataclass(frozen=True)
class Drift:
    kind: str
    size: Optional[float] = None
    mode: Optional[str] = None
    ramp_days: int = 0

    def checked(self) -> "Drift":
        if self.kind not in KINDS:
            raise SimulationError(f"drift type must be one of {', '.join(KINDS)}")
        modes = MODES[self.kind]
        mode = modes[0] if self.mode in (None, "") else self.mode
        if mode not in modes:
            raise SimulationError(f"{self.kind} mode must be one of {', '.join(modes)}")
        default, lo, hi, unit = size_spec(self.kind, mode)
        size = default if self.size is None else float(self.size)
        if not np.isfinite(size) or not lo <= size <= hi:
            raise SimulationError(f"{self.kind} size must be between {lo:g} and {hi:g} {unit}")
        if unit in ("days", "hours"):
            size = float(int(round(size)))
        ramp = int(self.ramp_days or 0)
        if self.kind != "new_equipment":
            ramp = 0
        elif not 0 <= ramp <= RAMP_MAX:
            raise SimulationError(f"phase-in must be 0 to {RAMP_MAX} days")
        return Drift(self.kind, size, mode, ramp)

    def describe(self) -> str:
        s, m = self.size, self.mode
        if self.kind == "heatwave":
            return (f"Heatwave: outdoor air warms up over {HEAT_BUILDUP_DAYS} days to +{s:g} °C at {HEAT_PEAK_HOUR}:00 "
                    f"(+{s * HEAT_NIGHT_SHARE:g} °C at night); energy follows the building's own temperature response (Model 4).")
        if self.kind == "sensor_fault":
            what = {"flatline": "is stuck at its last value", "zero": "reads 0", "missing": "sends no data",
                    "spikes": f"sends random spikes (about 1 hour in {SPIKE_EVERY_H} reads 3-6 times too high)",
                    "calibration": f"drifts out of calibration ({CALIBRATION_PER_DAY:.0%} higher every day)"}[m]
            return f"Sensor fault: for the last {int(s)} day(s) of the week the meter {what}."
        if self.kind == "new_equipment":
            what = {"cycling": "a unit that switches on for 1-3 hours and off for 1-4 hours, day and night (e.g. a compressor)",
                    "operating_hours": "running in the building's busy hours on its busy days, more on some days than others",
                    "weather": f"driven by heat (a new cooling unit, in proportion to degrees above {COOLING_BASE_C:g} °C)"}[m]
            ramp = f", phased in over {self.ramp_days} days" if self.ramp_days else ""
            return f"New equipment: adds {s:g} % of the week's energy, {what}{ramp}."
        what = {"later": f"winds down {int(s)} hour(s) later on its busy days",
                "earlier": f"starts up {int(s)} hour(s) earlier on its busy days",
                "quiet_days": f"runs its quiet days like its busiest day ({s:g} % of the way)"}[m]
        return f"Schedule change: the building {what}."


@dataclass
class Result:
    readings: np.ndarray
    weather: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def week_index(start: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start), periods=WEEK_H, freq="h")


def _days(start: pd.Timestamp) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = week_index(start)
    return np.arange(WEEK_H) // 24, idx.hour.to_numpy(), idx.dayofweek.to_numpy()


def _f(a) -> np.ndarray:
    return np.array(a, dtype="float64", copy=True)


def busy_days(readings: np.ndarray) -> np.ndarray:
    """Days 0-6 of the week whose total is at least 60 % of the busiest day's (all days when none has readings)."""
    y = np.asarray(readings, dtype="float64").reshape(7, 24)
    tot = np.array([np.nansum(d) if np.isfinite(d).sum() >= 12 else np.nan for d in y])
    if not np.isfinite(tot).any() or np.nanmax(tot) <= 0:
        return np.arange(7)
    return np.where(np.isfinite(tot) & (tot >= 0.6 * np.nanmax(tot)))[0]


def weekday_profile(readings: np.ndarray, start: pd.Timestamp) -> np.ndarray:
    """Mean use per hour of the day over the week's busy days (NaN where never observed)."""
    day, hour, _ = _days(start)
    y = np.asarray(readings, dtype="float64")
    busy = np.isin(day, busy_days(y))
    out = np.full(24, np.nan)
    for h in range(24):
        v = y[(hour == h) & busy]
        v = v[np.isfinite(v)]
        if v.size:
            out[h] = v.mean()
    return out


def busy_hours(profile: np.ndarray) -> Optional[np.ndarray]:
    """Hours of the day at or above halfway between the quietest and busiest hour; None when the profile is flat."""
    if not np.isfinite(profile).sum() >= 12:
        return None
    lo, hi = np.nanmin(profile), np.nanmax(profile)
    if not hi > lo * 1.15:   # less than 15 % between night and day: no schedule to speak of
        return None
    return np.where(np.isfinite(profile) & (profile >= lo + 0.5 * (hi - lo)))[0]


# ------------------------------------------------------------------ heatwave
def heat_shape(start: pd.Timestamp) -> np.ndarray:
    """Share of the peak warming in each hour: build-up over the first days x afternoon peak."""
    day, hour, _ = _days(start)
    diurnal = HEAT_NIGHT_SHARE + (1 - HEAT_NIGHT_SHARE) * (0.5 + 0.5 * np.cos(2 * np.pi * (hour - HEAT_PEAK_HOUR) / 24))
    buildup = np.minimum(1.0, (np.arange(7) + 1) / (HEAT_BUILDUP_DAYS + 1))
    f = np.random.default_rng(SEED).uniform(*HEAT_DAY_RANGE, 7)
    f[HEAT_BUILDUP_DAYS + int(np.argmax(f[HEAT_BUILDUP_DAYS:]))] = 1.0     # the hottest day reaches the peak
    return diurnal * (buildup * f)[day]


def _cp_daily(card: dict, t: np.ndarray) -> np.ndarray:
    """Model 4 daily use at daily mean temperature t (weekend term left out: it cancels in a difference)."""
    out = np.full_like(t, float(card.get("baseload_daily") or 0.0))
    if card.get("heating_balance_c") is not None and np.isfinite(card["heating_balance_c"]):
        out += float(card.get("heating_slope_per_c_day") or 0) * np.maximum(0, card["heating_balance_c"] - t)
    if card.get("cooling_balance_c") is not None and np.isfinite(card["cooling_balance_c"]):
        out += float(card.get("cooling_slope_per_c_day") or 0) * np.maximum(0, t - card["cooling_balance_c"])
    return out


def heatwave(readings: np.ndarray, weather: pd.DataFrame, start: pd.Timestamp, peak_c: float,
             card: Optional[dict]) -> Result:
    y, w = _f(readings), weather.copy()
    notes: list[str] = []
    if "airTemperature" not in w or not np.isfinite(w["airTemperature"].to_numpy(dtype="float64")).any():
        return Result(y, w, ["The site has no air temperature this week, so the heatwave changes nothing."])
    t0 = w["airTemperature"].to_numpy(dtype="float64")
    add = peak_c * heat_shape(start)
    t1 = np.clip(t0 + add, None, AIR_MAX_C)
    w["airTemperature"] = t1
    form = (card or {}).get("model_form")
    responsive = card is not None and (float(card.get("cooling_slope_per_c_day") or 0) > 0
                                       or float(card.get("heating_slope_per_c_day") or 0) > 0)
    if not responsive:
        notes.append("This building's Model 4 card " + (f"({form}) has no heating or cooling slope" if card else "is missing")
                     + ", so its energy use does not respond to temperature: only the weather changes.")
        return Result(y, w, notes)
    day = np.arange(WEEK_H) // 24
    total = 0.0
    for d in range(7):
        h = day == d
        if not np.isfinite(t0[h]).any():
            continue
        delta = float(_cp_daily(card, np.array([np.nanmean(t1[h])]))[0] - _cp_daily(card, np.array([np.nanmean(t0[h])]))[0])
        yd = y[h]
        occ = yd / np.nanmean(yd) if np.isfinite(yd).any() and np.nanmean(yd) > 0 else np.ones(24)
        weight = add[h] * np.where(np.isfinite(occ), occ, 1.0)
        if weight.sum() <= 0:
            continue
        extra = delta * weight / weight.sum()
        y[h] = np.where(np.isfinite(yd), np.maximum(yd + extra, 0.0), np.nan)
        total += delta
    verb = "adds" if total >= 0 else "saves"
    notes.append(f"Model 4 card {form}: cooling {float(card.get('cooling_slope_per_c_day') or 0):.3g} and heating "
                 f"{float(card.get('heating_slope_per_c_day') or 0):.3g} per °C-day; this heatwave {verb} "
                 f"{abs(total):.4g} over the week, mostly on hot afternoons.")
    return Result(y, w, notes)


# ------------------------------------------------------------------ sensor fault
def sensor_fault(readings: np.ndarray, days: int, mode: str) -> Result:
    y = _f(readings)
    s = WEEK_H - int(days) * 24
    window = np.arange(s, WEEK_H)
    if mode == "zero":   # hours that were already missing stay missing
        y[window] = np.where(np.isfinite(y[window]), 0.0, np.nan)
    elif mode == "missing":
        y[window] = np.nan
    elif mode == "flatline":
        before = y[:s][np.isfinite(y[:s])]
        held = before[-1] if before.size else (y[window][np.isfinite(y[window])][:1].tolist() or [np.nan])[0]
        y[window] = np.where(np.isfinite(y[window]), held, np.nan)
    elif mode == "spikes":
        rng = np.random.default_rng(SEED)
        hit = window[rng.random(window.size) < 1 / SPIKE_EVERY_H]
        y[hit] = y[hit] * rng.uniform(*SPIKE_RANGE, hit.size)
    elif mode == "calibration":
        y[window] = y[window] * (1 + CALIBRATION_PER_DAY * (1 + (window - s) // 24))
    return Result(y, pd.DataFrame(), [])


# ------------------------------------------------------------------ new equipment
def phase_in(ramp_days: int) -> np.ndarray:
    day = np.arange(WEEK_H) // 24
    return np.ones(WEEK_H) if not ramp_days else np.minimum(1.0, (day + 1) / (ramp_days + 1))


def new_equipment(readings: np.ndarray, weather: pd.DataFrame, start: pd.Timestamp, pct: float, mode: str,
                  ramp_days: int = 0) -> Result:
    y = _f(readings)
    ok = np.isfinite(y)
    total = pct / 100.0 * float(np.nansum(y))
    day, hour, _ = _days(start)
    notes: list[str] = []
    rng = np.random.default_rng(SEED + 1)
    if mode == "cycling":   # on 1-3 h, off 1-4 h, each cycle at 80-120 % power: a new pattern, different every day
        shape, t, on = np.zeros(WEEK_H), 0, bool(rng.integers(2))
        while t < WEEK_H:
            lo, hi = CYCLE_ON_H if on else CYCLE_OFF_H
            n = int(rng.integers(lo, hi + 1))
            if on:
                shape[t:t + n] = rng.uniform(0.8, 1.2)
            t, on = t + n, not on
    elif mode == "operating_hours":
        busy, bdays = busy_hours(weekday_profile(y, start)), busy_days(y)
        if busy is None:
            notes.append("This week has no clear busy hours (night and day use are within 15 %), so the load runs "
                         "from 08:00 to 18:00 on the busy days.")
            busy = np.arange(8, 19)
        lo, hi = int(busy.min()), int(busy.max())
        edge = np.where((hour == lo) | (hour == hi), 0.5, 1.0)          # ramps up and down
        shape = ((hour >= lo) & (hour <= hi) & np.isin(day, bdays)) * edge * rng.uniform(*DAY_VARIATION, 7)[day]
    else:
        t = weather["airTemperature"].to_numpy(dtype="float64") if "airTemperature" in weather else np.full(WEEK_H, np.nan)
        shape = np.maximum(0.0, np.nan_to_num(t, nan=COOLING_BASE_C) - COOLING_BASE_C)
        if shape.sum() <= 0:
            notes.append(f"No hour of this week is above {COOLING_BASE_C:g} °C, so a heat-driven unit would not run: "
                         "nothing changes. Pick a summer week.")
            return Result(y, weather.copy(), notes)
    shape = shape * phase_in(ramp_days) * ok
    if shape.sum() > 0:
        y = np.where(ok, y + total * shape / shape.sum(), np.nan)
    return Result(y, weather.copy(), notes)


# ------------------------------------------------------------------ schedule change
def schedule_change(readings: np.ndarray, start: pd.Timestamp, mode: str, size: float) -> Result:
    y0 = np.asarray(readings, dtype="float64")
    y = _f(y0)
    days = busy_days(y0)
    busy = busy_hours(weekday_profile(y0, start))
    if busy is None or (mode == "quiet_days" and len(days) == 7):
        why = ("no clear working hours this week (night and day use are within 15 %)" if busy is None
               else "no quiet day this week (every day uses at least 60 % of the busiest)")
        return Result(y, pd.DataFrame(), [f"This building has {why}, so there is no schedule to change."])
    open_h, close_h = int(busy.min()), int(busy.max())
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    notes = [f"Busy days this week: {', '.join(names[int(d)] for d in days)}; busy hours {open_h:02d}:00-{close_h + 1:02d}:00."]
    if mode == "quiet_days":   # quiet days move towards the busiest real day of the week (its own hourly readings)
        tot = np.array([np.nansum(y0[d * 24:(d + 1) * 24]) for d in range(7)])
        model = int(days[np.argmax(tot[days])])
        src = y0[model * 24:(model + 1) * 24]
        for d in range(7):
            if d in days:
                continue
            seg = y[d * 24:(d + 1) * 24]
            ok = np.isfinite(seg) & np.isfinite(src)
            seg[ok] = seg[ok] + size / 100.0 * (src[ok] - seg[ok])
        notes.append(f"Quiet days follow {names[model]}, the busiest day of the week.")
        return Result(y, pd.DataFrame(), notes)
    n = int(size)
    for d in days:   # the day's own ramp moves in time: no copied blocks, no gaps
        seg0, seg = y0[d * 24:(d + 1) * 24], y[d * 24:(d + 1) * 24]
        if not np.isfinite(seg0).any():
            continue
        peak = int(np.nanargmax(seg0))
        for h in range(24):
            if not np.isfinite(seg0[h]):
                continue
            src = min(h + n, peak) if mode == "earlier" and h < peak else max(h - n, peak) if mode == "later" and h > peak else h
            if np.isfinite(seg0[src]):
                seg[h] = max(seg0[h], seg0[src])
    notes.append(f"The {'morning ramp-up' if mode == 'earlier' else 'evening ramp-down'} of each busy day moves "
                 f"{n} hour(s) {'earlier' if mode == 'earlier' else 'later'}.")
    return Result(y, pd.DataFrame(), notes)


def apply(drift: Drift, start: pd.Timestamp, readings: np.ndarray, weather: pd.DataFrame,
          card: Optional[dict] = None) -> Result:
    """Drifted copies of one week's readings (168 values, NaN = missing) and site weather (hourly rows), plus notes.
    `card`: the building-meter's Model 4 row (performance.parquet), used by the heatwave."""
    d = drift.checked()
    readings = np.asarray(readings, dtype="float64")
    if readings.shape != (WEEK_H,):
        raise SimulationError(f"expected {WEEK_H} hourly readings, got {readings.shape[0]}")
    if d.kind == "heatwave":
        return heatwave(readings, weather, start, d.size, card)
    if d.kind == "sensor_fault":
        r = sensor_fault(readings, int(d.size), d.mode)
    elif d.kind == "new_equipment":
        return new_equipment(readings, weather, start, d.size, d.mode, d.ramp_days)
    else:
        r = schedule_change(readings, start, d.mode, d.size)
    r.weather = weather.copy()
    return r
