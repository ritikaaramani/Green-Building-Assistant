"""Gradual, combinable drift factors for the live tabs (simulated drift, applied to a copy).

Every factor is a pure function of absolute time: its strength at hour t is
    intensity x ramp(t),  ramp(t) = 0 before the onset, then rises linearly to 1 over `ramp_hours` (0 = sudden).
Random parts (cycling loads, noise, dropouts, heat-wave day-to-day variation) are drawn once per absolute hour of the
2016-2017 grid from a seeded generator, so any window can be recomputed on any call and gives the same values: the
server keeps no state and a demo can be repeated exactly.

The building's normal behaviour (busy days, opening hours, night base load, its busiest day's profile) comes from its
real readings in the 28 days before the first onset, never from the drifted data. Energy that follows the weather
uses the building's own Model 4 change-point card (cooling / heating slope per degree-day and balance points); a
building without a temperature response gets weather changes only, with a note.

Kinds: "data drift" = the inputs change, the building responds as before; "concept drift" = the building's own
behaviour changes (the relationship the model learned no longer holds); "data quality" = the meter reports wrongly.
Missing readings stay missing (only `dropouts` removes readings); readings are never turned into zeros.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd

from src.green_building.live.data import FIRST, GRID

SEED = 20171
PROFILE_DAYS = 28
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
COOLING_BASE_C = 18.0
HEAT_PEAK_HOUR = 15
MAX_RAMP_H = 24 * 56

# key -> (group, label, kind, unit, default, min, max, what it does, modes)
CATALOG: dict[str, dict] = {}


def _cat(key, group, label, kind, unit, default, lo, hi, what, modes=None):
    CATALOG[key] = {"key": key, "group": group, "label": label, "kind": kind, "unit": unit, "default": default,
                    "min": lo, "max": hi, "what": what, "modes": modes or []}


_cat("warming_trend", "Weather", "Warming trend", "data drift", "°C", 3, 0.5, 8,
     "Outdoor air gets steadily warmer; cooling use follows this building's own temperature response.")
_cat("heatwave", "Weather", "Heatwave", "data drift", "°C at the afternoon peak", 6, 1, 15,
     "Hot afternoons, warm nights, some days hotter than others; cooling use follows the building's response.")
_cat("cold_snap", "Weather", "Cold snap", "data drift", "°C colder", 8, 1, 20,
     "Outdoor air gets colder, most at night; heating use follows the building's response.")
_cat("humidity_rise", "Weather", "Humidity rise", "data drift", "°C higher dew point", 4, 1, 10,
     "More humid air (higher dew point, never above the air temperature). Use is left unchanged: the weather model "
     "has no humidity term, so this tests whether the checks notice an input change the model can live with.")
_cat("longer_hours", "Occupancy and schedule", "Longer operating hours", "concept drift", "hours later", 3, 1, 8,
     "The building winds down later on its busy days: its own evening ramp-down moves later.")
_cat("weekend_creep", "Occupancy and schedule", "Weekend use creeping up", "concept drift", "% of a busy day", 60, 10, 100,
     "Quiet days (usually the weekend) look more and more like the building's busiest day.")
_cat("new_shift", "Occupancy and schedule", "New night shift", "concept drift", "% of daytime use", 50, 10, 100,
     "Night hours (22:00-06:00) on busy days rise towards the daytime level.")
_cat("baseload_creep", "Equipment degradation", "Base load creeping up", "concept drift", "% of the night base load", 40, 5, 200,
     "Something stays on that used to switch off: every hour gains a share of the night-time base load.")
_cat("hvac_degradation", "Equipment degradation", "HVAC losing efficiency", "concept drift", "% stronger temperature response", 40, 5, 200,
     "Heating and cooling need more energy for the same weather: the building's slope per degree-day grows.")
_cat("equipment_added", "New load", "Equipment added", "concept drift", "% of normal use", 25, 5, 300,
     "A new load appears with its own pattern.", ["timer", "cycling", "operating_hours", "weather"])
_cat("calibration_bias", "Sensor and meter", "Calibration bias", "data quality", "% reading high", 15, 2, 60,
     "The meter drifts out of calibration and reads more and more high.")
_cat("noise", "Sensor and meter", "Noise increasing", "data quality", "% random error", 20, 2, 80,
     "Readings get noisier: each hour is off by a random amount.")
_cat("stuck", "Sensor and meter", "Stuck value", "data quality", "", 1, 1, 1,
     "From the onset the meter repeats its last value.")
_cat("dropouts", "Sensor and meter", "Dropouts", "data quality", "% of hours missing", 30, 5, 95,
     "Readings go missing at random, more and more often.")
_cat("repurposed", "Usage change", "Building repurposed", "concept drift", "% of the way", 100, 10, 100,
     "The daily shape changes to another kind of building (same daily total).", ["residential", "always_open"])

MODE_LABELS = {"timer": "switches on for 1 hour every 3 hours on a timer (e.g. a pump)",
               "cycling": "cycles on and off at random (e.g. a compressor)", "operating_hours": "runs in the building's busy hours",
               "weather": "runs when it is hot (a new cooling unit)", "residential": "to housing (morning and evening peaks)",
               "always_open": "to round-the-clock use (e.g. a data room)"}
ORDER = ["warming_trend", "heatwave", "cold_snap", "humidity_rise", "longer_hours", "weekend_creep", "new_shift",
         "baseload_creep", "hvac_degradation", "equipment_added", "repurposed", "calibration_bias", "noise", "stuck", "dropouts"]
WEATHER_KEYS = {"warming_trend", "heatwave", "cold_snap", "humidity_rise"}


class DriftError(ValueError):
    pass


@dataclass(frozen=True)
class Factor:
    key: str
    intensity: Optional[float] = None
    onset: Optional[pd.Timestamp] = None
    ramp_hours: int = 0
    mode: Optional[str] = None

    def checked(self, default_onset: pd.Timestamp) -> "Factor":
        c = CATALOG.get(self.key)
        if c is None:
            raise DriftError(f"unknown drift factor {self.key!r}; choose from {', '.join(ORDER)}")
        x = float(c["default"] if self.intensity is None else self.intensity)
        if not c["min"] <= x <= c["max"]:
            raise DriftError(f"{c['label']}: intensity must be {c['min']}-{c['max']} {c['unit']}".rstrip())
        mode = self.mode or (c["modes"][0] if c["modes"] else None)
        if c["modes"] and mode not in c["modes"]:
            raise DriftError(f"{c['label']}: mode must be one of {', '.join(c['modes'])}")
        if not 0 <= int(self.ramp_hours) <= MAX_RAMP_H:
            raise DriftError(f"ramp must be 0-{MAX_RAMP_H} hours")
        onset = pd.Timestamp(self.onset if self.onset is not None else default_onset).floor("h")
        return Factor(self.key, x, onset, int(self.ramp_hours), mode)


@dataclass
class Drift:
    factors: list[Factor]
    seed: int = SEED


@dataclass
class Result:
    readings: np.ndarray                       # drifted readings of the drifted meter
    weather: pd.DataFrame                      # drifted weather
    strength: dict[str, np.ndarray]            # factor -> ramp (0..1) per hour of the window
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ seeded per-hour random streams
@lru_cache(maxsize=64)
def _stream(seed: int, salt: str, kind: str = "uniform") -> np.ndarray:
    rng = np.random.default_rng([seed, sum(map(ord, salt)) * 7919 + len(salt)])
    n = len(GRID) + 24 * 400
    return rng.standard_normal(n) if kind == "normal" else rng.random(n)


def _hours_abs(idx: pd.DatetimeIndex) -> np.ndarray:
    return ((idx - FIRST) // pd.Timedelta(hours=1)).to_numpy().astype(int)


@lru_cache(maxsize=16)
def _cycling(seed: int) -> np.ndarray:
    """On/off pattern over the whole grid: on for 1-3 h, off for 1-4 h, power 0.8-1.2 while on."""
    rng = np.random.default_rng([seed, 4242])
    n = len(GRID) + 24 * 400
    out, i, on = np.zeros(n), 0, bool(rng.integers(0, 2))
    while i < n:
        k = int(rng.integers(1, 4) if on else rng.integers(1, 5))
        if on:
            out[i:i + k] = rng.uniform(0.8, 1.2)
        i, on = i + k, not on
    return out


def ramp(idx: pd.DatetimeIndex, f: Factor) -> np.ndarray:
    h = ((idx - f.onset) / pd.Timedelta(hours=1)).to_numpy(dtype=float)
    if f.ramp_hours <= 0:
        return (h >= 0).astype(float)
    return np.clip((h + 1) / f.ramp_hours, 0, 1) * (h >= 0)


# ------------------------------------------------------------------ the building's normal behaviour
@dataclass
class Profile:
    busy_days: list[int]
    open_h: Optional[int]
    close_h: Optional[int]
    by_hour_busy: np.ndarray          # mean use per hour of a busy day
    busiest_day: np.ndarray           # mean use per hour of the busiest weekday
    base: float                       # night base load (10th percentile of the reference hours)
    mean: float

    def describe(self) -> str:
        days = ", ".join(DAY_NAMES[d] for d in self.busy_days) or "none"
        hrs = f"{self.open_h:02d}:00-{self.close_h + 1:02d}:00" if self.open_h is not None else "no clear working hours"
        return f"Normal pattern (28 days before the drift starts): busy days {days}; busy hours {hrs}."


def profile(idx: pd.DatetimeIndex, y: np.ndarray) -> Profile:
    """From real readings only. Busy days: weekdays whose mean daily total is >= 60 % of the busiest weekday's."""
    s = pd.Series(y, index=idx).dropna()
    if len(s) < 24 * 7:
        raise DriftError("not enough real readings in the 28 days before the drift starts to learn the building's pattern")
    daily = s.groupby(s.index.normalize()).agg(["sum", "count"])
    daily = daily[daily["count"] >= 20]
    dow_tot = daily["sum"].groupby(daily.index.dayofweek).mean()
    busiest = int(dow_tot.idxmax())
    busy = sorted(int(d) for d, v in dow_tot.items() if v >= 0.6 * dow_tot.max())
    on_busy = s[s.index.dayofweek.isin(busy)]
    prof = on_busy.groupby(on_busy.index.hour).mean().reindex(range(24)).to_numpy()
    bday = s[s.index.dayofweek == busiest]
    bprof = bday.groupby(bday.index.hour).mean().reindex(range(24)).to_numpy()
    open_h = close_h = None
    if np.isfinite(prof).sum() >= 12 and np.nanmax(prof) > 1.15 * np.nanmin(prof):
        lo, hi = np.nanmin(prof), np.nanmax(prof)
        hrs = np.flatnonzero(prof >= lo + 0.5 * (hi - lo))
        open_h, close_h = int(hrs.min()), int(hrs.max())
    return Profile(busy, open_h, close_h, prof, bprof, float(np.nanquantile(s, 0.10)), float(s.mean()))


# ------------------------------------------------------------------ weather -> energy (Model 4 card)
def _cp_daily(card: dict, t: np.ndarray) -> np.ndarray:
    out = np.zeros_like(t, dtype=float)
    if card.get("cooling_balance_c") is not None and (card.get("cooling_slope_per_c_day") or 0) > 0:
        out += card["cooling_slope_per_c_day"] * np.maximum(0, t - card["cooling_balance_c"])
    if card.get("heating_balance_c") is not None and (card.get("heating_slope_per_c_day") or 0) > 0:
        out += card["heating_slope_per_c_day"] * np.maximum(0, card["heating_balance_c"] - t)
    return out


def _responds(card: Optional[dict]) -> bool:
    return bool(card) and ((card.get("cooling_slope_per_c_day") or 0) > 0 or (card.get("heating_slope_per_c_day") or 0) > 0)


def _spread_daily(idx: pd.DatetimeIndex, y: np.ndarray, daily_delta: pd.Series, weight: np.ndarray) -> np.ndarray:
    """Spread each day's extra use over its hours in proportion to `weight` x occupancy (use / day mean)."""
    day = idx.normalize()
    ys = pd.Series(np.where(np.isfinite(y), y, np.nan), index=idx)
    occ = (ys / ys.groupby(day).transform("mean")).fillna(1.0).clip(lower=0.2).to_numpy()
    w = np.maximum(weight, 0) * occ
    g = pd.Series(w, index=idx).groupby(day)
    wsum, nh = g.transform("sum").to_numpy(), g.transform("size").to_numpy()
    d = daily_delta.reindex(day).to_numpy() * nh / 24.0     # a day cut by the window gets its share only
    return np.where(wsum > 0, d * w / np.where(wsum > 0, wsum, 1), 0.0)


def _weather_energy(idx, y, t0, t1, card, weight, extra_slope: float = 0.0) -> np.ndarray:
    """Extra use from a temperature change (t0 -> t1) through the card; extra_slope > 0 scales the response itself."""
    day = idx.normalize()
    m0 = pd.Series(t0, index=idx).groupby(day).mean()
    m1 = pd.Series(t1, index=idx).groupby(day).mean()
    delta = pd.Series(_cp_daily(card, m1.to_numpy()) * (1 + extra_slope) - _cp_daily(card, m0.to_numpy()), index=m0.index)
    return _spread_daily(idx, y, delta, weight)


# ------------------------------------------------------------------ apply
def apply(drift: Drift, idx: pd.DatetimeIndex, y: np.ndarray, weather: pd.DataFrame, prof: Profile,
          card: Optional[dict] = None) -> Result:
    """Drifted copy of (readings, weather) on `idx`. `y` is the drifted meter's real readings on idx (NaN = missing)."""
    y0 = np.asarray(y, dtype=float)
    out, w = y0.copy(), weather.copy()
    notes: list[str] = [prof.describe()]
    strength: dict[str, np.ndarray] = {}
    hour, dow = idx.hour.to_numpy(), idx.dayofweek.to_numpy()
    habs = _hours_abs(idx)
    busy_day = np.isin(dow, prof.busy_days)
    responds = _responds(card)
    factors = sorted(drift.factors, key=lambda f: ORDER.index(f.key))
    for f in factors:
        r = ramp(idx, f)
        strength[f.key] = r
        x = f.intensity * r
        if f.key in WEATHER_KEYS:
            air = w["airTemperature"].to_numpy(dtype=float)
            if f.key == "humidity_rise":
                dew = w["dewTemperature"].to_numpy(dtype=float)
                w["dewTemperature"] = np.minimum(dew + x, np.where(np.isfinite(air), air, dew + x))
                continue
            if f.key == "warming_trend":
                add, weight = x, np.ones(len(idx))
            elif f.key == "heatwave":
                diurnal = 0.4 + 0.6 * (0.5 + 0.5 * np.cos(2 * np.pi * (hour - HEAT_PEAK_HOUR) / 24))
                dayf = 0.6 + 0.4 * _stream(drift.seed, "heatwave-day")[habs // 24]
                add = x * diurnal * dayf
                weight = add
            else:   # cold snap: nights colder than afternoons
                shape = 1.0 - 0.4 * (0.5 + 0.5 * np.cos(2 * np.pi * (hour - HEAT_PEAK_HOUR) / 24))
                add, weight = -x * shape, x * shape
            new_air = air + add
            w["airTemperature"] = new_air
            if "dewTemperature" in w:
                w["dewTemperature"] = np.minimum(w["dewTemperature"].to_numpy(dtype=float), new_air)
            if responds:
                out = out + np.where(np.isfinite(out), _weather_energy(idx, y0, air, new_air, card, weight), 0)
            elif not any("does not respond" in n for n in notes):
                notes.append("This building's use does not respond to outdoor temperature (Model 4), so weather factors "
                             "change the weather only.")
        elif f.key == "hvac_degradation":
            if responds:
                cur = w["airTemperature"].to_numpy(dtype=float)
                day = idx.normalize()
                m = pd.Series(cur, index=idx).groupby(day).mean()
                frac = pd.Series(x, index=idx).groupby(day).mean() / 100.0
                delta = pd.Series(_cp_daily(card, m.to_numpy()) * frac.to_numpy(), index=m.index)
                out = out + np.where(np.isfinite(out), _spread_daily(idx, y0, delta, np.ones(len(idx))), 0)
            else:
                notes.append("HVAC losing efficiency has no effect here: this building's use does not respond to outdoor "
                             "temperature (Model 4).")
        elif f.key == "longer_hours":
            if prof.close_h is None:
                notes.append("Longer operating hours: no clear working hours, nothing to extend.")
                continue
            n = np.rint(x).astype(int)
            src = out.copy()
            for i in np.flatnonzero(busy_day & (n > 0)):
                h = hour[i]
                if prof.close_h < h:      # hours after closing take the value from n hours earlier, not before closing
                    j = i - min(n[i], h - prof.close_h)
                    if j >= 0 and np.isfinite(src[j]) and np.isfinite(src[i]):
                        out[i] = max(src[i], src[j])
        elif f.key == "weekend_creep":
            quiet = ~busy_day
            if not quiet.any():
                notes.append("Weekend use creeping up: this building is already busy every day, so there is no quiet day to change.")
            target = prof.busiest_day[hour]
            a = x / 100.0
            out = np.where(quiet & np.isfinite(out) & np.isfinite(target), (1 - a) * out + a * np.maximum(out, target), out)
        elif f.key == "new_shift":
            night = (hour >= 22) | (hour < 6)
            day_level = np.nanmedian(prof.by_hour_busy[prof.open_h:prof.close_h + 1]) if prof.open_h is not None else prof.mean
            a = x / 100.0
            out = np.where(busy_day & night & np.isfinite(out), out + a * np.maximum(0, day_level - out), out)
        elif f.key == "baseload_creep":
            out = np.where(np.isfinite(out), out + x / 100.0 * prof.base, out)
        elif f.key == "equipment_added":
            if f.mode == "timer":
                shape = (habs % 3 == 0).astype(float)
            elif f.mode == "cycling":
                shape = _cycling(drift.seed)[habs]
            elif f.mode == "operating_hours":
                if prof.open_h is None:
                    shape = ((hour >= 8) & (hour < 18)).astype(float)
                    notes.append("Equipment added: no clear working hours, so 08:00-18:00 is used.")
                else:
                    edge = (hour == prof.open_h) | (hour == prof.close_h)
                    inside = (hour >= prof.open_h) & (hour <= prof.close_h)
                    shape = np.where(inside, np.where(edge, 0.5, 1.0), 0.0) * busy_day
                    shape = shape * (0.7 + 0.6 * _stream(drift.seed, "equipment-day")[habs // 24])
            else:
                t = w["airTemperature"].to_numpy(dtype=float)
                shape = np.nan_to_num(np.maximum(0, t - COOLING_BASE_C))
                if not shape.any():
                    notes.append("Equipment added (heat-driven): no hour is above 18 °C in this window, so it stays off.")
            # normalise so that, averaged over a typical week, the new load adds `intensity` % of normal use
            mean_shape = {"timer": 1 / 3, "cycling": 0.5, "weather": 4.0}.get(f.mode) or max(float(np.mean(shape)) if shape.any() else 1.0, 1e-9)
            out = np.where(np.isfinite(out), out + x / 100.0 * prof.mean * shape / mean_shape, out)
        elif f.key == "repurposed":
            if f.mode == "residential":
                arche = np.array([.6, .5, .5, .5, .5, .6, .9, 1.4, 1.5, 1.1, .8, .7, .7, .7, .7, .8, 1.0, 1.4, 1.8, 1.9, 1.8, 1.5, 1.1, .8])
            else:
                arche = np.ones(24)
            arche = arche / arche.mean()
            day = idx.normalize()
            dm = pd.Series(out, index=idx).groupby(day).transform("mean").to_numpy()
            a = x / 100.0
            out = np.where(np.isfinite(out) & np.isfinite(dm), (1 - a) * out + a * dm * arche[hour], out)
        elif f.key == "calibration_bias":
            out = out * (1 + x / 100.0)
        elif f.key == "noise":
            out = np.clip(out * (1 + x / 100.0 * _stream(drift.seed, "noise", "normal")[habs]), 0, None)
        elif f.key == "stuck":
            before = np.flatnonzero((idx < f.onset) & np.isfinite(out))
            if len(before):
                v = out[before[-1]]
                out = np.where((r > 0) & np.isfinite(out), v, out)
            else:
                notes.append("Stuck value: no reading before the onset in this window to hold.")
        elif f.key == "dropouts":
            hit = _stream(drift.seed, "dropouts")[habs] < x / 100.0
            out = np.where(hit, np.nan, out)
    out = np.where(np.isfinite(out), np.maximum(out, 0.0), out)
    out[~np.isfinite(y0)] = np.nan        # missing stays missing
    return Result(out, w, strength, notes)


def catalog() -> dict:
    groups: dict[str, list] = {}
    for k in ORDER:
        groups.setdefault(CATALOG[k]["group"], []).append(CATALOG[k])
    return {"factors": [CATALOG[k] for k in ORDER], "groups": [{"group": g, "factors": [x["key"] for x in v]} for g, v in groups.items()],
            "mode_labels": MODE_LABELS, "seed": SEED, "max_ramp_hours": MAX_RAMP_H}
