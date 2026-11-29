"""Pydantic schemas for the v1 inference endpoints.

Every field carries its unit in the description. Validation here covers what can be checked from
the request alone (ranges, hourly alignment, duplicates, leakage, enough history); checks that need
the models or the building table are made in the routes and also return 422/404/503 with a message.

History requirements come from the Phase 1 feature code (src/green_building/models/prediction/train.py,
src/green_building/features/timeseries.py): the forecast is scaled by the mean of the 168 hours ending
at the issue time, which needs at least half of them (84) observed, and the longest lag is 168 hours.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

HOUR = timedelta(hours=1)
SCALE_WINDOW_H = 168          # hours averaged for the scale, ending at the issue time
SCALE_MIN_OBSERVED = 84       # min_periods of that rolling mean (window * 0.5)
MAX_LAG_H = 168               # longest lag feature (lag_168h)
ANOMALY_WARMUP_H = 24         # hours scored before the window so rolling residual features are complete
MAX_ANOMALY_WINDOW_H = 24 * 31
# BDG2 meters (configs/phase1.yaml `meters`). Electricity is the Phase 1 model; the others are the per-meter models
# trained by models/prediction/train_meters.py and models/anomaly/train.py --meter.
Meter = Literal["electricity", "chilledwater", "steam", "hotwater", "gas", "water", "irrigation", "solar"]
METER_FIELD_DESC = ("BDG2 meter to forecast/score (default electricity, the Phase 1 model). Readings, forecasts and errors "
                    "are in that meter's own unit: kWh for electricity and solar, and for chilledwater/hotwater at the sites "
                    "verified as kWh; native (unconfirmed) units otherwise. GET /api/v1/models lists the meters with a model.")


def _on_the_hour(ts: datetime, what: str) -> datetime:
    if ts.tzinfo is not None:
        raise ValueError(f"{what}: timestamps must be site-local and naive (no timezone), got {ts.isoformat()}")
    if ts.minute or ts.second or ts.microsecond:
        raise ValueError(f"{what}: timestamps must be on the hour, got {ts:%Y-%m-%d %H:%M:%S}")
    return ts


def _no_duplicates(items, what: str) -> None:
    seen, dupes = set(), []
    for it in items:
        if it.timestamp in seen:
            dupes.append(it.timestamp)
        seen.add(it.timestamp)
    if dupes:
        raise ValueError(f"{what}: duplicate timestamps, e.g. {dupes[0]:%Y-%m-%d %H:%M}")


def _fmt(ts: datetime) -> str:
    return f"{ts:%Y-%m-%d %H:%M}"


# ------------------------------------------------------------------ inputs
class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: datetime = Field(description="Start of the hour, site-local, naive (e.g. 2017-07-01T12:00:00).")
    kwh: Optional[float] = Field(description="Consumption in that hour, >= 0: kWh for electricity (the field keeps its "
                                             "Phase 1 name; for other meters it is the meter's own unit, see `meter`). "
                                             "Send null for an hour with no reading; never 0 for a missing reading.", ge=0)

    @field_validator("timestamp")
    @classmethod
    def _hourly(cls, v: datetime) -> datetime:
        return _on_the_hour(v, "readings")


class WeatherHour(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: datetime = Field(description="Start of the hour, site-local, naive.")
    airTemperature: Optional[float] = Field(None, ge=-60, le=60, description="Outdoor air temperature, °C.")
    dewTemperature: Optional[float] = Field(None, ge=-60, le=60, description="Dew-point temperature, °C.")
    cloudCoverage: Optional[float] = Field(None, ge=0, le=9, description="Cloud cover, oktas (0 clear to 8 overcast; 9 = sky obscured).")
    windSpeed: Optional[float] = Field(None, ge=0, le=80, description="Wind speed, m/s.")
    seaLvlPressure: Optional[float] = Field(None, ge=850, le=1100, description="Sea-level pressure, hPa.")
    # used only by the per-meter models (meter != electricity); ignored by the electricity model
    precipDepth1HR: Optional[float] = Field(None, ge=0, le=2000, description="Precipitation depth over the hour, as in BDG2's weather file (unit as recorded there; the BDG2 maximum is 597). Per-meter models only.")
    precipDepth6HR: Optional[float] = Field(None, ge=0, le=4000, description="Precipitation depth over 6 hours, as in BDG2's weather file (BDG2 maximum 770). Per-meter models only.")
    precip_trace: Optional[float] = Field(None, ge=0, le=1, description="1 if a trace of precipitation was reported (BDG2's −1 sentinel), else 0 (per-meter models only).")
    windDirection: Optional[float] = Field(None, ge=0, le=360, description="Wind direction, degrees (per-meter models only; encoded as sin/cos).")

    @field_validator("timestamp")
    @classmethod
    def _hourly(cls, v: datetime) -> datetime:
        return _on_the_hour(v, "weather")


def _other_readings_ok(other: Optional[dict], meter: str, last_allowed: Optional[datetime]) -> None:
    if not other:
        return
    if meter == "electricity":
        raise ValueError("other_readings are used only by the per-meter models (meter other than electricity)")
    if meter in other:
        raise ValueError(f"other_readings must not contain the target meter {meter!r}; send it in readings")
    for m, items in other.items():
        _no_duplicates(items, f"other_readings[{m}]")
        if last_allowed is not None:
            late = [r.timestamp for r in items if r.timestamp > last_allowed]
            if late:
                raise ValueError(f"other_readings[{m}]: {len(late)} reading(s) after the issue time {_fmt(last_allowed)}")


class Forecast(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: datetime = Field(description="Hour the forecast is for, site-local, naive.")
    kwh: float = Field(ge=0, description="Model 2 t+1h electricity forecast for that hour, kWh.")

    @field_validator("timestamp")
    @classmethod
    def _hourly(cls, v: datetime) -> datetime:
        return _on_the_hour(v, "forecasts")


# ------------------------------------------------------------------ model info
class GateStatus(BaseModel):
    status: Literal["pass", "fail", "unavailable"] = Field(description="pass = every quality gate of this model passes on the committed metrics (configs/quality_gates.yaml); fail = at least one fails; unavailable = the gates could not be evaluated.")
    passed: int = Field(description="Number of this model's gates that pass.")
    total: int = Field(description="Number of this model's gates.")
    failed: list[str] = Field(default_factory=list, description="Ids of the failing gates.")
    reason: Optional[str] = Field(None, description="Why the gates could not be evaluated (status unavailable only).")


class ModelInfo(BaseModel):
    name: str = Field(description="Registry collection the model belongs to (gba-prediction, gba-anomaly, gba-prediction-<meter>, gba-anomaly-<meter>).")
    version: Optional[str] = Field(None, description="W&B Registry artifact version (v0, v1, ...); null when local files are served.")
    source: Literal["registry", "local", "history"] = Field(description="registry = loaded from the W&B Registry alias; local = files from configs/phase1.yaml paths.models; history = the files of the version history's production label (opt-in GBA_MODEL_SOURCE=history, gba-prediction only, docs/MODEL_VERSIONING.md section 9).")
    gates: GateStatus = Field(description="Quality-gate status of the model on the committed metrics.")


class ModelsResponse(BaseModel):
    alias: str = Field(description="Registry alias the service loads (GBA_MODEL_ALIAS, default production).")
    models: dict[str, ModelInfo] = Field(description="Keyed by component: prediction / anomaly (electricity, Model 2 / Model 3) and prediction_<meter> / anomaly_<meter> for the other trained meters.")
    meters: dict[str, list[str]] = Field(default_factory=dict, description="Meters served per kind: {'prediction': [...], 'anomaly': [...]}.")


# ------------------------------------------------------------------ POST /api/v1/predict/energy
class EnergyPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "building_id": "Bear_assembly_Jose", "horizon_hours": 1, "target_timestamp": "2017-07-01T13:00:00",
        "readings": [{"timestamp": "2017-06-24T13:00:00", "kwh": 210.5}, {"timestamp": "2017-06-24T14:00:00", "kwh": None}, "... every hour up to 2017-07-01T12:00:00"],
        "weather": [{"timestamp": "2017-07-01T13:00:00", "airTemperature": 18.9, "dewTemperature": 11.7, "cloudCoverage": 2, "windSpeed": 5.1, "seaLvlPressure": 1012.8}]}})
    building_id: str = Field(min_length=1, description="BDG2 building id, e.g. Bear_assembly_Jose. Static features (floor area, use, site, year built, floors, latitude) are taken from the unified buildings table.")
    horizon_hours: Literal[1, 24] = Field(1, description="Forecast horizon in hours: 1 or 24 (the two trained Model 2 horizons).")
    target_timestamp: datetime = Field(description="The hour to forecast, site-local, naive. The forecast is issued at target − horizon and may only use readings up to that hour.")
    readings: list[Reading] = Field(min_length=1, description=f"Hourly readings of `meter` (kWh for electricity) up to the issue time. They must span the {MAX_LAG_H} hours before the issue time, with at least {SCALE_MIN_OBSERVED} observed values in the {SCALE_WINDOW_H}-hour window ending at the issue time. Gaps are allowed (null or omitted hours).")
    meter: Meter = Field("electricity", description=METER_FIELD_DESC)
    other_readings: Optional[dict[Meter, list[Reading]]] = Field(None, description="Per-meter models only: hourly readings of the building's other meters up to the issue time (each in its own unit), used as cross-meter features (lag and 24-h mean, each divided by that meter's 168-h mean). Omitted meters are treated as missing, never as 0.")
    weather: list[WeatherHour] = Field(min_length=1, description="Site weather by hour, including the target hour (the model was trained on the weather observed at the target hour; operationally this is a weather forecast). The 24-hour temperature mean uses the 23 hours before the target when present.")

    @property
    def issued_at(self) -> datetime:
        return self.target_timestamp - timedelta(hours=self.horizon_hours)

    @model_validator(mode="after")
    def _consistent(self) -> "EnergyPredictRequest":
        _on_the_hour(self.target_timestamp, "target_timestamp")
        _no_duplicates(self.readings, "readings")
        _no_duplicates(self.weather, "weather")
        issue = self.issued_at
        late = [r.timestamp for r in self.readings if r.timestamp > issue]
        if late:
            raise ValueError(f"{len(late)} reading(s) after the issue time {_fmt(issue)} (latest {_fmt(max(late))}): a t+{self.horizon_hours}h "
                             f"forecast for {_fmt(self.target_timestamp)} may only use readings up to {_fmt(issue)}")
        window_start = issue - timedelta(hours=SCALE_WINDOW_H - 1)
        observed = sum(1 for r in self.readings if window_start <= r.timestamp <= issue and r.kwh is not None)
        if observed < SCALE_MIN_OBSERVED:
            raise ValueError(f"only {observed} observed reading(s) in the {SCALE_WINDOW_H}-hour window {_fmt(window_start)} … {_fmt(issue)}; "
                             f"at least {SCALE_MIN_OBSERVED} are needed (the forecast is scaled by that window's mean and the lags go back {MAX_LAG_H} hours)")
        if all(w.timestamp != self.target_timestamp for w in self.weather):
            raise ValueError(f"weather must include the target hour {_fmt(self.target_timestamp)}")
        _other_readings_ok(self.other_readings, self.meter, issue)
        return self


class Baselines(BaseModel):
    persistence_kwh: Optional[float] = Field(None, description="Reading at the issue time (value `horizon` hours before the target), kWh; null if not observed.")
    seasonal_naive_kwh: Optional[float] = Field(None, description="Reading 168 hours before the target (same hour last week), kWh; null if not observed.")


class EnergyPredictResponse(BaseModel):
    building_id: str
    meter: str = Field("electricity", description="Meter forecast.")
    unit: str = Field("kWh", description="Unit of readings, prediction, scale and baselines: kWh, or 'native (unconfirmed)' for series whose BDG2 unit is not verified.")
    horizon_hours: int
    target_timestamp: datetime = Field(description="Hour forecast, site-local.")
    issued_at: datetime = Field(description="Last hour whose reading was used (target − horizon).")
    prediction_kwh: float = Field(description="Model 2 forecast of electricity in the target hour, kWh (>= 0).")
    scale_kwh: float = Field(description="Mean of the observed readings in the 168 hours ending at the issue time, kWh; the model predicts the ratio to this value.")
    baselines: Baselines
    features: dict[str, Optional[float]] = Field(description="The model's input row (lags and rolling statistics as ratios to the scale; weather in °C, oktas, m/s, hPa; calendar; static codes). null = missing input, which XGBoost handles.")
    missing_inputs: list[str] = Field(description="Feature names that were null.")
    model: ModelInfo


# ------------------------------------------------------------------ POST /api/v1/score/anomaly
class AnomalyScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    building_id: str = Field(min_length=1, description="BDG2 building id with a Model 3 detector (an electricity meter with enough 2016 data).")
    window_start: datetime = Field(description="First hour to score, site-local, naive.")
    window_end: datetime = Field(description=f"Last hour to score (inclusive); at most {MAX_ANOMALY_WINDOW_H} hours after window_start.")
    meter: Meter = Field("electricity", description=METER_FIELD_DESC)
    other_readings: Optional[dict[Meter, list[Reading]]] = Field(None, description="Per-meter models only, when forecasts are not supplied: the building's other meters (cross-meter features of Model 2). Omitted meters are treated as missing.")
    readings: list[Reading] = Field(min_length=1, description=f"Hourly readings of `meter` (kWh for electricity). Must start at or before window_start − {ANOMALY_WARMUP_H + MAX_LAG_H} hours ({ANOMALY_WARMUP_H} h warm-up for the rolling residual features plus {MAX_LAG_H} h of Model 2 lags) and run to window_end.")
    weather: Optional[list[WeatherHour]] = Field(None, description=f"Site weather by hour from window_start − {ANOMALY_WARMUP_H + 23} hours to window_end. Required unless forecasts are supplied.")
    forecasts: Optional[list[Forecast]] = Field(None, description=f"Optional Model 2 t+1h forecasts (kWh) for window_start − {ANOMALY_WARMUP_H} hours … window_end. When given, the service scores these instead of computing forecasts, and weather is not needed.")
    zscore_threshold: Optional[float] = Field(None, ge=1, le=10, description="|z| of the normalised residual above which an hour is flagged (with the Isolation Forest rule). Default: anomaly.zscore_threshold in configs/phase1.yaml.")
    episode_gap_hours: Optional[int] = Field(None, ge=0, le=24, description="Flagged hours separated by at most this many hours form one episode. Default: anomaly.episode_gap_hours in configs/phase1.yaml.")

    @model_validator(mode="after")
    def _consistent(self) -> "AnomalyScoreRequest":
        _on_the_hour(self.window_start, "window_start")
        _on_the_hour(self.window_end, "window_end")
        if self.window_end < self.window_start:
            raise ValueError(f"window_end {_fmt(self.window_end)} is before window_start {_fmt(self.window_start)}")
        span = int((self.window_end - self.window_start) / HOUR) + 1
        if span > MAX_ANOMALY_WINDOW_H:
            raise ValueError(f"window spans {span} hours; at most {MAX_ANOMALY_WINDOW_H} hours ({MAX_ANOMALY_WINDOW_H // 24} days) per request")
        _no_duplicates(self.readings, "readings")
        first = min(r.timestamp for r in self.readings)
        last = max(r.timestamp for r in self.readings)
        need = self.window_start - timedelta(hours=ANOMALY_WARMUP_H + MAX_LAG_H)
        if first > need:
            raise ValueError(f"readings start at {_fmt(first)} but must start at or before {_fmt(need)} "
                             f"(window_start − {ANOMALY_WARMUP_H + MAX_LAG_H} h) so Model 2 lags and the residual warm-up are available")
        if last < self.window_start:
            raise ValueError(f"readings end at {_fmt(last)}, before window_start {_fmt(self.window_start)}: nothing to score")
        if self.forecasts is not None:
            _no_duplicates(self.forecasts, "forecasts")
            if not any(self.window_start <= f.timestamp <= self.window_end for f in self.forecasts):
                raise ValueError("forecasts contain no hour inside the window")
        else:
            if not self.weather:
                raise ValueError("weather is required when forecasts are not supplied (Model 2 needs it to forecast each hour)")
            _no_duplicates(self.weather, "weather")
            w_first = min(w.timestamp for w in self.weather)
            w_last = max(w.timestamp for w in self.weather)
            w_need = self.window_start - timedelta(hours=ANOMALY_WARMUP_H)
            if w_first > w_need or w_last < self.window_end:
                raise ValueError(f"weather covers {_fmt(w_first)} … {_fmt(w_last)} but must cover at least {_fmt(w_need)} … {_fmt(self.window_end)}")
        _other_readings_ok(self.other_readings, self.meter, None)
        return self


class AnomalyHour(BaseModel):
    timestamp: datetime
    actual_kwh: float = Field(description="Observed electricity, kWh.")
    forecast_kwh: float = Field(description="Model 2 t+1h forecast, kWh.")
    residual_norm: float = Field(description="(actual − forecast) ÷ the building's 2016 mean hourly consumption.")
    anomaly_score: float = Field(description="Isolation Forest score; > 0 is outside the contamination boundary fitted on 2016.")
    zscore: float = Field(description="Normalised residual as a z-score against its 2016 distribution.")
    is_anomaly: bool = Field(description="anomaly_score > 0 or |zscore| > zscore_threshold.")
    severity: Literal["none", "low", "medium", "high"]


class AnomalyEpisode(BaseModel):
    start: datetime
    end: datetime
    duration_h: int
    flagged_hours: int
    type: str = Field(description="spike, drop, level_shift, elevated_baseload, weekend_operation or abnormal_operation.")
    severity: Literal["low", "medium", "high"]
    peak_score: float
    excess_kwh: float = Field(description="Sum of (actual − forecast) over the episode, kWh.")


class AnomalyThresholds(BaseModel):
    score_threshold: float = Field(description="Isolation Forest decision boundary (0 = the contamination boundary fitted on 2016).")
    zscore_threshold: float
    episode_gap_hours: int


class AnomalyScoreResponse(BaseModel):
    building_id: str
    meter: str = Field("electricity", description="Meter scored.")
    unit: str = Field("kWh", description="Unit of actual/forecast/excess values (the *_kwh field names are kept from Phase 1).")
    window_start: datetime
    window_end: datetime
    hours_scored: int = Field(description="Hours in the window with both a reading and a forecast.")
    flagged_hours: int
    flag_rate: Optional[float] = Field(description="flagged_hours ÷ hours_scored.")
    thresholds: AnomalyThresholds
    hours: list[AnomalyHour]
    episodes: list[AnomalyEpisode]
    model: ModelInfo = Field(description="The Model 3 detector source.")
    forecast_model: Optional[ModelInfo] = Field(None, description="The Model 2 source when forecasts were computed here; null when the request supplied them.")


# ------------------------------------------------------------------ GET /api/v1/versions (docs/MODEL_VERSIONING.md)
VersionStatus = Literal["production", "candidate", "archived", "rolled_back"]


class TrainedOn(BaseModel):
    dataset: str = Field(description="What the version was trained on, e.g. 'BDG2 unified tables (real data)'.")
    scenario: Optional[str] = Field(None, description="Drift scenario of the training data (docs/DRIFT.md), null for real data.")
    date_range: Optional[list[str]] = Field(None, description="[start, end) of the training period, ISO dates.")
    buildings: Optional[int | dict[str, Optional[int]]] = Field(None, description="Buildings in the training sample (per horizon for Model 2); null if not recorded (see `nulls`).")


class VersionHorizonMetrics(BaseModel):
    mae: Optional[float] = Field(None, description="Mean absolute error of the version over the test rows, in `mae_unit`; null when no series has a confirmed unit.")
    persistence_mae: Optional[float] = Field(None, description="Same, for persistence (the reading at the issue time) on the same rows.")
    mae_unit: Optional[str] = Field(None, description="kWh, or null when the meter's unit is not confirmed.")
    median_nmae: Optional[float] = Field(None, description="Median over buildings of MAE / the building's mean use.")
    persistence_median_nmae: Optional[float] = Field(None, description="Same, for persistence.")


class VersionTestSet(BaseModel):
    split: str = Field(description="Which rows the metrics come from: 'test' (Phase 1 split) or a named held-out period.")
    date_range: list[str] = Field(description="[start, end) of the rows, ISO dates.")
    rows: dict[str, Optional[int]] = Field(default_factory=dict, description="Scored rows per horizon ('1', '24').")
    buildings: dict[str, Optional[int]] = Field(default_factory=dict, description="Buildings per horizon.")
    description: Optional[str] = Field(None, description="How the rows were chosen.")


class VersionRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", protected_namespaces=())
    model: str = Field(description="Registry collection, e.g. gba-prediction, gba-prediction-gas.")
    component: str = Field(description="Component key used by /api/v1/models (prediction, prediction_gas, ...).")
    meter: str = Field(description="BDG2 meter the version serves.")
    label: str = Field(description="Our label (v0, v1, v2, ...). W&B numbers versions itself; see wandb_version.")
    wandb_version: Optional[str] = Field(None, description="W&B Registry version (v0, v1, ...); null if not known (see `nulls`).")
    aliases: list[str] = Field(default_factory=list, description="Registry aliases on this version as recorded (production, latest, ...).")
    status: VersionStatus = Field(description="production = holds the production alias; candidate = registered, not promoted; archived = replaced; rolled_back = demoted by a rollback.")
    trained_on: Optional[TrainedOn] = None
    data_md5: Optional[dict[str, Optional[str]]] = Field(None, description="md5 (dvc.lock or the new files) of each training input and of the model files, keyed by dataset name.")
    git_sha: Optional[str] = None
    wandb_run_id: Optional[str] = None
    created_at: Optional[str] = Field(None, description="ISO 8601 date or date-time.")
    promoted_at: Optional[str] = None
    promoted_by: Optional[str] = None
    promotion_reason: Optional[str] = None
    rollback_reason: Optional[str] = None
    previous_version: Optional[str] = Field(None, description="Our label of the production version this one replaced (what a rollback returns to).")
    metrics: Optional[dict[str, VersionHorizonMetrics]] = Field(None, description="Model 2: per horizon ('1', '24'). Null for the other models (their checks are in `gates`).")
    metrics_test_set: Optional[VersionTestSet] = None
    gates: GateStatus
    dry_run: bool = Field(description="true when the W&B action of this record (register / promote / rollback) was only simulated.")
    notes: Optional[str] = None
    nulls: dict[str, str] = Field(default_factory=dict, description="Why each null field (or sub-field such as trained_on.buildings) is unknown.")


class VersionEvent(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())
    at: str = Field(description="UTC time of the event, ISO 8601.")
    action: Literal["backfill", "register", "promote", "rollback", "log", "delete"]
    model: Optional[str] = None
    by: Optional[str] = None
    reason: Optional[str] = None
    dry_run: bool = False


class VersionsResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model: Optional[str] = Field(None, description="The collection asked for; null = all.")
    collections: list[str] = Field(description="Every collection in the history.")
    production: dict[str, Optional[str]] = Field(description="Collection -> our label of its production version (null if none).")
    versions: list[VersionRecord]
    events: list[VersionEvent] = Field(description="Append-only audit trail (promotions, rollbacks, registrations), oldest first.")
