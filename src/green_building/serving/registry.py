"""Model loading for the inference service: W&B Registry first, local files as the fallback.

Source order for a component ("prediction" or "anomaly"):

1. The W&B Registry collection ``wandb-registry-model/gba-<component>`` at alias ``production``
   (``GBA_MODEL_ALIAS`` overrides the alias, but any alias other than ``production`` is refused with
   ``AliasNotAllowedError`` unless ``GBA_ALLOW_NON_PRODUCTION_ALIAS=1``: W&B puts ``latest`` on the newest version by
   itself, which may be an unpromoted candidate). Only the files that are asked for are downloaded,
   into ``artifacts/models/registry/<component>/<version>/`` (git-ignored) and reused afterwards.
   The anomaly bundle holds one detector per building (about 1.1 GB in total), so per-file
   download keeps a cold start to the few files a request needs.
2. The local files under ``paths.models/<component>`` from ``configs/phase1.yaml`` when W&B cannot
   be used: ``WANDB_MODE=disabled`` or ``offline``, ``GBA_MODEL_SOURCE=local``, wandb not installed,
   no credentials, a network or API error, or no artifact behind the alias. The reason is kept and
   reported by ``describe()``.

Per meter: electricity keeps the components "prediction" / "anomaly" (Registry ``gba-prediction`` /
``gba-anomaly``, local ``models/prediction`` / ``models/anomaly``) unchanged. Each other trained meter is its own
component ``prediction_<meter>`` / ``anomaly_<meter>`` (Registry ``gba-prediction-<meter>`` / ``gba-anomaly-<meter>``,
local ``models/prediction_meters/<meter>`` / ``models/anomaly_meters/<meter>``).

Opt-in history mode (``GBA_MODEL_SOURCE=history``, docs/MODEL_VERSIONING.md §9): electricity Model 2 ("prediction",
``gba-prediction``) is read from the folder of the production label in the version history (``GBA_VERSIONS_FILE``,
e.g. the dry-run demo copy): v0 -> ``paths.models/prediction``, vN -> ``artifacts/models/phase3/prediction/vN``. A
missing production label, a label that is not vN or a missing folder raises ``HistorySourceError``; it never falls
back to v0. Every other component loads as above. Unset (or any other value): unchanged.

Loaded model objects are cached in-process after the first load. Nothing here trains or writes
model files. The alias is moved by ``scripts/promote.py``, which first checks the model's quality
gates (``configs/quality_gates.yaml``); this module trusts whatever the alias points at.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from src.green_building.config import ROOT, load_config, path
from src.green_building.tracking.wandb_utils import REGISTRY

COMPONENTS = ("prediction", "anomaly")
# component -> `model` field of its gates in configs/quality_gates.yaml
GATE_MODEL = {"efficiency": "M1", "prediction": "M2", "anomaly": "M3", "performance": "M4"}
CACHE_DIR = ROOT / "artifacts" / "models" / "registry"
log = logging.getLogger(__name__)
DEFAULT_ALIAS = "production"
API_TIMEOUT_S = 30
HISTORY_SOURCE = "history"                       # GBA_MODEL_SOURCE=history (opt-in)
HISTORY_COMPONENTS = {"prediction": "gba-prediction"}
VERSIONS_ROOT = ROOT / "artifacts" / "models" / "phase3" / "prediction"   # vN folders (scripts/train_m2_version.py)


ALLOW_ALIAS_ENV = "GBA_ALLOW_NON_PRODUCTION_ALIAS"


class AliasNotAllowedError(RuntimeError):
    """GBA_MODEL_ALIAS names an alias other than production without GBA_ALLOW_NON_PRODUCTION_ALIAS=1; nothing is served."""


class HistorySourceError(RuntimeError):
    """GBA_MODEL_SOURCE=history cannot be honoured; raised instead of serving a version the history does not name."""


@dataclass(frozen=True)
class ModelSource:
    component: str
    source: str                             # "wandb" or "local"
    name: str                               # "gba-prediction:production" or the local directory
    version: Optional[str]                  # W&B artifact version such as "v0"; None for local files
    root: str                               # directory the model files are read from
    git_sha: Optional[str] = None           # git SHA recorded when the artifact was logged (W&B only)
    fallback_reason: Optional[str] = None   # why W&B was not used (local source only)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def alias() -> str:
    """The Registry alias to serve: production, or GBA_MODEL_ALIAS when GBA_ALLOW_NON_PRODUCTION_ALIAS=1 is also set.
    Any other alias raises AliasNotAllowedError (no fallback to production or local files)."""
    name = os.environ.get("GBA_MODEL_ALIAS", "").strip() or DEFAULT_ALIAS
    if name != DEFAULT_ALIAS and os.environ.get(ALLOW_ALIAS_ENV, "").strip() != "1":
        raise AliasNotAllowedError(
            f"GBA_MODEL_ALIAS={name!r} refused: only the {DEFAULT_ALIAS!r} alias is served (W&B moves 'latest' to the newest "
            f"version by itself, which may be an unpromoted candidate). Unset GBA_MODEL_ALIAS, or set {ALLOW_ALIAS_ENV}=1 "
            "to serve it on purpose.")
    return name


def wandb_allowed() -> bool:
    """False when the environment says not to touch W&B (CI, offline runs, explicit local source)."""
    if os.environ.get("GBA_MODEL_SOURCE", "").lower() == "local":
        return False
    return os.environ.get("WANDB_MODE", "").lower() not in ("disabled", "offline")


def component(kind: str, meter: str = "electricity") -> str:
    """Component key for a model kind ("prediction"/"anomaly") and meter; electricity keeps the Phase 1 key."""
    return kind if meter == "electricity" else f"{kind}_{meter}"


def split_component(comp: str) -> tuple[str, str]:
    kind, _, meter = comp.partition("_")
    return kind, (meter or "electricity")


def registry_name(comp: str) -> str:
    if comp in REGISTRY:
        return REGISTRY[comp]
    kind, meter = split_component(comp)
    if kind in COMPONENTS and meter != "electricity" and meter in load_config()["meters"]:
        return f"gba-{kind}-{meter}"
    raise ValueError(f"unknown component {comp!r}; expected one of {sorted(REGISTRY)} or prediction_<meter> / anomaly_<meter>")


def history_mode() -> bool:
    return os.environ.get("GBA_MODEL_SOURCE", "").lower() == HISTORY_SOURCE


def _history_source(comp: str) -> "ModelSource":
    """The production version of the history for a HISTORY_COMPONENTS component, or HistorySourceError."""
    import re
    from src.green_building import versioning
    model = HISTORY_COMPONENTS[comp]
    hist = versioning.history_file()
    rec = versioning.production(versioning.load(hist), model)
    if rec is None:
        raise HistorySourceError(f"GBA_MODEL_SOURCE=history: {model} has no production version in {hist.name}")
    label = rec["label"]
    if not re.fullmatch(r"v\d+", label or ""):
        raise HistorySourceError(f"GBA_MODEL_SOURCE=history: production label {label!r} of {model} is not vN")
    root = _local_root(comp) if label == "v0" else _versions_root() / label
    if not root.is_dir():
        raise HistorySourceError(f"GBA_MODEL_SOURCE=history: model folder of {model} {label} is missing; not falling back to v0")
    log.warning("%s model served from the version history: %s %s", comp, model, label)
    return ModelSource(comp, HISTORY_SOURCE, f"history:{model}:{label}", rec["wandb_version"], str(root), rec.get("git_sha"))


def _versions_root() -> Path:
    """VERSIONS_ROOT; on Vercel the runtime download of it (runtime_files), where fetch_data.py put the served vN."""
    from src.green_building import runtime_files
    if runtime_files.active():
        return runtime_files.data_root() / VERSIONS_ROOT.relative_to(ROOT)
    return VERSIONS_ROOT


def deployed_version(comp: str) -> Optional[str]:
    """On Vercel: the vN of a HISTORY_COMPONENTS component that the build put in the runtime manifest (the production
    version of the deployed commit's history, DVC-tracked). Then it is served from the history, since Vercel has no W&B
    client. None elsewhere, or when the deployment serves v0."""
    from src.green_building import runtime_files
    if comp not in HISTORY_COMPONENTS or not runtime_files.active():
        return None
    try:
        return runtime_files.manifest().get("served_versions", {}).get(HISTORY_COMPONENTS[comp])
    except (OSError, ValueError):
        return None


def _local_root(comp: str) -> Path:
    if comp in REGISTRY:
        return path("models", load_config()) / comp
    kind, meter = split_component(comp)
    return path("models", load_config()) / f"{kind}_meters" / meter


def trained_meters(kind: str) -> list[str]:
    """Non-electricity meters with a published model of this kind, from the committed reports."""
    rel = {"prediction": "prediction_meters", "anomaly": "anomaly_meters"}[kind]
    p = path("reports", load_config()) / rel / "metrics.json"
    try:
        meters = json.loads(p.read_text(encoding="utf-8")).get("meters", {})
    except (OSError, ValueError):
        return []
    return sorted(m for m, v in meters.items() if m != "electricity" and v.get("published", True))


def _fetch_artifact(component: str):
    """The registry artifact behind the alias (a wandb.Artifact). Any failure means 'use local'."""
    import wandb
    api = wandb.Api(timeout=API_TIMEOUT_S)
    return api.artifact(f"wandb-registry-model/{registry_name(component)}:{alias()}")


_lock = threading.Lock()
_artifacts: dict[str, Any] = {}
_sources: dict[str, ModelSource] = {}


def source(component: str) -> ModelSource:
    """Where this component's model files come from. Resolved once per process."""
    reg_name = registry_name(component)  # ValueError for an unknown component
    with _lock:
        if component in _sources:
            return _sources[component]
        try:
            alias()
        except AliasNotAllowedError as exc:   # refuse instead of falling back to production or local files
            log.error("%s model not served: %s", component, exc)
            raise
        if (history_mode() or deployed_version(component)) and component in HISTORY_COMPONENTS:   # raises, never falls back
            _sources[component] = src = _history_source(component)
            return src
        reason: Optional[str]
        if not wandb_allowed():
            reason = (f"W&B not used: WANDB_MODE={os.environ.get('WANDB_MODE', '')!r}, "
                      f"GBA_MODEL_SOURCE={os.environ.get('GBA_MODEL_SOURCE', '')!r}")
        else:
            try:
                art = _fetch_artifact(component)
                version = str(art.version)
                root = CACHE_DIR / component / version
                _artifacts[component] = art
                git_sha = str(art.metadata.get("git_sha") or "") or None
                src = ModelSource(component, "wandb", f"{reg_name}:{alias()}", version, str(root), git_sha)
                _sources[component] = src
                return src
            except Exception as exc:  # no wandb, no credentials, network, missing alias ...
                reason = f"{type(exc).__name__}: {exc}"[:240]
        local = _local_root(component)
        from src.green_building.runtime_files import data_root
        name = str(local)
        for base in (ROOT, data_root()):
            try:
                name = str(local.relative_to(base).as_posix())
                break
            except ValueError:
                pass
        src = ModelSource(component, "local", name, None, str(local), None, reason)
        log.warning("%s model served from local files %s (%s)", component, name, reason)
        _sources[component] = src
        return src


def model_file(component: str, relpath: str) -> Path:
    """Local path of one model file, downloading it from the registry artifact on first use."""
    src = source(component)
    target = Path(src.root) / relpath
    if src.source == "wandb" and not target.exists():
        art = _artifacts[component]
        try:
            entry = art.get_entry(relpath)
        except KeyError:
            raise FileNotFoundError(f"{src.name} (W&B {src.version}) has no file {relpath!r}") from None
        target.parent.mkdir(parents=True, exist_ok=True)
        entry.download(root=str(Path(src.root)))
    if not target.exists() and src.source == "local":
        try:  # not on disk (e.g. Vercel): the DVC remote, if credentials are set (remote_data.py)
            from src.green_building import remote_data
            return remote_data.local_file(target)
        except FileNotFoundError:
            pass
    if not target.exists():
        # This text reaches API clients (503 detail), so it names the file but not the server directory.
        log.warning("%s model file %s not found in %s", component, relpath, src.root)
        raise FileNotFoundError(f"{component} model file {relpath!r} not found ({src.source} model files)")
    return target


# ------------------------------------------------------------------ loaded objects (cached)
@lru_cache(maxsize=32)
def xgb_model(horizon: int, meter: str = "electricity"):
    """Model 2 XGBoost regressor for one horizon (xgb_h1.json / xgb_h24.json) of a meter."""
    from xgboost import XGBRegressor
    model = XGBRegressor()
    model.load_model(model_file(component("prediction", meter), f"xgb_h{int(horizon)}.json"))
    return model


@lru_cache(maxsize=32)
def feature_names(horizon: int, meter: str) -> list[str]:
    """features_h<h>.json saved next to a per-meter Model 2 (electricity's names are fixed in train.py)."""
    return json.loads(model_file(component("prediction", meter), f"features_h{int(horizon)}.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=64)
def anomaly_detector(building_id: str, meter: str = "electricity"):
    """Model 3 per-building detector (BuildingDetector pickled with joblib)."""
    import joblib
    return joblib.load(model_file(component("anomaly", meter), f"detectors/{building_id}.joblib"))


@lru_cache(maxsize=16)
def anomaly_index(meter: str = "electricity") -> dict[str, Any]:
    """detectors/index.json: the buildings with a detector, the feature list and the training config."""
    return json.loads(model_file(component("anomaly", meter), "detectors/index.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=16)
def anomaly_transitions(meter: str = "electricity") -> Optional[dict[str, Any]]:
    """transition_hours.json (Model 3 post-processing rule). Older Registry versions do not contain it; the file then
    comes from the local/DVC anomaly model folder. None when it exists nowhere (no suppression)."""
    comp = component("anomaly", meter)
    try:
        return json.loads(model_file(comp, "transition_hours.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    from src.green_building import remote_data
    try:
        p = remote_data.local_file(_local_root(comp) / "transition_hours.json")
        return json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def has_detector(building_id: str, meter: str = "electricity") -> bool:
    try:
        return building_id in set(anomaly_index(meter).get("buildings", []))
    except FileNotFoundError:
        return False


def gate_status(component: str) -> dict[str, Any]:
    """This model's quality gates (configs/quality_gates.yaml) evaluated on the committed metrics."""
    from src.green_building import quality_gates as qg
    kind, meter = split_component(component)
    tag = GATE_MODEL[kind]
    try:  # gates without a `meter` field are the Phase 1 (electricity) gates
        results = [r for r in qg.evaluate_all() if r.model == tag and (r.meter or "electricity") == meter]
        if meter != "electricity":  # a per-meter known exception (does not beat its baseline) counts as a failed gate
            results += [r for r in qg.evaluate_exceptions() if r.model == tag and r.meter == meter]
    except (qg.GateConfigError, OSError) as exc:
        return {"status": "unavailable", "passed": 0, "total": 0, "failed": [], "reason": f"{type(exc).__name__}: {exc}"[:200]}
    failed = [r.id for r in results if not r.passed]
    return {"status": "pass" if results and not failed else ("fail" if failed else "unavailable"),
            "passed": len(results) - len(failed), "total": len(results), "failed": failed,
            "reason": None if results else f"no gate with model {tag!r} and meter {meter!r} in configs/quality_gates.yaml"}


def public_info(component: str) -> dict[str, Any]:
    """What the API tells callers about a model: name, Registry version, source and gate status. No paths."""
    src = source(component)
    return {"name": registry_name(component), "version": src.version,
            "source": {"wandb": "registry", HISTORY_SOURCE: HISTORY_SOURCE}.get(src.source, "local"),
            "gates": gate_status(component)}


def describe() -> dict[str, Any]:
    """Payload of GET /api/v1/models. Resolves sources, downloads nothing."""
    comps = list(COMPONENTS) + [component(k, m) for k in COMPONENTS for m in trained_meters(k)]
    return {"alias": alias(), "models": {c: public_info(c) for c in comps},
            "meters": {k: ["electricity", *trained_meters(k)] for k in COMPONENTS}}


def reset() -> None:
    """Forget resolved sources and loaded models (tests)."""
    with _lock:
        _artifacts.clear()
        _sources.clear()
    xgb_model.cache_clear()
    anomaly_detector.cache_clear()
    anomaly_index.cache_clear()
    anomaly_transitions.cache_clear()
    feature_names.cache_clear()
