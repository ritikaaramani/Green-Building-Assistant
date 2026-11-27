"""Shared Phase 1 configuration loader (configs/phase1.yaml)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(os.environ.get("GBA_CONFIG", ROOT / "configs" / "phase1.yaml"))


@dataclass(frozen=True)
class Split:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp  # exclusive

    def mask(self, ts: pd.Series) -> pd.Series:
        return (ts >= self.start) & (ts < self.end)


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def path(key: str, cfg: dict[str, Any] | None = None, root: Path | None = None) -> Path:
    """Resolve a configured path relative to the repo root (or GBA_ROOT for tests; on Vercel the runtime download
    directory, see runtime_files.py)."""
    cfg = cfg or load_config()
    if os.environ.get("GBA_ROOT") or root is not None:
        base = Path(os.environ.get("GBA_ROOT", root or ROOT))
    else:
        from src.green_building import runtime_files
        base = runtime_files.data_root()
    return base / cfg["paths"][key]


def splits(cfg: dict[str, Any] | None = None) -> dict[str, Split]:
    cfg = cfg or load_config()
    return {name: Split(name, pd.Timestamp(a), pd.Timestamp(b)) for name, (a, b) in cfg["splits"].items()}


def split_of(ts: pd.Series, cfg: dict[str, Any] | None = None) -> pd.Series:
    """Label each timestamp train/validation/test (or None outside all splits)."""
    out = pd.Series(pd.NA, index=ts.index, dtype="object")
    for name, sp in splits(cfg).items():
        out[sp.mask(ts)] = name
    return out
