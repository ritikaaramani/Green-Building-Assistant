"""remote_data: one building's rows read through the ranged-read path equal a local read. No network:
the DVC remote is replaced by local parquet files served byte-range by byte-range."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from src.green_building import remote_data as rd


def _write(path: Path, df: pd.DataFrame, row_group_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, row_group_size=row_group_size)


@pytest.fixture
def fake_remote(tmp_path, monkeypatch):
    """Two 'remote' layouts: a single file and a hive directory, both sorted by building_id."""
    rng = np.random.default_rng(0)
    ts = pd.date_range("2017-01-01", periods=48, freq="h")
    b = [f"B{i:02d}" for i in range(12)]
    single = pd.DataFrame({"building_id": np.repeat(b, len(ts)), "timestamp": np.tile(ts, len(b)),
                           "value": rng.random(len(b) * len(ts)), "split": "test"})
    src = tmp_path / "src"
    _write(src / "scores.parquet", single, row_group_size=100)          # ~6 row groups, building spans cross groups
    for site, ids in {"S1": b[:6], "S2": b[6:]}.items():
        _write(src / "panel" / f"site_id={site}" / "part-0.parquet", single[single["building_id"].isin(ids)], 50)
    blobs = {}
    files = {"data/outputs/x/scores.parquet": src / "scores.parquet",
             "data/u/panel/site_id=S1/part-0.parquet": src / "panel/site_id=S1/part-0.parquet",
             "data/u/panel/site_id=S2/part-0.parquet": src / "panel/site_id=S2/part-0.parquet"}
    md5_of = {}
    for r, p in files.items():
        data = p.read_bytes()
        md5 = hashlib.md5(data).hexdigest()
        blobs[md5], md5_of[r] = data, md5
    calls = []

    def get(md5, rng=None):
        calls.append(rng)
        data = blobs[md5]
        return data if rng is None else data[rng[0]: rng[1] + 1]

    monkeypatch.setenv("DAGSHUB_USER", "u")
    monkeypatch.setenv("DAGSHUB_TOKEN", "t")
    monkeypatch.setattr(rd, "_get", get)
    monkeypatch.setattr(rd, "_size", lambda md5: len(blobs[md5]))
    monkeypatch.setattr(rd, "file_md5", lambda p: md5_of.get(rd.rel(p)))
    monkeypatch.setattr(rd, "list_files", lambda p: sorted(f for f in files if f.startswith(rd.rel(p).rstrip("/") + "/")))
    rd._cache.clear()
    rd._meta_cache.clear()
    return {"src": src, "calls": calls, "single": single}


def test_single_file_matches_local_read(fake_remote):
    flt = ds.field("timestamp") >= pd.Timestamp("2017-01-02")
    remote = rd.building_rows("data/outputs/x/scores.parquet", "B05", columns=["timestamp", "value"], filter=flt)
    local = rd.building_rows(fake_remote["src"] / "scores.parquet", "B05", columns=["timestamp", "value"], filter=flt)
    assert remote.column_names == ["timestamp", "value"]  # the filter column is read but not returned unless asked
    assert remote.num_rows == 24 and remote.to_pandas().equals(local.to_pandas())


def test_only_matching_row_groups_are_fetched(fake_remote):
    rd.building_rows("data/outputs/x/scores.parquet", "B00")
    data_reads = [r for r in fake_remote["calls"] if r is not None and r[0] < 4]  # reads starting at the file head
    assert len(data_reads) == 1  # the selected row groups arrive in one request (footer reads are separate)


def test_hive_partition_and_unknown_building(fake_remote):
    t = rd.building_rows("data/u/panel", "B07", columns=["timestamp", "value"], partition={"site_id": "S2"})
    exp = fake_remote["single"].query("building_id == 'B07'")[["timestamp", "value"]].reset_index(drop=True)
    assert t.to_pandas().reset_index(drop=True).equals(exp)
    assert rd.building_rows("data/u/panel", "B07", columns=["timestamp"], partition={"site_id": "S1"}).num_rows == 0


def test_local_file_wins_and_remote_off_without_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("DAGSHUB_USER", raising=False)
    monkeypatch.delenv("DAGSHUB_TOKEN", raising=False)
    assert not rd.enabled() and not rd.available(tmp_path / "missing.parquet")
    with pytest.raises(FileNotFoundError):
        rd.building_rows(tmp_path / "missing.parquet", "B1")
    monkeypatch.setenv("DAGSHUB_USER", "u")
    monkeypatch.setenv("DAGSHUB_TOKEN", "t")
    monkeypatch.setenv("GBA_REMOTE_DATA", "0")
    assert not rd.enabled()


def test_every_large_table_resolves_in_dvc_lock():
    outs = rd._lock_outs()
    for p in ["data/outputs/prediction", "data/outputs/anomaly", "data/processed/unified/panel_hourly",
              "data/processed/unified/meter_readings", "artifacts/models/phase1/anomaly"]:
        assert outs.get(p, "").endswith(".dir"), p
