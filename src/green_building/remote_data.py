"""Read DVC-tracked pipeline outputs that are not on local disk straight from the DagsHub remote.

Used where the large tables cannot be shipped (Vercel: 500 MB per function). The local file always wins;
the remote is used only when the file is missing *and* DagsHub credentials are set, so Render, Docker and
local runs keep reading their local copies.

Files are resolved through dvc.lock (path -> md5, directory outputs via their .dir listing), so exactly
the versions the pipeline produced are read. Parquet is read with HTTP range requests through DagsHub's
S3-compatible API (its plain DVC HTTP endpoint ignores Range), so one building's rows cost a few MB:
every large table is sorted by building_id in 2-9 MB row groups. Small files (detectors, index.json)
are downloaded once into the temp directory. Read-only; nothing is written to the remote.

Env: DAGSHUB_USER, DAGSHUB_TOKEN   credentials (the token is the S3 access key and secret)
     GBA_REMOTE_DATA=0             never use the remote
     GBA_REMOTE_S3_ENDPOINT        override (default: derived from the `dagshub` remote in .dvc/config)
"""
from __future__ import annotations

import configparser
import datetime as _dt
import hashlib
import hmac
import http.client
import io
import json
import logging
import os
import re
import tempfile
import threading
import urllib.parse
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs

from src.green_building.config import ROOT

log = logging.getLogger(__name__)
PathLike = Union[str, Path]

BLOCK = 1 << 20            # 1 MiB read blocks
CACHE_BLOCKS = 96          # at most ~96 MiB of cached blocks per process
REGION = "us-east-1"
BUCKET = "dvc"
TIMEOUT_S = 120


# ------------------------------------------------------------------ configuration
def enabled() -> bool:
    if os.environ.get("GBA_REMOTE_DATA", "").strip() == "0":
        return False
    return bool(os.environ.get("DAGSHUB_USER") and os.environ.get("DAGSHUB_TOKEN"))


@lru_cache(maxsize=1)
def _endpoint() -> tuple[str, str]:
    """(host, path prefix) of the S3 API, e.g. ('dagshub.com', '/owner/repo.s3')."""
    url = os.environ.get("GBA_REMOTE_S3_ENDPOINT")
    if not url:
        cfg = configparser.ConfigParser()
        cfg.read(ROOT / ".dvc" / "config", encoding="utf-8")
        name = cfg.get("core", "remote")
        dvc_url = cfg.get(f"'remote \"{name}\"'", "url")
        if not re.match(r"^https://dagshub\.com/[^/]+/[^/]+\.dvc/?$", dvc_url):
            raise RuntimeError("remote data needs a DagsHub DVC remote (https://dagshub.com/<owner>/<repo>.dvc)")
        url = dvc_url.rstrip("/")[: -len(".dvc")] + ".s3"
    u = urllib.parse.urlparse(url)
    return u.netloc, u.path.rstrip("/")


def rel(p: PathLike) -> str:
    """Repo-relative POSIX path ('data/outputs/...') for an absolute or relative path."""
    p = Path(p)
    if p.is_absolute():
        from src.green_building.runtime_files import runtime_root
        for base in (ROOT, runtime_root()):   # runtime_root: Vercel's download directory (runtime_files.py)
            try:
                return p.relative_to(base).as_posix()
            except ValueError:
                pass
        return p.as_posix()
    return p.as_posix()


# ------------------------------------------------------------------ S3 (SigV4) client
_local = threading.local()


def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def _request(method: str, key: str, rng: Optional[tuple[int, int]] = None) -> tuple[int, dict, bytes]:
    host, prefix = _endpoint()
    token = os.environ["DAGSHUB_TOKEN"]
    now = _dt.datetime.now(_dt.timezone.utc)
    amz, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    path = urllib.parse.quote(f"{prefix}/{BUCKET}/{key}")
    hdr = {"host": host, "x-amz-content-sha256": "UNSIGNED-PAYLOAD", "x-amz-date": amz}
    if rng:
        hdr["range"] = f"bytes={rng[0]}-{rng[1]}"
    signed = ";".join(sorted(hdr))
    canon = f"{method}\n{path}\n\n" + "".join(f"{k}:{hdr[k]}\n" for k in sorted(hdr)) + f"\n{signed}\nUNSIGNED-PAYLOAD"
    scope = f"{day}/{REGION}/s3/aws4_request"
    sts = f"AWS4-HMAC-SHA256\n{amz}\n{scope}\n" + hashlib.sha256(canon.encode()).hexdigest()
    k = _sign(_sign(_sign(_sign(("AWS4" + token).encode(), day), REGION), "s3"), "aws4_request")
    headers = {k2: v for k2, v in hdr.items() if k2 != "host"}
    headers["Authorization"] = (f"AWS4-HMAC-SHA256 Credential={token}/{scope}, SignedHeaders={signed}, "
                                f"Signature={hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()}")
    for attempt in range(3):
        conn = getattr(_local, "conn", None)
        if conn is None:
            conn = _local.conn = http.client.HTTPSConnection(host, timeout=TIMEOUT_S)
        try:
            conn.request(method, path, headers=headers)
            r = conn.getresponse()
            body = r.read()
            return r.status, {k2.lower(): v for k2, v in r.getheaders()}, body
        except (http.client.HTTPException, OSError):
            conn.close()
            _local.conn = None
            if attempt == 2:
                raise
    raise RuntimeError("unreachable")


def _object_key(md5: str) -> str:
    return f"files/md5/{md5[:2]}/{md5[2:]}"


def _get(md5: str, rng: Optional[tuple[int, int]] = None) -> bytes:
    status, _, body = _request("GET", _object_key(md5), rng)
    if status == 404:
        raise FileNotFoundError(f"object {md5} not on the DVC remote")
    if status not in (200, 206):
        raise OSError(f"DVC remote returned HTTP {status} for {md5}")
    if rng and status == 200:  # Range ignored: keep only the requested slice
        body = body[rng[0]: rng[1] + 1]
    return body


@lru_cache(maxsize=4096)
def _size(md5: str) -> int:
    status, headers, _ = _request("HEAD", _object_key(md5))
    if status == 404:
        raise FileNotFoundError(f"object {md5} not on the DVC remote")
    if status != 200:
        raise OSError(f"DVC remote returned HTTP {status} for {md5}")
    return int(headers["content-length"])


# ------------------------------------------------------------------ dvc.lock index
@lru_cache(maxsize=1)
def _lock_outs() -> dict[str, str]:
    """path -> md5 of every stage output (outputs, not deps: a stage that was not re-run can list an older md5)."""
    import yaml
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text(encoding="utf-8"))
    return {o["path"]: o["md5"] for st in lock.get("stages", {}).values() for o in st.get("outs", []) if "md5" in o}


@lru_cache(maxsize=64)
def _dir_listing(md5: str) -> dict[str, str]:
    return {e["relpath"]: e["md5"] for e in json.loads(_get(md5))}


def _out_for(path: str) -> Optional[tuple[str, str]]:
    """(out path, md5) of the dvc.lock output that is `path` or contains it."""
    outs = _lock_outs()
    if path in outs:
        return path, outs[path]
    for out, md5 in outs.items():
        if md5.endswith(".dir") and path.startswith(out + "/"):
            return out, md5
    return None


def file_md5(p: PathLike) -> Optional[str]:
    path = rel(p)
    hit = _out_for(path)
    if hit is None:
        return None
    out, md5 = hit
    if not md5.endswith(".dir"):
        return md5 if out == path else None
    return _dir_listing(md5).get(path[len(out) + 1:])


def list_files(p: PathLike) -> list[str]:
    """Repo-relative paths of the remote files under directory `p` (empty if unknown)."""
    path = rel(p).rstrip("/")
    outs = _lock_outs()
    found: list[str] = []
    for out, md5 in outs.items():
        if not md5.endswith(".dir"):
            continue
        if out == path or out.startswith(path + "/"):
            found += [f"{out}/{r}" for r in _dir_listing(md5)]
        elif path.startswith(out + "/"):
            sub = path[len(out) + 1:] + "/"
            found += [f"{out}/{r}" for r in _dir_listing(md5) if r.startswith(sub)]
    return sorted(found)


# ------------------------------------------------------------------ ranged reads with a block cache
_cache: "OrderedDict[tuple[str, int], bytes]" = OrderedDict()
_cache_lock = threading.Lock()


def _read_range(md5: str, size: int, start: int, n: int) -> bytes:
    if n <= 0 or start >= size:
        return b""
    end = min(size, start + n)
    first, last = start // BLOCK, (end - 1) // BLOCK
    with _cache_lock:
        have = {b: _cache[(md5, b)] for b in range(first, last + 1) if (md5, b) in _cache}
        for b in have:
            _cache.move_to_end((md5, b))
    missing = [b for b in range(first, last + 1) if b not in have]
    i = 0
    while i < len(missing):  # one request per run of consecutive missing blocks
        j = i
        while j + 1 < len(missing) and missing[j + 1] == missing[j] + 1:
            j += 1
        a, b = missing[i] * BLOCK, min(size, (missing[j] + 1) * BLOCK) - 1
        data = _get(md5, (a, b))
        for k, blk in enumerate(range(missing[i], missing[j] + 1)):
            have[blk] = data[k * BLOCK:(k + 1) * BLOCK]
        i = j + 1
    with _cache_lock:
        for blk in missing:
            _cache[(md5, blk)] = have[blk]
        while len(_cache) > CACHE_BLOCKS:
            _cache.popitem(last=False)
    buf = b"".join(have[b] for b in range(first, last + 1))
    off = start - first * BLOCK
    return buf[off: off + (end - start)]


class _RemoteFile(io.RawIOBase):
    def __init__(self, md5: str, size: int):
        self.md5, self.size, self.pos = md5, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.pos if n is None or n < 0 else n
        data = _read_range(self.md5, self.size, self.pos, n)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


class _Handler(pafs.FileSystemHandler):
    """Read-only pyarrow filesystem over the DVC remote; paths are repo-relative."""

    def get_type_name(self) -> str:
        return "gba-dvc-remote"

    def normalize_path(self, path: str) -> str:
        return rel(path)

    def _info(self, path: str) -> pafs.FileInfo:
        path = rel(path)
        md5 = file_md5(path)
        if md5:
            return pafs.FileInfo(path, pafs.FileType.File, size=_size(md5))
        if list_files(path):
            return pafs.FileInfo(path, pafs.FileType.Directory)
        return pafs.FileInfo(path, pafs.FileType.NotFound)

    def get_file_info(self, paths):
        return [self._info(p) for p in paths]

    def get_file_info_selector(self, selector):
        base = rel(selector.base_dir).rstrip("/")
        files = list_files(base)
        if not files and not selector.allow_not_found:
            raise FileNotFoundError(base)
        out, dirs = [], set()
        for f in files:
            parts = f[len(base) + 1:].split("/")
            for d in range(1, len(parts)):
                dirs.add(base + "/" + "/".join(parts[:d]))
            if selector.recursive or len(parts) == 1:
                out.append(pafs.FileInfo(f, pafs.FileType.File, size=_size(file_md5(f))))
        out += [pafs.FileInfo(d, pafs.FileType.Directory) for d in sorted(dirs)
                if selector.recursive or d.count("/") == base.count("/") + 1]
        return out

    def open_input_file(self, path):
        md5 = file_md5(path)
        if not md5:
            raise FileNotFoundError(path)
        return pa.PythonFile(_RemoteFile(md5, _size(md5)), mode="r")

    def open_input_stream(self, path):
        return self.open_input_file(path)

    def _ro(self, *a, **k):
        raise OSError("the DVC remote filesystem is read-only")

    create_dir = delete_dir = delete_dir_contents = delete_root_dir_contents = delete_file = _ro
    move = copy_file = open_output_stream = open_append_stream = _ro


@lru_cache(maxsize=1)
def filesystem() -> pafs.PyFileSystem:
    return pafs.PyFileSystem(_Handler())


# ------------------------------------------------------------------ helpers used by the API
def available(p: PathLike) -> bool:
    """The file/directory exists locally, or (remote enabled) on the DVC remote."""
    if Path(p).exists():
        return True
    if not enabled():
        return False
    try:
        return bool(file_md5(p)) or bool(list_files(p))
    except Exception as exc:  # network / credentials: report as unavailable, never crash
        log.warning("remote data check failed for %s: %s", rel(p), exc)
        return False


def dataset(p: PathLike, **kwargs) -> ds.Dataset:
    """pyarrow dataset over the local path, or over the DVC remote if it is missing locally.
    Fine for small files; for one building's rows of a large table use building_rows() (far fewer requests)."""
    if Path(p).exists() or not enabled():
        return ds.dataset(p, **kwargs)
    if not (file_md5(p) or list_files(p)):
        raise FileNotFoundError(rel(p))
    return ds.dataset(rel(p), filesystem=filesystem(), **kwargs)


_meta_cache: dict = {}  # md5 -> pyarrow.parquet.FileMetaData


def _remote_building_table(path: str, building_id: str, columns: Optional[list[str]],
                           filter: Optional[ds.Expression] = None) -> Optional[pa.Table]:
    """One building's rows of one remote parquet file: footer (cached), then the matching row groups in one request."""
    import pyarrow.parquet as pq
    md5 = file_md5(path)
    if not md5:
        raise FileNotFoundError(path)
    size = _size(md5)
    meta = _meta_cache.get(md5)
    if meta is None:
        meta = _meta_cache[md5] = pq.ParquetFile(pa.PythonFile(_RemoteFile(md5, size), mode="r")).metadata
    names = meta.schema.names
    bi = names.index("building_id")
    groups, spans = [], []
    for i in range(meta.num_row_groups):
        rg = meta.row_group(i)
        st = rg.column(bi).statistics
        if st is not None and st.has_min_max and not (st.min <= building_id <= st.max):
            continue
        groups.append(i)
        for c in range(rg.num_columns):
            col = rg.column(c)
            start = col.dictionary_page_offset if col.has_dictionary_page and col.dictionary_page_offset else col.data_page_offset
            spans.append((start, start + col.total_compressed_size))
    if not groups:
        return None
    lo, hi = min(s for s, _ in spans), max(e for _, e in spans)
    _read_range(md5, size, lo, hi - lo)  # one request fills the block cache for all selected row groups
    pf = pq.ParquetFile(pa.PythonFile(_RemoteFile(md5, size), mode="r"), metadata=meta)
    # also read the columns the filter refers to (they appear by name in the expression's text)
    used = [] if filter is None else [c for c in names if re.search(rf"\b{re.escape(c)}\b", str(filter))]
    cols = None if columns is None else [c for c in dict.fromkeys(["building_id", *columns, *used]) if c in names]
    return pf.read_row_groups(groups, columns=cols)


def building_rows(p: PathLike, building_id: str, columns: Optional[list[str]] = None,
                  filter: Optional[ds.Expression] = None, partition: Optional[dict[str, str]] = None) -> pa.Table:
    """Rows of one building from a parquet file or hive-partitioned directory, local or remote.

    `partition` selects hive partitions (e.g. {"site_id": "Bear"}); `filter` must not use partition fields.
    Local data is read exactly as before (pyarrow dataset). Remote data is read row group by row group,
    relying on the tables being sorted by building_id (true for every Phase 1 output).
    """
    bfilter = ds.field("building_id") == building_id
    full = bfilter if filter is None else bfilter & filter
    p = Path(p)
    if p.exists() or not enabled():
        part = None
        if partition:
            part = None
            for k, v in partition.items():
                e = ds.field(k) == v
                part = e if part is None else part & e
        d = ds.dataset(p, format="parquet", partitioning="hive" if p.is_dir() or partition else None)
        return d.to_table(columns=columns, filter=full if part is None else full & part)
    path = rel(p)
    if file_md5(path):
        files = [path]
    else:
        files = list_files(path)
        if not files:
            raise FileNotFoundError(path)
        if partition:
            want = [f"{k}={v}" for k, v in partition.items()]
            files = [f for f in files if all(w in f[len(path) + 1:].split("/") for w in want)]
    tables = [t for t in (_remote_building_table(f, building_id, columns, filter) for f in files if f.endswith(".parquet")) if t is not None]
    if not tables:  # building not in this table: empty result, like the local dataset filter
        return pa.table({c: pa.array([], pa.null()) for c in (columns or [])})
    t = pa.concat_tables(tables, promote_options="default") if len(tables) > 1 else tables[0]
    t = ds.dataset(t).to_table(filter=full)
    return t if columns is None else t.select([c for c in columns if c in t.column_names])


def local_file(p: PathLike) -> Path:
    """Path of a small file: the local one, or a copy downloaded once from the DVC remote."""
    p = Path(p)
    if p.exists() or not enabled():
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    md5 = file_md5(p)
    if not md5:
        raise FileNotFoundError(rel(p))
    target = Path(tempfile.gettempdir()) / "gba_remote" / rel(p)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        body = _get(md5)
        if hashlib.md5(body).hexdigest() != md5:
            raise OSError(f"md5 mismatch for {rel(p)}")
        tmp = target.with_name(target.name + f".{os.getpid()}.part")
        tmp.write_bytes(body)
        tmp.replace(target)
    return target


def names(p: PathLike, suffix: str = "") -> set[str]:
    """File names (without `suffix`) directly in directory `p`, local or remote."""
    p = Path(p)
    if p.is_dir():
        return {f.name[: len(f.name) - len(suffix)] if suffix else f.name for f in p.iterdir() if f.name.endswith(suffix)}
    if not enabled():
        return set()
    base = rel(p) + "/"
    out = set()
    for f in list_files(p):
        n = f[len(base):]
        if "/" not in n and n.endswith(suffix):
            out.add(n[: len(n) - len(suffix)] if suffix else n)
    return out
