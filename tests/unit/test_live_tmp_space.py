"""Space on Vercel's small /tmp: library test suites in /tmp/_vc_deps are removed before the runtime files are downloaded,
and quick-retrain candidates are capped. Offline, on temporary folders."""
from __future__ import annotations

import os
import time

from src.green_building import runtime_files as RF
from src.green_building.live import retrain as R


def _file(p, n=1000):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * n)


def test_only_library_test_suites_and_headers_are_removed(tmp_path):
    deps = tmp_path / RF.VC_DEPS / "lib" / "python3.12" / "site-packages"   # nested, as the installer may do
    keep = [deps / "pandas" / "core" / "frame.py", deps / "numpy" / "testing" / "x.py", deps / "pandas" / "_testing" / "y.py",
            deps / "xgboost" / "tests" / "z.py", deps / "pyarrow" / "lib.so"]
    gone = [deps / "pandas" / "tests" / "a.py", deps / "scipy" / "linalg" / "tests" / "b.py", deps / "pyarrow" / "include" / "c.h"]
    for f in keep + gone:
        _file(f)
    for pkg in ("pandas", "numpy", "scipy", "pyarrow", "xgboost"):
        _file(deps / pkg / "__init__.py", 0)
    assert RF.free_dependency_space(tmp_path) == 3000
    assert all(f.exists() for f in keep) and not any(f.exists() for f in gone)
    assert RF.free_dependency_space(tmp_path / "elsewhere") == 0          # not on Vercel: nothing happens


def test_quick_retrain_candidates_are_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "STORE", tmp_path)
    now = time.time()
    for i in range(9):
        _file(tmp_path / f"live-{i}" / "candidate.json")
        os.utime(tmp_path / f"live-{i}", (now - 100 + i, now - 100 + i))
    R.prune_store(4)
    assert sorted(d.name for d in tmp_path.iterdir()) == ["live-5", "live-6", "live-7", "live-8"]   # the newest four
