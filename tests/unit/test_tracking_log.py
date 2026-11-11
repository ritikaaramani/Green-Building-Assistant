"""The tracking console log must never carry a credential-file path or the home directory (reports/phase1/tracking_log.txt)."""
from __future__ import annotations

import io
from pathlib import Path

from src.green_building.tracking import track_phase1 as t

ROOT = Path(__file__).resolve().parents[2]


def test_sanitize_hides_netrc_paths_and_home():
    assert t.sanitize(r"wandb: Loaded credentials for https://api.wandb.ai from C:\Users\someone\_netrc.", home=r"C:\Users\someone") == \
        "wandb: Loaded credentials for https://api.wandb.ai from <netrc>."
    assert t.sanitize("from /home/someone/.netrc and /home/someone/work", home="/home/someone") == "from <netrc> and ~/work"
    assert t.sanitize("nothing to hide 42", home="/home/someone") == "nothing to hide 42"


def test_tee_writes_raw_to_stream_and_sanitized_to_file(tmp_path):
    stream, fh = io.StringIO(), io.StringIO()
    tee = t._Tee(stream, fh)
    tee.write("creds from /Users/me/.netrc\n")
    tee.flush()
    assert stream.getvalue() == "creds from /Users/me/.netrc\n"
    assert "<netrc>" in fh.getvalue() and ".netrc" not in fh.getvalue()


def test_committed_log_has_no_personal_path():
    text = (ROOT / "reports" / "phase1" / "tracking_log.txt").read_text(encoding="utf-8")
    assert "_netrc" not in text and ".netrc" not in text
    assert "<netrc>" in text
    assert "\\Users\\" not in text and "/Users/" not in text and "/home/" not in text
