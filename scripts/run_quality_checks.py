"""The single quality-check command for the Green Building Assistant.

    python scripts/run_quality_checks.py [--metrics-root FOLDER] [--junitxml PATH] [-- extra pytest args]

1. Sets WANDB_MODE=disabled and runs the FULL pytest suite (unit, integration, model-level, quality gates,
   model cards; tests marked `data` skip when the DVC outputs are not pulled).
2. Prints the quality-gate table (configs/quality_gates.yaml, via src/green_building/quality_gates.py).
3. Prints one verdict line, "ALL CHECKS PASSED" or "FAILED: <what>", and exits with pytest's exit code
   (or 1 if only the gate evaluation failed), so it is non-zero whenever anything regresses.

--metrics-root points the gates (in pytest and in the table) at another folder with the same layout as
`reports/`, through the GBA_METRICS_ROOT environment variable. Use it to check a candidate set of metrics; the
real report files are never written. --junitxml also writes a JUnit report, with `hostname` and absolute paths
stripped so it can be committed (reports/phase1/tests/junit.xml is read by /present).

Works on macOS, Linux and Windows, Python 3.9+ (no shell syntax; pathlib + subprocess with sys.executable).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.green_building import quality_gates as qg  # noqa: E402

RULE = "=" * 100


def sanitize_junit(path: Path) -> None:
    """Remove `hostname` and machine-specific absolute paths from a JUnit XML file (in place)."""
    text = path.read_text(encoding="utf-8")
    text = re.sub(r'\s+hostname="[^"]*"', "", text)
    repo_forms = {str(REPO), REPO.as_posix(), str(REPO).replace("\\", "\\\\")}
    for form in sorted(repo_forms, key=len, reverse=True):
        for sep in ("/", "\\\\", "\\"):
            text = text.replace(form + sep, "")
        text = text.replace(form, ".")
    home = str(Path.home())
    for form in sorted({home, Path.home().as_posix(), home.replace("\\", "\\\\")}, key=len, reverse=True):
        text = text.replace(form, "~")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:  # Path.write_text has no newline= on Python 3.9
        fh.write(text)


def failed_tests(junit: Path) -> List[str]:
    if not junit.exists():
        return []
    out = []
    for tc in ET.parse(junit).getroot().iter("testcase"):
        if tc.find("failure") is not None or tc.find("error") is not None:
            out.append(f"{tc.get('classname')}::{tc.get('name')}")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run all tests and quality gates; non-zero exit if anything fails.")
    ap.add_argument("--metrics-root", type=Path, help="check this metrics folder instead of reports/ (same layout)")
    ap.add_argument("--junitxml", type=Path, help="also write a sanitized JUnit XML report to this path")
    ap.add_argument("pytest_args", nargs="*", help="extra arguments passed to pytest (after --)")
    args = ap.parse_args(argv)

    env = dict(os.environ)
    env["WANDB_MODE"] = "disabled"
    metrics_root = None
    if args.metrics_root is not None:
        metrics_root = args.metrics_root.resolve()
        if not metrics_root.is_dir():
            print(f"--metrics-root {metrics_root} is not a folder", file=sys.stderr)
            return 2
        env[qg.ENV_ROOT] = str(metrics_root)
    else:
        env.pop(qg.ENV_ROOT, None)

    with tempfile.TemporaryDirectory() as tmp:
        junit = args.junitxml.resolve() if args.junitxml else Path(tmp) / "junit.xml"
        junit.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "pytest", "-rs", f"--junitxml={junit}", *args.pytest_args]
        print(RULE)
        print("Running:", " ".join(["python"] + cmd[1:]))
        print(f"WANDB_MODE=disabled  metrics root: {metrics_root or qg.REPO / qg.load_config()['metrics_root']}")
        print(RULE, flush=True)
        rc = subprocess.run(cmd, cwd=str(REPO), env=env).returncode
        failing = failed_tests(junit)
        if args.junitxml:
            sanitize_junit(junit)

    print()
    print(RULE)
    print("QUALITY GATES (configs/quality_gates.yaml)")
    print(RULE)
    gate_problems: List[str] = []
    try:
        results = qg.evaluate_all(root=metrics_root)
        print(qg.format_table(results))
        gate_problems = [r.id for r in results if not r.passed]
        for r in results:
            if not r.passed:
                print(f"  FAIL {r.id}: {r.message}")
        print("\nKnown exceptions (documented; expected NOT to beat their baseline):")
        for r in qg.evaluate_exceptions(root=metrics_root):
            state = "still an exception" if not r.beats_baseline else "NOW PASSES - promote it to a gate"
            print(f"  {r.id}: {r.value:.4g} vs {r.baseline_label} {r.baseline:.4g} ({state})")
        problems = qg.exception_partition_problems(root=metrics_root)
        for p in problems:
            print(f"  MISMATCH {p}")
        gate_problems += [f"exception mismatch ({len(problems)})"] if problems else []
    except qg.GateConfigError as e:
        print(f"  ERROR reading gates: {e}")
        gate_problems.append(f"gate config error: {e}")

    print(RULE)
    if rc == 0 and not gate_problems:
        print("ALL CHECKS PASSED")
        print(RULE)
        return 0
    what = []
    if rc != 0:
        shown = ", ".join(failing[:8]) + (f" (+{len(failing) - 8} more)" if len(failing) > 8 else "")
        what.append(f"pytest exit code {rc}" + (f"; failing tests: {shown}" if failing else ""))
    if gate_problems:
        what.append("gates: " + ", ".join(gate_problems))
    print("FAILED: " + " | ".join(what))
    print(RULE)
    return rc if rc != 0 else 1


if __name__ == "__main__":
    sys.exit(main())
