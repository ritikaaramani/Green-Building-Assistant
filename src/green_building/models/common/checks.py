"""Comparison table shared by the models' test.py scripts: recomputed value vs the committed one."""
from __future__ import annotations

import math
from typing import Any


class Checks:
    def __init__(self, title: str):
        self.title = title
        self.rows: list[tuple[str, Any, Any, bool]] = []

    def add(self, name: str, got: Any, expected: Any, rel: float = 1e-6, abs_tol: float = 1e-9) -> bool:
        if isinstance(got, (int, float)) and isinstance(expected, (int, float)) and not isinstance(got, bool):
            ok = (math.isnan(got) and math.isnan(expected)) or math.isclose(got, expected, rel_tol=rel, abs_tol=abs_tol)
        else:
            ok = got == expected
        self.rows.append((name, got, expected, bool(ok)))
        return bool(ok)

    def info(self, name: str, value: Any) -> None:
        """A value shown for reference only (taken from the committed metrics, not recomputed)."""
        self.rows.append((name, value, "(reference)", True))

    @property
    def ok(self) -> bool:
        return all(r[3] for r in self.rows)

    def report(self) -> bool:
        fmt = lambda v: f"{v:.6g}" if isinstance(v, float) else str(v)
        w = max([len(r[0]) for r in self.rows] + [10])
        print(f"\n{self.title}\n" + "=" * (w + 50))
        print(f"{'check':<{w}}  {'recomputed':>18}  {'committed':>18}  result")
        for name, got, exp, ok in self.rows:
            print(f"{name:<{w}}  {fmt(got):>18}  {fmt(exp):>18}  {'ok' if ok else 'MISMATCH'}")
        n_bad = sum(not r[3] for r in self.rows)
        print("=" * (w + 50) + f"\n{'ALL MATCH' if not n_bad else f'{n_bad} MISMATCH(ES)'} ({len(self.rows)} checks)")
        return not n_bad
