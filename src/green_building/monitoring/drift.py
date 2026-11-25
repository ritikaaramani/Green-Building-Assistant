"""Drift detectors for Phase 3 monitoring (numpy + scipy only, so the module also imports on Vercel).

Everything here is a pure function on arrays; loading the BDG2 tables, building windows and writing results lives in
`monitoring/compute.py` and `scripts/induce_drift.py`.

Detectors
---------
* `psi`            Population Stability Index of one feature: 10 bins cut at the reference quantiles, a small epsilon
                   for empty bins. Read with the industry rule of thumb: < 0.1 no meaningful shift, 0.1-0.25 moderate,
                   >= 0.25 significant.
* `ks`             Two-sample Kolmogorov-Smirnov statistic (largest gap between the two empirical CDFs) and its p-value.
* `error_ratio`    Model 2's error over a window divided by its error over the whole 2017 H2 test period.
* `longest_runs`   Per-building data-quality runs: a meter stuck at one non-zero value, a run of zeros, a run of
                   missing hours (longest run of each, in hours, per column).

Why alerts use the KS *statistic*, not the p-value
--------------------------------------------------
A weekly window here holds ~10^5 building-hours and its reference ~10^6. At that size the KS test rejects "same
distribution" (p < 0.05) for differences far too small to matter: the p-value measures how sure we are that *some*
difference exists, not how big it is, and it shrinks towards 0 as the sample grows even when the gap between the CDFs
stays at, say, 0.01. Weather never repeats exactly, so p < 0.05 would fire on almost every normal week. The statistic is
an effect size (the maximum CDF gap, 0..1) that does not grow with the sample, so it is what we threshold; the p-value
is reported for completeness only.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats

PSI_BINS = 10
PSI_EPS = 1e-4          # floor for an empty bin's share (log(0) otherwise); 1e-4 << 1/PSI_BINS
KS_MAX_N = 200_000      # KS on at most this many values per side (fixed-seed subsample); stat error ~ 1/sqrt(n) ~ 0.003


def _clean(x) -> np.ndarray:
    x = np.asarray(x, dtype="float64").ravel()
    return x[np.isfinite(x)]


def psi_edges(ref, bins: int = PSI_BINS) -> np.ndarray:
    """Inner bin edges at the reference quantiles 1/bins .. (bins-1)/bins (duplicates removed, so a feature with a
    large point mass, e.g. many zeros, gets fewer bins)."""
    ref = _clean(ref)
    if ref.size == 0:
        return np.array([])
    return np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))


def psi(ref, cur, bins: int = PSI_BINS, eps: float = PSI_EPS, edges: Optional[np.ndarray] = None) -> float:
    """PSI = sum_i (cur_i - ref_i) * ln(cur_i / ref_i) over the bins, shares floored at `eps`. NaN if either side is
    empty. Missing values are ignored (they are what the data-quality monitors look at)."""
    ref, cur = _clean(ref), _clean(cur)
    if ref.size == 0 or cur.size == 0:
        return float("nan")
    e = psi_edges(ref, bins) if edges is None else edges
    k = len(e) + 1
    r = np.bincount(np.searchsorted(e, ref, side="right"), minlength=k) / ref.size
    c = np.bincount(np.searchsorted(e, cur, side="right"), minlength=k) / cur.size
    r, c = np.maximum(r, eps), np.maximum(c, eps)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_status(value: float, moderate: float, significant: float) -> str:
    if not np.isfinite(value) or value < moderate:
        return "ok"
    return "moderate" if value < significant else "significant"


def _subsample(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return x if x.size <= n else rng.choice(x, n, replace=False)


def ks(ref, cur, max_n: int = KS_MAX_N, seed: int = 0) -> tuple[float, float]:
    """(statistic, p-value) of the two-sample KS test; (nan, nan) if a side is empty. Alert on the statistic only
    (see the module docstring). Samples above `max_n` are subsampled with a fixed seed so results are reproducible."""
    ref, cur = _clean(ref), _clean(cur)
    if ref.size == 0 or cur.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    r = stats.ks_2samp(_subsample(ref, max_n, rng), _subsample(cur, max_n, rng), method="asymp")
    return float(r.statistic), float(r.pvalue)


def mean_abs_error(actual, predicted, scale=None) -> float:
    """Mean |predicted - actual|, each row optionally divided by its building's scale (unit-free across buildings)."""
    a, p = np.asarray(actual, dtype="float64"), np.asarray(predicted, dtype="float64")
    e = np.abs(p - a)
    if scale is not None:
        e = e / np.asarray(scale, dtype="float64")
    e = e[np.isfinite(e)]
    return float(e.mean()) if e.size else float("nan")


def error_ratio(window_error: float, reference_error: float) -> float:
    """Window error / reference (2017 H2 test) error; 1.0 = as good as on the test period."""
    if not (np.isfinite(window_error) and np.isfinite(reference_error)) or reference_error <= 0:
        return float("nan")
    return float(window_error / reference_error)


def _longest_true_run(mask: np.ndarray) -> np.ndarray:
    """Longest run of consecutive True along axis 0, per column (T x B bool -> B int)."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim == 1:
        m = m[:, None]
    run = np.zeros(m.shape[1], dtype=np.int64)
    best = np.zeros(m.shape[1], dtype=np.int64)
    for row in m:
        run = np.where(row, run + 1, 0)
        np.maximum(best, run, out=best)
    return best


def longest_runs(values) -> dict[str, np.ndarray]:
    """Longest run in hours, per column of a T x B array of hourly readings:
    * `stuck_value`: the same non-zero value repeated (counted from the first hour of the run, so a value repeated for
      N hours gives N);
    * `zero_run`: consecutive zeros (a stuck-at-zero meter shows here, not under stuck_value);
    * `missing_run`: consecutive missing hours."""
    v = np.asarray(values, dtype="float64")
    if v.ndim == 1:
        v = v[:, None]
    obs = np.isfinite(v)
    same = np.zeros_like(obs)
    same[1:] = obs[1:] & obs[:-1] & (v[1:] == v[:-1]) & (v[1:] != 0)
    # a repeat at t means hours t-1 and t are equal: a run of k repeats covers k+1 hours
    stuck = _longest_true_run(same)
    stuck = np.where(stuck > 0, stuck + 1, 0)
    return {"stuck_value": stuck, "zero_run": _longest_true_run(obs & (v == 0)), "missing_run": _longest_true_run(~obs)}


DEAD_SHARE = 0.9   # fixed rule (not learned): a meter zero or missing in more than 90 % of a window's hours is dead


def dead_hours(values) -> np.ndarray:
    """Hours per column of a T x B array that are zero or missing (the dead-meter count)."""
    v = np.asarray(values, dtype="float64")
    if v.ndim == 1:
        v = v[:, None]
    return (~np.isfinite(v) | (v == 0)).sum(axis=0)


def is_dead(n_dead, hours: int, share: float = DEAD_SHARE) -> np.ndarray:
    """Dead meter: zero or missing in more than `share` of the window's `hours` (> 151.2 of 168 h, i.e. >= 152 h)."""
    return np.asarray(n_dead) > share * hours


def calibrated_threshold(normal_values, margin: float = 0.05, floor: float = 0.0) -> float:
    """Alert threshold just above the largest value seen on normal (no induced drift) windows: max x (1 + margin),
    never below `floor`. NaN values are ignored."""
    v = _clean(normal_values)
    if v.size == 0:
        return float("nan")
    return float(max(v.max() * (1 + margin), floor))
