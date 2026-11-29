"""PSI / KS / error ratio / data-quality runs on synthetic data with a known shift (monitoring/drift.py)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from src.green_building.monitoring import drift

N = 100_000


@pytest.fixture(scope="module")
def ref():
    return np.random.default_rng(1).normal(0, 1, N)


def _cur(shift: float, seed: int = 2, n: int = N) -> np.ndarray:
    return np.random.default_rng(seed).normal(shift, 1, n)


def test_psi_same_distribution_is_near_zero(ref):
    assert drift.psi(ref, _cur(0.0)) < 0.01


@pytest.mark.parametrize("shift,lo,hi", [(0.25, 0.04, 0.10), (0.5, 0.15, 0.35), (1.0, 0.7, 1.4)])
def test_psi_matches_known_shift(ref, shift, lo, hi):
    # For N(0,1) vs N(d,1) PSI ~ d^2 (symmetric KL = d^2), reduced a little by the 10-bin discretisation
    assert lo < drift.psi(ref, _cur(shift)) < hi


def test_psi_bands_on_known_shifts(ref):
    status = [drift.psi_status(drift.psi(ref, _cur(d)), 0.1, 0.25) for d in (0.0, 0.4, 1.0)]
    assert status == ["ok", "moderate", "significant"]


def test_psi_grows_with_shift(ref):
    v = [drift.psi(ref, _cur(d)) for d in (0, 0.2, 0.4, 0.8, 1.6)]
    assert all(a < b for a, b in zip(v, v[1:]))


def test_psi_empty_bin_is_finite(ref):
    cur = np.full(1000, 10.0)   # everything in the top bin, nine bins empty
    v = drift.psi(ref, cur)
    assert np.isfinite(v) and v > 1


def test_psi_point_mass_and_missing():
    ref = np.r_[np.zeros(8000), np.random.default_rng(0).uniform(0, 1, 2000), [np.nan] * 50]
    assert len(drift.psi_edges(ref)) < 9            # duplicate quantile edges merged
    assert drift.psi(ref, ref) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(drift.psi([], ref)) and np.isnan(drift.psi(ref, [np.nan]))


@pytest.mark.parametrize("shift", [0.1, 0.5, 1.0])
def test_ks_statistic_matches_theory(ref, shift):
    # sup |Phi(x) - Phi(x - d)| = 2 Phi(d/2) - 1
    expected = 2 * stats.norm.cdf(shift / 2) - 1
    stat, p = drift.ks(ref, _cur(shift))
    assert stat == pytest.approx(expected, abs=0.01)
    assert p < 1e-6


def test_ks_same_distribution(ref):
    stat, p = drift.ks(ref, _cur(0.0))
    assert stat < 0.01 and p > 0.001


def test_ks_p_value_flags_negligible_shift_with_large_samples():
    """Why we alert on the statistic: with 200k values per side a 0.02-sd shift is 'significant' (p < 0.05) although
    the CDFs differ by < 0.01."""
    a = np.random.default_rng(3).normal(0, 1, 200_000)
    b = np.random.default_rng(4).normal(0.02, 1, 200_000)
    stat, p = drift.ks(a, b)
    assert p < 0.05 and stat < 0.015


def test_ks_subsample_is_reproducible(ref):
    big = np.random.default_rng(5).normal(0.3, 1, 3 * drift.KS_MAX_N)
    assert drift.ks(ref, big, seed=7) == drift.ks(ref, big, seed=7)


def test_error_ratio():
    assert drift.error_ratio(1.5, 1.0) == 1.5
    assert np.isnan(drift.error_ratio(1.0, 0.0)) and np.isnan(drift.error_ratio(np.nan, 1.0))
    assert drift.mean_abs_error([1, 2, 3], [2, 2, 5], scale=[1, 1, 2]) == pytest.approx((1 + 0 + 1) / 3)


def test_longest_runs():
    nan = np.nan
    col_a = [1, 2, 5, 5, 5, 5, 3, 0, 0, 0, nan, nan, 4]   # stuck 4 h at 5, zeros 3 h, missing 2 h
    col_b = [0, 0, 0, 0, 0, 1, 1, nan, 2, 3, 4, 5, 6]     # zeros 5 h (not 'stuck'), stuck 2 h at 1, missing 1 h
    r = drift.longest_runs(np.array([col_a, col_b], dtype=float).T)
    assert r["stuck_value"].tolist() == [4, 2]
    assert r["zero_run"].tolist() == [3, 5]
    assert r["missing_run"].tolist() == [2, 1]


def test_longest_runs_stuck_across_missing_is_not_one_run():
    r = drift.longest_runs(np.array([[7, 7, np.nan, 7, 7]], dtype=float).T)
    assert r["stuck_value"].tolist() == [2] and r["missing_run"].tolist() == [1]


def test_calibrated_threshold():
    assert drift.calibrated_threshold([0.1, 0.3, np.nan, 0.2], margin=0.05) == pytest.approx(0.315)
    assert drift.calibrated_threshold([0.01], margin=0.0, floor=0.05) == 0.05
    assert np.isnan(drift.calibrated_threshold([np.nan]))
