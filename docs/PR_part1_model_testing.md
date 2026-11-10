## Part 1: model testing and quality gates

Merges `part1-model-testing` into `phase1-integration`. The branch adds model-level tests for M1–M4, quality gates
that compare every model with its baseline on the committed metrics, model cards, and one command that runs all of it
locally and in CI. No model was retrained, no dataset changed and no evaluation report was edited. The only regenerated
report is the test result file `reports/phase1/tests/junit.xml`. All numbers below come from repo files.

### Test counts (without DVC data, as in CI)

| | Passed | Skipped | Failed |
|---|---|---|---|
| Before (`origin/phase1-integration`, `84cfe71`) | 76 | 58 | 0 |
| After (this branch) | **161** | **14** | 0 |

All 14 remaining skips are tests marked `data` that say "needs DVC data … run `dvc pull …`": 7 in
`tests/smoke/test_phase1_smoke.py`, 5 in `tests/models/test_real_artifacts.py`, 2 in `tests/unit/test_model2_inference.py`.
`pytest -m "not data"` → 161 passed, 14 deselected. The same result on Python 3.9.6 (CI's version) and 3.11.15.

### The five Part 1 requirements and how each was met

**1. Fix or remove the always-skipped legacy tests.**
The 50 tests that could only skip were moved to `legacy/tests/` (not collected; `testpaths = ["tests"]`). Nothing was
deleted. `legacy/tests/README.md` explains why each moved and what restoring it would need.
- 35 Model 3 prototype tests (`git mv` of `tests/integration/test_anomaly_pipeline.py` and
  `tests/smoke/test_anomaly_smoke.py`). They import no project code and read `data/processed/anomaly/*`, which is in
  neither Git nor DVC.
- 15 ENB2012 tests split out of `tests/test_data.py` into `legacy/tests/test_data.py`, bodies unchanged. Their DVC
  object is unreachable (`docs/DVC_STATUS.md`). The file's 13 synthetic tests stay.
- The 8 DVC-data skips were kept and marked `data`. `inference_api.py` is still live (mounted at `/model2-legacy`),
  so its test stays in `tests/`.

**2. Model-level tests (deterministic, fixed synthetic sample).**
The synthetic BDG2-shaped fixture moved to `tests/conftest.py`. It is built once per session in about 6–7 s, and the 7
integration tests are unchanged and pass. `tests/models/test_model_level.py` (18 tests) checks, for M1–M4:
- **loads:** the saved artifacts load and *reproduce* the stored outputs exactly;
- **shape & range:** of every output;
- **beats its baseline:** see the table below.

The M2 leakage check refits on the rebuilt training sample, matches the saved model, and shows that every training
target is in 2016 and every early-stopping target is before 2017-07-01. Two full runs gave identical values.
`tests/models/test_real_artifacts.py` (5 tests, `data`) runs the same checks on the real artifacts.

| Model | Metric on the synthetic sample | Baseline | Result |
|---|---|---|---|
| M1 | electricity Spearman 2016 vs 2017 0.995 | > 0.8 | pass |
| M2 h1 / h24 | test MAE 1.22 / 1.23 | persistence 3.44 / 5.39 | pass |
| M3 | injected-anomaly hour F1 0.375 | time-of-week 0.364 | pass (narrow margin) |
| M4 | electricity median test CV(RMSE) 0.0219 | 1P 0.0468 | pass |

**3. Quality gates on the real Phase 1 results.**
`configs/quality_gates.yaml` holds 14 gates, read by the new module `src/green_building/quality_gates.py` (no existing
`src/` code changed). Each gate reads only committed metric files, so it runs in CI, and checks two things:
- the model must beat its baseline or a fixed bar;
- the model must not be more than **5% worse** than its `reference`, the committed value at `a15aaf9`.

`tests/gates/test_quality_gates.py` has 19 tests. `tests/gates/test_gates_catch_regressions.py` has 34 tests that prove
each gate fails on a worsened *copy* of the metrics (the real files are hashed before and after).

**4. Model cards.**
`docs/model_cards/` has M1_efficiency, M2_prediction, M3_anomaly, M4_performance, recommendations and
M1_legacy_cbecs, plus an index. All cards use the same 9 sections, and every number names its source file. Known
limitations come from `docs/MODEL_LIMITATIONS.md` (unchanged) and `docs/DATA_CARD.md`.
`tests/test_model_cards.py` (14 tests) checks the sections and that every gate id named in a card exists and is
complete.

**5. The single command.**
`python scripts/run_quality_checks.py` (Mac/Linux also `make check`) does the following:
- sets `WANDB_MODE=disabled` and runs the full suite;
- prints the gate table, then `ALL CHECKS PASSED` or `FAILED: <what>`;
- exits non-zero on any failure.

Options: `--metrics-root` (same as `GBA_METRICS_ROOT`) and `--junitxml` (sanitized). Explained in `docs/TESTING.md`.
Demonstrated:
- normal run → `ALL CHECKS PASSED`, exit 0;
- `--metrics-root` on a copy with M2 h1 MAE set to 7.5 → `FAILED: … m2_h1_test_mae_vs_persistence`, exit 1, real files
  unchanged.

### Quality gates (committed metrics)

| Gate | Model value | Baseline / threshold | Result |
|---|---|---|---|
| `m2_h1_test_mae_vs_persistence` | 5.77 | < 7.08 | PASS |
| `m2_h24_test_mae_vs_persistence` | 11.9 | < 15.1 | PASS |
| `m3_injection_f1_vs_time_of_week` | 0.294 | > 0.185 | PASS |
| `m3_injection_f1_vs_zscore_raw` | 0.294 | > 0.162 | PASS |
| `m4_electricity_median_test_cvrmse_vs_1p` | 0.186 | < 0.233 | PASS |
| `m4_chilledwater_median_test_cvrmse_vs_1p` | 0.318 | < 0.67 | PASS |
| `m4_steam_median_test_cvrmse_vs_1p` | 0.356 | < 0.723 | PASS |
| `m4_hotwater_median_test_cvrmse_vs_1p` | 0.729 | < 1.03 | PASS |
| `m4_gas_median_test_cvrmse_vs_1p` | 0.84 | < 1.1 | PASS |
| `m1_electricity_stability_spearman` | 0.958 | ≥ 0.90 | PASS |
| `m1_electricity_band_agreement_2017` | 0.887 | ≥ 0.85 | PASS |
| `m1_energystar_peer_vs_global` | 0.514 | > 0.344 | PASS |
| `legacy_m1_final_vs_logreg` | 0.793 | > 0.78 | PASS |
| `legacy_m1_logreg_vs_majority` | 0.78 | > 0.389 | PASS |

Sources: `reports/phase1/{prediction,anomaly,performance,efficiency}/metrics.json`,
`reports/model1/models/{final,baseline}_metrics.json`.

### Known exceptions (documented, not gated)

| Exception | Value | Baseline | Why |
|---|---|---|---|
| `m4_water_median_test_cvrmse_vs_1p` | 0.658 | 1P 0.652 | Water barely depends on temperature |
| `m4_irrigation_median_test_cvrmse_vs_1p` | 1.46 | 1P 1.46 (equal) | Same; 27 of 35 cards select 1P itself |
| `m1_rating_letter_peer_vs_global` | −0.501 | global −0.535 | On UK/IE letter ratings the peer percentile is no better than a global ranking |

A test fails if reality changes in either direction: an exception starts beating its baseline, or a gated meter or
check stops beating it.

### CI change

`.github/workflows/ci.yml`, two lines changed and nothing else:
- `part1-model-testing` was added to the push branches;
- the test step now runs `python scripts/run_quality_checks.py` instead of `python -m pytest -rs`.

CI has not run on this branch yet. It will on the first push.

### Note for `/present`

`reports/phase1/tests/junit.xml` was regenerated with the full suite, sanitized (no `hostname`, no absolute paths).
`/present` will now show **161 passed / 14 skipped**, because this run had no DVC data. The previous file showed 85
passed / 50 skipped from a Windows run with data; those 50 skips are the tests now in `legacy/tests/`.
`/api/phase1/summary` reads the new file (checked: 175 tests, and the leakage and missing-value tests it looks for are
present).

`pyproject.toml` now sets `junit_family = "xunit1"`, because the model-level tests record values with
`record_property`, which the default xunit2 does not support. The summary API reads the xunit1 file.

### Also on this branch

- The four legacy CBECS Model 1 DVC objects were pushed to DagsHub by their owner (Saakshi) on 2026-11-10
  (`dvc status -c` in sync). `docs/DVC_STATUS.md` now lists only the two ENB2012 objects (Rvk1110) as pending, and
  the legacy model card was updated.
- `CLAUDE.md` Environment and Change log updated for every step. `.gitignore` adds `*.egg-info/`.

### Files

New:
- `Makefile`, `scripts/run_quality_checks.py`, `src/green_building/quality_gates.py`, `configs/quality_gates.yaml`
- `docs/TESTING.md`, `docs/PR_part1_model_testing.md` (this text), `docs/model_cards/` (6 cards + `README.md`)
- `tests/conftest.py`, `tests/models/{__init__,test_model_level,test_real_artifacts}.py`,
  `tests/gates/{__init__,test_quality_gates,test_gates_catch_regressions}.py`, `tests/test_model_cards.py`
- `legacy/tests/README.md`, `legacy/tests/test_data.py`

Moved (`git mv`):
- `tests/integration/test_anomaly_pipeline.py` → `legacy/tests/integration/`
- `tests/smoke/test_anomaly_smoke.py` → `legacy/tests/smoke/`

Changed:
- `.github/workflows/ci.yml`, `.gitignore`, `pyproject.toml`, `README.md`, `CLAUDE.md`
- `docs/DVC_STATUS.md`, `docs/PR_phase1_into_main.md`
- `reports/phase1/tests/junit.xml`
- `tests/integration/test_phase1_pipeline.py`, `tests/smoke/test_phase1_smoke.py`, `tests/test_data.py`,
  `tests/unit/test_model2_inference.py`

Unchanged on purpose: all existing `src/` code, every metrics/report file except `junit.xml`,
`docs/MODEL_LIMITATIONS.md`, all datasets and models.

### Before merging

- [ ] CI green on this branch
- [ ] Team review of the gate thresholds (`m1_*` bars 0.90 / 0.85, 5% tolerance) and the three known exceptions

🤖 Generated with [Claude Code](https://claude.com/claude-code)
