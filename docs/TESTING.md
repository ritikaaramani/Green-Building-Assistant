# Testing & quality gates

## The one command

```bash
python scripts/run_quality_checks.py
```

It works the same on macOS, Linux and Windows (Python 3.9–3.12). On Mac/Linux, `make check` runs the same thing. CI
(`.github/workflows/ci.yml`) runs exactly this command on every push and pull request.

What it does:

1. Turns W&B off (`WANDB_MODE=disabled`), so nothing is logged and no login is needed.
2. Runs the **whole** pytest suite (all the groups below).
3. Prints the **quality-gate table**: each gate, the model's value, its baseline, and PASS or FAIL.
4. Prints one verdict line, `ALL CHECKS PASSED` or `FAILED: <what failed>`.
5. Exits with code **0** only if everything passed, and non-zero otherwise (pytest's own exit code).

Options:

| Option | What it does |
|---|---|
| `--metrics-root FOLDER` | Check the gates against another folder laid out like `reports/` (for example a candidate set of metrics). Same as setting `GBA_METRICS_ROOT`. The real report files are never written. |
| `--junitxml PATH` | Also write a JUnit XML report, with `hostname` and absolute paths removed. To refresh the one `/present` reads: `--junitxml reports/phase1/tests/junit.xml`. |
| `-- <pytest args>` | Extra arguments for pytest, e.g. `-- -k gates` to run only the gate tests. |

Setup on a new machine: see `CLAUDE.md` → Environment (`uv venv --python 3.11 .venv`, `uv pip install ".[dev]"`).

## What each test group checks

| Group | Checks | Needs DVC data? |
|---|---|---|
| `tests/unit/` | Building blocks: no leakage in lags/rolling windows, splits, efficiency maths, change-point fit, anomaly episodes, recommender, cleaning, the `/api/v1` schemas and routes, the model loader, `scripts/promote.py`, the tracking-log sanitizer. | Only `test_model2_inference.py` (2 tests, `data`) |
| `tests/test_data.py` | ENB2012 loader and validator on small synthetic frames. | No |
| `tests/integration/test_phase1_pipeline.py` | Runs the whole Phase 1 pipeline (ingest → M1–M4 → recommendations → API) on a tiny synthetic BDG2-shaped fixture (`tests/conftest.py`, 12 buildings, built once per run). | No |
| `tests/models/test_model_level.py` | For each of M1–M4 on that fixture: the saved model **loads and reproduces** its stored outputs; outputs have the right **shape and range**; the model **beats its baseline**. Also proves M2 never fits on test hours. | No |
| `tests/models/test_real_artifacts.py` | The same shape/range checks on the **real** trained models and outputs, plus agreement with the committed metrics. | Yes (`data`) |
| `tests/smoke/test_phase1_smoke.py` | The real models load, the API and `/present` respond, and the demo reproduces stored outputs. | Yes (`data`) |
| `tests/smoke/test_v1_inference.py` | `/api/v1` predictions and anomaly scores equal the stored pipeline outputs; uses the DVC data when present, otherwise the committed fixture `tests/fixtures/v1_parity/`. | No (fixture) |
| `tests/gates/test_quality_gates.py` | One test per **quality gate** on the committed metrics, the known exceptions, and the config itself. | No |
| `tests/gates/test_gates_catch_regressions.py` | Proves each gate **fails** when a metric gets worse, using copies of the metrics files in a temp folder. | No |
| `tests/test_model_cards.py` | Every model card exists, has all sections, and names only real gate ids. | No |

### How many tests, and where the number comes from

Counts go stale as tests are added, so this file does not list them per group. The authoritative numbers are:

- **`reports/phase1/tests/junit.xml`**: the last committed run of the one command with `--junitxml` (the `<testsuite>`
  attributes `tests`, `skipped`, `failures`). `/present` reads this file. Refresh it with
  `python scripts/run_quality_checks.py --junitxml reports/phase1/tests/junit.xml` and commit it with the change that
  added or removed tests; the sanitizer strips the hostname and absolute paths.
- **The CI log** of the latest run (`gh run view <id> --log`, last `… passed, … skipped …` line): the same suite without
  DVC data, so the `data` tests are skipped there.
- **Right now on your machine:** `pytest --collect-only -q | tail -1` (collected) or the final pytest line of the one command.

Last measured (2026-11-11, branch `phase2-inference`):

| Where | Result |
|---|---|
| Windows, Python 3.9, DVC data pulled (`run_quality_checks.py --junitxml`, the committed `junit.xml`) | 232 passed, 0 skipped, 0 failed, 14/14 gates PASS |
| CI (ubuntu-24.04, Python 3.9, no DVC data) | 218 passed, 14 skipped (all `data`), 0 failed, ALL CHECKS PASSED |

The 14 skips in CI are `tests/models/test_real_artifacts.py` (5), `tests/smoke/test_phase1_smoke.py` (7) and
`tests/unit/test_model2_inference.py` (2). Tests marked `data` skip with the reason "needs DVC data … run `dvc pull …`"
when the files are not pulled. CI never pulls data, so they always skip there. To run them locally: `dvc pull dvc.yaml`
(Phase 1 outputs) and/or `dvc pull data/processed/bdg2.dvc` (legacy Model 2 features). Old tests that could only ever
skip are in `legacy/tests/` (not run; see its README).

## The quality gates

A **gate** is a rule a model's committed result must meet, written in `configs/quality_gates.yaml` and read only from
committed metrics files (no data, no training). Each gate checks two things:

1. **Beats its baseline:** the model must do better than a simple reference method, or meet a fixed bar.
2. **No silent regression:** the value may not get more than **5% worse** than its recorded `reference` (the value at
   commit `a15aaf9`). For errors (MAE, CV(RMSE)) "worse" means higher; for scores (F1, Spearman, agreement,
   macro-F1) it means lower.

Values below are from the committed files on 2026-11-10 (as printed by the command).

| Gate | In simple words | Model | Baseline / bar |
|---|---|---|---|
| `m2_h1_test_mae_vs_persistence` | The 1-hour-ahead forecast is closer to reality than "same as an hour ago". | MAE 5.77 | persistence 7.08 |
| `m2_h24_test_mae_vs_persistence` | The day-ahead forecast is closer than "same as yesterday at this hour". | MAE 11.9 | persistence 15.1 |
| `m3_injection_f1_vs_time_of_week` | Model 3 finds planted anomalies better than a "typical for this hour of the week" rule. | F1 0.294 | 0.185 |
| `m3_injection_f1_vs_zscore_raw` | …and better than flagging unusually high/low raw readings. | F1 0.294 | 0.162 |
| `m4_electricity_median_test_cvrmse_vs_1p` | The weather model fits unseen electricity days better than a flat average (1P). | CV(RMSE) 0.186 | 1P 0.233 |
| `m4_chilledwater_median_test_cvrmse_vs_1p` | Same for chilled water. | 0.318 | 0.67 |
| `m4_steam_median_test_cvrmse_vs_1p` | Same for steam. | 0.356 | 0.723 |
| `m4_hotwater_median_test_cvrmse_vs_1p` | Same for hot water. | 0.729 | 1.03 |
| `m4_gas_median_test_cvrmse_vs_1p` | Same for gas. | 0.84 | 1.1 |
| `m1_electricity_stability_spearman` | Efficiency rankings barely change between 2016 and 2017. | 0.958 | ≥ 0.90 |
| `m1_electricity_band_agreement_2017` | Most buildings keep their efficient/typical/inefficient band in 2017. | 0.887 | ≥ 0.85 |
| `m1_energystar_peer_vs_global` | Comparing with similar buildings agrees better with ENERGY STAR than one global ranking. | 0.514 | 0.344 |
| `legacy_m1_final_vs_logreg` | The legacy CBECS classifier beats its simpler logistic-regression baseline. | macro-F1 0.793 | 0.78 |
| `legacy_m1_logreg_vs_majority` | …and that baseline beats always guessing the most common class. | 0.78 | 0.389 |

Metric files: `reports/phase1/{prediction,anomaly,performance,efficiency}/metrics.json`,
`reports/model1/models/{final,baseline}_metrics.json`. Per-model details: `docs/model_cards/`.

### Known exceptions

These checks do **not** beat their baseline today. They are documented limitations, not gates
(`known_exceptions` in the config; reasons in `docs/MODEL_LIMITATIONS.md`):

| Exception | Value | Baseline | Why |
|---|---|---|---|
| `m4_water_median_test_cvrmse_vs_1p` | 0.658 | 1P 0.652 | Water use barely depends on temperature. |
| `m4_irrigation_median_test_cvrmse_vs_1p` | 1.46 | 1P 1.46 (equal) | Same; 27 of 35 irrigation cards select 1P itself. |
| `m1_rating_letter_peer_vs_global` | −0.501 | global −0.535 | On UK/IE letter ratings the peer percentile is no better than a global ranking. |

A test fails if reality changes in either direction: an exception starts beating its baseline, or a gated meter or
check stops beating it. The list then has to be updated on purpose.

## When something fails

Read the `FAILED:` line and the `FAIL <gate>: …` lines above it. Each message says what failed, e.g.
`M2 h1 test MAE 7.784 must be < persistence 7.077`.

1. **A unit/integration/model-level test failed:** a code change broke behaviour. Fix the code. Don't edit the test
   to make it pass unless the behaviour change is intended and agreed.
2. **A gate failed because the model no longer beats its baseline:** the new model is worse than a simple
   method. Don't merge it. Investigate the change (data, features, parameters) and re-run the pipeline.
3. **A gate failed on "regressed: more than 5% …" only:** the model still beats its baseline but got noticeably
   worse than the recorded reference. Either fix it, or, if the drop is understood and accepted by the team,
   update that gate's `reference` and `reference_commit` in the same pull request and explain why.
4. **"exception mismatch" / a known-exception test failed:** a known exception now beats its baseline (promote it
   to a gate and update `docs/MODEL_LIMITATIONS.md`), or a gated meter stopped beating it (treat as case 2).
5. **"gate config error":** a metrics file or JSON key named in `configs/quality_gates.yaml` is missing. Usually a
   metrics file changed shape; fix the path in the config.

Never make a gate pass by loosening its rule, its baseline or the 5% tolerance, or by editing a report file by hand.
Report files are produced by the pipeline (`dvc repro`) only.

## Promotion to the W&B Registry

The same gates decide whether a model version may take the `production` alias that `/api/v1` serves:

```bash
python scripts/promote.py --model gba-prediction --version v1 [--metrics-root FOLDER] [--dry-run]
```

`check_gates()` evaluates that model's gates (M1 → `gba-efficiency`, M2 → `gba-prediction`, M3 → `gba-anomaly`,
M4 → `gba-performance`) on the committed `reports/` or on `--metrics-root`, and refuses with `refused: …` (exit 2) before
touching W&B if any gate fails. Details in `docs/TRACKING.md`.
