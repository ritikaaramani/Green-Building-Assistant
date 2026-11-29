# Incidents

Post-incident reports, newest first. Blameless: they describe what the system allowed, not who did what.

## 2026-11-27: a unit test moved `gba-prediction:production` from v0 to v2 in the real W&B Registry

**Summary.** A unit test ran a real (not dry-run) promotion while a W&B login was available on the machine. The test
was meant to be refused, but it went through. For about 27 minutes the `production` alias of `gba-prediction` pointed at
v2. v2 is a demo model trained on synthetic drift; the owner had decided that production must stay on v0. The alias was
put back on v0 and three guards were added, so a test can no longer reach the real Registry.

### Timeline (UTC, 2026-11-27)

| Time | What happened |
|---|---|
| 09:55 | Real W&B run from `docs/MODEL_VERSIONING.md` §9: gba-prediction v1 and v2 logged to the Registry. |
| 09:56–09:58 | v2 demo-promoted (`--force-demo`), then rolled back. `production` back on v0, confirmed by a fresh API process (490.6877 kWh, version v0). |
| ~10:19 | The updated version history (v1 and v2 now carry W&B versions) pushed as PR #18. CI fails: three test files assumed v1/v2 had no W&B version yet. |
| 10:21–10:22:50 | The unit tests run locally to reproduce the CI failure. `test_retrain_gates.py::test_real_promotion_without_a_wandb_version_is_refused` runs a real promotion of v2. With the updated history v2 has a W&B version, so it is not refused, and it **moves `production` v0 → v2 in the real Registry**. The test reports a failure (it expected a refusal), which was read as the same failure CI showed. |
| 10:25 | Test fix (the three files start from a saved copy of the pre-run history) passes locally; pushed. |
| 10:28 | PR #18 merged. Its description says "production v0", which was no longer true. |
| 10:34–10:36 | gba-efficiency v1 logged and promoted (another collection; not affected). |
| 10:48:46 | Reading the final Registry state for the report shows `gba-prediction` v2 with `production`. |
| 10:50:02 | `production` moved back to v0 (`promote.move_alias("gba-prediction", "v0", "production")`). The Registry shows v0 `production`, v2 `latest`. |
| ~10:52 | A fresh API process (`GBA_MODEL_SOURCE` unset) serves v0 from the Registry: Bear_assembly_Angel t+1 h 490.6877 kWh, logged version v0. |
| 11:44 | PR #20 (prevention, below) merged after CI passed; CI on `phase3-monitoring` green. |

### Impact

* `gba-prediction:production` pointed at v2 from 10:22:50 at the latest until 10:50:02, about 27 minutes.
* Any process that resolved the alias in that window got v2. That includes an API instance started then, or one that
  loaded the model for the first time (`serving/registry.py` resolves the alias once per process and caches it). An
  instance that resolved it earlier kept serving v0 until restart. v2's predictions differ from v0's
  (Bear_assembly_Angel t+1 h: 494.0355 vs 490.6877 kWh).
* Known processes: none of the processes run in this session loaded `gba-prediction` in the window; the test suites ran
  with `WANDB_MODE=disabled` and served local files.
* Vercel: unknown. The Vercel runtime logs for 10:22–10:50 were checked afterwards, but on our plan Vercel keeps only the
  last hour, so that window was no longer available. Whether the deployed site served v2 cannot be established.
* Render: not affected. `render.yaml` sets `GBA_MODEL_SOURCE=local` (and `WANDB_MODE=disabled`); either one makes
  `serving/registry.py` `wandb_allowed()` return False, so Render serves the model files pulled from DVC and never reads
  the W&B `production` alias. The repo does not show whether a Render service is actually deployed (no service URL or
  deploy record); deployed or not, the promotion could not reach it, assuming the dashboard does not override these
  Blueprint values.
* The committed version history (`reports/phase3/model_versions.json`) was never wrong: the test wrote only a
  temporary copy. Only the Registry, and PR #18's description, were out of step with it.
* No data, model files or metrics were changed.

### Root cause

1. **The test called the real W&B code.** `test_real_promotion_without_a_wandb_version_is_refused` runs
   `scripts/promote.py` without `--dry-run` and does not replace `move_alias` (the function that moves the alias) with a
   stub. It relied on the promotion being refused first, because v2 had no W&B version. Once the real run gave v2 a W&B
   version, that assumption broke and the code went on to `move_alias`.
2. **`WANDB_MODE=disabled` does not block the W&B API client.** The test runner sets `WANDB_MODE=disabled`, which stops
   W&B *runs* from logging. `wandb.Api()`, which reads and changes the Registry, ignores it and uses whatever login the
   machine has (`~/_netrc` here). So "W&B is disabled in tests" was true for runs but not for the Registry.
3. **CI could not show it.** CI has no W&B credentials, so the same test fails safely there. It was only dangerous on a
   machine with a login.

Contributing: the failing test was taken to be the expected CI failure, and its output was not read for what it had
done. The final Registry check happened only at the end of the work.

### Detection

Found by the planned end-of-task check: reading the Registry state for `gba-efficiency` and `gba-prediction`
(read-only) before reporting. No alert or monitor caught it.

### Fix

* `production` moved back to v0 with the same `move_alias` function the promote and rollback scripts use. The committed
  history already said v0, so no history change was needed.
* Checked afterwards: Registry v0 `production`, v1 no alias, v2 `latest`; a fresh API process serves v0 from the Registry.

### Prevention

| Guard | Where | What it stops |
|---|---|---|
| A real alias move is refused when `WANDB_MODE` is `disabled` or `offline` | `scripts/promote.py` `move_alias` (PR #20) | Any code path, in a test or not, moving an alias while W&B is meant to be off |
| Test isolation: every test runs with `wandb.Api` replaced by a function that raises | `tests/conftest.py` autouse fixture `_no_real_wandb_api` (PR #20) | Any test reaching the real Registry, even with a login on the machine; tests that need the API must stub it |
| Both guards are tested | `tests/unit/test_promote_wandb_guard.py` (PR #20) | The guards being removed unnoticed |
| Serving refuses any alias other than `production` unless `GBA_ALLOW_NON_PRODUCTION_ALIAS=1` | `serving/registry.py` `alias()` (PR #19) | Serving an unpromoted version on purpose or by mistake, e.g. W&B's automatic `latest`, which sits on v2 |

Practice: our Vercel plan keeps runtime logs for about one hour, so after any incident that may affect the deployed
site, check Vercel's logs immediately, before the window expires. After any work that touches the Registry, read its state before merging, not only at the end; and read a
failing test's output for side effects before treating it as an expected failure.
