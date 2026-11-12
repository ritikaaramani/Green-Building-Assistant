# Model card — Recommendation engine (BDG2, integrated)

Code: `src/green_building/recommendations/{integrated,ranker,catalog,explain}.py`. Numbers:
`reports/phase1/recommendations/summary.json` (generated 2026-11-09T19:08:28Z) unless another file is named.

## Purpose

Turn the outputs of the four models into a ranked list of actions per building, each with a reason, the model
evidence behind it (which model, which output, which value) and a priority. This is the assistant's user-facing output.

## Data & split

- Inputs (`data/outputs/`): M1 `efficiency/efficiency.parquet`, M2 `prediction/predictions_h24.parquet`,
  M3 `anomaly/episodes.parquet`, M4 `performance/performance.parquet`.
- Window (`integrated.py` docstring): the last 28 days of the test period (2017-12-04..2017-12-31) for demand
  comparisons, and the whole test period (2017-07..12) for anomaly episodes, i.e. an "as of end-2017" view.
- 1,636 buildings considered (`buildings`).

## Method

- For every building, an adapter builds the `building_state` the existing ranker accepts (`ranker.get_conditions`,
  `rank_interventions`), plus an evidence list.
- Conditions include nighttime anomalies, spike events, level shifts, weekend operation, high after-hours use, high
  baseload and weather-sensitive heating/cooling (`conditions`). Each one maps to catalogue actions
  (`catalog.py` → `INTERVENTIONS`).
- **Priority = 0.6 × catalogue priority (assumption-based) + 0.4 × evidence strength (0–1, from the model outputs)**
  (`integrated.py` docstring).

## Baseline

None. No measured outcome (energy saved after an action) exists in BDG2, so there is nothing to score the
recommendations against. Their quality rests on the evidence models (M1–M4) and their gates.

## Results vs baseline

No baseline comparison is possible (see above). Output summary (`summary.json`):

| Item | Value |
|---|---|
| Recommendations | 4,453 for 1,414 of 1,636 buildings (`recommendations`, `buildings_with_recommendations`) |
| By severity | high 1,988 · medium 2,396 · low 69 (`by_severity`) |
| Combining ≥ 2 models | 293 (`recommendations_combining_2plus_models`) |
| Citing each model | M1 1,211 · M3 2,101 · M4 1,350 · M2 + M4 87 (`recommendations_citing_each_model`) |
| Buildings with evidence from 0 / 1 / 2 / 3 / 4 models | 222 / 544 / 585 / 279 / 6 (`buildings_with_evidence_from_n_models`) |
| Most common action | "Inspect building equipment" 977, "Align weekend operating schedules" 758 (`by_action`) |
| `score_basis` | "catalogue impact/urgency/feasibility/cost scores are assumptions, not measured savings" |

## Quality gates that protect it

No gate in `configs/quality_gates.yaml` scores the recommendations directly, because there is no measured outcome.
They are protected indirectly by the gates on their evidence models (see `M1_efficiency.md`, `M2_prediction.md`,
`M3_anomaly.md` and `M4_performance.md`). `tests/integration/test_phase1_pipeline.py` asserts that every
recommendation carries its evidence columns and `score_basis == "assumption"`. `tests/smoke/test_phase1_smoke.py`
asserts the same on the real outputs (`data`).

Known exceptions: none.

## Intended use / not intended for

- **Intended:** a starting list of what to inspect first in each building, with the model evidence shown so that a
  person can check it; the dashboard and `/present` demo.
- **Not intended for:** savings estimates, payback or budget decisions (no savings are estimated); buildings with no
  model evidence (they get no recommendation); actions needing occupancy controls.

## Known limitations

- **Catalogue impact, urgency, feasibility and cost scores are assumptions, not measured savings.** No energy savings
  are estimated (`docs/MODEL_LIMITATIONS.md` → `recommendations`; `summary.json` → `score_basis`).
- Actions that need occupancy controls are excluded because BDG2 does not record occupancy controls
  (`docs/MODEL_LIMITATIONS.md`).
- Buildings with no evidence from any model receive no recommendation: 222 buildings (`docs/MODEL_LIMITATIONS.md`;
  `buildings_with_evidence_from_n_models."0"`).
- It inherits its inputs' limitations: M2 uses observed weather (optimistic), M3 is evaluated only on synthetic
  anomalies, M4 water and irrigation don't beat 1P, and M1's peer percentile doesn't beat a global ranking on letter
  ratings (see the other cards).
- **Units are unconfirmed for every meter except electricity and solar** (`configs/phase1.yaml` → `units`;
  `docs/DATA_CARD.md` § Units), so thermal-meter evidence is compared only within a site.

## Owner & version

- Owners: Saawan (recommendation engine: catalogue and ranker, branch `feature/intervention-recommendation`, first
  commit `28de899`) and Ritika (integration adapter, branch `phase1-integration`; `CLAUDE.md` → Team / branches).
- Code and summary: commit `4cdb11f` (2026-11-10).
- W&B: run `wnfhcp35` (`reports/phase1/tracking.json`); no registry entry.
