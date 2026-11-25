# Model card — M1 Energy efficiency assessment (BDG2, integrated)

Code: `src/green_building/models/efficiency/benchmark.py`. Numbers: `reports/phase1/efficiency/metrics.json`
(generated 2026-11-09T16:33:02Z) unless another file is named. 3 significant figures.

**How it differs from the legacy CBECS Model 1** (`docs/model_cards/M1_legacy_cbecs.md`): this model runs on BDG2
meter data and reports a peer percentile with no labels. The legacy model is a classifier trained on CBECS 2018
survey data with EUI-tertile labels, and it cannot score BDG2 buildings.

## Purpose

Rank each building × meter's 2016 energy intensity against similar buildings. The peer percentile is the share of
peers with a higher intensity, so 100 = least energy-intensive (`benchmark.py` docstring). It also gives a band
(efficient / typical / inefficient), or "uncertain" when the band is not stable under bootstrap.
Inefficient bands feed the recommendation engine.

## Data & split

- Daily totals per building × meter (`data/processed/unified/building_daily.parquet`) and floor area from metadata.
- Eligibility: valid daily totals on ≥ 50% of 2016 days (`configs/phase1.yaml` → `data.min_train_coverage`). A daily
  total needs ≥ 20 of 24 observed hours (`data.daily_min_hours`).
- Split (`configs/phase1.yaml` → `splits`): peers and percentiles from 2016 (train). 2017 (validation + test) is
  re-scored against the same 2016 peers to measure stability.
- Assessed series (`meters.<meter>.assessed`): electricity 1,371, chilledwater 506, steam 328, gas 160, hotwater 157,
  water 133, irrigation 32.

## Method

- Peer groups: electricity by primary space usage (fallback: all buildings). Other meters by site × usage (fallback:
  site), because their units are unconfirmed. A group needs ≥ 10 buildings (`efficiency.min_peer_group`).
- Percentile of the building's 2016 intensity within its peer group. Bands are cut at 33.333 / 66.667
  (`efficiency.bands`): inefficient < 33.3 ≤ typical < 66.7 ≤ efficient.
- Confidence = share of 200 month-stratified bootstrap resamples of the building's own days that give the same band
  (`efficiency.bootstrap`). Below 0.7 the band becomes "uncertain" (`benchmark.py`).
- Saved artifact: `artifacts/models/phase1/efficiency/peer_distributions.parquet` (peer group sizes, medians, cut points).

## Baseline

- Stability: a fixed bar. 2016-vs-2017 Spearman rank correlation ≥ 0.90 and band agreement ≥ 0.85 for electricity
  (`configs/quality_gates.yaml`).
- External validity: a **global ranking** (the same intensity ranked against all buildings, no peer groups;
  `global_percentile_baseline`), compared on the only external labels BDG2 has.

## Results vs baseline

Stability, 2016 vs 2017 (`meters.<meter>`):

| Meter | Assessed | Spearman 2016 vs 2017 | Band agreement 2017 | Band agreement, high confidence |
|---|---|---|---|---|
| electricity | 1,371 | **0.958** | **0.887** | 0.903 |
| chilledwater | 506 | 0.874 | 0.825 | 0.872 |
| steam | 328 | 0.9 | 0.795 | 0.849 |
| gas | 160 | 0.783 | 0.669 | 0.722 |
| hotwater | 157 | 0.845 | 0.787 | 0.822 |
| water | 133 | 0.942 | 0.842 | 0.911 |
| irrigation | 32 | 0.87 | 0.897 | 0.923 |

Electricity bands: efficient 445, typical 447, inefficient 446, uncertain 33 (`meters.electricity.bands`).

External labels, electricity (`external_validity_electricity`; used only as checks, never for fitting):

| Label | n | Expected sign | Peer percentile Spearman | Global ranking Spearman | Peer beats global? |
|---|---|---|---|---|---|
| ENERGY STAR score (Hog) | 48 | positive | **0.514** | 0.344 | yes |
| A–G rating (UK/IE) | 178 | negative | −0.501 | −0.535 | no |

On the fixed synthetic sample in `tests/models/test_model_level.py`, the electricity Spearman is 0.995 (> 0.8;
`CLAUDE.md` change log, Part 1 Phase 2).

## Quality gates that protect it

From `configs/quality_gates.yaml` (references at commit `a15aaf9`, 5% tolerance):
- `m1_electricity_stability_spearman`: 0.958 ≥ 0.90 (regression limit 0.910).
- `m1_electricity_band_agreement_2017`: 0.887 ≥ 0.85 (regression limit 0.842).
- `m1_energystar_peer_vs_global`: 0.514 > global ranking 0.344 (regression limit 0.488).

Known exception:
- `m1_rating_letter_peer_vs_global`: peer −0.501 vs global −0.535 (expected negative), so the peer percentile does
  **not** beat the global ranking. The gate test fails if this changes.

## Intended use / not intended for

- **Intended:** comparing a building's intensity with similar BDG2 buildings; prioritising buildings for review;
  evidence for recommendations (bands with their confidence).
- **Not intended for:** certification or official ratings (it is not ENERGY STAR or an EPC); comparing non-electric
  meters across sites; buildings outside BDG2 without rebuilding the peer groups; reading "uncertain" as "typical".

## Known limitations

- BDG2 has no efficiency label, so M1 reports peer percentiles, not classes. ENERGY STAR scores and letter ratings
  cover only a few sites and are used only as checks (`docs/MODEL_LIMITATIONS.md` → `efficiency`).
- **The peer percentile doesn't beat a global ranking on letter ratings** (−0.501 vs −0.535 above;
  `docs/MODEL_LIMITATIONS.md`).
- **Units are unconfirmed for every meter except electricity and solar** (`configs/phase1.yaml` → `units`).
  Those meters are compared only within a site, which limits their peer groups (`docs/MODEL_LIMITATIONS.md`).
  `docs/DATA_CARD.md` § Units verified chilled water and hot water as kWh at the Kaggle sites only. Steam is volume
  at five sites.
- The `rating` field is defined by BDG2 only as "Other building energy ratings". An A–G scale is consistent with
  Display Energy Certificates but unconfirmed (`docs/DATA_CARD.md` → External labels).
- Coverage thresholds decide who is assessed. Sensitivity across 40–70% coverage and 20–24 h: electricity 1,363–1,372
  assessed, band agreement 0.886–0.890 (`reports/phase1/sensitivity/coverage_m1.json`, summarised in `CLAUDE.md`).
- BDG2's cleaned electricity turned every zero into NaN (`docs/DATA_CARD.md`).
- **Meters dead all of 2016 that report zeros are ranked as the most efficient.** 66 building-meters (chilledwater
  15, water 16, irrigation 13, hotwater 10, gas 7, steam 5; none on electricity, whose zeros BDG2 removed) send
  zeros through all of 2016 (`scripts/dead_meters_in_models.py`, `reports/phase3/dead_meters_in_models.{json,csv}`; set = building-meters dead (≥ 152 of 168 h zero or missing) in every 2016 week that report zeros, not gaps). Zeros count as valid daily totals, so **all 66 are assessed**: 61 have an
  intensity of exactly 0, and the bands are 63 `efficient`, 2 `uncertain`, 1 `typical`. The `check_data` band only
  catches intensities above 5× the peer median, not near zero. They sit in 26 peer groups with 490 other
  building-meters, whose percentiles count them as peers with lower use. Not changed (report only); excluding dead
  meters before ranking is the fix to decide on.

## Owner & version

- Owner: Ritika (integrated pipeline, branch `phase1-integration`; `CLAUDE.md` → Team / branches).
- Code and metrics: commit `4cdb11f` (2026-11-10). Gate references: commit `a15aaf9`.
- W&B: run `krintimk`, registry `wandb-registry-model/gba-efficiency:production`, artifact `efficiency-model:v0`
  (`reports/phase1/tracking.json`).
