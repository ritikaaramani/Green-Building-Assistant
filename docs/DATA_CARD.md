# Data card — Building Data Genome Project 2 (BDG2)

## Approval

| Field | Value |
|---|---|
| Approval date | **TODO (project owner)** |
| Approved by | **TODO (project owner)** |
| License confirmed for this use | CC BY-SA 4.0 (project owner, 2026-11-27); see License below |

## Source and citation

- **Dataset:** Building Data Genome Project 2 (BDG2): 3,053 energy meters from 1,636 non-residential buildings,
  hourly, 2016-01-01 to 2017-12-31. A subset was used in the ASHRAE Great Energy Predictor III (GEPIII)
  Kaggle competition.
- **Repository:** <https://github.com/buds-lab/building-data-genome-project-2>
- **Citation:** Miller, C., Kathirgamanathan, A., Picchetti, B. et al. *The Building Data Genome Project 2,
  energy meter data from the ASHRAE Great Energy Predictor III competition.* Sci Data 7, 368 (2020).
  <https://doi.org/10.1038/s41597-020-00712-x>

## License

The `LICENSE` file in the downloaded repository is headed **"Attribution-ShareAlike 4.0"**, i.e. Creative
Commons BY-SA 4.0. That means attribution is required and derived data must be shared under the same license.
Confirmed by the project owner on 2026-11-27: the license is CC BY-SA 4.0.

Derived data published on DagsHub (tables, model outputs and models in the DVC remote) is shared under CC BY-SA 4.0,
with attribution to Miller et al. 2020 (citation above).


## Public DagsHub repository

DagsHub public: BDG2 is CC BY-SA 4.0 (the `LICENSE` file of the BDG2 download, see License above), no personal
data. The DagsHub repo (its mirror of this Git repository and the DVC remote) is public while GitHub is private. The
data are building-level meter readings, weather and building metadata with pseudonymous building names (e.g.
`Bear_assembly_Angel`), plus models and outputs derived from them; no occupant or personal records. Checked
2026-11-27 over all 204 commits of every pushed branch and tag: no access tokens or keys (the DagsHub token and the
W&B key do not occur in any revision), no credential files (`.env`, `config.local`, netrc, key files) ever
committed. One personal path remains in Git history only: old versions of `reports/phase1/tracking_log.txt` (before
the 2026-11-11 fix) contain W&B's login line with the local Windows user folder (no credential); the tips of
`part1-model-testing` and the tag `backup/phase1-integration-before-split` still carry that version. Removing it
from history needs a history rewrite of shared refs on GitHub and DagsHub (owner decision; not done).

## Acquisition

| Item | Value |
|---|---|
| How | `git clone` of the BDG2 repository at commit `9b97ccbe90096aff42ed4fd6493bf7ae692d7118` (dated 2023-10-14). Its 19 data files (metadata, weather, raw/cleaned/Kaggle meters) are versioned by DVC as `data/raw/bdg2/` (`data/raw/bdg2.dvc`); all 19 are md5-identical to the clone (checked 2026-11-10). The clone itself is no longer recorded in Git (the gitlink had no `.gitmodules` and broke CI checkout cleanup) |
| Working copy | `data/raw/bdg2/` (19 files, 1,644,009,795 bytes), tracked by `data/raw/bdg2.dvc` |
| When | added to DVC by Saawanvk on 2026-10-14 (commit `0ae5f37`); local files dated 2026-10-15 |
| Versioning | DVC, remote DagsHub `ritikaaramani/Green-Building-Assistant`, md5 `a051a0c85f4edc2489f44b3d713e9927.dir` |

### Raw files used

| Folder | Files | Used for |
|---|---|---|
| `meters/raw/` | `{electricity,chilledwater,steam,hotwater,gas,water,irrigation,solar}.csv` | `raw_value`, and identifying readings BDG2 cleaning removed |
| `meters/cleaned/` | `<meter>_cleaned.csv` (same 8 meters) | `value`: the reading used by all models |
| `metadata/` | `metadata.csv` (1,636 × 32) | building attributes, floor area, usage, external labels |
| `weather/` | `weather.csv` (331,166 rows, 19 sites) | site weather |
| `meters/kaggle/` | `kaggle.csv` | not used |

Meter CSVs are wide (`timestamp` + one column per building) with site-local timestamps across 6 time zones.

## Unified tables (measured, `reports/phase1/data/*.json`)

Built by `src/green_building/data/unified.py` (DVC stages `ingest`, `panel`, `daily`). All 16 contracts in
`reports/phase1/data/validation.json` pass, including a row-by-row match with `data/processed/bdg2_integrated.parquet`.

| Meter | Buildings | Rows (building × hour) | Observed | Missing in raw | Removed by BDG2 cleaning | Unit |
|---|---|---|---|---|---|---|
| electricity | 1,578 | 27,684,432 | 25,212,579 | 1,312,095 | 1,159,758 | kWh |
| chilledwater | 555 | 9,736,920 | 8,980,764 | 676,512 | 79,644 | unconfirmed |
| steam | 370 | 6,491,280 | 5,700,506 | 730,865 | 59,909 | unconfirmed |
| hotwater | 185 | 3,245,640 | 3,004,661 | 201,260 | 39,719 | unconfirmed |
| gas | 177 | 3,105,288 | 2,957,164 | 103,630 | 44,494 | unconfirmed |
| water | 146 | 2,561,424 | 2,383,705 | 148,128 | 29,591 | unconfirmed |
| irrigation | 37 | 649,128 | 571,938 | 69,435 | 7,755 | unconfirmed |
| solar | 5 | 87,720 | 68,665 | 17,656 | 1,399 | kWh |

Totals: 1,636 buildings, 19 sites, 3,053 installed meter series, 53,561,832 meter-hour rows (17,544 hours each).
`panel_hourly`: 28,701,984 building-hours. `building_daily`: 1,195,916 rows (1,636 buildings × 731 days).
`weather_hourly`: 333,336 site-hours on a complete grid (331,166 in the source).

## Units (checked 2026-11-10)

The [BDG2 wiki](https://github.com/buds-lab/building-data-genome-project-2/wiki/Meters-data-features) states:
"All energy meters are in **kWh** and all volume meters in **litres**." It adds that the Kaggle (GEPIII) data in
`meters/kaggle/` "was not completely converted to kWh". Its table lists per-site Kaggle units and conversion factors:
kBTU (× 0.293071), tons (× 3.51685), mmBTU (× 293.071), MJ (× 0.277778), and steam in lbs ("1 litre = lbs 0.305").

We use `meters/raw/` and `meters/cleaned/`, not `meters/kaggle/`. To test the wiki's claim,
`src/green_building/analysis/units_check_kaggle.py` compares `raw/` with `kaggle.csv` for the same building-hours
(up to 6 buildings per site × meter, 2017). Result: `reports/phase1/data/units_check_kaggle.csv`.

| Meter | Sites checked | Median `raw/` ÷ Kaggle | Reading |
|---|---|---|---|
| electricity | 16 Kaggle sites | 1.0, except Panther 0.293071 (kBTU) and Moose 0.277778 (MJ) | kWh everywhere |
| chilledwater | Bobcat, Bull, Cockatoo, Crow, Eagle, Fox, Hog, Moose, Panther, Peacock | exactly the wiki factor for each site (Crow 1.0) | kWh |
| hotwater | Bobcat, Cockatoo, Crow, Eagle, Fox, Moose, Robin | wiki factor (Bobcat, Cockatoo, Eagle, Fox); 1.0 at Crow, Moose, Robin | kWh |
| steam | Bull, Cockatoo, Eagle, Hog, Peacock | 0.305 (lbs → "litres") | **volume, not energy** |
| steam | Moose | 1.0 (not listed in the wiki table) | unit unknown |

The p10–p90 of every ratio is within 1e-5 of the median, so the conversion is exact and consistent. Two conclusions
follow. Chilled water and hot water at these sites are kWh, so cross-site comparison of them is possible once the
team agrees. Steam must be treated as volume: it is never compared with or converted to energy.

**Not verifiable this way:** gas, water, irrigation and solar (not in the Kaggle data), and the three non-Kaggle
sites (Mouse, Shrew, Swan). For these we rely on the wiki statement only. The pipeline still keeps every
non-electric meter in native units and compares them only within a site; that default is unchanged.

## Split

One chronological split for every model, defined in `configs/phase1.yaml` (half-open intervals):

| Split | Period |
|---|---|
| train | 2016-01-01 to 2016-12-31 |
| validation | 2017-01-01 to 2017-06-30 (early stopping, reliability gates only) |
| test | 2017-07-01 to 2017-12-31 (reported once) |

## Hard rules (enforced in code and contracts)

- **Units are never summed.** Each meter is its own column. Electricity is verified kWh at all Kaggle sites; the
  other meters stay in BDG2's native units and are compared only within a site (see Units for what is verified).
  Contract: `panel_units_never_summed`.
- **Missing is never zero.** `obs_status` = 0 missing, 1 observed, 2 removed by BDG2 cleaning. A daily total
  needs at least 20 of 24 observed hours. Contract: `missing_not_zero_filled`.
- **No leakage.** Lags and rolling windows refuse windows that include the target hour
  (`features/timeseries.py`). All fitting (peers, scalers, forests, thresholds, change-points) uses 2016 only.

## Known limitations

- Units of the non-electric meters are only partly verified (see Units). Steam is volume at five sites and unknown at
  Moose; gas, water, irrigation and solar are unverified. Cross-site comparisons of non-electric meters are not made.
- BDG2's cleaned electricity file turned every zero into NaN (zero share 4.19% → 0.00%), so true zero
  consumption cannot be told apart from removed readings.
- Weather: `cloudCoverage` is 51.95% missing, `precipDepth1HR` 44.3% and `precipDepth6HR` 95.63%;
  precipitation `-1` is a sentinel (12,313 values) and is turned into NaN plus a `precip_trace` flag.
- Coverage varies by site and meter. Model 1 needs valid daily totals on at least 50% of 2016 days
  (`data.min_train_coverage`) plus 9 months with 10 or more valid days; a daily total needs 20 of 24 observed hours
  (`data.daily_min_hours`, also used by Model 4). Model 2 decides eligibility row by row (lags present, rolling
  windows at least 50% observed). Sensitivity: `reports/phase1/sensitivity/coverage_m1.json` (M1 barely moves
  between 40% and 70%, or between 20/24 and 24/24 hours).
- No efficiency label exists for BDG2 (see below), and no ground-truth anomaly labels.

## External labels — used only as checks, never for fitting

| Field | Coverage | Used for |
|---|---|---|
| `energystarscore` | 163 buildings, Hog site only | Model 1 external check (48 buildings with an electricity percentile) |
| `rating` (letters A–G) | 184 buildings at Lamb, Robin, Shrew, Mouse, Wolf (UK/IE sites) | Model 1 external check (178 buildings). The wiki defines it only as "Other building energy ratings"; an A–G scale at UK university sites is consistent with Display Energy Certificates, but unconfirmed |
| `eui` | 299 buildings (Hog, Panther) | not used |
| `leed_level` | 16 buildings (Panther) | not used |

## Phase 3 — Evaluation coverage and responsible use

The existing chronological split is unchanged. On 2026-11-27, the stored Model 2 electricity predictions were evaluated on `split == "test"` without retraining. NMBE (%) is 100 × sum(actual − predicted) / sum(actual), using matched finite pairs and a positive denominator; positive values indicate underprediction and negative values indicate overprediction.

| Evaluation | 1-hour horizon | 24-hour horizon |
|---|---:|---:|
| Test rows | 6,158,601 | 6,135,514 |
| Buildings with defined XGBoost NMBE | 1,493 | 1,492 |
| XGBoost aggregate NMBE (%) | +0.0310 | −0.1741 |
| Median building NMBE (%) | −0.0032 | −0.1798 |
| Buildings with undefined NMBE | 0 | 0 |

See [NMBE evaluation](../reports/phase3/NMBE_EVALUATION.md) for baseline comparisons, methodology and test evidence. These counts describe eligible test predictions, not all 1,636 buildings or all eight meters. The exact registry version and artifact hashes were not independently verified. Aggregate bias can conceal individual errors and is not evidence of fairness, accuracy or regulatory compliance. Interpret alongside MAE, RMSE and building-level metrics. No new acceptance threshold is established.

### Intended use and limitations

- Support exploratory building-energy forecasting, benchmarking and operational decision support; outputs require human interpretation and are not certified energy audits or automatic control instructions.
- Historical coverage is limited to 2016–2017 and the represented sites, building types and meters. Generalization to new sites, later periods or different operating conditions is not established by this evaluation.
- Missingness, cleaning and eligibility rules can affect representation. Review coverage and errors by site, building and meter before extending use; no demographic fairness claim is made.

### Governance and access

- Project owner: complete the outstanding dataset approval fields above and confirm any changes to licensing, publication or intended use. License confirmation is not a substitute for formal approval.
- Model and data maintainers: retain source attribution, DVC lineage, chronological splits and validation evidence; review changes to data, units and eligibility before release.
- Deployment maintainer: configure production secrets outside Git and use HTTPS. The two v1 inference POST endpoints now require an API key; this does not make the public dataset, read-only endpoints or dashboard private.
- The earlier repository-history audit is retained as historical evidence, not a fresh audit of subsequent commits. The recorded personal-path issue remains subject to the owner's decision.
