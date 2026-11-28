# Green Building Assistant — Model Governance (Unit 5 aligned)

**Status:** proposed for team review; not a certification or production approval. Evidence date: 27 November 2026.

Academic basis: Unit 5 Part 1, Mark Treveil, Chapter 8, *Model Governance*, printed pp. 105–124. The framework below follows the eight steps on pp. 117–124 and the nine policy categories in Table 8-3 (p. 121). Appendix A retains the detailed technical evidence and release checklist from the earlier draft.

## 1. Classify analytics use cases

Proposed classification: moderate operational risk for an academic, advisory prototype; lower for historical demonstrations, higher for real operational decisions. This is not a formal regulatory classification. Intended audiences are building operators, analysts and academic reviewers. Forecasts have hourly/day-ahead horizons; interventions may have longer consequences for cost, comfort and resource usage. No continuous availability SLA is claimed. Weather, equipment, occupancy and sensor changes can degrade performance. Outputs are advisory; billing, autonomous equipment control and safety-critical decisions are outside scope and require separate assessment.

| Use case | Risk | Justified control |
|---|---|---|
| M1 benchmarking | Misleading building comparisons | Comparable peers, documented units and coverage |
| M2 forecasting | Systematic forecast error | Baselines, NMBE, drift detection and versioning |
| M3 anomaly detection | False alarms or missed faults | Validation, human investigation and severity checks |
| M4 performance | Weak fits or misleading associations | Reliability gates and noncausal interpretation |
| Recommendations | Inappropriate intervention | Evidence-linked explanations and operator review |

## 2. Establish an ethical position

Proposed commitments: support energy efficiency while preserving occupant comfort and safety; do not claim unmeasured energy savings; disclose uncertainty and limitations; do not identify or profile occupants; avoid discriminatory use of building scores. Recommendations remain optional for human operators. Evaluate error and coverage differences across relevant building groups before wider adoption. NMBE is a statistical bias measure, not proof of ethical fairness. Do not infer demographic attributes. Privacy and sector-specific legal obligations must be assessed if scope changes; no GDPR, CCPA, GxP or financial-regulation compliance is asserted.

## 3. Establish responsibilities

Proposed RACI (R = responsible, A = accountable, C = consulted, I = informed). Team role assignments and approval authority require confirmation. The owner sets the strategic direction, technical leads implement it, and team members execute and record checks. Actual interventions remain the responsibility of authorized building operators.

| Activity | Owner | Drift (Person A) | Versioning (Person B) | Dashboard (Person C) | Governance (Person D) |
|---|---|---|---|---|---|
| Data policy and approval | A | C | C | I | R |
| Drift monitoring and investigation | A | R | C | C | C |
| Candidate evaluation and registry | A | C | R | I | C |
| Dashboard and explanations | A | C | C | R | C |
| Security, NMBE and documentation | A | C | C | C | R |
| Release review and deployment | A | C | R | C | R |
| Incident response and rollback | A | R | R | C | C |

## 4. Determine governance policies

The nine considerations from Table 8-3 are mapped to the actual controls and their justification. The detailed evidence is in Appendix A.

| Consideration | Current evidence | Justification and remaining work |
|---|---|---|
| Reproducibility and traceability | Git, DVC, W&B, Docker | Recreate changes and failures; verify artifact identity and live alias |
| Audit and documentation | Data Card, model cards, request logs, model history | Trace decisions; formal approvals and log retention pending |
| Human sign-off | Promotion and rollback commands; proposed peer review | Prevent unreviewed releases; formal approval not yet recorded |
| Preproduction verification | CI, quality gates, unit/smoke tests, Docker tests | Detect defects before release; resolve or disposition Model 3 mismatch |
| Transparency and explainability | Model cards, feature importance and recommendation reasons | Help users interpret results; global importance is not individual attribution |
| Bias and harm testing | Aggregate/per-building NMBE; drift-group MAE gate | Detect systematic prediction error; further subgroup and harm review needed |
| Deployment modes | Container and CI/CD workflows | Reproducible serving; live deployment and secure configuration pending |
| Production monitoring | Drift reports/configs, request logs, registry rollback history | Detect deterioration; verify live alerting and response |
| Data quality and compliance | BDG2 Data Card, DVC, validation, licensing | Ensure suitable inputs; formal dataset approval and privacy review pending |

Explainability evidence: `reports/phase1/prediction/feature_importance_h1.csv` and `feature_importance_h24.csv` record M2 model-level feature importance; `reports/phase1/performance/rf_driver_importance.csv` records M4 driver importance. `src/green_building/recommendations/explain.py` maps matched conditions to human-readable reasons. These support transparency but do not establish causal explanations, SHAP analysis or individual forecast explanations. For higher-risk applications, evaluate additional explanation methods and subgroup errors by site, usage and meter, subject to data availability. No new arbitrary NMBE acceptance threshold is imposed.

## 5. Integrate policies into the MLOps process

| Stage | Control |
|---|---|
| Scoping | Intended use, risk and proposed owner sign-off |
| Data preparation | Data Card, DVC, validation and chronological split |
| Development | Versioned code, model cards and training records |
| Verification | Baselines, NMBE, CI quality and retraining gates |
| Preproduction | Tests, Docker checks and peer review |
| Deployment | Approved model alias, container and release verification |
| Monitoring and feedback | Drift checks, investigation, validated retraining or rollback |

Record evidence and ownership at each stage. A passed automated check does not substitute for required human approval. A demonstration override is not production approval.

## 6. Select tools for centralized governance management

GitHub is the proposed central reference for policy, code, CI, review and evidence; DVC tracks data versions; W&B tracks model versions and aliases; reports and model cards capture evaluation; dashboard and monitoring expose status. Together these support traceability and collaboration. They are not a single enterprise governance platform, and enforcement of branch protection and live production controls has not been verified.

## 7. Engage and educate

Proposed team walkthrough and rehearsal: drift owner explains detection and response; versioning owner demonstrates candidate, promotion and rollback; dashboard owner presents pipeline and monitoring views; governance owner explains risk, ethical position, NMBE, access and limitations. Share the policy and data/model cards with teammates. Each member should understand escalation duties and the difference between a demonstration and release approval. Record review before claiming completed training. Operators should be informed about advisory use and limitations.

## 8. Monitor and refine

Monitor both model performance and execution of governance. Proposed governance KPIs (not yet measured or enforced): releases with recorded review and approval; models linked to data/code/metrics; outstanding test failures and their disposition; drift alerts with investigation records; access-control verification and secret review status. Review before releases and following incidents, and revise policies when evidence or risk changes. Existing configured model and drift thresholds remain in force. Appendix A details actual evaluation evidence and open checks.

## Appendix A — Technical implementation and release evidence


Status: proposed policy for team review. Implementation baseline: `c8491d7` (`phase3-monitoring`), plus governance branch commits `00fc7da`, `75bd1bb` and `e806281`. Evidence date: 2026-11-27. This document distinguishes existing repository controls from proposed controls; it does not certify a live deployment.

### A.1 Purpose and scope

The system supports building energy benchmarking (M1), forecasting (M2), anomaly detection (M3), performance analysis (M4), and intervention recommendations. Outputs are decision support for building operators, not autonomous control commands, regulatory certification, or guaranteed energy savings. Operators must investigate anomalies and validate recommendations before acting.

### A.2 Data governance

Use the Building Data Genome Project 2 (BDG2) dataset with attribution to Miller et al. (2020), DOI 10.1038/s41597-020-00712-x. The project data card records CC BY-SA 4.0 and sharing of derived data under that license. Preserve provenance, licensing, DVC hashes and data contracts for each dataset revision. Formal dataset approval remains pending in `docs/DATA_CARD.md`; the project owner must record the approver and date rather than backfill them without evidence.

BDG2 contains 1,636 non-residential buildings, 19 sites and eight meter types across 2016–2017. Respect the chronological train/validation/test split; do not use test rows for fitting or drift-threshold calibration. Retain missingness and cleaning information, and avoid cross-site comparisons when units are unconfirmed. Do not combine the data with identifiable occupant information or attempt re-identification. Restrict credentials and nonpublic operational data; public release of new data requires owner review.

Evidence: `docs/DATA_CARD.md`, `data/raw/bdg2.dvc`, `reports/phase1/data/validation.json`.

### A.3 Model evaluation and acceptance

Existing CI quality gates compare models with baselines and apply configured regression guards (5% relative tolerance in `configs/quality_gates.yaml`). These gates read committed metrics; passing them does not itself prove a new model was retrained or evaluated. Candidate releases must provide metrics from their own reproducible evaluation and pass applicable promotion checks.

For M2, compare both 1-hour and 24-hour forecasts against persistence and the production champion on matched held-out rows. Drift-retrained candidates additionally face Rule C: beat persistence and MAE no more than 1% above v0, for each horizon and both affected and unaffected building groups (`configs/retrain_gates.yaml`). Follow the existing champion-versus-challenger promotion rules; a demo override is not routine production approval.

Implemented Part D control: report signed forecast NMBE (%) = 100 × sum(actual − predicted) / sum(actual), using matched finite observations and a positive observed denominator. Positive means aggregate underprediction; negative means overprediction. Undefined values must be reported as unavailable, not zero. Report by meter, horizon and building where feasible; aggregate signed errors may cancel. NMBE complements MAE/RMSE and is not an individual fairness measure. M4 already computes a degrees-of-freedom-adjusted NMBE fraction in `models/performance/analysis.py`; retain its definition and clearly distinguish units. Establish any new acceptance threshold through validation and owner approval, not an arbitrary numerical cutoff. M2 implementation is committed as `75bd1bb`. Dedicated tests: 11 passed; combined prediction/NMBE suite: 21 passed (including those 11). Stored electricity test predictions yielded aggregate XGBoost NMBE +0.0310% (1 hour, 6,158,601 rows, 1,493 buildings) and −0.1741% (24 hours, 6,135,514 rows, 1,492 buildings). Median building NMBE was −0.0032% and −0.1798%, respectively; all evaluated buildings had defined NMBE. Persistence had lower absolute bias at 24 hours. See `reports/phase3/NMBE_EVALUATION.md`. Artifact hashes and registry version identity are unverified; no retraining or new acceptance gate was introduced.

### A.4 Versioning, promotion and rollback

Record the model label, registry version, training dataset and scenario, metrics, code revision, actor and reason. Use `scripts/promote.py`, `scripts/rollback.py`, and `reports/phase3/model_versions.json` to preserve audit history. Production serves the approved alias, not `latest`. Review candidate evidence before promotion; rollback on a failed release or material degradation and restart serving processes as required by the registry implementation.

The committed history records real W&B logging of electricity M2 v1/v2, a demo promotion of v2, and rollback to v0 on 2026-11-27. At this baseline, electricity v0 is marked production, v1 candidate and v2 rolled_back. The live alias must still be independently checked. `docs/MODEL_VERSIONING.md` contains stale pending-run text; update that separately with the model owner. Keep production on electricity v0 after the demonstration. Synthetic-drift candidates are not automatically approved for real deployment.

### A.5 Drift and incident response

Existing monitoring uses PSI, calibrated KS statistics, error and prediction drift checks and meter-health checks. `configs/monitoring.yaml` records Rule A calibration using normal 2017 H1 weeks and a 5% margin, with 2016 seasonal reference data; 2017 H2 is excluded from calibration. Do not tune thresholds on the test set. Induced scenarios demonstrate detection, not proven field reliability.

Proposed response: monitoring owner investigates alerts, checks sensor/data quality and distinguishes distribution changes from confirmed model degradation. Record the affected meter/site/building, timestamp, evidence and decision. Retrain only when justified; validate and review before promotion. Roll back if the approved model release is defective. Escalate persistent issues to the project owner.

Evidence: `docs/DRIFT.md`, `configs/monitoring.yaml`, `reports/phase3/drift_summary.json`.

### A.6 API security and auditability

Existing v1 request logging records endpoint, status, latency and selected model/building fields without logging headers, bodies or credentials (`api/v1/request_log.py`). Restrict log access and define retention with the project owner before operational deployment.

Implemented Part D control (`00fc7da`): server-side `X-API-Key` validation protects POST `/api/v1/predict/energy` and `/api/v1/score/anomaly`. Missing or incorrect keys return 401; missing server configuration returns 503. `GBA_API_KEY` is supplied through the environment; the dashboard prompts for a key and retains it only in memory. Stage 2B extends the same dependency to GET `/api/demo/predict`, POST `/api/demo/whatif`, GET `/api/demo/anomaly`, and GET `/api/demo/changepoint`. The presentation page uses a masked input and an in-memory key, cleared on HTTP 401. Public report, configuration and monitoring routes remain public; this is not application-wide authentication. The demo UI labels reconstructed data as illustrative, not verified inference. A reconstructed what-if response counts as a failed counterfactual, not a success. Stage 2B focused runtime verification: 77 tests passed on 28 November 2026, including API authentication, NMBE and registry guards; Ruff F checks passed. Seven Phase 1 smoke tests passed after restoring versioned efficiency and recommendation artifacts via DVC. These results precede the subsequent legacy endpoint and Grafana configuration changes, which require separate verification. The legacy Model 2 prediction and range routes now use the same key dependency. Grafana requires a locally configured administrator password; anonymous Viewer access is intended only for localhost demonstration and must be reviewed before public deployment. An existing Grafana data volume retains its initialized password and requires separate rotation. M4 aggregate NMBE is not published in the committed performance report and is not assessed for compliance. Shared keys do not establish individual accountability. Production requires HTTPS, securely provisioned secrets, rotation and review of alternate routes and log retention.

Local verification: 30 authentication-related unit tests passed; smoke tests yielded 13 passed, 3 skipped and 1 failed (Model 3 stored severity mismatch, reproduced with authentication bypassed; root cause unconfirmed). Browser missing/wrong key behavior and acceptance of a correct key were observed, but successful live forecast was not confirmed. Docker built and started healthy; container key injection verified; energy endpoint returned 401 without a key, 401 with a wrong key and 422 with a valid key and empty payload. This verifies authentication and input validation, not successful inference. Temporary testing container stopped and shell key removed. Production configuration and live deployment remain unverified.

### A.7 Deployment and change management

GitHub Actions CI checks dependencies, lint, tests and quality gates (`.github/workflows/ci.yml`); the CD workflow builds and publishes Docker images on main pushes or manual dispatch (`.github/workflows/cd.yml`). Image publication is not proof of a successful production deployment. Proposed release policy: require peer review, passing applicable checks, recorded evaluation and owner approval before merge/release. The governance feature branch should target the integrated Phase 3 branch; no direct changes to shared production branches. Resolve deployment permission failures through authorized access or documented owner decisions, not silent bypasses. Branch-protection settings and live CI/CD status have not been independently verified.

### A.8 Responsibilities and limitations

| Role | Proposed accountability |
|---|---|
| A — Drift | Monitor, investigate and report drift |
| B — Versioning | Candidate evidence, registry, promotion and rollback |
| C — Dashboard | Accurate status display and authentication compatibility |
| D — Governance | Policy, API security, NMBE, data card and governance tests |
| Project owner | Approvals, access, release decisions and incident escalation |

Model limitations include absent ground-truth anomaly labels, reliance on observed weather in historical evaluation, uncertain meter units, coverage differences, and noncausal performance associations. Review `docs/MODEL_LIMITATIONS.md` and model cards; distinguish synthetic test performance from real-world reliability. Some Phase 1 documentation may be stale relative to multi-meter implementation.

The Data Card update (`e806281`) preserves the outstanding owner approval fields and adds evaluation coverage and responsible-use limitations. The Model 3 severity mismatch remains an open regression investigation for the model owner.

### A.9 Release evidence checklist

- [ ] Dataset approval recorded by owner; provenance and license reviewed.
- [ ] Candidate evaluation and applicable quality/retrain gates verified.
- [x] NMBE implementation, definitions and local tests verified; electricity results recorded.
- [x] Scoped inference authentication verified locally; Docker energy endpoint checks passed.
- [ ] Successful browser live inference and alternate route review completed.
- [ ] Full release secret audit completed (local request-log credential tests passed).
- [ ] Drift scenario, alerts and response demonstrated.
- [ ] Version history and rollback demonstrated; live electricity production alias verified as v0.
- [ ] PR review, CI and deployment checks verified; owner approval recorded.
- [ ] Slides and poster distinguish implemented controls from pending work.


### A.10 Recorded registry incident — 27 November 2026

See [INCIDENTS.md](INCIDENTS.md) for the incident record. A unit test unintentionally moved `gba-prediction:production` from v0 to synthetic drift-demo v2 for approximately 27 minutes. Manual registry inspection detected the issue; no automated alert caught it. The alias was restored to v0 and a fresh API process verified v0 serving. The committed history and model/data files were unchanged. Vercel impact is unknown because logs expired; Render configuration uses local models and would be unaffected if deployed without overrides. Actual Render deployment is unverified. Cached model instances may require restart and verification.

Implemented safeguards: `move_alias` refuses real mutations under disabled/offline W&B mode; the autouse test fixture blocks real `wandb.Api`; serving rejects non-production aliases unless explicitly overridden. These are distinct from proposed operational controls: immediate log preservation, read-only registry checks before release, owner-approved recovery, and alerting on unexpected alias changes. Record evidence and owner sign-off before closing future incidents.

The committed version history records Model 1 v1 as production after the dead-meter rule update and Model 2 v0 as production after rollback. These records are not a fresh live registry verification.


### Model 3 evaluation disclosure (28 November 2026)

The committed electricity injection report records F1 0.3035, precision 24.98%, recall 38.66%, and time-of-week baseline F1 0.1847. Real-data flag rate is 3.49%; real false alarm rate is unknown. The 2.90% non-injected hour flag rate is not a verified normal-hour false-positive rate. Transition suppression was selected on the injected test set; this is a selection-bias limitation. Future candidates must select thresholds and suppression on validation data and compare against frozen v0 on an independent test benchmark. No retraining or registry promotion is authorized by this reporting change. Multi-meter performance and detection delay require separate evidence.
