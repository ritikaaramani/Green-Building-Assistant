# Known model limitations (Phase 1)

One section per component. `/present` reads this file (`/api/phase1/summary` → `limitations`), so keep the
`## <key>` headings. Sources: the implementation report, `docs/DATA_CARD.md` and the metrics files.

## efficiency

- BDG2 has no efficiency label, so M1 reports peer percentiles, not classes. ENERGY STAR scores and letter ratings cover only a few sites and are used only as checks.
- Meters with unconfirmed units are compared only within a site, which limits the peer groups for those meters.
- Against the letter ratings, the peer percentile does no better than a global ranking.

## prediction

- The model is given observed site weather at the target hour, so its error is optimistic compared with running on real weather forecasts.
- It forecasts electricity only. Other meters are not predicted.
- It is trained on a stratified sample of 2,500 rows per building from 2016, not every hour.

## anomaly

- BDG2 has no anomaly labels. Accuracy is measured only on synthetic anomalies injected into the test period, and precision is a lower bound because real anomalies count as false positives.
- Some buildings with M2 residuals got no detector; the reason has not been checked yet.
- Real-data figures are flag rates, not accuracy.

## performance

- Change-point models are weak where consumption barely depends on temperature (water, irrigation); only models with validation CV(RMSE) ≤ 0.30 feed weather-based findings.
- Building metadata partly identifies individual buildings, so the Random Forest driver importances are cross-building associations, not causes.

## recommendations

- Catalogue impact, urgency, feasibility and cost scores are assumptions. No energy savings are estimated.
- Actions that need occupancy controls are excluded because BDG2 does not record occupancy controls.
- Buildings with no evidence from any model receive no recommendation.
