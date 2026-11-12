# Model cards

One card per model, all with the same sections: Purpose · Data & split · Method · Baseline · Results vs baseline ·
Quality gates that protect it · Intended use / not intended for · Known limitations · Owner & version. Every number
is copied from a committed file, which is named next to it. Gates: `configs/quality_gates.yaml`, explained in
[docs/TESTING.md](../TESTING.md). `tests/test_model_cards.py` checks the sections and that every gate id named here exists.

- [M1_efficiency.md](M1_efficiency.md): BDG2 peer-percentile efficiency benchmark (no labels), electricity Spearman 2016 vs 2017 0.958.
- [M2_prediction.md](M2_prediction.md): XGBoost hour- and day-ahead electricity forecast, test MAE 5.77 / 11.9 vs persistence 7.08 / 15.1.
- [M3_anomaly.md](M3_anomaly.md): IsolationForest on Model 2 residuals, injected-anomaly hour F1 0.3035 (0.294 before transition suppression) vs time-of-week baseline 0.185.
- [M2_prediction_meters.md](M2_prediction_meters.md): XGBoost per meter for the seven other meters; beats persistence for chilledwater, steam, gas, water (both horizons) and solar h1; hotwater and irrigation do not.
- [M3_anomaly_meters.md](M3_anomaly_meters.md): Model 3 per meter; beats both baselines for chilledwater, steam, hotwater; gas, water, irrigation, solar lose to the time-of-week rule.
- [M4_performance.md](M4_performance.md): change-point weather models and Random Forest drivers. Beats 1P for 5 of 7 meters; water and irrigation don't.
- [recommendations.md](recommendations.md): ranked actions from M1–M4 evidence. 4,453 for 1,414 buildings; scores are assumptions.
- [M1_legacy_cbecs.md](M1_legacy_cbecs.md): legacy CBECS 2018 classifier (not BDG2), test macro-F1 0.793 vs LogReg 0.78.
