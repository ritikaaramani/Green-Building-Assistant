import React from 'react';
import { PerformanceData } from '../types/mlops';
import {
  BarChart2,
  TrendingUp,
  AlertCircle,
  Zap,
  Thermometer,
  ShieldCheck,
  CheckCircle2,
  Info,
} from 'lucide-react';

interface ModelPerformanceViewProps {
  data: PerformanceData | null;
  loading: boolean;
}

export const ModelPerformanceView: React.FC<ModelPerformanceViewProps> = ({
  data,
  loading,
}) => {
  if (loading && !data) {
    return <div style={{ padding: '40px', textAlign: 'center', color: 'var(--ink-muted)' }}>Loading performance benchmarks...</div>;
  }

  if (!data) {
    return <div style={{ padding: '40px', textAlign: 'center', color: 'var(--danger)' }}>Failed to load performance data.</div>;
  }

  const { M1_Efficiency, M2_Prediction, M3_Anomaly, M4_Performance } = data.models;

  return (
    <div>
      <div className="section-header">
        <div>
          <h1 className="section-title">Model Performance & Evaluation</h1>
          <p className="section-desc">
            Test set evaluation metrics across all four ML components, benchmarked against persistence and baseline models.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <span className="badge badge-primary">Split: 2017 H2 Test</span>
          <span className="badge badge-success">
            <ShieldCheck size={12} />
            Recorded Evaluation Metrics
          </span>
        </div>
      </div>

      {/* 4 Models Summary Grid */}
      <div className="cards-grid">
        {/* M1 Efficiency */}
        <div className="card">
          <div className="card-title">
            <span>M1 Efficiency Benchmark</span>
            <Zap size={16} />
          </div>
          <div className="card-value">{M1_Efficiency.buildings_analyzed} <span style={{ fontSize: '13px', fontWeight: 400 }}>buildings</span></div>
          <div className="card-subtext">{M1_Efficiency.model_family}</div>
          <div style={{ marginTop: '12px', paddingTop: '12px', borderTop: '1px solid var(--panel-border)', fontSize: '12px' }}>
            <div>ENERGY STAR Agreement: <strong>{(M1_Efficiency.energy_star_agreement * 100).toFixed(0)}%</strong></div>
            <div style={{ marginTop: '4px', color: 'var(--ink-muted)' }}>Quantile bands: 33% Efficient | 33% Typical | 34% Inefficient</div>
          </div>
        </div>

        {/* M2 Prediction */}
        <div className="card">
          <div className="card-title">
            <span>M2 Energy Forecast</span>
            <TrendingUp size={16} />
          </div>
          <div className="card-value">{M2_Prediction.horizons['t+1h']?.mae ?? 'Unavailable'} <span style={{ fontSize: '14px', fontWeight: 400 }}>kWh MAE</span></div>
          <div className="card-subtext">
            <span className="badge badge-success">{M2_Prediction.horizons['t+1h']?.improvement_pct} vs Persistence</span>
          </div>
          <div style={{ marginTop: '12px', paddingTop: '12px', borderTop: '1px solid var(--panel-border)', fontSize: '12px' }}>
            <div>t+1h NMAE: <strong>{M2_Prediction.horizons['t+1h']?.nmae}</strong> | t+24h MAE: <strong>{M2_Prediction.horizons['t+24h']?.mae ?? 'Unavailable'} kWh</strong></div>
            <div style={{ marginTop: '4px', color: 'var(--ink-muted)' }}>Trained Horizons: {M2_Prediction.supported_horizons.join(', ')}</div>
          </div>
        </div>

        {/* M3 Anomaly */}
        <div className="card">
          <div className="card-title">
            <span>M3 Anomaly Detection</span>
            <AlertCircle size={16} />
          </div>
          <div className="card-value">Synthetic F1 {M3_Anomaly.f1_score?.toFixed(4) ?? "Unavailable"}</div>
          <div className="card-subtext">
            <span className="badge">Synthetic hour recall: {M3_Anomaly.recall}</span>
          </div>
          <div style={{ marginTop: '12px', paddingTop: '12px', borderTop: '1px solid var(--panel-border)', fontSize: '12px' }}>
            <div>Synthetic precision: <strong>{M3_Anomaly.precision}</strong></div>
            <div>Real-data flag rate: {M3_Anomaly.real_flag_rate}</div>
            <div>Non-injected hour flag rate: {M3_Anomaly.synthetic_non_injected_flag_rate}</div>
            <div>Real false alarm rate: {M3_Anomaly.false_alarm_rate}</div>
            <div style={{ marginTop: '4px', color: 'var(--ink-muted)' }}>Time-of-week baseline F1: {M3_Anomaly.baseline_f1?.toFixed(4) ?? "Unavailable"}</div>
          </div>
        </div>

        {/* M4 Weather Performance */}
        <div className="card">
          <div className="card-title">
            <span>M4 Weather Performance</span>
            <Thermometer size={16} />
          </div>
          <div className="card-value">{M4_Performance.median_test_cvrmse} <span style={{ fontSize: '13px', fontWeight: 400 }}>CV-RMSE</span></div>
          <div className="card-subtext">{M4_Performance.ashrae_guideline_cvrmse}</div>
          <div style={{ marginTop: '12px', paddingTop: '12px', borderTop: '1px solid var(--panel-border)', fontSize: '12px' }}>
            <div>NMBE: <strong>{M4_Performance.nmbe_metric.median_nmbe}</strong> (compliance not assessed)</div>
            <div style={{ marginTop: '4px', color: 'var(--ink-muted)' }}>Fitted Models: {M4_Performance.models_fitted ?? "Unavailable"} buildings</div>
          </div>
        </div>
      </div>

      {/* Multi-Horizon Metrics Table (Genuine t+1h and t+24h only) */}
      <div className="section-header">
        <h2 style={{ fontSize: '16px', fontWeight: 600 }}>Model 2 Forecast Horizons (Genuine Phase 1 Horizons)</h2>
      </div>
      <div className="table-container" style={{ marginBottom: '24px' }}>
        <table>
          <thead>
            <tr>
              <th>Forecast Horizon</th>
              <th>Best Iteration</th>
              <th>XGBoost MAE</th>
              <th>XGBoost RMSE</th>
              <th>Normalized MAE (NMAE)</th>
              <th>Persistence Baseline MAE</th>
              <th>MAE Reduction vs Persistence</th>
              <th>Evaluation Source</th>
            </tr>
          </thead>
          <tbody>
            {Object.values(M2_Prediction.horizons).map((h) => (
              <tr key={h.horizon}>
                <td style={{ fontWeight: 600 }}>{h.horizon}</td>
                <td>{h.best_iteration ?? "Unavailable"}</td>
                <td style={{ fontWeight: 700, color: 'var(--primary)' }}>{h.mae ?? "Unavailable"}{h.mae == null ? "" : " kWh"}</td>
                <td>{h.rmse ?? "Unavailable"}{h.rmse == null ? "" : " kWh"}</td>
                <td>{h.nmae}</td>
                <td>{h.baseline_mae ?? "Unavailable"}{h.baseline_mae == null ? "" : " kWh"}</td>
                <td><span className="badge badge-success">{h.improvement_pct}</span></td>
                <td><span>Test report</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Model 4 Change-Point Breakdown with NMBE */}
      <div className="section-header">
        <h2 style={{ fontSize: '16px', fontWeight: 600 }}>Model 4 Change-Point & Bias Reporting</h2>
      </div>
      <div className="table-container" style={{ marginBottom: '24px' }}>
        <table>
          <thead>
            <tr>
              <th>Evaluation Metric</th>
              <th>Formula / Definition</th>
              <th>Observed Value</th>
              <th>Evaluation context</th>
              <th>Evidence status</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td style={{ fontWeight: 600 }}>CV-RMSE (Test)</td>
              <td><code>sqrt(sum(resid²)/(N - p)) / y_mean</code></td>
              <td style={{ fontWeight: 700, color: 'var(--primary)' }}>{M4_Performance.median_test_cvrmse}</td>
              <td>Daily test median; validation screen is separate</td>
              <td><span>Not assessed</span></td>
            </tr>
            <tr>
              <td style={{ fontWeight: 600 }}>NMBE (Normalized Mean Bias Error)</td>
              <td><code>sum(actual - pred) / ((N - p) * y_mean)</code></td>
              <td style={{ fontWeight: 700, color: 'var(--primary)' }}>{M4_Performance.nmbe_metric.median_nmbe}</td>
              <td>Daily aggregates; no compliance assessment</td>
              <td><span>Not assessed</span></td>
            </tr>
            <tr>
              <td style={{ fontWeight: 600 }}>Beats 1P Baseline Share</td>
              <td>Proportion of change-point models beating mean baseline</td>
              <td style={{ fontWeight: 700 }}>{M4_Performance.share_beats_baseline_test} of electricity models</td>
              <td>Descriptive comparison</td>
              <td><span>Test report</span></td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* Data Lineage Note */}
      <div
        className="card"
        style={{
          borderLeft: '4px solid var(--primary)',
          background: 'var(--surface)',
          padding: '16px 20px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: '12px' }}>
          <Info size={20} style={{ color: 'var(--primary)', flexShrink: 0, marginTop: '2px' }} />
          <div>
            <div style={{ fontSize: '14px', fontWeight: 600, color: 'var(--ink)' }}>
              Evaluation Rigor Note
            </div>
            <div style={{ fontSize: '13px', color: 'var(--ink-muted)', marginTop: '4px' }}>
              All metrics above are loaded directly from committed Phase 1 reports (<code>reports/phase1/*/metrics.json</code>).
              The fictional <code>t+6h</code> forecast horizon and synthetic sinusoidal prediction curves identified during the Phase 3 audit have been completely removed.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
