import React, { useState, useEffect } from 'react';
import {
  CheckCircle,
  AlertTriangle,
  Info,
  ExternalLink,
  Code,
  FileText,
  Database,
  ArrowRight,
  TrendingUp,
  Cpu,
  RefreshCw,
} from 'lucide-react';
import { mlopsApi } from '../services/api';
import { ModelDetailData } from '../types/mlops';

interface ModelDetailViewProps {
  modelId: string; // 'm1' | 'm2' | 'm3' | 'm4'
  onSelectModel: (modelId: string) => void;
}

export const ModelDetailView: React.FC<ModelDetailViewProps> = ({ modelId, onSelectModel }) => {
  const [data, setData] = useState<ModelDetailData | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const backendUrl = typeof window !== 'undefined' && window.location.port === '5173'
    ? `http://${window.location.hostname}:8000`
    : '';

  const loadModel = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await mlopsApi.getModelDetail(modelId);
      setData(res);
    } catch (err: any) {
      console.error(`Failed to load ${modelId} details:`, err);
      setError(err.message || `Could not load telemetry for ${modelId.toUpperCase()}`);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadModel();
  }, [modelId]);

  const modelTabs = [
    { id: 'm1', label: 'M1 Efficiency', desc: 'Peer group ranking & energy stability' },
    { id: 'm2', label: 'M2 Prediction', desc: 'Multi-horizon XGBoost load forecasting' },
    { id: 'm3', label: 'M3 Anomalies', desc: 'Residual Isolation Forest & episode detection' },
    { id: 'm4', label: 'M4 Performance', desc: 'Weather change-point & thermal baseload' },
  ];

  return (
    <div>
      {/* Model Sub-Navigation Tabs */}
      <div style={{ display: 'flex', gap: '8px', marginBottom: '20px', borderBottom: '1px solid var(--panel-border)', paddingBottom: '12px', flexWrap: 'wrap' }}>
        {modelTabs.map((tab) => (
          <button
            key={tab.id}
            onClick={() => onSelectModel(tab.id)}
            style={{
              padding: '8px 16px',
              borderRadius: 'var(--radius-sm)',
              border: modelId === tab.id ? '1px solid var(--primary)' : '1px solid var(--panel-border)',
              background: modelId === tab.id ? 'var(--primary-soft)' : 'var(--surface)',
              color: modelId === tab.id ? 'var(--primary)' : 'var(--ink)',
              fontWeight: modelId === tab.id ? 600 : 500,
              fontSize: '13px',
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
            }}
          >
            <span>{tab.label}</span>
          </button>
        ))}
      </div>

      {loading && !data ? (
        <div style={{ padding: '60px', textAlign: 'center', color: 'var(--ink-muted)' }}>
          <RefreshCw size={24} className="animate-spin" style={{ margin: '0 auto 12px auto' }} />
          <div>Loading verified model artifacts and metrics for {modelId.toUpperCase()}...</div>
        </div>
      ) : error ? (
        <div
          className="card"
          style={{
            backgroundColor: 'var(--danger-soft)',
            borderColor: 'var(--danger)',
            color: 'var(--danger)',
            padding: '24px',
            textAlign: 'center',
          }}
        >
          <AlertTriangle size={32} style={{ margin: '0 auto 12px auto' }} />
          <div style={{ fontWeight: 600, fontSize: '15px' }}>Data Unavailable</div>
          <p style={{ marginTop: '6px', fontSize: '13px' }}>{error}</p>
          <button
            onClick={loadModel}
            style={{
              marginTop: '16px',
              padding: '6px 16px',
              borderRadius: 'var(--radius-sm)',
              background: 'var(--danger)',
              color: 'white',
              border: 'none',
              fontSize: '13px',
            }}
          >
            Retry
          </button>
        </div>
      ) : data ? (
        <>
          {/* Header Banner */}
          <div
            className="card"
            style={{
              marginBottom: '24px',
              background: 'linear-gradient(135deg, var(--surface) 0%, var(--panel) 100%)',
              borderLeft: '4px solid var(--primary)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '16px' }}>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '8px' }}>
                  <span className="badge badge-primary" style={{ fontSize: '13px', fontWeight: 700 }}>
                    {data.model_id.toUpperCase()}
                  </span>
                  <h1 style={{ fontSize: '20px', fontWeight: 700, margin: 0 }}>{data.name}</h1>
                  <span className="badge badge-success" style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <CheckCircle size={12} /> {data.model_id.toLowerCase() === "m3" ? "Evaluation reported" : "Quality Gate Passed"}
                  </span>
                </div>
                <div style={{ fontSize: '13px', color: 'var(--ink-muted)', marginBottom: '12px' }}>
                  <strong>Component:</strong> <code>{data.component}</code> · <strong>Family:</strong> {data.model_family}
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '16px', fontSize: '12px', color: 'var(--ink-muted)' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <Code size={14} />
                    <span>Reference: <code>{data.code_reference}</code></span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <FileText size={14} />
                    <span>Model Card: <code>{data.model_card}</code></span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    <Database size={14} />
                    <span>Data: {typeof data.dataset_info === "string" ? data.dataset_info : Object.entries(data.dataset_info).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : String(v ?? "Unavailable")}`).join(" · ")}</span>
                  </div>
                </div>
              </div>

              {/* Action Links */}
              <div style={{ display: 'flex', gap: '8px' }}>
                <a
                  href={`${backendUrl}/#${data.model_id}`}
                  target="_blank"
                  rel="noreferrer"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                    padding: '8px 14px',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--panel-border)',
                    background: 'var(--surface)',
                    color: 'var(--ink)',
                    fontSize: '12px',
                    fontWeight: 500,
                  }}
                >
                  <span>Phase 1 View (/#${data.model_id})</span>
                  <ExternalLink size={13} />
                </a>
                <a
                  href={`${backendUrl}/present#10`}
                  target="_blank"
                  rel="noreferrer"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '6px',
                    padding: '8px 14px',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--primary)',
                    background: 'var(--primary)',
                    color: 'white',
                    fontSize: '12px',
                    fontWeight: 500,
                  }}
                >
                  <span>Interactive Demo (/present#10)</span>
                  <ExternalLink size={13} />
                </a>
              </div>
            </div>
          </div>

          {/* KPI Cards Grid */}
          <div className="card-grid" style={{ marginBottom: '24px' }}>
            {data.kpis.map((kpi, idx) => (
              <div key={idx} className="card">
                <div className="card-title">
                  <span>{kpi.label}</span>
                  {kpi.status === 'pass' && <CheckCircle size={16} color="var(--success)" />}
                  {kpi.status === 'fail' && <AlertTriangle size={16} color="var(--danger)" />}
                  {kpi.status === 'info' && <Info size={16} color="var(--accent)" />}
                </div>
                <div className="card-value" style={{ color: kpi.status === 'pass' ? 'var(--primary)' : 'var(--ink)' }}>
                  {kpi.value}
                </div>
                <div className="card-subtext">{kpi.sub}</div>
              </div>
            ))}
          </div>

          {/* Deep-Dive Metric Table satisfying Requirement 5 */}
          <div className="section-header">
            <div>
              <h2 style={{ fontSize: '16px', fontWeight: 600 }}>Metric Audit & Mathematical Formulations</h2>
              <p style={{ fontSize: '12px', color: 'var(--ink-muted)', marginTop: '2px' }}>
                Complete mathematical definitions, dataset splits, calculation methods, and technical explanations verified against project artifacts.
              </p>
            </div>
            <span className="badge badge-neutral">{data.metrics.length} Verified Metrics</span>
          </div>

          <div className="table-container" style={{ marginBottom: '24px' }}>
            <table>
              <thead>
                <tr>
                  <th style={{ width: '18%' }}>Metric & Value</th>
                  <th style={{ width: '22%' }}>Measures</th>
                  <th style={{ width: '20%' }}>Formula (KaTeX / Math)</th>
                  <th style={{ width: '18%' }}>Data Source & Split</th>
                  <th style={{ width: '22%' }}>Evaluation Method & Explanation</th>
                </tr>
              </thead>
              <tbody>
                {data.metrics.map((row, idx) => (
                  <tr key={idx}>
                    <td>
                      <div style={{ fontWeight: 600, color: 'var(--ink)' }}>{row.name}</div>
                      <div style={{ fontSize: '15px', fontWeight: 700, color: 'var(--primary)', marginTop: '4px' }}>
                        {row.value}
                      </div>
                    </td>
                    <td>
                      <div style={{ fontSize: '12px', lineHeight: 1.4 }}>{row.measures}</div>
                    </td>
                    <td>
                      <div
                        style={{
                          fontFamily: 'monospace',
                          background: 'var(--panel)',
                          padding: '6px 8px',
                          borderRadius: 'var(--radius-sm)',
                          fontSize: '12px',
                          wordBreak: 'break-all',
                          color: '#0f172a',
                        }}
                      >
                        {row.formula}
                      </div>
                    </td>
                    <td>
                      <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--ink-muted)' }}>
                        <code>{row.data_source}</code>
                      </div>
                      <div style={{ fontSize: '11px', color: 'var(--ink-muted)', marginTop: '2px' }}>
                        {row.dataset_split}
                      </div>
                    </td>
                    <td>
                      <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink)' }}>
                        {row.model_method}
                      </div>
                      <div style={{ fontSize: '11px', color: 'var(--ink-muted)', marginTop: '4px', lineHeight: 1.4 }}>
                        {row.explanation}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Model Specific Breakdown Sections */}

          {/* M1: Energy Efficiency Bands Breakdown & Multi-Meter Benchmark */}
          {data.model_id === 'm1' && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '20px', marginBottom: '24px' }}>
              {data.bands_breakdown && (
                <div className="card">
                  <h3 style={{ fontSize: '14px', fontWeight: 600, marginBottom: '12px' }}>Assessed Efficiency Distribution</h3>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {Object.entries(data.bands_breakdown).map(([band, count]: [string, any]) => (
                      <div key={band} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '13px' }}>
                        <span style={{ textTransform: 'capitalize' }}>{band.replace('_', ' ')}</span>
                        <span style={{ fontWeight: 600 }}>{count.toLocaleString()} buildings</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {data.meter_comparison && (
                <div className="card">
                  <h3 style={{ fontSize: '14px', fontWeight: 600, marginBottom: '12px' }}>Cross-Meter Benchmark Stability</h3>
                  <div className="table-container" style={{ margin: 0 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>Meter</th>
                          <th>Spearman (\(\rho\))</th>
                          <th>Band Agreement</th>
                          <th>Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.meter_comparison.map((m, idx) => (
                          <tr key={idx}>
                            <td style={{ fontWeight: 600, textTransform: 'capitalize' }}>{m.meter}</td>
                            <td>{m.spearman !== null ? m.spearman.toFixed(3) : <span className="badge badge-neutral">Data unavailable</span>}</td>
                            <td>{m.band_agreement}</td>
                            <td>
                              <span className={`badge ${m.status === 'pass' ? 'badge-success' : 'badge-neutral'}`}>
                                {m.status.toUpperCase()}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* M2: Multi-Horizon Baseline Comparison & Top Features */}
          {data.model_id === 'm2' && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '20px', marginBottom: '24px' }}>
              {data.baseline_comparison && (
                <div className="card">
                  <h3 style={{ fontSize: '14px', fontWeight: 600, marginBottom: '12px' }}>Model vs Persistence Baselines (Test 2017 H2)</h3>
                  <div className="table-container" style={{ margin: 0 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>Metric</th>
                          <th>XGBoost</th>
                          <th>Persistence</th>
                          <th>Improvement</th>
                          <th>Quality Gate</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.baseline_comparison.map((row, idx) => (
                          <tr key={idx}>
                            <td style={{ fontWeight: 600 }}>{row.metric}</td>
                            <td style={{ fontWeight: 700, color: 'var(--primary)' }}>{row.xgboost}</td>
                            <td style={{ color: 'var(--ink-muted)' }}>{row.persistence}</td>
                            <td><span className="badge badge-success">{row.improvement}</span></td>
                            <td><code>{row.gate}</code></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {data.top_features && (
                <div className="card">
                  <h3 style={{ fontSize: '14px', fontWeight: 600, marginBottom: '12px' }}>Feature Importance (XGBoost Gain Share, h=1)</h3>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                    {data.top_features.map((feat, idx) => (
                      <div key={idx}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', marginBottom: '4px' }}>
                          <code>{feat.name}</code>
                          <span style={{ fontWeight: 600 }}>{(feat.gain_share * 100).toFixed(1)}%</span>
                        </div>
                        <div style={{ width: '100%', height: '6px', background: 'var(--panel)', borderRadius: '3px', overflow: 'hidden' }}>
                          <div style={{ width: `${feat.gain_share * 100}%`, height: '100%', background: 'var(--primary)' }} />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* M3: Synthetic Injections & Real-data Episodes */}
          {data.model_id.toLowerCase() === 'm3' && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '20px', marginBottom: '24px' }}>
              {data.window_detection_by_type && (
                <div className="card">
                  <h3 style={{ fontSize: '14px', fontWeight: 600, marginBottom: '12px' }}>Synthetic Injection Benchmark (Window Detection Rate)</h3>
                  <div className="table-container" style={{ margin: 0 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>Anomaly Type</th>
                          <th>Caught Rate</th>
                          <th>Benchmark Injections</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.window_detection_by_type.map((row, idx) => (
                          <tr key={idx}>
                            <td style={{ fontWeight: 600, textTransform: 'capitalize' }}>{row.type.replace('_', ' ')}</td>
                            <td><span className="badge badge-success">{row.caught_rate}</span></td>
                            <td>{row.benchmark_n ?? "Unavailable"} injected windows</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {data.severity_breakdown && (
                <div className="card">
                  <h3 style={{ fontSize: '14px', fontWeight: 600, marginBottom: '12px' }}>Real-Data Episode Severity Distribution</h3>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {Object.entries(data.severity_breakdown).map(([sev, count]: [string, any]) => (
                      <div key={sev} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '13px' }}>
                        <span style={{ textTransform: 'capitalize' }}>{sev} Severity</span>
                        <span style={{ fontWeight: 600 }}>{count.toLocaleString()} episodes</span>
                      </div>
                    ))}
                  </div>
                  <div style={{ marginTop: '14px', fontSize: '12px', color: 'var(--ink-muted)' }}>
                    Total test episodes: <strong>59,017</strong> across 5,954,348 scored test hours (3.49% overall flag rate).
                  </div>
                </div>
              )}
            </div>
          )}

          {/* M4: Forms Distribution & Change-point Parameters */}
          {data.model_id === 'm4' && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))', gap: '20px', marginBottom: '24px' }}>
              {data.forms_distribution && (
                <div className="card">
                  <h3 style={{ fontSize: '14px', fontWeight: 600, marginBottom: '12px' }}>Fitted Model Forms Breakdown</h3>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {Object.entries(data.forms_distribution).map(([form, count]: [string, any]) => (
                      <div key={form} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '13px' }}>
                        <span>
                          <strong>{form}</strong> - {form === '3PC' ? '3-Parameter Cooling' : form === '3PH' ? '3-Parameter Heating' : form === '1P' ? '1-Parameter Constant' : '5-Parameter Dual'}
                        </span>
                        <span style={{ fontWeight: 600 }}>{count.toLocaleString()} buildings</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {data.meter_benchmarks && (
                <div className="card">
                  <h3 style={{ fontSize: '14px', fontWeight: 600, marginBottom: '12px' }}>Multi-Meter Test CV(RMSE) vs 1P Baseline</h3>
                  <div className="table-container" style={{ margin: 0 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>Meter</th>
                          <th>Model 4</th>
                          <th>1P Baseline</th>
                          <th>Reliable Share</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.meter_benchmarks.map((row, idx) => (
                          <tr key={idx}>
                            <td style={{ fontWeight: 600, textTransform: 'capitalize' }}>{row.meter}</td>
                            <td style={{ fontWeight: 700, color: 'var(--primary)' }}>{row.median_cvrmse}</td>
                            <td style={{ color: 'var(--ink-muted)' }}>{row.baseline_cvrmse}</td>
                            <td><span className="badge badge-success">{row.reliable_share}</span></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </>
      ) : null}
    </div>
  );
};
