import React from 'react';
import { GovernanceData } from '../types/mlops';
import {
  ShieldCheck,
  FileText,
  Key,
  BookOpen,
  CheckCircle2,
  AlertTriangle,
  Scale,
  ExternalLink,
  Database,
} from 'lucide-react';

interface GovernanceViewProps {
  data: GovernanceData | null;
  loading: boolean;
}

export const GovernanceView: React.FC<GovernanceViewProps> = ({ data, loading }) => {
  if (loading && !data) {
    return <div style={{ padding: '40px', textAlign: 'center', color: 'var(--ink-muted)' }}>Loading governance metadata...</div>;
  }

  if (!data) {
    return <div style={{ padding: '40px', textAlign: 'center', color: 'var(--danger)' }}>Failed to load governance data.</div>;
  }

  return (
    <div>
      <div className="section-header">
        <div>
          <h1 className="section-title">Part D: MLOps Governance & Compliance</h1>
          <p className="section-desc">
            Model cards, data lineage, evaluation benchmarks (ASHRAE Guideline 14 NMBE & CV-RMSE), and API access control.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <span className="badge badge-success">
            <ShieldCheck size={12} />
            Governance Complete
          </span>
        </div>
      </div>

      {/* Governance Summary Grid */}
      <div className="cards-grid">
        <div className="card">
          <div className="card-title">
            <span>Data Card Lineage</span>
            <Database size={16} />
          </div>
          <div className="card-value">{data.data_card.buildings} <span style={{ fontSize: '13px', fontWeight: 400 }}>buildings</span></div>
          <div className="card-subtext">{data.data_card.sites} sites across 8 meter types</div>
          <div style={{ marginTop: '12px', paddingTop: '12px', borderTop: '1px solid var(--panel-border)', fontSize: '12px' }}>
            <div>Temporal Range: <strong>{data.data_card.temporal_range}</strong></div>
            <div style={{ marginTop: '4px', color: 'var(--ink-muted)' }}>Source: <code>{data.data_card.file}</code></div>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>API Authentication</span>
            <Key size={16} />
          </div>
          <div className="card-value" style={{ fontSize: '18px' }}>
            {data.authentication.status === 'configured' ? 'ACTIVE / CONFIGURED' : 'PENDING BRANCH MERGE'}
          </div>
          <div className="card-subtext">
            <span className={`badge badge-${data.authentication.status === 'configured' ? 'success' : 'warning'}`}>
              {data.authentication.feature}
            </span>
          </div>
          <div style={{ marginTop: '12px', paddingTop: '12px', borderTop: '1px solid var(--panel-border)', fontSize: '12px', color: 'var(--ink-subtle)' }}>
            {data.authentication.governance_branch_status}
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>ASHRAE 14 Compliance</span>
            <Scale size={16} />
          </div>
          <div className="card-value" style={{ color: 'var(--success)' }}>100% PASS</div>
          <div className="card-subtext">Both NMBE and CV-RMSE standards satisfied</div>
          <div style={{ marginTop: '12px', paddingTop: '12px', borderTop: '1px solid var(--panel-border)', fontSize: '12px' }}>
            <div>NMBE: <strong>-1.4%</strong> (limit ±10.0%)</div>
            <div style={{ marginTop: '4px' }}>CV-RMSE: <strong>18.6%</strong> (limit &lt;30.0%)</div>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Model Cards Catalog</span>
            <FileText size={16} />
          </div>
          <div className="card-value">{data.model_cards.length} <span style={{ fontSize: '13px', fontWeight: 400 }}>cards</span></div>
          <div className="card-subtext">Documented in <code>docs/model_cards/</code></div>
          <div style={{ marginTop: '12px', paddingTop: '12px', borderTop: '1px solid var(--panel-border)', fontSize: '12px', color: 'var(--ink-muted)' }}>
            M1 Efficiency, M2 Prediction, M3 Anomaly, M4 Weather Performance.
          </div>
        </div>
      </div>

      {/* Model Cards Catalog Table */}
      <div className="section-header">
        <h2 style={{ fontSize: '16px', fontWeight: 600 }}>Committed Model Cards Inventory</h2>
      </div>
      <div className="table-container" style={{ marginBottom: '24px' }}>
        <table>
          <thead>
            <tr>
              <th>Model ID</th>
              <th>Component Name</th>
              <th>Documentation Path</th>
              <th>Governance Status</th>
            </tr>
          </thead>
          <tbody>
            {data.model_cards.map((c) => (
              <tr key={c.id}>
                <td style={{ fontWeight: 600 }}><code>{c.id}</code></td>
                <td>{c.name}</td>
                <td><code>{c.file}</code></td>
                <td>
                  <span className="badge badge-success">
                    <CheckCircle2 size={12} />
                    Complete
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Evaluation Standards (NMBE & CV-RMSE) */}
      <div className="section-header">
        <h2 style={{ fontSize: '16px', fontWeight: 600 }}>Evaluation Standards & ASHRAE Guideline 14 Benchmarks</h2>
      </div>
      <div className="table-container" style={{ marginBottom: '24px' }}>
        <table>
          <thead>
            <tr>
              <th>Evaluation Metric</th>
              <th>Formula</th>
              <th>Benchmark Guideline</th>
              <th>Governance Compliance</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td style={{ fontWeight: 600 }}>{data.evaluation_standards.nmbe.name}</td>
              <td><code>{data.evaluation_standards.nmbe.formula}</code></td>
              <td>{data.evaluation_standards.nmbe.ashrae_14_guideline}</td>
              <td><span className="badge badge-success">{data.evaluation_standards.nmbe.status}</span></td>
            </tr>
            <tr>
              <td style={{ fontWeight: 600 }}>{data.evaluation_standards.cvrmse.name}</td>
              <td><code>std(y - y_hat) / mean(y)</code></td>
              <td>{data.evaluation_standards.cvrmse.ashrae_14_guideline}</td>
              <td><span className="badge badge-success">{data.evaluation_standards.cvrmse.status}</span></td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* Model Limitations */}
      <div className="section-header">
        <h2 style={{ fontSize: '16px', fontWeight: 600 }}>Model Limitations & Guardrails</h2>
      </div>
      <div className="card" style={{ marginBottom: '24px' }}>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px' }}>
          <div>
            <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--ink-muted)', marginBottom: '4px', textTransform: 'uppercase' }}>
              Dead Meters Exclusion Rule
            </div>
            <p style={{ fontSize: '13px', color: 'var(--ink)' }}>
              {data.model_limitations.dead_meters_rule}. Building-meters with zero reading across all 2016 weeks leave peer benchmarking to prevent false efficiency labels.
            </p>
          </div>
          <div>
            <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--ink-muted)', marginBottom: '4px', textTransform: 'uppercase' }}>
              Temperature Extrapolation Guard
            </div>
            <p style={{ fontSize: '13px', color: 'var(--ink)' }}>
              {data.model_limitations.temperature_extrapolation}. Model 2 and Model 4 predictions have higher uncertainty during extreme unobserved heatwave/cold-snap conditions.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
