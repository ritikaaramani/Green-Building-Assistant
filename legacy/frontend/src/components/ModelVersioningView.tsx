import React, { useState } from 'react';
import { VersioningData, RollbackResult } from '../types/mlops';
import { mlopsApi } from '../services/api';
import {
  GitBranch,
  ShieldCheck,
  CheckCircle2,
  ExternalLink,
  RotateCcw,
  Clock,
  AlertTriangle,
  History,
} from 'lucide-react';

interface ModelVersioningViewProps {
  data: VersioningData | null;
  loading: boolean;
  onRefresh: () => void;
}

export const ModelVersioningView: React.FC<ModelVersioningViewProps> = ({
  data,
  loading,
  onRefresh,
}) => {
  const [selectedModel, setSelectedModel] = useState<string>('gba-efficiency');
  const [rollbackReason, setRollbackReason] = useState<string>('Demonstration rollback in safe dry-run mode');
  const [rollingBack, setRollingBack] = useState<boolean>(false);
  const [rollbackResult, setRollbackResult] = useState<RollbackResult | null>(null);
  const [showModal, setShowModal] = useState<boolean>(false);

  if (loading && !data) {
    return <div style={{ padding: '40px', textAlign: 'center', color: 'var(--ink-muted)' }}>Loading registry and versioning...</div>;
  }

  if (!data) {
    return <div style={{ padding: '40px', textAlign: 'center', color: 'var(--danger)' }}>Failed to load versioning data.</div>;
  }

  const handleRollback = async () => {
    setRollingBack(true);
    try {
      const res = await mlopsApi.executeRollback(selectedModel, rollbackReason);
      setRollbackResult(res);
      onRefresh();
    } catch (err: any) {
      alert(`Rollback failed: ${err.message}`);
    } finally {
      setRollingBack(false);
    }
  };

  return (
    <div>
      <div className="section-header">
        <div>
          <h1 className="section-title">Model Versioning & Registry (Part B)</h1>
          <p className="section-desc">
            Artifact registry with Weights & Biases (W&B) and committed audit history in <code>reports/phase3/model_versions.json</code>.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <span className="badge badge-success">
            <ShieldCheck size={12} />
            {data.production_safeguard}
          </span>
          <button
            onClick={() => setShowModal(true)}
            style={{
              padding: '6px 12px',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--panel-border)',
              background: 'var(--primary)',
              color: 'white',
              fontSize: '12px',
              fontWeight: 600,
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
            }}
          >
            <RotateCcw size={13} />
            <span>Dry-Run Rollback</span>
          </button>
        </div>
      </div>

      {/* Production Models Cards */}
      <div className="section-header">
        <h2 style={{ fontSize: '16px', fontWeight: 600 }}>Recorded Production Registry Aliases</h2>
      </div>
      <div className="cards-grid">
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
            <span className="badge badge-success">production</span>
            <span className="badge badge-primary">{data.active_production['gba-prediction'] || 'Not recorded'}</span>
          </div>
          <div style={{ fontSize: '15px', fontWeight: 700 }}>M2 Energy Prediction</div>
          <div style={{ fontSize: '12px', color: 'var(--ink-muted)', marginTop: '2px' }}><code>gba-prediction</code></div>
          <div style={{ marginTop: '10px', fontSize: '12px', color: 'var(--ink-subtle)' }}>
            Restored to v0 after v2 new_equipment retrain demo (safeguard satisfied).
          </div>
        </div>

        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
            <span className="badge badge-success">production</span>
            <span className="badge badge-primary">{data.active_production['gba-efficiency'] || 'Not recorded'}</span>
          </div>
          <div style={{ fontSize: '15px', fontWeight: 700 }}>M1 Efficiency Benchmark</div>
          <div style={{ fontSize: '12px', color: 'var(--ink-muted)', marginTop: '2px' }}><code>gba-efficiency</code></div>
          <div style={{ marginTop: '10px', fontSize: '12px', color: 'var(--ink-subtle)' }}>
            Promoted to v1 (dead or zero meters excluded from peer groups).
          </div>
        </div>

        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
            <span className="badge badge-success">production</span>
            <span className="badge badge-primary">{data.active_production['gba-anomaly'] || 'Not recorded'}</span>
          </div>
          <div style={{ fontSize: '15px', fontWeight: 700 }}>M3 Anomaly Detection</div>
          <div style={{ fontSize: '12px', color: 'var(--ink-muted)', marginTop: '2px' }}><code>gba-anomaly</code></div>
          <div style={{ marginTop: '10px', fontSize: '12px', color: 'var(--ink-subtle)' }}>
            Phase 1 model; baseline detector for electricity.
          </div>
        </div>

        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
            <span className="badge badge-success">production</span>
            <span className="badge badge-primary">{data.active_production['gba-performance'] || 'Not recorded'}</span>
          </div>
          <div style={{ fontSize: '15px', fontWeight: 700 }}>M4 Weather Performance</div>
          <div style={{ fontSize: '12px', color: 'var(--ink-muted)', marginTop: '2px' }}><code>gba-performance</code></div>
          <div style={{ marginTop: '10px', fontSize: '12px', color: 'var(--ink-subtle)' }}>
            Change-point model; electricity baseload and slopes.
          </div>
        </div>
      </div>

      {/* Genuine Version History Table (25 real records) */}
      <div className="section-header" style={{ marginTop: '24px' }}>
        <h2 style={{ fontSize: '16px', fontWeight: 600 }}>All Registered Version Records ({data.total_versions})</h2>
      </div>
      <div className="table-container" style={{ marginBottom: '28px' }}>
        <table>
          <thead>
            <tr>
              <th>Model Collection</th>
              <th>Version</th>
              <th>Status</th>
              <th>W&B Version</th>
              <th>Dataset / Scenario</th>
              <th>Git Commit</th>
              <th>Created Date</th>
              <th>Promoted By</th>
            </tr>
          </thead>
          <tbody>
            {data.versions.map((v, i) => (
              <tr key={`${v.model}-${v.label}-${i}`}>
                <td style={{ fontWeight: 600 }}><code>{v.model}</code></td>
                <td><span className="badge badge-primary">{v.label}</span></td>
                <td>
                  {v.status === 'production' && <span className="badge badge-success">production</span>}
                  {v.status === 'candidate' && <span className="badge badge-neutral">candidate</span>}
                  {v.status === 'rolled_back' && <span className="badge badge-danger">rolled_back</span>}
                  {v.status === 'archived' && <span className="badge badge-neutral">archived</span>}
                </td>
                <td>{v.wandb_version || 'local'}</td>
                <td style={{ fontSize: '12px' }}>{v.trained_on.scenario || v.trained_on.dataset}</td>
                <td><code>{v.git_sha ? v.git_sha.slice(0, 7) : '—'}</code></td>
                <td>{v.created_at && Number.isFinite(Date.parse(v.created_at)) ? new Date(v.created_at).toLocaleDateString() : "Not recorded"}</td>
                <td style={{ fontSize: '12px' }}>{v.promoted_by || '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Audit Events Log */}
      <div className="section-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <History size={18} />
          <h2 style={{ fontSize: '16px', fontWeight: 600 }}>Part B Registry Audit Trail (Last 10 Events)</h2>
        </div>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', marginBottom: '28px' }}>
        {data.audit_events.map((evt, i) => (
          <div
            key={i}
            className="card"
            style={{
              padding: '14px 18px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              background: 'var(--surface)',
            }}
          >
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <span className={`badge badge-${evt.action === 'rollback' ? 'danger' : evt.action === 'promote' ? 'success' : 'neutral'}`}>
                  {(evt.action || evt.event || 'EVENT').toUpperCase()}
                </span>
                {evt.model && <code>{evt.model}</code>}
                {evt.label && <span className="badge badge-primary">{evt.label}</span>}
                {evt.from_label && evt.to_label && (
                  <span style={{ fontSize: '12px', color: 'var(--ink-muted)' }}>
                    ({evt.from_label} → {evt.to_label})
                  </span>
                )}
                {evt.by && <span style={{ fontSize: '12px', fontWeight: 500 }}>by {evt.by}</span>}
                {evt.dry_run && <span className="badge badge-warning">dry-run</span>}
              </div>
              <div style={{ fontSize: '13px', color: 'var(--ink-muted)', marginTop: '4px' }}>
                {evt.reason}
              </div>
            </div>
            {evt.at && (
              <span style={{ fontSize: '12px', color: 'var(--ink-subtle)', whiteSpace: 'nowrap' }}>
                {new Date(evt.at).toLocaleDateString()}
              </span>
            )}
          </div>
        ))}
      </div>

      {/* Rollback Modal */}
      {showModal && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(0,0,0,0.5)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 100,
          }}
        >
          <div className="card" style={{ width: '520px', maxWidth: '90%', padding: '24px' }}>
            <h3 style={{ fontSize: '18px', fontWeight: 700, marginBottom: '8px' }}>
              Execute Safe Dry-Run Rollback
            </h3>
            <p style={{ fontSize: '13px', color: 'var(--ink-muted)', marginBottom: '16px' }}>
              Runs the same steps as <code>scripts/rollback.py</code> (<code>src.green_building.versioning</code>) as a dry run: the result is written to a demo copy of the version history. No W&amp;B alias moves and the committed history is unchanged. Asks for the API key once.
            </p>

            <div style={{ marginBottom: '14px' }}>
              <label style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink)', display: 'block', marginBottom: '6px' }}>
                Select Collection:
              </label>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                style={{
                  width: '100%',
                  padding: '8px',
                  borderRadius: '6px',
                  border: '1px solid var(--panel-border)',
                  fontSize: '13px',
                }}
              >
                <option value="gba-efficiency">gba-efficiency (Active: v1, Target: v0)</option>
                <option value="gba-prediction">gba-prediction (Active: v0, Already Restored)</option>
              </select>
            </div>

            <div style={{ marginBottom: '16px' }}>
              <label style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink)', display: 'block', marginBottom: '6px' }}>
                Audit Reason:
              </label>
              <input
                type="text"
                value={rollbackReason}
                onChange={(e) => setRollbackReason(e.target.value)}
                style={{
                  width: '100%',
                  padding: '8px',
                  borderRadius: '6px',
                  border: '1px solid var(--panel-border)',
                  fontSize: '13px',
                }}
              />
            </div>

            {rollbackResult && (
              <div style={{ padding: '10px 12px', background: 'var(--panel)', borderRadius: '6px', marginBottom: '16px', fontSize: '12px' }}>
                <strong>Result:</strong> {rollbackResult.status === 'already_restored' ? rollbackResult.message : `Rolled back ${rollbackResult.rolled_back_version} -> restored ${rollbackResult.restored_version} (dry-run)`}
              </div>
            )}

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px' }}>
              <button
                onClick={() => { setShowModal(false); setRollbackResult(null); }}
                style={{ padding: '8px 14px', borderRadius: '6px', border: '1px solid var(--panel-border)', background: 'var(--surface)' }}
              >
                Close
              </button>
              <button
                onClick={handleRollback}
                disabled={rollingBack}
                style={{ padding: '8px 16px', borderRadius: '6px', border: 'none', background: 'var(--danger)', color: 'white', fontWeight: 600 }}
              >
                {rollingBack ? 'Executing...' : 'Run Dry-Run Rollback'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
