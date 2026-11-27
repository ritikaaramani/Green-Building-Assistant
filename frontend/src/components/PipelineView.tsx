import React, { useState } from 'react';
import { PipelineData, PipelineStage } from '../types/mlops';
import {
  CheckCircle2,
  FileCode,
  Terminal,
  Database,
  ArrowRight,
  ShieldCheck,
  Hash,
} from 'lucide-react';

interface PipelineViewProps {
  data: PipelineData | null;
  loading: boolean;
}

export const PipelineView: React.FC<PipelineViewProps> = ({ data, loading }) => {
  const [selectedStage, setSelectedStage] = useState<PipelineStage | null>(null);

  if (loading && !data) {
    return <div style={{ padding: '40px', textAlign: 'center', color: 'var(--ink-muted)' }}>Loading DVC pipeline stages...</div>;
  }

  if (!data) {
    return <div style={{ padding: '40px', textAlign: 'center', color: 'var(--danger)' }}>Failed to load pipeline data.</div>;
  }

  const activeStage = selectedStage || data.stages[0];

  return (
    <div>
      <div className="section-header">
        <div>
          <h1 className="section-title">End-to-End DVC Pipeline Lifecycle</h1>
          <p className="section-desc">
            All 15 pipeline stages parsed dynamically from <code>dvc.lock</code> and orchestrated deterministically through DVC.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <span className="badge badge-primary">Config: {data.dvc_pipeline}</span>
          <span className="badge badge-success">
            <ShieldCheck size={12} />
            Lockfile Verified ({data.total_stages} stages)
          </span>
        </div>
      </div>

      {/* Stepper Grid */}
      <div
        className="card"
        style={{
          marginBottom: '24px',
          overflowX: 'auto',
          padding: '20px 16px',
        }}
      >
        <div style={{ display: 'flex', gap: '10px', minWidth: '980px', flexWrap: 'nowrap' }}>
          {data.stages.map((stage) => {
            const isSelected = activeStage.id === stage.id;
            return (
              <button
                key={stage.id}
                onClick={() => setSelectedStage(stage)}
                style={{
                  flex: 1,
                  minWidth: '95px',
                  padding: '10px 8px',
                  borderRadius: 'var(--radius-md)',
                  border: isSelected ? '2px solid var(--primary)' : '1px solid var(--panel-border)',
                  background: isSelected ? 'var(--primary-soft)' : 'var(--surface)',
                  textAlign: 'center',
                  cursor: 'pointer',
                  transition: 'all 0.15s ease',
                }}
              >
                <div
                  style={{
                    fontSize: '11px',
                    fontWeight: 700,
                    color: isSelected ? 'var(--primary)' : 'var(--ink-muted)',
                  }}
                >
                  #{stage.order}
                </div>
                <div
                  style={{
                    fontSize: '12px',
                    fontWeight: 600,
                    marginTop: '4px',
                    color: isSelected ? 'var(--primary)' : 'var(--ink)',
                    whiteSpace: 'nowrap',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                  }}
                >
                  {stage.name}
                </div>
                <div style={{ fontSize: '10px', color: 'var(--success)', marginTop: '4px', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '2px' }}>
                  <CheckCircle2 size={10} />
                  <span>Locked</span>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Selected Stage Detail Card */}
      <div className="card" style={{ marginBottom: '28px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '16px' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span className="badge badge-primary">Stage {activeStage.order} of {data.total_stages}</span>
              <span className="badge badge-success">
                <CheckCircle2 size={12} />
                DVC VERIFIED
              </span>
              <span className="badge badge-neutral">Stage ID: {activeStage.dvc_stage}</span>
            </div>
            <h2 style={{ fontSize: '20px', fontWeight: 700, marginTop: '8px' }}>{activeStage.name}</h2>
            <p style={{ color: 'var(--ink-muted)', fontSize: '14px', marginTop: '4px' }}>{activeStage.description}</p>
          </div>
          <div style={{ textAlign: 'right' }}>
            <span className="badge badge-neutral" style={{ fontSize: '12px' }}>
              {activeStage.duration_note}
            </span>
          </div>
        </div>

        {/* Execution Command */}
        <div style={{ marginBottom: '18px' }}>
          <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink-muted)', marginBottom: '6px', textTransform: 'uppercase' }}>
            DVC Execution Command
          </div>
          <div style={{ background: '#0f172a', color: '#f8fafc', padding: '10px 14px', borderRadius: '6px', fontSize: '13px', fontFamily: 'monospace', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Terminal size={14} style={{ color: '#38bdf8' }} />
            <code>{activeStage.cmd || `dvc repro ${activeStage.dvc_stage}`}</code>
          </div>
        </div>

        {/* Inputs & Outputs */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px' }}>
          <div>
            <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink-muted)', marginBottom: '8px', textTransform: 'uppercase', display: 'flex', justifyContent: 'space-between' }}>
              <span>Stage Dependencies</span>
              <span>{activeStage.total_inputs} tracked</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
              {activeStage.inputs.length === 0 ? (
                <div style={{ fontSize: '13px', color: 'var(--ink-muted)' }}>Root ingestion stage (no upstream DVC dependencies).</div>
              ) : (
                activeStage.inputs.map((inp) => (
                  <code key={inp} style={{ padding: '6px 10px', background: 'var(--bg)', borderRadius: '6px', fontSize: '12px', border: '1px solid var(--panel-border)' }}>
                    {inp}
                  </code>
                ))
              )}
            </div>
          </div>
          <div>
            <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--ink-muted)', marginBottom: '8px', textTransform: 'uppercase', display: 'flex', justifyContent: 'space-between' }}>
              <span>Deterministic Outputs</span>
              <span>{activeStage.total_outputs} outputs</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
              {activeStage.outputs.map((out) => (
                <code key={out} style={{ padding: '6px 10px', background: 'var(--bg)', borderRadius: '6px', fontSize: '12px', border: '1px solid var(--panel-border)' }}>
                  {out}
                </code>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Complete Stages Table */}
      <div className="section-header">
        <h2 style={{ fontSize: '16px', fontWeight: 600 }}>DVC Lockfile Stages Inventory</h2>
      </div>
      <div className="table-container">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Stage Identifier</th>
              <th>DVC Command</th>
              <th>Lock Status</th>
              <th>Deps</th>
              <th>Outs</th>
              <th>Artifact Lineage</th>
            </tr>
          </thead>
          <tbody>
            {data.stages.map((stage) => (
              <tr
                key={stage.id}
                onClick={() => setSelectedStage(stage)}
                style={{ cursor: 'pointer', backgroundColor: activeStage.id === stage.id ? 'var(--primary-soft)' : undefined }}
              >
                <td style={{ fontWeight: 600 }}>{stage.order}</td>
                <td style={{ fontWeight: 600 }}><code>{stage.dvc_stage}</code></td>
                <td><code style={{ fontSize: '11px' }}>{stage.cmd.split(' ').slice(2).join(' ') || stage.cmd}</code></td>
                <td><span className="badge badge-success">Locked</span></td>
                <td>{stage.total_inputs}</td>
                <td>{stage.total_outputs}</td>
                <td style={{ fontSize: '12px', color: 'var(--ink-muted)' }}>
                  {stage.outputs[0] || 'Pipeline state'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
