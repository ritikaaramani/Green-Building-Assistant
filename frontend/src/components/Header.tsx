import React from 'react';
import { RefreshCw, CheckCircle2, ShieldCheck } from 'lucide-react';

interface HeaderProps {
  onRefresh: () => void;
  loading: boolean;
  lastUpdated: string;
}

export const Header: React.FC<HeaderProps> = ({ onRefresh, loading, lastUpdated }) => {
  return (
    <header className="top-header">
      <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span
            style={{
              width: '8px',
              height: '8px',
              borderRadius: '50%',
              backgroundColor: 'var(--success)',
              display: 'inline-block',
            }}
          />
          <span style={{ fontSize: '13px', fontWeight: 600, color: 'var(--ink)' }}>
            System Operational
          </span>
        </div>
        <span className="badge badge-neutral">Docker Linux ARM64</span>
        <span className="badge badge-success">
          <ShieldCheck size={12} />
          Quality Gates 100% Passed
        </span>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
        <span style={{ fontSize: '12px', color: 'var(--ink-muted)' }}>
          Updated: {lastUpdated || 'Just now'}
        </span>
        <button
          onClick={onRefresh}
          disabled={loading}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '6px',
            padding: '6px 12px',
            borderRadius: 'var(--radius-sm)',
            border: '1px solid var(--panel-border)',
            background: 'var(--surface)',
            color: 'var(--ink)',
            fontSize: '12px',
            fontWeight: 500,
          }}
        >
          <RefreshCw size={13} className={loading ? 'animate-spin' : ''} />
          <span>Sync</span>
        </button>
      </div>
    </header>
  );
};
