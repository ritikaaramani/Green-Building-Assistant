import React from 'react';
import {
  Layers,
  Activity,
  GitBranch,
  BarChart2,
  Server,
  Zap,
  Shield,
  ExternalLink,
  ListChecks,
} from 'lucide-react';
import { SITE_URL } from '../config';

interface SidebarProps {
  activeTab: string;
  onSelectTab: (tab: string) => void;
}

export const Sidebar: React.FC<SidebarProps> = ({ activeTab, onSelectTab }) => {
  const backendUrl = SITE_URL;

  const navItems = [
    { id: 'lifecycle', label: 'MLOps Lifecycle', icon: <ListChecks size={18} /> },
    { id: 'pipeline', label: 'Pipeline Overview', icon: <Layers size={18} /> },
    { id: 'drift', label: 'Drift Monitoring', icon: <Activity size={18} /> },
    { id: 'versioning', label: 'Model Versioning', icon: <GitBranch size={18} /> },
    { id: 'performance', label: 'Model Performance', icon: <BarChart2 size={18} /> },
    { id: 'governance', label: 'Governance & Audits', icon: <Shield size={18} /> },
    { id: 'system', label: 'System Monitoring', icon: <Server size={18} /> },
    { id: 'grafana', label: 'Grafana & Telemetry', icon: <Activity size={18} /> },
  ];

  return (
    <aside className="sidebar">
      <div className="brand-section">
        <div className="brand-icon">
          <Zap size={22} />
        </div>
        <div>
          <div className="brand-title">Green Building</div>
          <div className="brand-subtitle">MLOps Platform</div>
        </div>
      </div>

      <div className="nav-group-title">MLOps Lifecycle</div>
      <nav style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
        {navItems.map((item) => (
          <button
            key={item.id}
            className={`nav-item ${activeTab === item.id ? 'active' : ''}`}
            onClick={() => onSelectTab(item.id)}
          >
            {item.icon}
            <span>{item.label}</span>
          </button>
        ))}
      </nav>

      <div className="nav-group-title" style={{ marginTop: '28px' }}>
        Try The Models
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
        <a
          href={`${backendUrl}/#building`}
          target="_blank"
          rel="noreferrer"
          className="nav-item"
          style={{ justifyContent: 'space-between' }}
        >
          <span>Choose a building</span>
          <ExternalLink size={14} />
        </a>

        {[
          { id: 'm1', label: 'M1 Efficiency' },
          { id: 'm2', label: 'M2 Prediction' },
          { id: 'm3', label: 'M3 Anomalies' },
          { id: 'm4', label: 'M4 Performance' },
        ].map((m) => (
          <div
            key={m.id}
            className={`nav-item ${activeTab === m.id ? 'active' : ''}`}
            style={{ justifyContent: 'space-between', paddingRight: '8px' }}
          >
            <button
              onClick={() => onSelectTab(m.id)}
              style={{
                background: 'none',
                border: 'none',
                color: 'inherit',
                font: 'inherit',
                textAlign: 'left',
                flex: 1,
                padding: 0,
                display: 'flex',
                alignItems: 'center',
              }}
            >
              <span>{m.label}</span>
            </button>
            <a
              href={`${backendUrl}/#${m.id}`}
              target="_blank"
              rel="noreferrer"
              title={`Open ${m.label} on Phase 1 Site`}
              style={{
                color: activeTab === m.id ? 'var(--primary)' : 'var(--ink-subtle)',
                display: 'flex',
                alignItems: 'center',
                padding: '2px 4px',
              }}
              onClick={(e) => e.stopPropagation()}
            >
              <ExternalLink size={13} />
            </a>
          </div>
        ))}

        <a
          href={`${backendUrl}/present#10`}
          target="_blank"
          rel="noreferrer"
          className="nav-item"
          style={{ justifyContent: 'space-between' }}
        >
          <span>Phase 1 Review</span>
          <ExternalLink size={14} />
        </a>
      </div>

      <div style={{ marginTop: 'auto', paddingTop: '16px', borderTop: '1px solid var(--panel-border)' }}>
        <div style={{ fontSize: '11px', color: 'var(--ink-subtle)', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <span>Phase 3 Part C</span>
          <span className="badge badge-primary">v1.1.0 Truthful</span>
        </div>
      </div>
    </aside>
  );
};
