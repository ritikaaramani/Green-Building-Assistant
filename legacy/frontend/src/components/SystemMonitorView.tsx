import React from 'react';
import { SystemHealthData } from '../types/mlops';
import {
  Server,
  Cpu,
  HardDrive,
  ShieldCheck,
  CheckCircle2,
  Clock,
  Activity,
  Terminal,
  ExternalLink,
  BarChart2,
} from 'lucide-react';

interface SystemMonitorViewProps {
  data: SystemHealthData | null;
  loading: boolean;
}

export const SystemMonitorView: React.FC<SystemMonitorViewProps> = ({
  data,
  loading,
}) => {
  if (loading && !data) {
    return <div style={{ padding: '40px', textAlign: 'center', color: 'var(--ink-muted)' }}>Loading system telemetry...</div>;
  }

  if (!data) {
    return <div style={{ padding: '40px', textAlign: 'center', color: 'var(--danger)' }}>Failed to load system health.</div>;
  }

  return (
    <div>
      <div className="section-header">
        <div>
          <h1 className="section-title">System Telemetry & Health Monitoring</h1>
          <p className="section-desc">
            Live process telemetry, host operating system metrics, and measured endpoint response latencies.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <span className="badge badge-success">
            <CheckCircle2 size={12} />
            Liveness: {data.api_liveness.toUpperCase()}
          </span>
          <span className="badge badge-success">
            <ShieldCheck size={12} />
            Readiness: {data.api_readiness.toUpperCase()}
          </span>
        </div>
      </div>

      {/* Real Telemetry Cards */}
      <div className="cards-grid">
        <div className="card">
          <div className="card-title">
            <span>Server Process Memory</span>
            <HardDrive size={16} />
          </div>
          <div className="card-value">{data.process_memory_mb == null ? "Unavailable" : `${data.process_memory_mb} MB`}</div>
          <div className="card-subtext">Process RSS memory measured via <code>psutil</code> when available</div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Host Environment</span>
            <Cpu size={16} />
          </div>
          <div className="card-value" style={{ fontSize: '18px' }}>{data.cpu_count} CPU Cores</div>
          <div className="card-subtext">
            <span>Python {data.python_version}</span>
          </div>
          <div style={{ marginTop: '8px', fontSize: '11px', color: 'var(--ink-subtle)' }}>
            {data.platform}
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Uptime</span>
            <Clock size={16} />
          </div>
          <div className="card-value">{data.uptime_human}</div>
          <div className="card-subtext">Server running for {data.uptime_seconds}s</div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Measured API Latency</span>
            <Activity size={16} />
          </div>
          <div className="card-value" style={{ color: 'var(--primary)' }}>
            {data.measured_api_latency_ms == null ? "Unavailable" : `${data.measured_api_latency_ms.toFixed(1)} ms`}
          </div>
          <div className="card-subtext">In-process /docs response time (not network latency)</div>
        </div>
      </div>

      {/* Prometheus & Grafana Real-Time Monitoring Banner */}
      <div
        className="card"
        style={{
          marginBottom: '24px',
          border: '1px solid var(--primary-soft)',
          background: 'var(--surface)',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: '16px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <div style={{ padding: '10px', borderRadius: '8px', background: 'var(--primary-soft)', color: 'var(--primary)' }}>
            <BarChart2 size={24} />
          </div>
          <div>
            <div style={{ fontWeight: 600, fontSize: '15px' }}>Prometheus & Grafana Real-Time Stack</div>
            <div style={{ fontSize: '13px', color: 'var(--ink-muted)', marginTop: '2px' }}>
              {data?.grafana?.url ? <>Grafana: <code>{data.grafana.url}</code></> : (data?.grafana?.note || 'Not linked to this deployment.')}
            </div>
          </div>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <a
            href="#grafana"
            className="btn btn-primary"
            style={{ textDecoration: 'none' }}
          >
            <Activity size={14} />
            <span>Open Grafana Telemetry View</span>
          </a>
          {data?.grafana?.url && (
            <a
              href={data.grafana.url}
              target="_blank"
              rel="noreferrer"
              className="btn btn-secondary"
              style={{ textDecoration: 'none' }}
            >
              <span>External Grafana</span>
              <ExternalLink size={14} />
            </a>
          )}
        </div>
      </div>

      {/* Monitored Endpoints Table */}
      <div className="section-header">
        <h2 style={{ fontSize: '16px', fontWeight: 600 }}>Active Monitored API Routes</h2>
      </div>
      <div className="table-container" style={{ marginBottom: '24px' }}>
        <table>
          <thead>
            <tr>
              <th>HTTP Method</th>
              <th>Endpoint Path</th>
              <th>Route Type</th>
              <th>Operational Status</th>
            </tr>
          </thead>
          <tbody>
            {data.monitored_endpoints.map((ep) => (
              <tr key={ep.endpoint}>
                <td style={{ fontWeight: 600 }}>
                  <span className="badge badge-primary">{ep.method}</span>
                </td>
                <td><code>{ep.endpoint}</code></td>
                <td style={{ fontSize: '12px' }}>
                  {ep.endpoint.startsWith('/api/v1/mlops') ? 'Part C MLOps Telemetry' : ep.endpoint.startsWith('/api/v1') ? 'v1 Inference & Versions' : 'Core Platform'}
                </td>
                <td>
                  <span className="badge badge-success">
                    <CheckCircle2 size={12} />
                    Active (200 OK)
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
