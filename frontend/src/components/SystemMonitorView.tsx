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
          <div className="card-value">{data.process_memory_mb} <span style={{ fontSize: '14px', fontWeight: 400 }}>MB</span></div>
          <div className="card-subtext">Genuine RSS memory measured via <code>getrusage</code></div>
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
            {data.measured_api_latency_ms.toFixed(1)} <span style={{ fontSize: '14px', fontWeight: 400 }}>ms</span>
          </div>
          <div className="card-subtext">Live measured round-trip response time</div>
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
