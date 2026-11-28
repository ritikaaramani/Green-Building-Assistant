import React, { useState } from 'react';
import { SystemHealthData } from '../types/mlops';
import { API_ORIGIN } from '../config';
import {
  ExternalLink,
  Activity,
  Server,
  Cpu,
  HardDrive,
  BarChart2,
  CheckCircle2,
  RefreshCw,
  Info,
  Maximize2,
  Sliders,
} from 'lucide-react';

interface GrafanaMonitorViewProps {
  systemData: SystemHealthData | null;
  loading: boolean;
  onRefresh: () => void;
}

export const GrafanaMonitorView: React.FC<GrafanaMonitorViewProps> = ({
  systemData,
  loading,
  onRefresh,
}) => {
  const [selectedDashboard, setSelectedDashboard] = useState<string>('gba-api-performance');
  const [timeRange, setTimeRange] = useState<string>('now-15m');
  const [isIframeLoaded, setIsIframeLoaded] = useState<boolean>(true);

  // URLs come from the API (GBA_GRAFANA_URL / GBA_PROMETHEUS_URL); none are guessed from this page's host.
  const grafanaBaseUrl = systemData?.grafana?.url || '';
  const prometheusBaseUrl = systemData?.prometheus?.url || '';
  const nodeExporterBaseUrl = prometheusBaseUrl;
  const metricsEndpointUrl = `${API_ORIGIN}/metrics`;

  const dashboards = [
    {
      uid: 'gba-api-performance',
      title: 'API Performance & Latency',
      desc: 'HTTP throughput (req/s), latency percentiles (p50, p95, p99), error rates, and endpoint breakdowns.',
      icon: <Activity size={18} />,
    },
    {
      uid: 'gba-infrastructure',
      title: 'Infrastructure & Host',
      desc: 'Container VM CPU active timeline, RAM allocation (Used vs Available), Disk usage %, and network I/O.',
      icon: <Cpu size={18} />,
    },
    {
      uid: 'gba-docker-containers',
      title: 'Docker Process Telemetry',
      desc: 'Genuine process resident memory (RSS MB), process CPU usage, open file descriptors, and uptime.',
      icon: <Server size={18} />,
    },
    {
      uid: 'gba-ml-application',
      title: 'ML Application & Inference',
      desc: 'Real-time prediction requests by model (M1–M4), inference latency by horizon, and counterfactual runs.',
      icon: <BarChart2 size={18} />,
    },
  ];

  const currentDashboard = dashboards.find((d) => d.uid === selectedDashboard) || dashboards[0];
  const iframeSrc = `${grafanaBaseUrl}/d/${selectedDashboard}?orgId=1&kiosk=tv&from=${timeRange}&to=now&theme=dark`;

  if (!grafanaBaseUrl) {
    return (
      <div>
        <div className="section-header">
          <div>
            <h1 className="section-title">Prometheus & Grafana</h1>
            <p className="section-desc">Request metrics are exported by the API; the Prometheus and Grafana servers are a local docker-compose add-on.</p>
          </div>
        </div>
        <div className="card" style={{ marginBottom: '16px' }}>
          <div className="card-title"><span>Status in this deployment</span><span className="badge"><Info size={12} /> {systemData?.grafana?.status || 'unknown'}</span></div>
          <div className="card-subtext" style={{ marginTop: '8px' }}>
            {systemData?.grafana?.note || 'Grafana is not linked to this deployment.'}
          </div>
        </div>
        <div className="card">
          <div className="card-title"><span>FastAPI Prometheus metrics</span></div>
          <div className="card-value" style={{ fontSize: '16px', marginTop: '6px' }}><code>GET /metrics</code></div>
          <div className="card-subtext" style={{ marginTop: '8px' }}>
            <a href={metricsEndpointUrl} target="_blank" rel="noreferrer" style={{ color: 'var(--primary)', textDecoration: 'none', display: 'flex', alignItems: 'center', gap: '4px' }}>
              <span>View raw metrics</span><ExternalLink size={12} />
            </a>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div>
      <div className="section-header">
        <div>
          <h1 className="section-title">Prometheus & Grafana Real-Time Monitoring</h1>
          <p className="section-desc">
            Continuous real-time infrastructure, container process metrics, and ML application telemetry powered by Prometheus and Grafana.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <button className="btn btn-secondary" onClick={onRefresh} disabled={loading}>
            <RefreshCw size={14} className={loading ? 'spin' : ''} />
            <span>Refresh Telemetry</span>
          </button>
          <a
            href={grafanaBaseUrl}
            target="_blank"
            rel="noreferrer"
            className="btn btn-primary"
            style={{ textDecoration: 'none' }}
          >
            <span>Open Grafana App</span>
            <ExternalLink size={14} />
          </a>
        </div>
      </div>

      {/* Service Connectivity Indicators */}
      <div className="cards-grid" style={{ marginBottom: '24px' }}>
        <div className="card">
          <div className="card-title">
            <span>FastAPI Prometheus Metrics</span>
            <span className="badge badge-success"><CheckCircle2 size={12} /> Active</span>
          </div>
          <div className="card-value" style={{ fontSize: '16px', marginTop: '6px' }}>
            <code>GET /metrics</code>
          </div>
          <div className="card-subtext" style={{ marginTop: '8px' }}>
            <a href={metricsEndpointUrl} target="_blank" rel="noreferrer" style={{ color: 'var(--primary)', textDecoration: 'none', display: 'flex', alignItems: 'center', gap: '4px' }}>
              <span>View Raw Metrics</span>
              <ExternalLink size={12} />
            </a>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Prometheus TSDB Engine</span>
            <span className="badge badge-success"><CheckCircle2 size={12} /> 9090</span>
          </div>
          <div className="card-value" style={{ fontSize: '16px', marginTop: '6px' }}>
            Scrape: 5s Interval
          </div>
          <div className="card-subtext" style={{ marginTop: '8px' }}>
            <a href={prometheusBaseUrl} target="_blank" rel="noreferrer" style={{ color: 'var(--primary)', textDecoration: 'none', display: 'flex', alignItems: 'center', gap: '4px' }}>
              <span>Prometheus UI & Targets</span>
              <ExternalLink size={12} />
            </a>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Grafana Provisioning</span>
            <span className="badge badge-success"><CheckCircle2 size={12} /> 3000</span>
          </div>
          <div className="card-value" style={{ fontSize: '16px', marginTop: '6px' }}>
            4 Dashboards Provisioned
          </div>
          <div className="card-subtext" style={{ marginTop: '8px' }}>
            <a href={`${grafanaBaseUrl}/dashboards`} target="_blank" rel="noreferrer" style={{ color: 'var(--primary)', textDecoration: 'none', display: 'flex', alignItems: 'center', gap: '4px' }}>
              <span>All Dashboards</span>
              <ExternalLink size={12} />
            </a>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Node Exporter</span>
            <span className="badge badge-success"><CheckCircle2 size={12} /> 9100</span>
          </div>
          <div className="card-value" style={{ fontSize: '16px', marginTop: '6px' }}>
            Docker VM / Host Metrics
          </div>
          <div className="card-subtext" style={{ marginTop: '8px' }}>
            <a href={nodeExporterBaseUrl} target="_blank" rel="noreferrer" style={{ color: 'var(--primary)', textDecoration: 'none', display: 'flex', alignItems: 'center', gap: '4px' }}>
              <span>Host Node Metrics</span>
              <ExternalLink size={12} />
            </a>
          </div>
        </div>
      </div>

      {/* Dashboard Selector Tabs */}
      <div style={{ marginBottom: '16px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          {dashboards.map((d) => (
            <button
              key={d.uid}
              className={`btn ${selectedDashboard === d.uid ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setSelectedDashboard(d.uid)}
              style={{ display: 'flex', alignItems: 'center', gap: '6px' }}
            >
              {d.icon}
              <span>{d.title}</span>
            </button>
          ))}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ fontSize: '13px', color: 'var(--ink-muted)' }}>Window:</span>
          <select
            value={timeRange}
            onChange={(e) => setTimeRange(e.target.value)}
            style={{
              padding: '6px 12px',
              borderRadius: '6px',
              border: '1px solid var(--border)',
              background: 'var(--surface)',
              color: 'var(--ink)',
              fontSize: '13px',
            }}
          >
            <option value="now-5m">Last 5 minutes</option>
            <option value="now-15m">Last 15 minutes</option>
            <option value="now-1h">Last 1 hour</option>
            <option value="now-6h">Last 6 hours</option>
            <option value="now-24h">Last 24 hours</option>
          </select>
          <a
            href={`${grafanaBaseUrl}/d/${selectedDashboard}?from=${timeRange}&to=now`}
            target="_blank"
            rel="noreferrer"
            className="btn btn-secondary"
            title="Open in Full Window"
          >
            <Maximize2 size={14} />
          </a>
        </div>
      </div>

      {/* Embedded Live Grafana Iframe */}
      <div
        className="card"
        style={{
          padding: '0',
          overflow: 'hidden',
          marginBottom: '24px',
          border: '1px solid var(--border)',
          borderRadius: '8px',
          background: '#111217',
        }}
      >
        <div
          style={{
            padding: '12px 16px',
            background: 'var(--surface)',
            borderBottom: '1px solid var(--border)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
          }}
        >
          <div>
            <span style={{ fontWeight: 600, fontSize: '14px' }}>{currentDashboard.title}</span>
            <span style={{ marginLeft: '8px', fontSize: '12px', color: 'var(--ink-muted)' }}>
              {currentDashboard.desc}
            </span>
          </div>
          <span className="badge badge-primary" style={{ fontSize: '11px' }}>
            Live Kiosk View
          </span>
        </div>

        <div style={{ width: '100%', height: '580px', position: 'relative' }}>
          <iframe
            src={iframeSrc}
            title={currentDashboard.title}
            width="100%"
            height="100%"
            style={{ border: 'none', display: 'block' }}
            onError={() => setIsIframeLoaded(false)}
          />
        </div>
      </div>

      {/* Metric Definitions & Data Integrity Legend */}
      <div className="card">
        <div className="card-title" style={{ marginBottom: '12px' }}>
          <Info size={16} />
          <span>Metric Definitions & Data Integrity Specification</span>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '16px', fontSize: '13px' }}>
          <div>
            <div style={{ fontWeight: 600, color: 'var(--ink)' }}>Resident Memory (RSS) vs Virtual</div>
            <p style={{ color: 'var(--ink-muted)', marginTop: '4px', lineHeight: 1.4 }}>
              <b>RSS (Resident Set Size)</b> measures the exact amount of physical RAM actively occupied by the Python FastAPI process inside the container. <b>Virtual Memory (VMS)</b> includes memory-mapped file pages and shared libraries.
            </p>
          </div>
          <div>
            <div style={{ fontWeight: 600, color: 'var(--ink)' }}>Host vs Docker Desktop VM Metrics</div>
            <p style={{ color: 'var(--ink-muted)', marginTop: '4px', lineHeight: 1.4 }}>
              On macOS Apple Silicon (M2), Docker Desktop operates within a lightweight Linux VM. <code>node_exporter</code> monitors the container execution runtime (CPU cores, memory, disk I/O) within this VM layer.
            </p>
          </div>
          <div>
            <div style={{ fontWeight: 600, color: 'var(--ink)' }}>p95 / p99 Latency vs Averages</div>
            <p style={{ color: 'var(--ink-muted)', marginTop: '4px', lineHeight: 1.4 }}>
              Average response time masks tail latency outliers. Prometheus histograms compute quantile estimates (p50, p95, p99) to evaluate strict SLA compliance under concurrent prediction workloads.
            </p>
          </div>
          <div>
            <div style={{ fontWeight: 600, color: 'var(--ink)' }}>Live Invocations vs Offline Metrics</div>
            <p style={{ color: 'var(--ink-muted)', marginTop: '4px', lineHeight: 1.4 }}>
              ML application metrics represent <b>live API execution counters</b> (e.g. <code>ml_prediction_requests_total</code>). Model evaluation benchmarks (MAE, RMSE, CV(RMSE)) are separate offline gate metrics.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
