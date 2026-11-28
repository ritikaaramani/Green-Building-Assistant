import React, { useState, useEffect } from 'react';
import { Sidebar } from './components/Sidebar';
import { Header } from './components/Header';
import { PipelineView } from './components/PipelineView';
import { DriftMonitorView } from './components/DriftMonitorView';
import { ModelVersioningView } from './components/ModelVersioningView';
import { ModelPerformanceView } from './components/ModelPerformanceView';
import { GovernanceView } from './components/GovernanceView';
import { SystemMonitorView } from './components/SystemMonitorView';
import { GrafanaMonitorView } from './components/GrafanaMonitorView';
import { ModelDetailView } from './components/ModelDetailView';
import { LifecycleView } from './components/LifecycleView';
import { mlopsApi } from './services/api';
import {
  PipelineData,
  DriftData,
  VersioningData,
  PerformanceData,
  SystemHealthData,
  GovernanceData,
  LifecycleData,
} from './types/mlops';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<string>('lifecycle');
  const [loading, setLoading] = useState<boolean>(false);
  const [lastUpdated, setLastUpdated] = useState<string>('');
  const [error, setError] = useState<string | null>(null);

  // Data states
  const [pipelineData, setPipelineData] = useState<PipelineData | null>(null);
  const [driftData, setDriftData] = useState<DriftData | null>(null);
  const [versioningData, setVersioningData] = useState<VersioningData | null>(null);
  const [performanceData, setPerformanceData] = useState<PerformanceData | null>(null);
  const [systemData, setSystemData] = useState<SystemHealthData | null>(null);
  const [governanceData, setGovernanceData] = useState<GovernanceData | null>(null);
  const [lifecycleData, setLifecycleData] = useState<LifecycleData | null>(null);

  // Drift parameters
  const [scenario, setScenario] = useState<string>('none');
  const [meter, setMeter] = useState<string>('electricity');

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const [life, pipe, drift, ver, perf, sys, gov] = await Promise.all([
        mlopsApi.getLifecycle(),
        mlopsApi.getPipeline(),
        mlopsApi.getDrift(scenario, meter),
        mlopsApi.getVersioning(),
        mlopsApi.getPerformance(),
        mlopsApi.getSystemHealth(),
        mlopsApi.getGovernance(),
      ]);

      setLifecycleData(life);
      setPipelineData(pipe);
      setDriftData(drift);
      setVersioningData(ver);
      setPerformanceData(perf);
      setSystemData(sys);
      setGovernanceData(gov);
      setLastUpdated(new Date().toLocaleTimeString());
    } catch (err: any) {
      console.error('Failed to fetch MLOps data:', err);
      setError(err.message || 'An error occurred while loading MLOps telemetry.');
    } finally {
      setLoading(false);
    }
  };

  const handleScenarioChange = async (newScenario: string) => {
    setScenario(newScenario);
    setLoading(true);
    try {
      const updatedDrift = await mlopsApi.getDrift(newScenario, meter);
      setDriftData(updatedDrift);
    } catch (err: any) {
      console.error('Failed to change drift scenario:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleMeterChange = async (newMeter: string) => {
    setMeter(newMeter);
    setLoading(true);
    try {
      const updatedDrift = await mlopsApi.getDrift(scenario, newMeter);
      setDriftData(updatedDrift);
    } catch (err: any) {
      console.error('Failed to change meter:', err);
    } finally {
      setLoading(false);
    }
  };

  const setTabAndHash = (tab: string) => {
    setActiveTab(tab);
    window.location.hash = `#${tab}`;
  };

  useEffect(() => {
    loadData();

    const handleHash = () => {
      const hash = window.location.hash.replace(/^#\/?/, '').toLowerCase();
      if (['m1', 'm2', 'm3', 'm4', 'lifecycle', 'pipeline', 'drift', 'versioning', 'performance', 'governance', 'system', 'grafana'].includes(hash)) {
        setActiveTab(hash);
      }
    };

    handleHash();
    window.addEventListener('hashchange', handleHash);
    return () => window.removeEventListener('hashchange', handleHash);
  }, []);

  return (
    <div className="app-container">
      <Sidebar activeTab={activeTab} onSelectTab={setTabAndHash} />
      <div className="main-content">
        <Header onRefresh={loadData} loading={loading} lastUpdated={lastUpdated} platform={systemData?.platform} operational={!error && systemData?.api_liveness === "pass" && systemData?.api_readiness === "pass"} />

        <main className="content-body">
          {error && (
            <div
              className="card"
              style={{
                backgroundColor: 'var(--danger-soft)',
                borderColor: 'var(--danger)',
                color: 'var(--danger)',
                marginBottom: '24px',
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
              }}
            >
              <span>{error}</span>
              <button
                onClick={loadData}
                style={{
                  padding: '4px 10px',
                  borderRadius: '4px',
                  background: 'var(--danger)',
                  color: 'white',
                  border: 'none',
                  fontSize: '12px',
                }}
              >
                Retry
              </button>
            </div>
          )}

          {activeTab === 'lifecycle' && (
            <LifecycleView data={lifecycleData} loading={loading} onSelectTab={setTabAndHash} />
          )}

          {activeTab === 'pipeline' && (
            <PipelineView data={pipelineData} loading={loading} />
          )}

          {activeTab === 'drift' && (
            <DriftMonitorView
              data={driftData}
              loading={loading}
              onScenarioChange={handleScenarioChange}
              onMeterChange={handleMeterChange}
            />
          )}

          {activeTab === 'versioning' && (
            <ModelVersioningView
              data={versioningData}
              loading={loading}
              onRefresh={loadData}
            />
          )}

          {activeTab === 'performance' && (
            <ModelPerformanceView data={performanceData} loading={loading} />
          )}

          {activeTab === 'governance' && (
            <GovernanceView data={governanceData} loading={loading} />
          )}

          {activeTab === 'system' && (
            <SystemMonitorView data={systemData} loading={loading} />
          )}

          {activeTab === 'grafana' && (
            <GrafanaMonitorView
              systemData={systemData}
              loading={loading}
              onRefresh={loadData}
            />
          )}

          {['m1', 'm2', 'm3', 'm4'].includes(activeTab) && (
            <ModelDetailView
              modelId={activeTab}
              onSelectModel={setTabAndHash}
            />
          )}
        </main>
      </div>
    </div>
  );
};
