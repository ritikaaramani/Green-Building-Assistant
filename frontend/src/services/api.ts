import {
  MLOpsOverview,
  PipelineData,
  DriftData,
  VersioningData,
  PerformanceData,
  SystemHealthData,
  GovernanceData,
  RollbackResult,
} from '../types/mlops';

const API_BASE = ((import.meta as any).env?.VITE_API_BASE_URL || '') + '/api/v1/mlops';

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  if (!res.ok) {
    let errMessage = `${res.status} ${res.statusText}`;
    try {
      const errBody = await res.json();
      if (errBody && errBody.detail) errMessage = errBody.detail;
    } catch (_) {}
    throw new Error(errMessage);
  }
  return res.json();
}

export const mlopsApi = {
  getOverview: (): Promise<MLOpsOverview> => {
    return fetchJson<MLOpsOverview>(`${API_BASE}/overview`);
  },

  getPipeline: (): Promise<PipelineData> => {
    return fetchJson<PipelineData>(`${API_BASE}/pipeline`);
  },

  getDrift: (scenario: string = 'none', meter: string = 'electricity'): Promise<DriftData> => {
    const params = new URLSearchParams({ scenario, meter });
    return fetchJson<DriftData>(`${API_BASE}/drift?${params.toString()}`);
  },

  getVersioning: (model?: string): Promise<VersioningData> => {
    const url = model ? `${API_BASE}/versioning?model=${encodeURIComponent(model)}` : `${API_BASE}/versioning`;
    return fetchJson<VersioningData>(url);
  },

  getPerformance: (): Promise<PerformanceData> => {
    return fetchJson<PerformanceData>(`${API_BASE}/performance`);
  },

  getSystemHealth: (): Promise<SystemHealthData> => {
    return fetchJson<SystemHealthData>(`${API_BASE}/system`);
  },

  getGovernance: (): Promise<GovernanceData> => {
    return fetchJson<GovernanceData>(`${API_BASE}/governance`);
  },

  getModelDetail: (modelId: string): Promise<any> => {
    return fetchJson<any>(`${API_BASE}/models/${modelId}`);
  },

  executeRollback: (model: string = 'gba-prediction', reason: string = 'UI safe demonstration'): Promise<RollbackResult> => {
    return fetchJson<RollbackResult>(`${API_BASE}/rollback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        reason,
        by: 'MLOps Dashboard User',
        dry_run: true,
      }),
    });
  },
};
