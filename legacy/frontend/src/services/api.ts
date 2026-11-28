import {
  MLOpsOverview,
  PipelineData,
  DriftData,
  VersioningData,
  PerformanceData,
  SystemHealthData,
  GovernanceData,
  RollbackResult,
  LifecycleData,
} from '../types/mlops';
import { API_ORIGIN } from '../config';

const API_BASE = API_ORIGIN + '/api/v1/mlops';

// Same as the main site: the API key is asked once, kept in memory only, never stored or logged; a 401 forgets it.
let apiKey = '';
function withKey(init: RequestInit): RequestInit {
  if (!apiKey) {
    const entered = window.prompt('Enter your Green Building Assistant API key:');
    if (!entered || !entered.trim()) throw new Error('An API key is required for this action');
    apiKey = entered.trim();
  }
  return { ...init, headers: { ...(init.headers || {}), 'X-API-Key': apiKey } };
}

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  if (!res.ok) {
    if (res.status === 401) apiKey = '';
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
  getLifecycle: (): Promise<LifecycleData> => {
    return fetchJson<LifecycleData>(`${API_BASE}/lifecycle`);
  },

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
    return fetchJson<RollbackResult>(`${API_BASE}/rollback`, withKey({
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        reason,
        by: 'MLOps Dashboard User',
        dry_run: true,
      }),
    }));
  },
};
