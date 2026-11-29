export interface MLOpsOverview {
  status: string;
  pipeline_health: string;
  models_in_production: number;
  total_models_tracked: number;
  production_prediction_version: string;
  production_efficiency_version: string;
  active_drift_scenarios: number;
  quality_gates_total: number;
  api_uptime_seconds: number;
  process_memory_mb: number | null;
  environment: string;
  last_deployment: string;
  head_commit: string;
}

export interface PipelineStage {
  id: string;
  name: string;
  order: number;
  status: 'completed' | 'running' | 'failed' | 'pending';
  dvc_stage: string;
  cmd: string;
  description: string;
  inputs: string[];
  outputs: string[];
  total_inputs: number;
  total_outputs: number;
  duration_note: string;
  tools: string[];
}

export interface PipelineData {
  pipeline_name: string;
  dvc_pipeline: string;
  dvc_lock: string;
  total_stages: number;
  stages: PipelineStage[];
}

export interface DriftFeature {
  name: string;
  ks_threshold: number;
  status: string;
}

export interface DriftData {
  source: string;
  reference: string;
  scenario: string;
  meter: string;
  rule: string;
  margin: number;
  drift_start: string | null;
  summary: {
    detected: boolean | null;
    first_alert_week: string | null;
    delay_days: number | null;
    detectors_fired: string[];
    checks_fired: string[];
    max_error_ratio: number | null;
    max_error_increase_vs_none: number | null;
  };
  thresholds: {
    psi_moderate: number;
    psi_significant: number;
    ks_stat_by_feature: Record<string, number>;
    prediction_psi: number;
  };
  features: DriftFeature[];
  false_alarm_calibration: Record<string, any>;
  time_series_status: string;
  note: string;
}

export interface VersionRecord {
  model: string;
  component: string;
  meter?: string | null;
  label: string;
  status: 'production' | 'candidate' | 'rolled_back' | 'archived';
  wandb_version: string | null;
  aliases: string[];
  trained_on: {
    dataset: string;
    scenario?: string | null;
    date_range?: string[];
    buildings?: any;
  };
  git_sha: string;
  created_at: string | null;
  promoted_at?: string | null;
  promoted_by?: string | null;
  promotion_reason?: string | null;
  rollback_reason?: string | null;
  previous_version?: string | null;
  metrics?: Record<string, any> | null;
  gates?: {
    status: string;
    passed: number;
    total: number;
    failed: string[];
    reason?: string | null;
  };
  notes?: string;
}

export interface AuditEvent {
  action?: string;
  event?: string;
  model?: string;
  label?: string;
  from_label?: string;
  to_label?: string;
  by?: string;
  at?: string;
  reason?: string;
  dry_run?: boolean;
}

export interface VersioningData {
  registry_source: string;
  active_production: Record<string, string | null>;
  total_versions: number;
  versions: VersionRecord[];
  audit_events: AuditEvent[];
  quality_gates: Array<{
    id: string;
    model: string;
    label: string;
    rule: string;
    direction: string;
    reference: number;
    reason: string;
    baseline_label?: string;
  }>;
  total_quality_gates: number;
  tolerance_relative: number;
  rollback_guard: Record<string, {
    eligible: boolean;
    current?: string | null;
    target?: string | null;
    target_wandb?: string | null;
    reason?: string;
  }>;
  production_safeguard: string;
}

export interface HorizonMetric {
  horizon: string;
  best_iteration: number | null;
  mae: number | null;
  rmse: number | null;
  nmae: string;
  baseline_mae: number | null;
  improvement_pct: string;
}

export interface PerformanceData {
  models: {
    M1_Efficiency: {
      name: string;
      model_family: string;
      buildings_analyzed: number;
      energy_star_agreement: number;
      bands: Record<string, string>;
      status: string;
    };
    M2_Prediction: {
      name: string;
      model_family: string;
      horizons: Record<string, HorizonMetric>;
      supported_horizons: string[];
      note: string;
      status: string;
    };
    M3_Anomaly: {
      name: string;
      model_family: string;
      f1_score: number | null;
      baseline_f1: number | null;
      precision: string;
      recall: string;
      synthetic_non_injected_flag_rate: string;
      real_flag_rate: string;
      false_alarm_rate: string;
      status: string;
    };
    M4_Performance: {
      name: string;
      model_family: string;
      models_fitted: number | null;
      forms_breakdown: Record<string, number>;
      median_test_cvrmse: string;
      share_beats_baseline_test: string;
      ashrae_guideline_cvrmse: string;
      nmbe_metric: {
        definition: string;
        ashrae_guideline_hourly: string;
        median_nmbe: string;
        compliance: string;
      };
      status: string;
    };
  };
  timeseries_status: string;
  note: string;
}

export interface SystemHealthData {
  status: string;
  api_liveness: string;
  api_readiness: string;
  service: string;
  python_version: string;
  platform: string;
  cpu_count: number;
  process_memory_mb: number | null;
  uptime_seconds: number;
  uptime_human: string;
  measured_api_latency_ms: number | null;
  deployment?: string;
  prometheus?: {
    status: string;
    url: string | null;
    note?: string | null;
    metrics_endpoint: string;
    scrape_interval: string;
  };
  grafana?: {
    status: string;
    url: string | null;
    note?: string | null;
    dashboards: Array<{
      title: string;
      uid: string;
    }>;
  };
  node_exporter?: {
    status: string;
    url: string | null;
  };
  monitored_endpoints: Array<{
    endpoint: string;
    method: string;
    status: string;
  }>;
}

export interface GovernanceData {
  data_card: {
    title: string;
    file: string;
    buildings: number;
    sites: number;
    meters: number;
    temporal_range: string;
  };
  model_cards: Array<{
    id: string;
    name: string;
    file: string;
    status: string;
  }>;
  authentication: {
    feature: string;
    status: string;
    governance_branch_status: string;
  };
  evaluation_standards: {
    nmbe: {
      name: string;
      formula: string;
      ashrae_14_guideline: string;
      status: string;
    };
    cvrmse: {
      name: string;
      ashrae_14_guideline: string;
      status: string;
    };
  };
  model_limitations: {
    file: string;
    dead_meters_rule: string;
    temperature_extrapolation: string;
  };
}

export interface RollbackResult {
  status: string;
  dry_run: boolean;
  model: string;
  rolled_back_version?: string;
  restored_version?: string;
  current_version?: string;
  message?: string;
  saved_to?: string;
  audit_event?: AuditEvent;
}

export interface MetricCard {
  label: string;
  value: string;
  sub: string;
  status: 'pass' | 'fail' | 'info' | 'warn';
}

export interface MetricTableRow {
  name: string;
  value: string;
  measures: string;
  formula: string;
  data_source: string;
  dataset_split: string;
  model_method: string;
  explanation: string;
}

export interface ModelDetailData {
  model_id: string;
  name: string;
  component: string;
  code_reference: string;
  model_card: string;
  model_family: string;
  status: string;
  dataset_info: string | Record<string, unknown>;
  kpis: MetricCard[];
  metrics: MetricTableRow[];
  bands_breakdown?: Record<string, any>;
  meter_comparison?: Array<{ meter: string; spearman: number; band_agreement: string; status: string }>;
  baseline_comparison?: Array<{ metric: string; xgboost: string; persistence: string; improvement: string; gate: string }>;
  top_features?: Array<{ name: string; gain_share: number; description: string }>;
  window_detection_by_type?: Array<{ type: string; caught_rate: string; benchmark_n: number | null }>;
  episodes_breakdown?: Record<string, any>;
  severity_breakdown?: Record<string, any>;
  forms_distribution?: Record<string, number>;
  meter_benchmarks?: Array<{ meter: string; median_cvrmse: string; baseline_cvrmse: string; reliable_share: string }>;
  rf_drivers?: Array<{ feature: string; importance: number; description: string }>;
}

export interface LifecycleStage {
  id: string;
  name: string;
  tab: string;
  status: 'ok' | 'partial' | 'fail' | 'missing' | 'unavailable';
  facts: string[];
  files: string[];
}

export interface LifecycleData {
  stages: LifecycleStage[];
  source: string;
}
