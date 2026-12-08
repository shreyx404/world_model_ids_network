export type StreamConnectionState =
  | "connecting"
  | "connected"
  | "reconnecting"
  | "disconnected"
  | "paused"
  | "stopped"
  | "model_unavailable"
  | "source_unavailable";

export type StreamSourceMode = "dataset_replay" | "demo_synthetic" | "external_ingest";

export interface StreamCatalog {
  scaler_ready: boolean;
  models: Array<{
    key: string;
    label: string;
    horizon: 3 | 5;
    benign_only: boolean;
    available: boolean;
    default_threshold: number;
  }>;
  sources: Array<{
    key: StreamSourceMode;
    label: string;
    available: boolean;
    detail: string;
  }>;
  features: string[];
}

export interface StreamFeatureResidual {
  feature: string;
  feature_group: string;
  observed_z: number;
  predicted_z: number;
  residual_z: number;
  observed_raw: number;
  predicted_raw: number;
  err_scale: number;
  scaled_err: number;
}

export interface FutureHorizonPoint {
  horizon_step: number;
  step: number;
  seconds_ahead: number;
  forecast_flow_count: number;
  forecast_packet_rate: number;
  forecast_byte_rate: number;
}

export interface StreamFrame {
  step: number;
  timestamp: string;
  subsegment_id: string;
  context_ready: boolean;
  context_progress: string;
  source_mode: StreamSourceMode;
  model_key: string;
  horizon: 3 | 5;
  observed_flow_count: number;
  forecast_flow_count: number;
  packet_rate: number;
  byte_rate: number;
  fwd_packets: number;
  bwd_packets: number;
  raw_divergence: number;
  world_model_z_div: number;
  world_model_p_div: number;
  benign_tail_pvalue: number | null;
  supervised_head_p_infil: number;
  active_score: number;
  threshold: number;
  alert_triggered: boolean;
  severity: "Statistical Anomaly" | "Suspected Malicious Activity" | null;
  ground_truth_attack: number;
  ground_truth_label: string;
  observed_scaled: number[];
  predicted_scaled: number[];
  observed_raw: number[];
  predicted_raw: number[];
  err_scale: number[];
  top_residuals: StreamFeatureResidual[];
  future_forecast_horizon: FutureHorizonPoint[];
}

export interface StreamAlert {
  alert_id: string;
  step: number;
  timestamp: string;
  score: number;
  z_divergence: number;
  threshold: number;
  severity: "Statistical Anomaly" | "Suspected Malicious Activity";
  top_feature: string;
  feature_group: string;
  observed_value: number;
  predicted_value: number;
  residual: number;
  model_key: string;
  source_mode: StreamSourceMode;
  status: "open" | "acknowledged" | "investigating" | "resolved" | "confirmed_attack";
  ground_truth_label: string | null;
  explanation: string;
  top_residuals: StreamFeatureResidual[];
  shap_explanation: {
    backend: string;
    score_explained?: string;
    attribution_disclaimer?: string;
    top_features: Array<{
      feature: string;
      feature_group?: string;
      shap_value?: number;
      share_pct?: number;
      z_value?: number;
      plain_language?: string;
      residual_z?: number;
      observed_raw?: number;
      predicted_raw?: number;
    }>;
  } | null;
}

export interface StreamLogEntry {
  id: string;
  category: "SYSTEM" | "MODEL_PREDICTION" | "ANOMALY" | "GROUND_TRUTH";
  source: StreamSourceMode;
  timestamp: string;
  score: number | null;
  alert_id: string | null;
  step: number | null;
  message: string;
}

export interface StreamSessionSnapshot {
  session_id: string;
  source_mode: StreamSourceMode;
  model_key: string;
  horizon: 3 | 5;
  replay_day: string;
  threshold: number;
  speed_ms: number;
  cooldown_windows: number;
  status: "stopped" | "running" | "paused" | "model_unavailable" | "source_unavailable";
  status_reason: string;
  step_counter: number;
  total_source_windows: number | null;
  source_cursor: number;
  frames: StreamFrame[];
  alerts: StreamAlert[];
  event_log: StreamLogEntry[];
}
