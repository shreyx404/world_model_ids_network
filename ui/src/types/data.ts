// Strictly typed contracts matching ui/public/data/*.json outputs.

export interface WindowsByClass {
  benign: number;
  attack: number;
  total: number;
  attack_prevalence: number;
}

export interface SummaryData {
  project: string;
  headline_model: string;
  secondary_model: string;
  window_seconds: number;
  lookahead_k3_seconds: number;
  lookahead_k5_seconds: number;
  datasets: string[];
  total_flows_loaded: number;
  attack_labels_flow_level: Record<string, number>;
  headline_metrics_k5: {
    pr_auc: number;
    pr_auc_ci: [number, number];
    roc_auc: number;
    macro_f1: number;
    macro_f1_ci: [number, number];
    fpr: number;
    false_alerts_per_hour: number;
    windows_by_class: WindowsByClass;
  };
  default_replay_id: string;
  ctu13_status: string;
}

export interface ShapFeatureItem {
  feature: string;
  shap_value: number;
  abs_shap: number;
  share_pct: number;
  z_value: number;
  direction: "increases_risk" | "reduces_risk";
  plain_language: string;
}

export interface ShapExplanation {
  backend: string;
  top_features: ShapFeatureItem[];
  all_feature_shap: number[];
}

export interface ReplayFrame {
  step: number;
  timestamp: string;
  observed_flow_count: number;
  forecast_flow_count: number;
  ground_truth_attack: number;
  ground_truth_label: string;
  world_model_p_div: number;
  world_model_z_div: number;
  world_model_alert: number;
  supervised_head_p_infil: number;
  supervised_head_alert: number;
  lr_p_infil: number;
  lr_alert: number;
  plain_lstm_p_infil: number;
  plain_lstm_alert: number;
  predicted_attack_stage: string;
  crosswalk_technique: string;
  crosswalk_approximate: boolean;
  crosswalk_rationale: string;
}

export interface RelativeDelaySummary {
  definition: string;
  window_seconds: number;
  total_episodes: number;
  wm_detected_episodes: number;
  baseline_detected_episodes: number;
  both_detected_episodes: number;
  wm_only_detected_episodes: number;
  baseline_only_detected_episodes: number;
  n_positive_episodes: number;
  n_zero_episodes: number;
  n_negative_episodes: number;
  median_relative_delay_windows: number | null;
  median_relative_delay_seconds: number | null;
  mean_relative_delay_windows: number | null;
  mean_relative_delay_seconds: number | null;
  median_wm_delay_windows: number | null;
  median_baseline_delay_windows: number | null;
}

export interface ReplayEpisode {
  replay_id: string;
  day_id: string;
  segment_id: string;
  horizon: number;
  lookahead_seconds: number;
  window_seconds: number;
  world_model_threshold: number;
  supervised_head_threshold: number;
  lr_threshold: number;
  plain_lstm_threshold: number;
  n_frames: number;
  n_attack_frames: number;
  relative_delay_vs_lr: RelativeDelaySummary;
  relative_delay_vs_plain_lstm: RelativeDelaySummary;
  shap_explanations: Record<string, ShapExplanation>;
  frames: ReplayFrame[];
}

export interface ReplaysData {
  seed: number;
  window_seconds: number;
  seq_len: number;
  n_replays: number;
  replays: ReplayEpisode[];
}

export interface EvalModelRow {
  id: string;
  key: string;
  label: string;
  roc_auc: number;
  pr_auc: number;
  pr_auc_ci: [number, number];
  macro_f1: number;
  macro_f1_ci: [number, number];
  precision: number;
  recall: number;
  fpr: number;
  fpr_at_80_recall: number;
  false_alerts_per_hour: number;
  tp?: number;
  fp?: number;
  tn?: number;
  fn?: number;
  threshold?: number;
  median_relative_delay_windows: number | null;
  median_relative_delay_seconds: number | null;
  both_detected_episodes: number | null;
  detected_episodes: number | null;
  total_episodes: number | null;
  windows_by_class: WindowsByClass;
}

export interface ForecastMseComparison {
  val_benign_sequences: number;
  val_lstm_mse: number;
  val_persistence_mse: number;
  val_lstm_beats_persistence: boolean;
  test_benign_sequences: number;
  test_lstm_mse: number;
  test_persistence_mse: number;
  test_lstm_beats_persistence: boolean;
}

export interface WindowAblationEntry {
  window_seconds: number;
  history_seconds: number;
  total_windows: number;
  non_empty_windows: number;
  empty_window_rate: number;
  mean_flows_per_nonempty_window: number;
  median_flows_per_nonempty_window: number;
  split_windows: { train: number; val: number; test: number };
  split_attack_windows: { train: number; val: number; test: number };
  sequence_counts: {
    k3: { train: number; val: number; test: number };
    k5: { train: number; val: number; test: number };
  };
  lr_probe_test: { macro_f1: number; precision: number; recall: number; fpr: number };
}

export interface ThresholdTransferEntry {
  calibrated_on_day: string;
  source_p95_z_threshold: number;
  evaluated_on_day: string;
  target_benign_windows: number;
  target_fpr: number;
  target_false_alerts_per_hour: number;
}

export interface EvalData {
  seed: number;
  window_seconds: number;
  windows_by_class: WindowsByClass;
  windows_by_class_5pct: WindowsByClass;
  rows_full: EvalModelRow[];
  rows_5pct: EvalModelRow[];
  relative_detection_delay: {
    benign_k5_vs_lr: RelativeDelaySummary;
    benign_k5_vs_plain_lstm: RelativeDelaySummary;
    all_comparisons: Record<string, RelativeDelaySummary>;
  };
  forecast_mse_vs_persistence: {
    k3: ForecastMseComparison;
    k5: ForecastMseComparison;
  };
  window_ablation?: WindowAblationEntry[];
  leave_one_attack_out_same_day: {
    status: string;
    shared_day_id?: string;
    train_seen_attack_classes?: string[];
    excluded_unseen_attack_class?: string;
    windows_by_class?: WindowsByClass;
  };
  unseen_day_plus_attack_stress_case: {
    label: string;
    excluded_attack_class: string;
    test_day_id: string;
    windows_by_class: WindowsByClass;
  };
  threshold_transfer: {
    pooled_calibration: {
      pooled_p95_z_threshold: number;
      total_benign_windows: number;
    };
    cross_day_transfer: ThresholdTransferEntry[];
    fpr_drift_span_across_days: number;
    note: string;
  };
  cross_dataset_ctu13: {
    status: string;
    reason: string;
  };
  what_did_not_work: string[];
}

export interface CrosswalkEntry {
  dataset_label: string;
  dataset: string;
  tactic: string;
  technique_id: string;
  technique_name: string;
  approximate: boolean;
  rationale: string;
}

export interface CrosswalkData {
  note: string;
  approximate: boolean;
  tactics: string[];
  mappings: CrosswalkEntry[];
}

export interface FeatureCatalogItem {
  name: string;
  group: "Flow Statistics" | "TCP Flags" | "Timing / IAT Statistics" | "Protocol Indicators";
  continuous: boolean;
  transform: string;
  high_description: string;
  low_description: string;
  index: number;
}

export interface WorldModelHorizonMeta {
  horizon: number;
  lookahead_seconds: number;
  config: {
    input_dim: number;
    hidden_dim: number;
    num_layers: number;
    horizon: number;
    num_stages: number;
    dropout: number;
    div_weight: number;
  };
  pretrain: {
    lr: number;
    patience: number;
    epochs_ran: number;
    best_epoch: number;
    n_benign_train_sequences: number;
    n_benign_val_sequences: number;
    train_huber_curve: number[];
    val_huber_curve: number[];
    val_mse_autoregressive_curve: number[];
    initial_val_mse: number;
    final_val_mse: number;
    calibrated_div_prob_threshold: number;
  };
  checkpoints: Record<string, string>;
}

export interface ObservatoryData {
  dataset: {
    name: string;
    seed: number;
    small_sample_rows_per_file: number;
    total_flows_loaded: number;
    flows_per_day: Record<string, number>;
    attack_labels_flow_level: Record<string, number>;
    default_window_seconds: number;
    seq_len: number;
    context_seconds: number;
    state_dim: number;
    windows_per_split: { train: number; val: number; test: number };
    attack_windows_per_split: { train: number; val: number; test: number };
    sequence_shapes: Record<string, Record<string, [number, number, number]>>;
    clip_z: number;
    required_csv_columns: string[];
  };
  features: {
    total_count: number;
    group_counts: Record<string, number>;
    items: FeatureCatalogItem[];
  };
  world_model: {
    k3: WorldModelHorizonMeta;
    k5: WorldModelHorizonMeta;
  };
  runtime: {
    mode: string;
    backend_api_connected: boolean;
    ctu13_status: string;
    ctu13_reason: string;
    last_completed_phase: string;
    artifact_files: Record<string, string>;
  };
}

export type AlertSeverity = "critical" | "warning" | "info";
export type InvestigationState = "Open" | "Investigating" | "Reviewed";

export interface DerivedAlertEvent {
  event_id: string;
  replay_id: string;
  day_id: string;
  horizon: number;
  step: number;
  timestamp: string;
  severity: AlertSeverity;
  ground_truth_attack: number;
  ground_truth_label: string;
  world_model_p_div: number;
  world_model_z_div: number;
  world_model_alert: number;
  lr_alert: number;
  lr_p_infil: number;
  plain_lstm_alert: number;
  observed_flow_count: number;
  forecast_flow_count: number;
  predicted_attack_stage: string;
  crosswalk_technique: string;
  crosswalk_approximate: boolean;
  crosswalk_rationale: string;
}

export interface UploadedInferenceRun {
  run_id: string;
  mode: "uploaded_csv_inference";
  created_utc: string;
  duration_ms: number;
  horizon: 3 | 5;
  lookahead_seconds: number;
  window_seconds: number;
  seq_len: number;
  validation: {
    compatible: boolean;
    filename: string;
    sha256: string;
    size_bytes: number;
    row_count_raw: number;
    row_count_valid: number;
    missing_columns: string[];
    unexpected_columns: string[];
    matched_columns: string[];
    label_column_present: boolean;
    ground_truth_available: boolean;
    label_leakage_guard: string;
    duplicate_row_count: number;
    null_value_count: number;
    infinite_value_count: number;
    invalid_timestamp_count: number;
    chronological_order_ok: boolean;
    timestamp_range: { min: string | null; max: string | null };
    errors: string[];
    warnings: string[];
  };
  pipeline_preview: {
    steps: Array<{ stage: string; detail: string | Record<string, number> }>;
  };
  checkpoints: {
    benign_model: string;
    benign_sha256: string;
    scaler: string;
    scaler_sha256: string;
    feature_schema_sha256: string;
  };
  summary: {
    flows_loaded: number;
    windows_built: number;
    scored_windows: number;
    alert_count: number;
    threshold: number;
    supervised_threshold: number;
    supervised_available: boolean;
    feature_dim: number;
    score_types_legend: Record<string, string>;
  };
  metrics: Record<string, unknown> | null;
  frames: Array<
    ReplayFrame & {
      window_idx?: number;
      raw_divergence?: number;
      benign_tail_pvalue?: number;
      benign_tail_surprise?: number;
      persistence_p_div?: number;
      persistence_alert?: number;
      raw_state_vector?: number[];
      transformed_state_vector?: number[];
      normalized_state_vector?: number[];
    }
  >;
}

export interface OperatorPreset {
  id: string;
  name: string;
  replayId?: string;
  horizon: 3 | 5;
  threshold: number | null;
  detector: DetectorId;
  chartMode: "forecast" | "divergence";
  speedMs: number;
  visibleLayers: VisibleChartLayers;
}

export type DetectorId =
  | "world_model_benign"
  | "world_model_supervised"
  | "logistic_regression"
  | "persistence"
  | "plain_lstm";

export interface VisibleChartLayers {
  observed: boolean;
  predicted: boolean;
  horizon: boolean;
  amberDivergence: boolean;
  criticalMarkers: boolean;
  episodes: boolean;
}

export interface ResearchAddonsData {
  schema_version: string;
  calibration: {
    validation_fit_only: boolean;
    summary_rows: Array<Record<string, unknown>>;
    experiments: Array<Record<string, unknown>>;
  };
  prevalence_sweep_k5: Array<Record<string, unknown>>;
  threshold_sensitivity: {
    policies: Record<string, Record<string, unknown>>;
    curve_k5: Array<{
      threshold: number;
      precision: number;
      recall: number;
      macro_f1: number;
      fpr: number;
      false_alerts_per_hour: number;
      tp: number;
      fp: number;
      tn: number;
      fn: number;
      total_episodes: number;
      detected_episodes: number;
      missed_episodes: number;
      median_delay_windows: number | null;
    }>;
  };
  drift_monitoring: {
    benign_only_comparison: boolean;
    days: string[];
    pairwise_day_drift: Array<Record<string, unknown>>;
    detailed_pairs: Record<string, Record<string, unknown>>;
    separation_pillars: Record<string, string>;
  };
  stage_forecasting: {
    label: string;
    status: string;
    supports_multi_stage_progression_claim: boolean;
    dataset_limitation: string;
    tactics: string[];
    evaluations: Array<Record<string, unknown>>;
  };
  shap_validation: Record<string, unknown>;
  ctu13: {
    evaluation: Record<string, unknown>;
    compatibility: Record<string, unknown>;
  };
  pcap_extension: Record<string, unknown>;
  manifest?: Record<string, unknown>;
}

export interface AllUIData {
  summary: SummaryData;
  replays: ReplaysData;
  evalData: EvalData;
  crosswalk: CrosswalkData;
  researchAddons?: ResearchAddonsData | null;
}
