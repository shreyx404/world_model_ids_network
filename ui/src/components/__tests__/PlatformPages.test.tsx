// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../../App";
import { deriveReplayAlerts } from "../../lib/data";
import { SIDEBAR_NAV_ITEMS } from "../layout/Sidebar";

const MOCK_SUMMARY = {
  project: "World Model IDS (Network)",
  headline_model: "World Model (benign-only)",
  secondary_model: "World Model + supervised head",
  window_seconds: 5,
  lookahead_k3_seconds: 15,
  lookahead_k5_seconds: 25,
  datasets: ["Friday-02-03-2018", "Thursday-01-03-2018", "Wednesday-14-02-2018"],
  total_flows_loaded: 119994,
  attack_labels_flow_level: { Benign: 88532, Infilteration: 11454 },
  headline_metrics_k5: {
    pr_auc: 0.841,
    pr_auc_ci: [0.6914, 0.9502],
    roc_auc: 0.7072,
    macro_f1: 0.3228,
    macro_f1_ci: [0.1903, 0.4363],
    fpr: 0.0122,
    false_alerts_per_hour: 8.78,
    windows_by_class: { benign: 82, attack: 190, total: 272, attack_prevalence: 0.6985 },
  },
  default_replay_id: "Thursday-01-03-2018_seg3_mixed_k5",
  ctu13_status: "pending",
};

const MOCK_REPLAYS = {
  seed: 42,
  window_seconds: 5,
  seq_len: 12,
  n_replays: 2,
  replays: [
    {
      replay_id: "Thursday-01-03-2018_seg3_mixed_k3",
      day_id: "Thursday-01-03-2018",
      segment_id: "Thursday-01-03-2018_seg3_mixed",
      horizon: 3,
      lookahead_seconds: 15,
      window_seconds: 5,
      world_model_threshold: 0.5,
      supervised_head_threshold: 0.5,
      lr_threshold: 0.8,
      plain_lstm_threshold: 0.5,
      n_frames: 3,
      n_attack_frames: 2,
      relative_delay_vs_lr: {
        definition: "baseline - wm",
        window_seconds: 5,
        total_episodes: 4,
        wm_detected_episodes: 1,
        baseline_detected_episodes: 2,
        both_detected_episodes: 1,
        wm_only_detected_episodes: 0,
        baseline_only_detected_episodes: 1,
        n_positive_episodes: 1,
        n_zero_episodes: 0,
        n_negative_episodes: 0,
        median_relative_delay_windows: 49,
        median_relative_delay_seconds: 245,
        mean_relative_delay_windows: 49,
        mean_relative_delay_seconds: 245,
        median_wm_delay_windows: 1,
        median_baseline_delay_windows: 50,
      },
      relative_delay_vs_plain_lstm: {
        definition: "baseline - wm",
        window_seconds: 5,
        total_episodes: 4,
        wm_detected_episodes: 1,
        baseline_detected_episodes: 2,
        both_detected_episodes: 1,
        wm_only_detected_episodes: 0,
        baseline_only_detected_episodes: 1,
        n_positive_episodes: 1,
        n_zero_episodes: 0,
        n_negative_episodes: 0,
        median_relative_delay_windows: 1,
        median_relative_delay_seconds: 5,
        mean_relative_delay_windows: 1,
        mean_relative_delay_seconds: 5,
        median_wm_delay_windows: 1,
        median_baseline_delay_windows: 2,
      },
      shap_explanations: {},
      frames: [
        {
          step: 0,
          timestamp: "2018-03-01 13:58:00",
          observed_flow_count: 45,
          forecast_flow_count: 44,
          ground_truth_attack: 0,
          ground_truth_label: "Benign",
          world_model_p_div: 0.15,
          world_model_z_div: -0.2,
          world_model_alert: 0,
          supervised_head_p_infil: 0.1,
          supervised_head_alert: 0,
          lr_p_infil: 0.2,
          lr_alert: 0,
          plain_lstm_p_infil: 0.2,
          plain_lstm_alert: 0,
          predicted_attack_stage: "Benign",
          crosswalk_technique: "N/A",
          crosswalk_approximate: false,
          crosswalk_rationale: "Normal.",
        },
      ],
    },
    {
      replay_id: "Thursday-01-03-2018_seg3_mixed_k5",
      day_id: "Thursday-01-03-2018",
      segment_id: "Thursday-01-03-2018_seg3_mixed",
      horizon: 5,
      lookahead_seconds: 25,
      window_seconds: 5,
      world_model_threshold: 0.5,
      supervised_head_threshold: 0.5,
      lr_threshold: 0.8,
      plain_lstm_threshold: 0.5,
      n_frames: 2,
      n_attack_frames: 1,
      relative_delay_vs_lr: {
        definition: "baseline - wm",
        window_seconds: 5,
        total_episodes: 4,
        wm_detected_episodes: 1,
        baseline_detected_episodes: 2,
        both_detected_episodes: 1,
        wm_only_detected_episodes: 0,
        baseline_only_detected_episodes: 1,
        n_positive_episodes: 1,
        n_zero_episodes: 0,
        n_negative_episodes: 0,
        median_relative_delay_windows: 49,
        median_relative_delay_seconds: 245,
        mean_relative_delay_windows: 49,
        mean_relative_delay_seconds: 245,
        median_wm_delay_windows: 1,
        median_baseline_delay_windows: 50,
      },
      relative_delay_vs_plain_lstm: {
        definition: "baseline - wm",
        window_seconds: 5,
        total_episodes: 4,
        wm_detected_episodes: 1,
        baseline_detected_episodes: 2,
        both_detected_episodes: 1,
        wm_only_detected_episodes: 0,
        baseline_only_detected_episodes: 1,
        n_positive_episodes: 1,
        n_zero_episodes: 0,
        n_negative_episodes: 0,
        median_relative_delay_windows: 1,
        median_relative_delay_seconds: 5,
        mean_relative_delay_windows: 1,
        mean_relative_delay_seconds: 5,
        median_wm_delay_windows: 1,
        median_baseline_delay_windows: 2,
      },
      shap_explanations: {
        "1": {
          backend: "DeepExplainer",
          top_features: [
            {
              feature: "flow_count",
              shap_value: 0.142,
              abs_shap: 0.142,
              share_pct: 22.5,
              z_value: 2.34,
              direction: "increases_risk",
              plain_language: "elevated flow burst rate",
            },
          ],
          all_feature_shap: Array(35).fill(0.01),
        },
      },
      frames: [
        {
          step: 0,
          timestamp: "2018-03-01 13:58:00",
          observed_flow_count: 40,
          forecast_flow_count: 41,
          ground_truth_attack: 0,
          ground_truth_label: "Benign",
          world_model_p_div: 0.12,
          world_model_z_div: -0.3,
          world_model_alert: 0,
          supervised_head_p_infil: 0.1,
          supervised_head_alert: 0,
          lr_p_infil: 0.2,
          lr_alert: 0,
          plain_lstm_p_infil: 0.2,
          plain_lstm_alert: 0,
          predicted_attack_stage: "Benign",
          crosswalk_technique: "N/A",
          crosswalk_approximate: false,
          crosswalk_rationale: "Normal baseline.",
        },
        {
          step: 1,
          timestamp: "2018-03-01 14:00:05",
          observed_flow_count: 152,
          forecast_flow_count: 42,
          ground_truth_attack: 1,
          ground_truth_label: "Infilteration",
          world_model_p_div: 0.87,
          world_model_z_div: 3.9,
          world_model_alert: 1,
          supervised_head_p_infil: 0.8,
          supervised_head_alert: 1,
          lr_p_infil: 0.35,
          lr_alert: 0,
          plain_lstm_p_infil: 0.4,
          plain_lstm_alert: 0,
          predicted_attack_stage: "Execution / Persistence",
          crosswalk_technique: "T1105",
          crosswalk_approximate: true,
          crosswalk_rationale: "Ingress tool transfer / scan.",
        },
      ],
    },
  ],
};

const MOCK_EVAL = {
  seed: 42,
  window_seconds: 5,
  windows_by_class: { benign: 82, attack: 190, total: 272, attack_prevalence: 0.6985 },
  windows_by_class_5pct: { benign: 82, attack: 4, total: 86, attack_prevalence: 0.0465 },
  rows_full: [
    {
      id: "lr",
      key: "logistic_regression",
      label: "Logistic Regression",
      roc_auc: 0.3227,
      pr_auc: 0.6395,
      pr_auc_ci: [0.4287, 0.8476],
      macro_f1: 0.3062,
      macro_f1_ci: [0.1616, 0.4499],
      precision: 0.6667,
      recall: 0.0947,
      fpr: 0.1098,
      fpr_at_80_recall: 0.9634,
      false_alerts_per_hour: 79.02,
      tp: 18,
      fp: 9,
      tn: 73,
      fn: 172,
      threshold: 0.8,
      median_relative_delay_windows: 0,
      median_relative_delay_seconds: 0,
      both_detected_episodes: 2,
      detected_episodes: 2,
      total_episodes: 4,
      windows_by_class: { benign: 82, attack: 190, total: 272, attack_prevalence: 0.6985 },
    },
    {
      id: "wm_benign",
      key: "world_model_benign_k5",
      label: "World Model (benign-only)",
      roc_auc: 0.7072,
      pr_auc: 0.841,
      pr_auc_ci: [0.6914, 0.9502],
      macro_f1: 0.3228,
      macro_f1_ci: [0.1903, 0.4363],
      precision: 0.9444,
      recall: 0.0895,
      fpr: 0.0122,
      fpr_at_80_recall: 0.561,
      false_alerts_per_hour: 8.78,
      tp: 17,
      fp: 1,
      tn: 81,
      fn: 173,
      threshold: 0.5,
      median_relative_delay_windows: 49,
      median_relative_delay_seconds: 245,
      both_detected_episodes: 1,
      detected_episodes: 1,
      total_episodes: 4,
      windows_by_class: { benign: 82, attack: 190, total: 272, attack_prevalence: 0.6985 },
    },
  ],
  rows_5pct: [
    {
      id: "wm_benign",
      key: "world_model_benign_k5",
      label: "World Model (benign-only)",
      roc_auc: 0.7072,
      pr_auc: 0.45,
      pr_auc_ci: [0.2, 0.7],
      macro_f1: 0.5,
      macro_f1_ci: [0.3, 0.7],
      precision: 0.7,
      recall: 0.1,
      fpr: 0.0122,
      fpr_at_80_recall: 0.561,
      false_alerts_per_hour: 8.78,
      tp: 1,
      fp: 1,
      tn: 81,
      fn: 3,
      threshold: 0.5,
      median_relative_delay_windows: null,
      median_relative_delay_seconds: null,
      both_detected_episodes: null,
      detected_episodes: null,
      total_episodes: null,
      windows_by_class: { benign: 82, attack: 4, total: 86, attack_prevalence: 0.0465 },
    },
  ],
  relative_detection_delay: {
    benign_k5_vs_lr: MOCK_REPLAYS.replays[1].relative_delay_vs_lr,
    benign_k5_vs_plain_lstm: MOCK_REPLAYS.replays[1].relative_delay_vs_plain_lstm,
    all_comparisons: {},
  },
  forecast_mse_vs_persistence: {
    k3: { val_benign_sequences: 165, val_lstm_mse: 0.6778, val_persistence_mse: 0.8475, val_lstm_beats_persistence: true, test_benign_sequences: 70, test_lstm_mse: 0.4637, test_persistence_mse: 0.5097, test_lstm_beats_persistence: true },
    k5: { val_benign_sequences: 156, val_lstm_mse: 0.677, val_persistence_mse: 0.8541, val_lstm_beats_persistence: true, test_benign_sequences: 62, test_lstm_mse: 0.4654, test_persistence_mse: 0.5328, test_lstm_beats_persistence: true },
  },
  window_ablation: [
    {
      window_seconds: 5,
      history_seconds: 60,
      total_windows: 1228,
      non_empty_windows: 1228,
      empty_window_rate: 0.0,
      mean_flows_per_nonempty_window: 97.71,
      median_flows_per_nonempty_window: 49.0,
      split_windows: { train: 562, val: 335, test: 331 },
      split_attack_windows: { train: 241, val: 117, test: 212 },
      sequence_counts: { k3: { train: 473, val: 264, test: 260 }, k5: { train: 461, val: 256, test: 252 } },
      lr_probe_test: { macro_f1: 0.3806, precision: 0.5285, recall: 0.3066, fpr: 0.4874 },
    },
  ],
  leave_one_attack_out_same_day: { status: "evaluated", shared_day_id: "Wednesday-14-02-2018", excluded_unseen_attack_class: "SSH-Bruteforce", windows_by_class: { benign: 100, attack: 50, total: 150, attack_prevalence: 0.33 } },
  unseen_day_plus_attack_stress_case: { label: "stress", excluded_attack_class: "Bot", test_day_id: "Friday-02-03-2018", windows_by_class: { benign: 80, attack: 20, total: 100, attack_prevalence: 0.2 } },
  threshold_transfer: { pooled_calibration: { pooled_p95_z_threshold: 2.38, total_benign_windows: 539 }, cross_day_transfer: [], fpr_drift_span_across_days: 0.08, note: "Thresholds drift across days." },
  cross_dataset_ctu13: { status: "pending", reason: "No local CTU-13 captures found." },
  what_did_not_work: ["Benign thresholds drift across capture days."],
};

const MOCK_CROSSWALK = {
  note: "Approximate crosswalk.",
  approximate: true,
  tactics: ["Benign", "Execution / Persistence"],
  mappings: [
    {
      dataset_label: "Infilteration",
      dataset: "CIC-IDS-2018",
      tactic: "Execution / Persistence",
      technique_id: "T1105",
      technique_name: "Ingress Tool Transfer",
      approximate: true,
      rationale: "Approximate payload + scan pattern.",
    },
  ],
};

const MOCK_OBSERVATORY = {
  dataset: {
    name: "CSE-CIC-IDS2018",
    seed: 42,
    small_sample_rows_per_file: 40000,
    total_flows_loaded: 119994,
    flows_per_day: { "Wednesday-14-02-2018": 39998, "Thursday-01-03-2018": 39998, "Friday-02-03-2018": 39998 },
    attack_labels_flow_level: { Benign: 88532, Infilteration: 11454 },
    default_window_seconds: 5,
    seq_len: 12,
    context_seconds: 60,
    state_dim: 35,
    windows_per_split: { train: 562, val: 335, test: 331 },
    attack_windows_per_split: { train: 241, val: 117, test: 212 },
    sequence_shapes: { k3: { train: [473, 12, 35] }, k5: { train: [461, 12, 35] } },
    clip_z: 5.0,
    required_csv_columns: ["Dst Port", "Protocol", "Timestamp", "Label"],
  },
  features: {
    total_count: 1,
    group_counts: { "Flow Statistics": 1, "TCP Flags": 0, "Timing / IAT Statistics": 0, "Protocol Indicators": 0 },
    items: [
      {
        name: "flow_count",
        group: "Flow Statistics",
        continuous: true,
        transform: "signed_log1p + train_zscore (±5 clip)",
        high_description: "elevated flow burst rate",
        low_description: "unusually quiet flow rate",
        index: 0,
      },
    ],
  },
  world_model: {
    k3: {
      horizon: 3,
      lookahead_seconds: 15,
      config: { input_dim: 35, hidden_dim: 32, num_layers: 1, horizon: 3, num_stages: 7, dropout: 0.25, div_weight: 0.5 },
      pretrain: { lr: 0.0003, patience: 6, epochs_ran: 30, best_epoch: 30, n_benign_train_sequences: 226, n_benign_val_sequences: 165, train_huber_curve: [0.3, 0.2], val_huber_curve: [0.4, 0.3], val_mse_autoregressive_curve: [0.9, 0.7], initial_val_mse: 0.9, final_val_mse: 0.6778, calibrated_div_prob_threshold: 0.5 },
      checkpoints: { benign: "artifacts/models/world_model_benign_k3.pt" },
    },
    k5: {
      horizon: 5,
      lookahead_seconds: 25,
      config: { input_dim: 35, hidden_dim: 32, num_layers: 1, horizon: 5, num_stages: 7, dropout: 0.25, div_weight: 0.5 },
      pretrain: { lr: 0.0003, patience: 6, epochs_ran: 30, best_epoch: 30, n_benign_train_sequences: 226, n_benign_val_sequences: 156, train_huber_curve: [0.3, 0.2], val_huber_curve: [0.4, 0.3], val_mse_autoregressive_curve: [0.9, 0.7], initial_val_mse: 0.9, final_val_mse: 0.677, calibrated_div_prob_threshold: 0.5 },
      checkpoints: { benign: "artifacts/models/world_model_benign_k5.pt" },
    },
  },
  runtime: {
    mode: "offline_precomputed",
    backend_api_connected: false,
    ctu13_status: "pending",
    ctu13_reason: "No CTU-13 files found.",
    last_completed_phase: "Phase 4",
    artifact_files: { phase1_summary: "artifacts/reports/phase1_summary.json" },
  },
};

describe("Full 13-page World Model IDS Observatory", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    window.scrollTo = vi.fn();
    window.location.hash = "#/login";
    window.sessionStorage.clear();
    window.localStorage.clear();
    delete document.documentElement.dataset.theme;
    document.documentElement.classList.remove("light");

    vi.stubGlobal(
      "EventSource",
      class {
        url: string;
        onerror: ((ev: Event) => void) | null = null;
        constructor(url: string) {
          this.url = url;
        }
        addEventListener() {}
        removeEventListener() {}
        close() {}
      },
    );

    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string | URL | Request) => {
        const s = String(url);
        let payload: unknown = MOCK_SUMMARY;
        if (s.includes("replays.json")) payload = MOCK_REPLAYS;
        else if (s.includes("eval.json")) payload = MOCK_EVAL;
        else if (s.includes("crosswalk.json")) payload = MOCK_CROSSWALK;
        else if (s.includes("observatory.json")) payload = MOCK_OBSERVATORY;
        else if (s.includes("/api/v1/stream/catalog")) {
          payload = {
            scaler_ready: true,
            models: [
              {
                key: "world_model_benign_k5",
                label: "World Model (benign-only, K=5 / 25s)",
                horizon: 5,
                benign_only: true,
                available: true,
                default_threshold: 0.5,
              },
            ],
            sources: [
              {
                key: "dataset_replay",
                label: "Mode B · CIC-IDS-2018 Dataset Replay",
                available: true,
                detail: "Mock dataset replay.",
              },
            ],
            features: ["flow_count", "pkt_rate", "byte_rate"],
          };
        } else if (s.includes("/api/v1/stream/sessions")) {
          payload = {
            session_id: "sess_mock",
            source_mode: "dataset_replay",
            model_key: "world_model_benign_k5",
            horizon: 5,
            replay_day: "all",
            threshold: 0.5,
            speed_ms: 350,
            cooldown_windows: 3,
            status: "stopped",
            status_reason: "Mock session ready.",
            step_counter: 0,
            total_source_windows: 100,
            source_cursor: 0,
            frames: [],
            alerts: [],
            event_log: [],
          };
        }
        return { ok: true, json: async () => payload } as Response;
      }),
    );
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.unstubAllGlobals();
  });

  it("derives deterministic alert events strictly from replay frames", () => {
    const events = deriveReplayAlerts(MOCK_REPLAYS.replays as never);
    expect(events).toHaveLength(1);
    expect(events[0].event_id).toBe("THU-K5-W001");
    expect(events[0].severity).toBe("critical");
  });

  it("navigates across all 13 pages cleanly without errors", async () => {
    await act(async () => {
      root.render(<App />);
    });

    // Page 01: Login
    expect(container.textContent).toContain("World Model IDS");
    expect(container.textContent).toContain("Welcome back");

    // Verify Light / Dark mode toggle and localStorage persistence
    const themeBtn = container.querySelector<HTMLButtonElement>('[data-testid="theme-toggle"]')!;
    expect(document.documentElement.dataset.theme).toBe("dark");
    await act(async () => {
      themeBtn.click();
    });
    expect(document.documentElement.dataset.theme).toBe("light");
    expect(window.localStorage.getItem("wm_ids_theme")).toBe("light");
    await act(async () => {
      themeBtn.click();
    });
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(window.localStorage.getItem("wm_ids_theme")).toBe("dark");

    // Verify Show/Hide password, Forgot Password, Create Account, and Google Demo badge on Login
    const pwInput = container.querySelector<HTMLInputElement>("#auth-password")!;
    const showBtn = container.querySelector<HTMLButtonElement>('button[aria-label="Show password"]')!;
    expect(pwInput.type).toBe("password");
    await act(async () => {
      showBtn.click();
    });
    expect(pwInput.type).toBe("text");

    const forgotBtn = Array.from(container.querySelectorAll<HTMLButtonElement>("button")).find((b) =>
      b.textContent?.includes("Forgot Password?"),
    )!;
    await act(async () => {
      forgotBtn.click();
    });
    expect(container.textContent).toContain("Check Account Status");

    const reqBtn = Array.from(container.querySelectorAll<HTMLButtonElement>("button")).find((b) =>
      b.textContent?.includes("Create Account"),
    )!;
    await act(async () => {
      reqBtn.click();
    });
    expect(container.textContent).toContain("Create operator access");

    expect(container.textContent).toContain("Continue with Google");
    expect(container.textContent).not.toContain("FRONTEND DEMO");
    expect(container.textContent).not.toContain("DEMO NOTICE");

    // Enter Overview via footer workspace link
    const enterBtn = Array.from(container.querySelectorAll<HTMLButtonElement>("button")).find((b) =>
      b.textContent?.includes("Research Observatory Workspace"),
    )!;
    await act(async () => {
      enterBtn.click();
    });
    expect(container.textContent).toContain("NETWORK INTELLIGENCE OVERVIEW");
    expect(container.textContent).toContain("The Forecast Horizon");

    // Visit every remaining page via Sidebar navigation
    const expectedHeadings: Record<string, string> = {
      live: "LIVE NETWORK MONITORING & FORECASTING",
      "world-model": "INSIDE THE WORLD MODEL",
      "replay-console": "REPLAY CONSOLE & THRESHOLD LAB",
      alerts: "SECURITY ALERTS",
      investigation: "ANOMALY INVESTIGATION",
      "attack-map": "ATTACK BEHAVIOUR MAPPING",
      generalisation: "DRIFT, CTU-13, CALIBRATION & STAGE FORECASTING",
      provenance: "EVIDENCE & PROVENANCE CENTRE",
    };

    const removedLabels = [
      "Data & Replay",
      "Feature Space",
      "Explanations",
      "Evaluation",
      "Experiment Workbench",
      "Research Roadmap",
      "System Observatory",
    ];
    for (const label of removedLabels) {
      expect(SIDEBAR_NAV_ITEMS.some((i) => i.label === label)).toBe(false);
    }

    for (const item of SIDEBAR_NAV_ITEMS) {
      if (item.route === "overview") continue;
      const navBtn = Array.from(container.querySelectorAll<HTMLButtonElement>("aside button")).find((b) =>
        b.textContent?.includes(item.label),
      )!;
      await act(async () => {
        navBtn.click();
      });
      expect(container.textContent).toContain(expectedHeadings[item.route]);
    }
  });

  it("redirects deleted module hash routes cleanly to Overview", async () => {
    const deletedHashes = [
      "#/data-replay",
      "#/feature-space",
      "#/explanations",
      "#/evaluation",
      "#/workbench",
      "#/roadmap",
      "#/observatory",
    ];

    await act(async () => {
      root.render(<App />);
    });
    await act(async () => {
      await Promise.resolve();
    });

    for (const h of deletedHashes) {
      await act(async () => {
        window.location.hash = h;
        window.dispatchEvent(new HashChangeEvent("hashchange"));
      });
      expect(container.textContent).toContain("NETWORK INTELLIGENCE OVERVIEW");
    }
  });
});
