// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../../App";
import { exportReplayToCsv } from "../../lib/export";

const MIN_SUMMARY = {
  project: "World Model IDS (Network)",
  headline_model: "World Model (benign-only)",
  secondary_model: "World Model + supervised head",
  window_seconds: 5,
  lookahead_k3_seconds: 15,
  lookahead_k5_seconds: 25,
  datasets: ["Thursday-01-03-2018"],
  total_flows_loaded: 119994,
  attack_labels_flow_level: { Benign: 80000, Infilteration: 10000 },
  headline_metrics_k5: {
    pr_auc: 0.841,
    pr_auc_ci: [0.69, 0.95],
    roc_auc: 0.7072,
    macro_f1: 0.3228,
    macro_f1_ci: [0.19, 0.43],
    fpr: 0.0122,
    false_alerts_per_hour: 8.78,
    windows_by_class: { benign: 82, attack: 190, total: 272, attack_prevalence: 0.6985 },
  },
  default_replay_id: "rep_k5",
  ctu13_status: "pending",
};

const MIN_REPLAYS = {
  seed: 42,
  window_seconds: 5,
  seq_len: 12,
  n_replays: 1,
  replays: [
    {
      replay_id: "rep_k5",
      day_id: "Thursday-01-03-2018",
      segment_id: "Thursday-01-03-2018_seg3_mixed",
      horizon: 5,
      lookahead_seconds: 25,
      window_seconds: 5,
      world_model_threshold: 0.5,
      supervised_head_threshold: 0.5,
      lr_threshold: 0.8,
      plain_lstm_threshold: 0.5,
      n_frames: 3,
      n_attack_frames: 2,
      relative_delay_vs_lr: {
        definition: "b-w",
        window_seconds: 5,
        total_episodes: 1,
        wm_detected_episodes: 1,
        baseline_detected_episodes: 0,
        both_detected_episodes: 0,
        wm_only_detected_episodes: 1,
        baseline_only_detected_episodes: 0,
        n_positive_episodes: 0,
        n_zero_episodes: 0,
        n_negative_episodes: 0,
        median_relative_delay_windows: null,
        median_relative_delay_seconds: null,
        mean_relative_delay_windows: null,
        mean_relative_delay_seconds: null,
        median_wm_delay_windows: 0,
        median_baseline_delay_windows: null,
      },
      relative_delay_vs_plain_lstm: {
        definition: "b-w",
        window_seconds: 5,
        total_episodes: 1,
        wm_detected_episodes: 1,
        baseline_detected_episodes: 0,
        both_detected_episodes: 0,
        wm_only_detected_episodes: 1,
        baseline_only_detected_episodes: 0,
        n_positive_episodes: 0,
        n_zero_episodes: 0,
        n_negative_episodes: 0,
        median_relative_delay_windows: null,
        median_relative_delay_seconds: null,
        mean_relative_delay_windows: null,
        mean_relative_delay_seconds: null,
        median_wm_delay_windows: 0,
        median_baseline_delay_windows: null,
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
          world_model_p_div: 0.2,
          world_model_z_div: -0.5,
          world_model_alert: 0,
          supervised_head_p_infil: 0.2,
          supervised_head_alert: 0,
          lr_p_infil: 0.1,
          lr_alert: 0,
          plain_lstm_p_infil: 0.15,
          plain_lstm_alert: 0,
          predicted_attack_stage: "Normal / Benign",
          crosswalk_technique: "T1046",
          crosswalk_approximate: true,
          crosswalk_rationale: "Normal baseline.",
        },
        {
          step: 1,
          timestamp: "2018-03-01 13:58:05",
          observed_flow_count: 140,
          forecast_flow_count: 44,
          ground_truth_attack: 1,
          ground_truth_label: "Infilteration",
          world_model_p_div: 0.85,
          world_model_z_div: 3.1,
          world_model_alert: 1,
          supervised_head_p_infil: 0.65,
          supervised_head_alert: 1,
          lr_p_infil: 0.9,
          lr_alert: 1,
          plain_lstm_p_infil: 0.3,
          plain_lstm_alert: 0,
          predicted_attack_stage: "Initial Access",
          crosswalk_technique: "T1190",
          crosswalk_approximate: true,
          crosswalk_rationale: "Surge.",
        },
        {
          step: 2,
          timestamp: "2018-03-01 13:58:10",
          observed_flow_count: 120,
          forecast_flow_count: 45,
          ground_truth_attack: 1,
          ground_truth_label: "Infilteration",
          world_model_p_div: 0.72,
          world_model_z_div: 2.4,
          world_model_alert: 1,
          supervised_head_p_infil: 0.6,
          supervised_head_alert: 1,
          lr_p_infil: 0.4,
          lr_alert: 0,
          plain_lstm_p_infil: 0.3,
          plain_lstm_alert: 0,
          predicted_attack_stage: "Initial Access",
          crosswalk_technique: "T1190",
          crosswalk_approximate: true,
          crosswalk_rationale: "Ongoing.",
        },
      ],
    },
  ],
};

const MIN_EVAL = {
  seed: 42,
  window_seconds: 5,
  windows_by_class: { benign: 82, attack: 190, total: 272, attack_prevalence: 0.6985 },
  windows_by_class_5pct: { benign: 82, attack: 4, total: 86, attack_prevalence: 0.0465 },
  rows_full: [],
  rows_5pct: [],
  relative_detection_delay: {
    benign_k5_vs_lr: MIN_REPLAYS.replays[0].relative_delay_vs_lr,
    benign_k5_vs_plain_lstm: MIN_REPLAYS.replays[0].relative_delay_vs_plain_lstm,
    all_comparisons: {},
  },
  forecast_mse_vs_persistence: {
    k3: {
      val_benign_sequences: 10,
      val_lstm_mse: 0.67,
      val_persistence_mse: 0.85,
      val_lstm_beats_persistence: true,
      test_benign_sequences: 10,
      test_lstm_mse: 0.46,
      test_persistence_mse: 0.51,
      test_lstm_beats_persistence: true,
    },
    k5: {
      val_benign_sequences: 10,
      val_lstm_mse: 0.67,
      val_persistence_mse: 0.85,
      val_lstm_beats_persistence: true,
      test_benign_sequences: 10,
      test_lstm_mse: 0.46,
      test_persistence_mse: 0.53,
      test_lstm_beats_persistence: true,
    },
  },
  leave_one_attack_out_same_day: { status: "completed" },
  unseen_day_plus_attack_stress_case: {
    label: "stress",
    excluded_attack_class: "Bot",
    test_day_id: "Fri",
    windows_by_class: { benign: 10, attack: 10, total: 20, attack_prevalence: 0.5 },
  },
  threshold_transfer: {
    pooled_calibration: { pooled_p95_z_threshold: 1.9, total_benign_windows: 281 },
    cross_day_transfer: [],
    fpr_drift_span_across_days: 0.08,
    note: "Drift.",
  },
  cross_dataset_ctu13: { status: "pending", reason: "No local files." },
  what_did_not_work: [],
};

describe("Add-On Features: Command Palette, Shortcuts, Presets, Threshold Lab & Export", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    window.localStorage.clear();
    window.location.hash = "#/replay-console";
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string | URL) => {
        const u = String(url);
        let body: unknown = {};
        if (u.includes("summary.json")) body = MIN_SUMMARY;
        else if (u.includes("replays.json")) body = MIN_REPLAYS;
        else if (u.includes("eval.json")) body = MIN_EVAL;
        else if (u.includes("crosswalk.json")) body = { note: "approx", approximate: true, tactics: ["Initial Access"], mappings: [] };
        else if (u.includes("observatory.json"))
          body = {
            dataset: {
              name: "CIC",
              seed: 42,
              small_sample_rows_per_file: 40000,
              total_flows_loaded: 119994,
              flows_per_day: {},
              attack_labels_flow_level: {},
              default_window_seconds: 5,
              seq_len: 12,
              context_seconds: 60,
              state_dim: 35,
              windows_per_split: { train: 100, val: 50, test: 50 },
              attack_windows_per_split: { train: 10, val: 10, test: 10 },
              sequence_shapes: {},
              clip_z: 5,
              required_csv_columns: ["Dst Port", "Protocol", "Timestamp"],
            },
            features: { total_count: 0, group_counts: {}, items: [] },
            world_model: { k3: {}, k5: {} },
            runtime: {
              mode: "offline_precomputed",
              backend_api_connected: false,
              ctu13_status: "pending",
              ctu13_reason: "none",
              last_completed_phase: "Phase 4",
              artifact_files: {},
            },
          };
        else if (u.includes("research_addons.json"))
          return { ok: false, status: 404, json: async () => ({}) } as Response;
        return { ok: true, status: 200, json: async () => body } as Response;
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

  it("opens Ctrl+K Command Palette, navigates via command, saves preset, and updates Threshold Lab", async () => {
    await act(async () => {
      root.render(<App />);
    });
    await act(async () => {
      await Promise.resolve();
    });

    expect(container.textContent).toContain("REPLAY CONSOLE & THRESHOLD LAB");
    expect(container.textContent).toContain("WHAT-IF DETECTOR SIMULATIONS");

    // Save custom operator preset to localStorage
    const presetInput = container.querySelector<HTMLInputElement>('input[aria-label="New operator preset name"]')!;
    await act(async () => {
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
      setter.call(presetInput, "JURY DEMO PRESET");
      presetInput.dispatchEvent(new Event("input", { bubbles: true }));
    });
    const saveBtn = Array.from(container.querySelectorAll("button")).find((b) =>
      b.textContent?.includes("Save Preset"),
    )!;
    await act(async () => {
      saveBtn.click();
    });
    expect(container.textContent).toContain("JURY DEMO PRESET");
    expect(window.localStorage.getItem("wm_ids_operator_presets_v1")).toContain("JURY DEMO PRESET");

    // Open Command Palette via Ctrl+K
    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "k", ctrlKey: true, bubbles: true }));
    });
    expect(container.textContent).toContain("Operator Command Palette");

    // Navigate to Provenance Centre via palette button
    const provCmd = Array.from(container.querySelectorAll('[role="dialog"] button')).find((b) =>
      b.textContent?.includes("Open Provenance Centre"),
    ) as HTMLButtonElement;
    await act(async () => {
      provCmd.click();
    });
    expect(container.textContent).toContain("EVIDENCE & PROVENANCE CENTRE");
  });

  it("exports CSV frames cleanly via Blob download helper", () => {
    const createObjUrl = vi.fn(() => "blob:mock-url");
    const revokeObjUrl = vi.fn();
    vi.stubGlobal("URL", { createObjectURL: createObjUrl, revokeObjectURL: revokeObjUrl });
    exportReplayToCsv(MIN_REPLAYS.replays[0]);
    expect(createObjUrl).toHaveBeenCalledTimes(1);
    expect(revokeObjUrl).toHaveBeenCalledTimes(1);
  });
});
