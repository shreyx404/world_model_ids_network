// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { ModelToggle } from "../ModelToggle";
import { ResultsTable } from "../ResultsTable";
import type { CrosswalkData, EvalData, ReplayEpisode, ReplayFrame } from "../../types/data";

const SAMPLE_FRAME: ReplayFrame = {
  step: 10,
  timestamp: "14:00:50",
  observed_flow_count: 140,
  forecast_flow_count: 42,
  ground_truth_attack: 1,
  ground_truth_label: "Infilteration",
  world_model_p_div: 0.62,
  world_model_z_div: 2.1,
  world_model_alert: 1,
  supervised_head_p_infil: 0.71,
  supervised_head_alert: 1,
  lr_p_infil: 0.34,
  lr_alert: 0,
  plain_lstm_p_infil: 0.4,
  plain_lstm_alert: 0,
  predicted_attack_stage: "Initial Access",
  crosswalk_technique: "T1190",
  crosswalk_approximate: true,
  crosswalk_rationale: "Approximate flow pattern.",
};

const SAMPLE_REPLAY: ReplayEpisode = {
  replay_id: "rep_1",
  day_id: "Thursday-01-03-2018",
  segment_id: "Thursday-01-03-2018_seg3_mixed",
  horizon: 5,
  lookahead_seconds: 25,
  window_seconds: 5,
  world_model_threshold: 0.5,
  supervised_head_threshold: 0.5,
  lr_threshold: 0.8,
  plain_lstm_threshold: 0.5,
  n_frames: 1,
  n_attack_frames: 1,
  relative_delay_vs_lr: {
    definition: "baseline - wm",
    window_seconds: 5,
    total_episodes: 4,
    wm_detected_episodes: 3,
    baseline_detected_episodes: 2,
    both_detected_episodes: 2,
    wm_only_detected_episodes: 1,
    baseline_only_detected_episodes: 0,
    n_positive_episodes: 2,
    n_zero_episodes: 0,
    n_negative_episodes: 0,
    median_relative_delay_windows: 2,
    median_relative_delay_seconds: 10,
    mean_relative_delay_windows: 2,
    mean_relative_delay_seconds: 10,
    median_wm_delay_windows: 1,
    median_baseline_delay_windows: 3,
  },
  relative_delay_vs_plain_lstm: {
    definition: "baseline - wm",
    window_seconds: 5,
    total_episodes: 4,
    wm_detected_episodes: 3,
    baseline_detected_episodes: 2,
    both_detected_episodes: 2,
    wm_only_detected_episodes: 1,
    baseline_only_detected_episodes: 0,
    n_positive_episodes: 2,
    n_zero_episodes: 0,
    n_negative_episodes: 0,
    median_relative_delay_windows: 2,
    median_relative_delay_seconds: 10,
    mean_relative_delay_windows: 2,
    mean_relative_delay_seconds: 10,
    median_wm_delay_windows: 1,
    median_baseline_delay_windows: 3,
  },
  shap_explanations: {},
  frames: [SAMPLE_FRAME],
};

const SAMPLE_EVAL: EvalData = {
  seed: 42,
  window_seconds: 5,
  windows_by_class: { benign: 82, attack: 132, total: 214, attack_prevalence: 0.6168 },
  windows_by_class_5pct: { benign: 82, attack: 4, total: 86, attack_prevalence: 0.0465 },
  rows_full: [
    {
      id: "lr",
      key: "logistic_regression",
      label: "Logistic Regression",
      roc_auc: 0.85,
      pr_auc: 0.9,
      pr_auc_ci: [0.8, 0.95],
      macro_f1: 0.78,
      macro_f1_ci: [0.7, 0.85],
      precision: 0.88,
      recall: 0.72,
      fpr: 0.02,
      fpr_at_80_recall: 0.09,
      false_alerts_per_hour: 12.0,
      median_relative_delay_windows: 0,
      median_relative_delay_seconds: 0,
      both_detected_episodes: 2,
      detected_episodes: 2,
      total_episodes: 4,
      windows_by_class: { benign: 82, attack: 132, total: 214, attack_prevalence: 0.6168 },
    },
    {
      id: "wm_benign",
      key: "world_model_benign_k5",
      label: "World Model (benign-only)",
      roc_auc: 0.78,
      pr_auc: 0.84,
      pr_auc_ci: [0.69, 0.95],
      macro_f1: 0.68,
      macro_f1_ci: [0.55, 0.8],
      precision: 0.84,
      recall: 0.56,
      fpr: 0.012,
      fpr_at_80_recall: 0.14,
      false_alerts_per_hour: 8.8,
      median_relative_delay_windows: -3,
      median_relative_delay_seconds: -15,
      both_detected_episodes: 1,
      detected_episodes: 3,
      total_episodes: 4,
      windows_by_class: { benign: 82, attack: 132, total: 214, attack_prevalence: 0.6168 },
    },
  ],
  rows_5pct: [
    {
      id: "lr",
      key: "logistic_regression",
      label: "Logistic Regression",
      roc_auc: 0.85,
      pr_auc: 0.52,
      pr_auc_ci: [0.3, 0.75],
      macro_f1: 0.65,
      macro_f1_ci: [0.5, 0.78],
      precision: 0.45,
      recall: 0.72,
      fpr: 0.02,
      fpr_at_80_recall: 0.09,
      false_alerts_per_hour: 12.0,
      median_relative_delay_windows: 0,
      median_relative_delay_seconds: 0,
      both_detected_episodes: 2,
      detected_episodes: 2,
      total_episodes: 4,
      windows_by_class: { benign: 82, attack: 4, total: 86, attack_prevalence: 0.0465 },
    },
    {
      id: "wm_benign",
      key: "world_model_benign_k5",
      label: "World Model (benign-only)",
      roc_auc: 0.78,
      pr_auc: 0.48,
      pr_auc_ci: [0.25, 0.72],
      macro_f1: 0.62,
      macro_f1_ci: [0.48, 0.74],
      precision: 0.6,
      recall: 0.56,
      fpr: 0.012,
      fpr_at_80_recall: 0.14,
      false_alerts_per_hour: 8.8,
      median_relative_delay_windows: null,
      median_relative_delay_seconds: null,
      both_detected_episodes: null,
      detected_episodes: null,
      total_episodes: null,
      windows_by_class: { benign: 82, attack: 4, total: 86, attack_prevalence: 0.0465 },
    },
  ],
  relative_detection_delay: {
    benign_k5_vs_lr: SAMPLE_REPLAY.relative_delay_vs_lr,
    benign_k5_vs_plain_lstm: SAMPLE_REPLAY.relative_delay_vs_plain_lstm,
    all_comparisons: {},
  },
  forecast_mse_vs_persistence: {
    k3: {
      val_benign_sequences: 20,
      val_lstm_mse: 0.42,
      val_persistence_mse: 0.61,
      val_lstm_beats_persistence: true,
      test_benign_sequences: 30,
      test_lstm_mse: 0.51,
      test_persistence_mse: 0.68,
      test_lstm_beats_persistence: true,
    },
    k5: {
      val_benign_sequences: 20,
      val_lstm_mse: 0.49,
      val_persistence_mse: 0.65,
      val_lstm_beats_persistence: true,
      test_benign_sequences: 30,
      test_lstm_mse: 0.58,
      test_persistence_mse: 0.72,
      test_lstm_beats_persistence: true,
    },
  },
  leave_one_attack_out_same_day: {
    status: "evaluated",
    shared_day_id: "Wednesday-14-02-2018",
    excluded_unseen_attack_class: "SSH-Bruteforce",
    windows_by_class: { benign: 40, attack: 25, total: 65, attack_prevalence: 0.38 },
  },
  unseen_day_plus_attack_stress_case: {
    label: "stress",
    excluded_attack_class: "Bot",
    test_day_id: "Friday-02-03-2018",
    windows_by_class: { benign: 30, attack: 18, total: 48, attack_prevalence: 0.375 },
  },
  threshold_transfer: {
    pooled_calibration: { pooled_p95_z_threshold: 1.96, total_benign_windows: 240 },
    cross_day_transfer: [
      {
        calibrated_on_day: "Wednesday",
        source_p95_z_threshold: 1.85,
        evaluated_on_day: "Thursday",
        target_benign_windows: 35,
        target_fpr: 0.085,
        target_false_alerts_per_hour: 61.2,
      },
    ],
    fpr_drift_span_across_days: 0.08,
    note: "Thresholds drift across days.",
  },
  cross_dataset_ctu13: { status: "pending", reason: "No CTU-13 files found." },
  what_did_not_work: ["Threshold drift persists across days."],
};

const SAMPLE_CROSSWALK: CrosswalkData = {
  note: "Approximate crosswalk.",
  approximate: true,
  tactics: ["Benign", "Credential Access"],
  mappings: [
    {
      dataset_label: "Benign",
      dataset: "CIC-IDS-2018",
      tactic: "Benign",
      technique_id: "N/A",
      technique_name: "Normal Baseline Traffic",
      approximate: false,
      rationale: "Normal flows.",
    },
    {
      dataset_label: "FTP-BruteForce",
      dataset: "CIC-IDS-2018",
      tactic: "Credential Access",
      technique_id: "T1110",
      technique_name: "Brute Force",
      approximate: true,
      rationale: "Repeated auth bursts.",
    },
  ],
};

describe("Interactive workspace controls", () => {
  let container: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
  });

  it("highlights disagreement and responds live to custom WM threshold in ModelToggle", async () => {
    await act(async () => {
      root.render(<ModelToggle replay={SAMPLE_REPLAY} frame={SAMPLE_FRAME} effectiveWmThreshold={0.5} />);
    });
    expect(container.textContent).toContain("Models Disagree");

    // Raise threshold above sample world_model_p_div (0.62) -> switches WM verdict to NORMAL
    await act(async () => {
      root.render(<ModelToggle replay={SAMPLE_REPLAY} frame={SAMPLE_FRAME} effectiveWmThreshold={0.75} />);
    });
    expect(container.textContent).not.toContain("Models Disagree");
    expect(container.textContent).toContain("@ τ=0.75");
  });

  it("supports clicking rows, threshold transfer tab, and tactic-filtered ATT&CK crosswalk in ResultsTable", async () => {
    await act(async () => {
      root.render(<ResultsTable evalData={SAMPLE_EVAL} crosswalk={SAMPLE_CROSSWALK} />);
    });

    // Click Logistic Regression row
    const lrCell = Array.from(container.querySelectorAll("tbody tr")).find((tr) =>
      tr.textContent?.includes("Logistic Regression"),
    ) as HTMLElement;
    await act(async () => {
      lrCell.click();
    });
    expect(container.textContent).toContain("88.0%"); // Precision of LR in detail strip

    // Switch to MITRE ATT&CK Crosswalk tab and filter by Credential Access
    const crosswalkTab = Array.from(container.querySelectorAll('[role="tab"]')).find((btn) =>
      btn.textContent?.includes("MITRE ATT&CK Crosswalk"),
    ) as HTMLButtonElement;
    await act(async () => {
      crosswalkTab.click();
    });
    expect(container.textContent).toContain("FTP-BruteForce");

    const credFilter = Array.from(container.querySelectorAll("button")).find(
      (btn) => btn.textContent === "Credential Access",
    ) as HTMLButtonElement;
    await act(async () => {
      credFilter.click();
    });
    expect(container.textContent).toContain("T1110");
    expect(container.textContent).not.toContain("Normal Baseline Traffic");
  });
});
