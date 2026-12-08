/** Real underlying data export helpers (CSV / JSON) — never fabricated. */

import type { DerivedAlertEvent, ReplayEpisode, ReplayFrame } from "@/types/data";

function triggerDownload(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function exportReplayToCsv(replay: ReplayEpisode) {
  const headers = [
    "step",
    "timestamp",
    "observed_flow_count",
    "forecast_flow_count",
    "world_model_p_div",
    "world_model_z_div",
    "world_model_alert",
    "supervised_head_p_infil",
    "lr_p_infil",
    "plain_lstm_p_infil",
    "ground_truth_attack",
    "ground_truth_label",
    "predicted_attack_stage",
  ];
  const lines = [headers.join(",")];
  for (const f of replay.frames) {
    lines.push(
      [
        f.step,
        JSON.stringify(f.timestamp),
        f.observed_flow_count,
        f.forecast_flow_count,
        f.world_model_p_div,
        f.world_model_z_div,
        f.world_model_alert,
        f.supervised_head_p_infil,
        f.lr_p_infil,
        f.plain_lstm_p_infil,
        f.ground_truth_attack,
        JSON.stringify(f.ground_truth_label),
        JSON.stringify(f.predicted_attack_stage),
      ].join(","),
    );
  }
  triggerDownload(`${replay.replay_id}_frames.csv`, lines.join("\n"), "text/csv;charset=utf-8");
}

export function exportJsonArtifact(filename: string, payload: unknown) {
  triggerDownload(filename, JSON.stringify(payload, null, 2), "application/json;charset=utf-8");
}

export function exportWindowJson(replay: ReplayEpisode, frame: ReplayFrame) {
  exportJsonArtifact(`${replay.replay_id}_window_${frame.step}.json`, {
    replay_id: replay.replay_id,
    horizon: replay.horizon,
    window_seconds: replay.window_seconds,
    threshold: replay.world_model_threshold,
    frame,
  });
}

export function exportInvestigationReport(
  event: DerivedAlertEvent | null,
  frame: ReplayFrame | null,
  replay: ReplayEpisode | null,
  shap: unknown,
) {
  exportJsonArtifact(
    `investigation_${event?.event_id ?? `step_${frame?.step ?? 0}`}.json`,
    {
      exported_utc: new Date().toISOString(),
      replay_id: replay?.replay_id ?? null,
      horizon: replay?.horizon ?? null,
      event,
      frame,
      shap_attribution: shap,
    },
  );
}
