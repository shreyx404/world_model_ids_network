import { useState } from "react";
import { ForecastHorizon } from "@/components/charts/ForecastHorizon";
import { ObservedPredictedChart } from "@/components/charts/ObservedPredictedChart";
import { useObservatory } from "@/context/ObservatoryContext";
import { exportInvestigationReport } from "@/lib/export";
import type { InvestigationState } from "@/types/data";

interface EventSpecificShap {
  window_id: number;
  detector: string;
  detector_score: number;
  score_explained: string;
  attribution_disclaimer: string;
  additivity_residual: number;
  backend: string;
  top_features: Array<{
    feature: string;
    feature_group?: string;
    shap_value: number;
    share_pct: number;
    z_value: number;
    raw_value?: number;
    transformed_value?: number;
    direction: "increases_risk" | "reduces_risk";
    plain_language: string;
  }>;
}

/**
 * PAGE 08 — INVESTIGATION
 * ANOMALY INVESTIGATION structured around:
 * 1) What was expected? 2) What actually happened?
 * 3) Where did they diverge? 4) Why was this flagged? (Event-specific SHAP)
 */
export function Investigation() {
  const {
    activeReplay,
    activeStep,
    activeFrame,
    setActiveStep,
    effectiveThreshold,
    selectedEvent,
    alertStatuses,
    setAlertStatus,
    nearestShap,
    uploadedRun,
    isUploadedRunActive,
    navigate,
  } = useObservatory();

  const [liveShap, setLiveShap] = useState<EventSpecificShap | null>(null);
  const [shapDetector, setShapDetector] = useState<"world_model_benign" | "world_model_supervised">("world_model_benign");
  const [shapLoading, setShapLoading] = useState(false);
  const [shapErr, setShapErr] = useState<string | null>(null);

  if (!activeReplay || !activeFrame) return null;

  const fetchEventShap = async (det: "world_model_benign" | "world_model_supervised" = shapDetector) => {
    if (!uploadedRun) return;
    setShapLoading(true);
    setShapErr(null);
    try {
      const res = await fetch(
        `/api/v1/runs/${uploadedRun.run_id}/explanations/${activeStep}?detector=${det}`,
      );
      if (!res.ok) {
        const err = (await res.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(err?.detail || `HTTP ${res.status}`);
      }
      setLiveShap((await res.json()) as EventSpecificShap);
    } catch (e: unknown) {
      setShapErr(e instanceof Error ? e.message : "Failed to compute event-specific SHAP.");
    } finally {
      setShapLoading(false);
    }
  };

  const eventId =
    selectedEvent && selectedEvent.replay_id === activeReplay.replay_id && selectedEvent.step === activeStep
      ? selectedEvent.event_id
      : `${activeReplay.day_id.slice(0, 3).toUpperCase()}-K${activeReplay.horizon}-W${String(activeStep).padStart(3, "0")}`;

  const status: InvestigationState = alertStatuses[eventId] ?? "Open";
  const residual = activeFrame.observed_flow_count - activeFrame.forecast_flow_count;
  const pctGap =
    activeFrame.forecast_flow_count > 0
      ? (residual / activeFrame.forecast_flow_count) * 100
      : 0;
  const isCritical = activeFrame.world_model_p_div >= effectiveThreshold;

  const prevWindow = activeStep > 0 ? activeReplay.frames[activeStep - 1] : null;

  return (
    <div className="space-y-6">
      {/* Header & Triage Actions */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="mono-label text-[#F17E86]">Page 08 · Event Forensics</p>
          <h1 className="font-display mt-1 text-3xl font-semibold tracking-tight text-[#DCEAF4]">
            ANOMALY INVESTIGATION · <span className="font-mono-tabular text-[#65DDF5]">{eventId}</span>
          </h1>
          <p className="mt-1 text-sm text-[#7F97AE]">
            {activeReplay.day_id} · Window #{activeFrame.step} ({activeFrame.timestamp}) · Ground Truth:{" "}
            <span className="text-[#DCEAF4]">{activeFrame.ground_truth_label}</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {(["Open", "Investigating", "Reviewed"] as const).map((st) => (
            <button
              key={st}
              type="button"
              onClick={() => setAlertStatus(eventId, st)}
              className={`mono-label cursor-pointer border px-3 py-1.5 text-[10px] ${
                status === st
                  ? "border-[#5EDAC0] bg-[#5EDAC0]/15 text-[#5EDAC0]"
                  : "border-[#1B2C3E] text-[#7F97AE] hover:text-[#DCEAF4]"
              }`}
            >
              {st}
            </button>
          ))}
        </div>
      </div>

      {/* 4 Narrative Forensic Cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="vault-panel border-l-2 border-l-[#65DDF5] p-5">
          <span className="mono-label text-[#65DDF5]">01 · What Was Expected?</span>
          <p className="font-display font-mono-tabular mt-2 text-2xl font-semibold text-[#65DDF5]">
            {activeFrame.forecast_flow_count.toFixed(0)} flows / 5s
          </p>
          <p className="mt-2 text-xs leading-relaxed text-[#9BB2C7]">
            Based on the preceding 12-window context (60s){prevWindow ? `, which ran at ${prevWindow.observed_flow_count.toFixed(0)} flows/5s` : ""}, the benign-only LSTM world model expected normal cadence to hold around {activeFrame.forecast_flow_count.toFixed(0)} flows.
          </p>
        </div>

        <div className="vault-panel border-l-2 border-l-[#DCEAF4] p-5">
          <span className="mono-label text-[#DCEAF4]">02 · What Actually Happened?</span>
          <p className="font-display font-mono-tabular mt-2 text-2xl font-semibold text-[#DCEAF4]">
            {activeFrame.observed_flow_count.toFixed(0)} flows / 5s
          </p>
          <p className="mt-2 text-xs leading-relaxed text-[#9BB2C7]">
            Observed traffic recorded {activeFrame.observed_flow_count.toFixed(0)} flows (delta{" "}
            <span className={residual >= 0 ? "text-[#F17E86]" : "text-[#F3BD68]"}>
              {residual >= 0 ? "+" : ""}{residual.toFixed(0)} flows / {pctGap >= 0 ? "+" : ""}{pctGap.toFixed(0)}%
            </span>
            ). World Model: {isCritical ? "ALERT" : "NORMAL"} · Logistic Regression: {activeFrame.lr_alert === 1 ? "ALERT" : "NORMAL"}.
          </p>
        </div>

        <div className="vault-panel border-l-2 border-l-[#F3BD68] p-5">
          <span className="mono-label text-[#F3BD68]">03 · Where Did They Diverge?</span>
          <p className="font-display font-mono-tabular mt-2 text-2xl font-semibold text-[#F17E86]">
            {(activeFrame.world_model_p_div * 100).toFixed(1)}% · z = {activeFrame.world_model_z_div >= 0 ? "+" : ""}{activeFrame.world_model_z_div.toFixed(2)}
          </p>
          <p className="mt-2 text-xs leading-relaxed text-[#9BB2C7]">
            Across the {activeReplay.horizon}-step rollout ({activeReplay.lookahead_seconds}s horizon), normalised trajectory divergence reached{" "}
            {(activeFrame.world_model_p_div * 100).toFixed(1)}% vs calibrated threshold {(effectiveThreshold * 100).toFixed(0)}%.
          </p>
        </div>

        <div className="vault-panel border-l-2 border-l-[#F17E86] p-5">
          <span className="mono-label text-[#F17E86]">04 · Why Was This Flagged?</span>
          <p className="mt-2 text-sm font-medium text-[#DCEAF4]">
            Approx. Tactic: {activeFrame.predicted_attack_stage}{" "}
            <span className="font-mono-tabular text-xs text-[#F3BD68]">({activeFrame.crosswalk_technique})</span>
          </p>
          <p className="mt-1.5 text-xs leading-relaxed text-[#9BB2C7]">
            {nearestShap.shap?.top_features[0]
              ? `Primary SHAP driver: ${nearestShap.shap.top_features[0].feature} — ${nearestShap.shap.top_features[0].plain_language}.`
              : activeFrame.crosswalk_rationale}
          </p>
          <div className="mt-3 flex flex-wrap gap-3">
            <button
              type="button"
              onClick={() => navigate("attack-map")}
              className="mono-label cursor-pointer text-[10px] text-[#F3BD68] hover:underline"
            >
              View ATT&amp;CK Mapping →
            </button>
          </div>
        </div>
      </div>

      {/* Zoomed Trajectory + Synchronized Forecast Horizon */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[1.2fr_1fr]">
        <div className="vault-panel p-5">
          <span className="mono-label text-[#65DDF5]">Local Context + Rollout Divergence Zoom</span>
          <p className="mt-1 mb-3 text-xs text-[#7F97AE]">
            12 history context windows before w{activeStep} and +{activeReplay.horizon} rollout horizon ahead.
          </p>
          <ObservedPredictedChart replay={activeReplay} focusStep={activeStep} />
        </div>

        <div className="vault-panel p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-2">
            <div>
              <span className="mono-label text-[#DCEAF4]">
                WHY WAS THIS FLAGGED? · w{liveShap?.window_id ?? nearestShap.shapStep ?? activeStep}
              </span>
              <span className="ml-2 font-mono-tabular text-[10px] text-[#5EDAC0]">
                {liveShap
                  ? `${liveShap.backend} (${liveShap.score_explained})`
                  : nearestShap.shap
                    ? `${nearestShap.shap.backend} (Anchor w${nearestShap.shapStep})`
                    : "Pending live explanation"}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {isUploadedRunActive && (
                <>
                  <select
                    aria-label="Select detector score for SHAP"
                    value={shapDetector}
                    onChange={(e) => {
                      const d = e.target.value as "world_model_benign" | "world_model_supervised";
                      setShapDetector(d);
                      void fetchEventShap(d);
                    }}
                    className="border border-[#1B2C3E] bg-[#070D16] px-2 py-0.5 font-mono text-[10px] text-[#DCEAF4]"
                  >
                    <option value="world_model_benign">Benign Divergence Score</option>
                    <option value="world_model_supervised">Supervised Head Score</option>
                  </select>
                  <button
                    type="button"
                    disabled={shapLoading}
                    onClick={() => void fetchEventShap()}
                    className="mono-label cursor-pointer border border-[#65DDF5]/60 bg-[#65DDF5]/15 px-2 py-0.5 text-[10px] text-[#65DDF5]"
                  >
                    {shapLoading ? "Computing…" : `Explain w${activeStep}`}
                  </button>
                </>
              )}
              <button
                type="button"
                onClick={() => exportInvestigationReport(selectedEvent, activeFrame, activeReplay, liveShap ?? nearestShap.shap)}
                className="mono-label cursor-pointer border border-[#1B2C3E] px-2 py-0.5 text-[10px] text-[#9BB2C7] hover:border-[#65DDF5]"
              >
                Export Report
              </button>
            </div>
          </div>

          {shapErr && <p className="mt-2 text-xs text-[#F17E86]">{shapErr}</p>}

          {(liveShap?.top_features ?? nearestShap.shap?.top_features) ? (
            <>
              <ul className="mt-3 space-y-2.5">
                {(liveShap?.top_features ?? nearestShap.shap!.top_features).map((f) => (
                  <li key={f.feature} className="space-y-1 text-xs">
                    <div className="flex justify-between font-mono-tabular">
                      <span className="text-[#DCEAF4]">
                        {f.feature}
                        {"feature_group" in f && f.feature_group ? (
                          <span className="ml-1.5 text-[10px] text-[#7F97AE]">[{f.feature_group}]</span>
                        ) : null}
                      </span>
                      <span className={f.direction === "increases_risk" ? "text-[#F3BD68]" : "text-[#5EDAC0]"}>
                        {f.shap_value >= 0 ? "+" : ""}{f.shap_value.toFixed(4)} ({f.share_pct.toFixed(1)}%)
                      </span>
                    </div>
                    <div className="h-1.5 w-full bg-[#070D16]">
                      <div
                        className={f.direction === "increases_risk" ? "h-1.5 bg-[#F3BD68]" : "h-1.5 bg-[#5EDAC0]"}
                        style={{ width: `${Math.min(100, Math.max(6, f.share_pct * 4))}%` }}
                      />
                    </div>
                    <p className="text-[11px] text-[#7F97AE]">
                      {f.plain_language}
                      {"raw_value" in f && f.raw_value !== undefined
                        ? ` · raw=${f.raw_value} -> log1p=${f.transformed_value}`
                        : ""}
                    </p>
                  </li>
                ))}
              </ul>
              <p className="mt-3 border-t border-[#1B2C3E] pt-2 text-[10px] text-[#7F97AE]">
                {liveShap
                  ? `${liveShap.attribution_disclaimer} Additivity residual: ${liveShap.additivity_residual}.`
                  : "Model-attribution evidence (not causal proof). Precomputed anchor shown for offline replay; use Live Monitor or Replay Console for live per-window SHAP."}
              </p>
            </>
          ) : (
            <p className="mt-3 text-xs text-[#7F97AE]">
              {isUploadedRunActive
                ? `Click "Explain w${activeStep}" above to compute exact event-specific SHAP attributions for this window.`
                : "No precomputed SHAP anchor exported for this replay."}
            </p>
          )}
        </div>
      </div>

      {/* Full Synchronized Forecast Horizon */}
      <ForecastHorizon
        replay={activeReplay}
        activeStep={activeStep}
        effectiveThreshold={effectiveThreshold}
        onSelectStep={setActiveStep}
        compact
      />
    </div>
  );
}
