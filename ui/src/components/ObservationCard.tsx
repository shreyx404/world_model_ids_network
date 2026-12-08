import type { ReplayFrame, ShapExplanation } from "@/types/data";

// Marginalia card showing plain-English alert reason, SHAP top-5 hairline bars, and ATT&CK tag.
interface ObservationCardProps {
  frame: ReplayFrame;
  shapStep: number | null;
  shap: ShapExplanation | null;
  threshold: number;
  calibratedThreshold?: number;
}

export function ObservationCard({
  frame,
  shapStep,
  shap,
  threshold,
  calibratedThreshold,
}: ObservationCardProps) {
  const isCustomThreshold =
    calibratedThreshold !== undefined && Math.abs(threshold - calibratedThreshold) > 0.004;
  const isAlert = isCustomThreshold
    ? frame.world_model_p_div >= threshold
    : frame.world_model_alert === 1;
  const maxShare = Math.max(
    1,
    ...(shap?.top_features.map((f) => f.share_pct) ?? [100]),
  );

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between border-b border-[#2B2E31] pb-2">
        <span className="mono-label text-[#D9B878]">Observation · w{frame.step}</span>
        <span
          className={`mono-label ${isAlert ? "text-[#B5483A]" : "text-[#6FA99A]"}`}
        >
          {isAlert ? "◆ ALERT" : "○ NOMINAL"}
        </span>
      </div>

      <p className="text-sm leading-relaxed text-[#F1ECE0]">
        {isAlert
          ? `Benign-only forecast divergence crossed ${isCustomThreshold ? "interactive " : ""}threshold (${frame.world_model_p_div.toFixed(2)} ≥ ${threshold.toFixed(2)}, z=${frame.world_model_z_div >= 0 ? "+" : ""}${frame.world_model_z_div.toFixed(2)}).`
          : `Observed 5-second flow dynamics remain within the learned benign envelope (${frame.world_model_p_div.toFixed(2)} < ${threshold.toFixed(2)}).`}
      </p>

      <div className="border-t border-[#2B2E31] pt-3">
        <div className="flex items-center justify-between">
          <span className="mono-label text-[#8E8A7E]">Secondary ATT&amp;CK Tactic</span>
          <span className="mono-label text-[#8E8A7E]">approximate</span>
        </div>
        <p className="mt-1 text-sm text-[#F1ECE0]">
          {frame.predicted_attack_stage} ·{" "}
          <span className="font-mono-tabular text-xs text-[#8E8A7E]">
            {frame.crosswalk_technique}
          </span>
        </p>
        {frame.crosswalk_rationale && (
          <p className="mt-1 text-[11px] leading-snug text-[#8E8A7E]">
            {frame.crosswalk_rationale}
          </p>
        )}
      </div>

      {shap && (
        <div className="border-t border-[#2B2E31] pt-3">
          <p className="mono-label text-[#8E8A7E]">
            Top-5 SHAP Drivers {shapStep !== null ? `(anchor w${shapStep} · ${shap.backend})` : ""}
          </p>
          <ul className="mt-3 space-y-2.5">
            {shap.top_features.map((feat) => {
              const barW = Math.max(4, Math.round((feat.share_pct / maxShare) * 100));
              const increases = feat.direction === "increases_risk";
              return (
                <li key={feat.feature} className="space-y-1">
                  <div className="flex items-baseline justify-between gap-2 text-xs">
                    <span className="font-mono-tabular text-[#F1ECE0]">{feat.feature}</span>
                    <span className="font-mono-tabular text-[#8E8A7E]">
                      {increases ? "+" : "−"} {feat.share_pct.toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-[2px] w-full bg-[#2B2E31]">
                    <div
                      className={increases ? "h-[2px] bg-[#D9B878]" : "h-[2px] bg-[#6FA99A]"}
                      style={{ width: `${barW}%` }}
                    />
                  </div>
                  <p className="text-[11px] leading-snug text-[#8E8A7E]">{feat.plain_language}</p>
                </li>
              );
            })}
          </ul>
        </div>
      )}

      <p className="border-t border-[#2B2E31] pt-3 text-[11px] leading-relaxed text-[#8E8A7E]">
        ¹ Divergence: normalised gap between benign-pretrained rollout forecast and observed state.
      </p>
    </div>
  );
}
