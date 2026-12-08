import { useState } from "react";
import type { ReplayEpisode, ReplayFrame } from "@/types/data";

// Interactive comparison toggle: Logistic Regression says X vs World Model says Y.
interface ModelToggleProps {
  replay: ReplayEpisode;
  frame: ReplayFrame;
  effectiveWmThreshold?: number;
}

export function ModelToggle({ replay, frame, effectiveWmThreshold }: ModelToggleProps) {
  const [focusModel, setFocusModel] = useState<"both" | "lr" | "wm">("both");

  const activeThr = effectiveWmThreshold ?? replay.world_model_threshold;
  const isCustomThr = Math.abs(activeThr - replay.world_model_threshold) > 0.004;

  const lrIsAlert = frame.lr_alert === 1;
  const wmIsAlert = isCustomThr
    ? frame.world_model_p_div >= activeThr
    : frame.world_model_alert === 1;
  const modelsDisagree = lrIsAlert !== wmIsAlert;

  const lrDelay = replay.relative_delay_vs_lr.median_baseline_delay_windows;
  const wmDelay = replay.relative_delay_vs_lr.median_wm_delay_windows;

  return (
    <div className="border border-[#2B2E31] bg-[#131518]/60 p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#2B2E31] pb-3">
        <div className="flex flex-wrap items-center gap-3">
          <span className="mono-label text-[#8E8A7E]">Detector Comparison</span>
          {modelsDisagree && (
            <span className="mono-label border border-[#D9B878]/60 bg-[#D9B878]/10 px-2 py-0.5 text-[10px] text-[#D9B878]">
              ◆ Models Disagree
            </span>
          )}
        </div>
        <div className="flex items-center gap-4" role="group" aria-label="Model verdict focus">
          {(
            [
              ["both", "Side-by-Side"],
              ["lr", "Logistic Reg."],
              ["wm", "World Model"],
            ] as const
          ).map(([mode, label]) => (
            <button
              key={mode}
              type="button"
              onClick={() => setFocusModel(mode)}
              className={`mono-label cursor-pointer border-b pb-0.5 transition-colors duration-300 ${
                focusModel === mode
                  ? "border-[#D9B878] text-[#D9B878]"
                  : "border-transparent text-[#8E8A7E] hover:text-[#F1ECE0]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
        {focusModel !== "wm" && (
          <div className="border-l border-[#2B2E31] pl-3">
            <p className="mono-label text-[#8E8A7E]">Logistic Regression says</p>
            <p
              className={`mt-1.5 font-mono-tabular text-base ${
                lrIsAlert ? "text-[#B5483A]" : "text-[#6FA99A]"
              }`}
            >
              {lrIsAlert ? "◆ ALERT" : "○ NORMAL"}{" "}
              <span className="text-xs text-[#8E8A7E]">
                ({(frame.lr_p_infil * 100).toFixed(1)}% · thr {replay.lr_threshold.toFixed(2)})
              </span>
            </p>
            <p className="mt-1 text-xs text-[#8E8A7E]">
              Episode onset delay:{" "}
              <span className="font-mono-tabular text-[#F1ECE0]">
                {lrDelay !== null ? `${lrDelay.toFixed(0)} win (${(lrDelay * 5).toFixed(0)}s)` : "not triggered"}
              </span>
            </p>
          </div>
        )}

        {focusModel !== "lr" && (
          <div className="border-l border-[#D9B878]/60 pl-3">
            <p className="mono-label text-[#D9B878]">
              World Model (benign-only) says{isCustomThr ? ` @ τ=${activeThr.toFixed(2)}` : ""}
            </p>
            <p
              className={`mt-1.5 font-mono-tabular text-base ${
                wmIsAlert ? "text-[#B5483A]" : "text-[#6FA99A]"
              }`}
            >
              {wmIsAlert ? "◆ ALERT" : "○ NORMAL"}{" "}
              <span className="text-xs text-[#8E8A7E]">
                (p_div {(frame.world_model_p_div * 100).toFixed(1)}% · z {frame.world_model_z_div >= 0 ? "+" : ""}{frame.world_model_z_div.toFixed(2)})
              </span>
            </p>
            <p className="mt-1 text-xs text-[#8E8A7E]">
              Episode onset delay:{" "}
              <span className="font-mono-tabular text-[#F1ECE0]">
                {wmDelay !== null ? `${wmDelay.toFixed(0)} win (${(wmDelay * 5).toFixed(0)}s)` : "not triggered"}
              </span>
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
