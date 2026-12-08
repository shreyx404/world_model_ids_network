import * as d3 from "d3";
import { useMemo, useState } from "react";
import { useTheme } from "@/context/ThemeContext";
import type { ReplayEpisode, ReplayFrame } from "@/types/data";

interface ForecastHorizonProps {
  replay: ReplayEpisode;
  activeStep: number;
  effectiveThreshold: number;
  onSelectStep: (step: number) => void;
  onChangeHorizon?: (k: 3 | 5) => void;
  onInvestigateStep?: (step: number) => void;
  /** Compact height option for secondary pages like Investigation. */
  compact?: boolean;
}

/**
 * THE FORECAST HORIZON — Signature World Model IDS visualization:
 * Observed (Ice White) vs Predicted (Electric Cyan dashed), shaded divergence
 * (Signal Amber warning / Alert Coral critical), translucent future prediction horizon
 * band [activeStep .. activeStep + K], and synchronized event timeline.
 */
export function ForecastHorizon({
  replay,
  activeStep,
  effectiveThreshold,
  onSelectStep,
  onChangeHorizon,
  onInvestigateStep,
  compact = false,
}: ForecastHorizonProps) {
  const { theme } = useTheme();
  const isLight = theme === "light";
  const [hoverStep, setHoverStep] = useState<number | null>(null);
  const frames = replay.frames;

  const width = 920;
  const height = compact ? 280 : 370;
  const margin = { top: 24, right: 98, bottom: 36, left: 52 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const {
    xScale,
    yScale,
    obsPath,
    predPath,
    warningBands,
    criticalBands,
    attackBands,
    alertFrames,
    yTicks,
    xTicks,
    lastFrame,
  } = useMemo(() => {
    const maxStep = Math.max(frames.length - 1, 1);
    const maxVal = Math.max(
      10,
      d3.max(frames, (d) => Math.max(d.observed_flow_count, d.forecast_flow_count)) ?? 10,
    );

    const xs = d3.scaleLinear().domain([0, maxStep]).range([0, innerW]);
    const ys = d3.scaleLinear().domain([0, maxVal * 1.12]).nice().range([innerH, 0]);

    const lineObs = d3
      .line<ReplayFrame>()
      .x((d) => xs(d.step))
      .y((d) => ys(d.observed_flow_count));

    const linePred = d3
      .line<ReplayFrame>()
      .x((d) => xs(d.step))
      .y((d) => ys(d.forecast_flow_count));

    // Area between Observed & Predicted for contiguous warning (amber) & critical (coral) segments
    const divArea = d3
      .area<ReplayFrame>()
      .x((d) => xs(d.step))
      .y0((d) => ys(Math.min(d.observed_flow_count, d.forecast_flow_count)))
      .y1((d) => ys(Math.max(d.observed_flow_count, d.forecast_flow_count)));

    const warnPaths: string[] = [];
    const critPaths: string[] = [];

    let curSeg: ReplayFrame[] = [];
    let curLevel: "none" | "warn" | "crit" = "none";

    const flushSeg = () => {
      if (curSeg.length < 2) {
        curSeg = [];
        return;
      }
      const dStr = divArea(curSeg) ?? "";
      if (dStr) {
        if (curLevel === "crit") critPaths.push(dStr);
        else if (curLevel === "warn") warnPaths.push(dStr);
      }
      curSeg = [];
    };

    for (let i = 0; i < frames.length; i += 1) {
      const f = frames[i];
      const isCrit = f.world_model_p_div >= effectiveThreshold;
      const isWarn = !isCrit && (f.world_model_z_div >= 1.2 || f.world_model_p_div >= effectiveThreshold * 0.72);
      const lvl: "none" | "warn" | "crit" = isCrit ? "crit" : isWarn ? "warn" : "none";

      if (lvl === curLevel) {
        curSeg.push(f);
      } else {
        flushSeg();
        curLevel = lvl;
        if (lvl !== "none") {
          curSeg = i > 0 ? [frames[i - 1], f] : [f];
        }
      }
    }
    flushSeg();

    // Ground-truth attack bands along bottom rail
    const atkSpans: Array<{ start: number; end: number }> = [];
    let spanStart: number | null = null;
    for (let i = 0; i <= frames.length; i += 1) {
      const isAtk = i < frames.length ? frames[i].ground_truth_attack === 1 : false;
      if (isAtk && spanStart === null) {
        spanStart = i;
      } else if (!isAtk && spanStart !== null) {
        atkSpans.push({ start: spanStart, end: Math.max(spanStart + 1, i - 1) });
        spanStart = null;
      }
    }

    const alerts = frames.filter((f) => f.world_model_p_div >= effectiveThreshold);

    return {
      xScale: xs,
      yScale: ys,
      obsPath: lineObs(frames) ?? "",
      predPath: linePred(frames) ?? "",
      warningBands: warnPaths,
      criticalBands: critPaths,
      attackBands: atkSpans,
      alertFrames: alerts,
      yTicks: ys.ticks(4),
      xTicks: xs.ticks(compact ? 5 : 8),
      lastFrame: frames[frames.length - 1] ?? null,
    };
  }, [frames, innerW, innerH, effectiveThreshold, compact]);

  const clampedStep = Math.max(0, Math.min(activeStep, Math.max(frames.length - 1, 0)));
  const currentFrame = frames[clampedStep];
  const inspectedFrame =
    hoverStep !== null && hoverStep >= 0 && hoverStep < frames.length ? frames[hoverStep] : currentFrame;

  const horizonEnd = Math.min(Math.max(frames.length - 1, 0), clampedStep + replay.horizon);
  const horizonX1 = xScale(clampedStep);
  const horizonX2 = xScale(horizonEnd);

  const isCritCurrent = (currentFrame?.world_model_p_div ?? 0) >= effectiveThreshold;

  return (
    <div className="vault-panel p-4 sm:p-6">
      {/* Header strip */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-[#1B2C3E] pb-3">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="mono-label text-[#65DDF5]">Signature View · The Forecast Horizon</span>
            <span className="font-mono-tabular border border-[#5EDAC0]/40 bg-[#5EDAC0]/10 px-2 py-0.5 text-[10px] tracking-[0.12em] text-[#5EDAC0] uppercase">
              Measured Replay Data
            </span>
          </div>
          <h2 className="font-display mt-1 text-xl font-semibold tracking-tight text-[#DCEAF4] sm:text-2xl">
            Expected Future vs. Observed Network State{" "}
            <span className="font-mono-tabular text-sm font-normal text-[#7F97AE]">
              ({replay.day_id} · K={replay.horizon} / {replay.lookahead_seconds}s)
            </span>
          </h2>
        </div>

        {/* K=3 / K=5 selector */}
        {onChangeHorizon && (
          <div className="flex items-center gap-1.5" role="group" aria-label="Prediction horizon selector">
            <span className="mono-label mr-1 text-[10px] text-[#7F97AE]">Horizon:</span>
            {([3, 5] as const).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={replay.horizon === k}
                onClick={() => onChangeHorizon(k)}
                className={`font-mono-tabular cursor-pointer border px-2.5 py-1 text-xs ${
                  replay.horizon === k
                    ? "border-[#65DDF5] bg-[#65DDF5]/15 text-[#65DDF5]"
                    : "border-[#1B2C3E] bg-[#070D16]/70 text-[#7F97AE] hover:text-[#DCEAF4]"
                }`}
              >
                K={k} ({k * 5}s)
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Live readout strip */}
      {inspectedFrame && (
        <div className="mb-3 grid grid-cols-2 gap-2 border border-[#1B2C3E] bg-[#070D16]/80 px-3 py-2 sm:grid-cols-5">
          <div>
            <span className="mono-label block text-[9px] text-[#7F97AE]">
              {hoverStep !== null && hoverStep !== clampedStep ? "Inspecting Hover" : "Selected Window"}
            </span>
            <span className="font-mono-tabular text-xs text-[#DCEAF4]">
              w{inspectedFrame.step} · {inspectedFrame.timestamp.split(" ").pop()}
            </span>
          </div>
          <div>
            <span className="mono-label block text-[9px] text-[#DCEAF4]">Observed Flow</span>
            <span className="font-mono-tabular text-xs font-medium text-[#DCEAF4]">
              {inspectedFrame.observed_flow_count.toFixed(0)} flows/5s
            </span>
          </div>
          <div>
            <span className="mono-label block text-[9px] text-[#65DDF5]">Predicted Flow</span>
            <span className="font-mono-tabular text-xs font-medium text-[#65DDF5]">
              {inspectedFrame.forecast_flow_count.toFixed(0)} flows/5s
            </span>
          </div>
          <div>
            <span className="mono-label block text-[9px] text-[#F3BD68]">Divergence Score</span>
            <span
              className={`font-mono-tabular text-xs font-medium ${
                inspectedFrame.world_model_p_div >= effectiveThreshold
                  ? "text-[#F17E86]"
                  : "text-[#5EDAC0]"
              }`}
            >
              {(inspectedFrame.world_model_p_div * 100).toFixed(1)}% (z {inspectedFrame.world_model_z_div >= 0 ? "+" : ""}{inspectedFrame.world_model_z_div.toFixed(2)})
            </span>
          </div>
          <div className="col-span-2 flex items-center justify-between sm:col-span-1 sm:justify-end">
            <span
              className={`font-mono-tabular border px-2 py-0.5 text-[10px] uppercase ${
                inspectedFrame.world_model_p_div >= effectiveThreshold
                  ? "border-[#F17E86]/60 bg-[#F17E86]/15 text-[#F17E86]"
                  : inspectedFrame.ground_truth_attack === 1
                    ? "border-[#F3BD68]/60 bg-[#F3BD68]/15 text-[#F3BD68]"
                    : "border-[#5EDAC0]/40 bg-[#5EDAC0]/10 text-[#5EDAC0]"
              }`}
            >
              {inspectedFrame.ground_truth_label}
            </span>
          </div>
        </div>
      )}

      {/* Main D3 Time-Series Visualization */}
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-auto w-full select-none overflow-visible"
        role="img"
        aria-label={`Forecast Horizon visualization showing observed vs predicted network traffic across ${frames.length} five-second windows.`}
      >
        <g transform={`translate(${margin.left},${margin.top})`}>
          {/* Horizontal grid lines */}
          {yTicks.map((t) => (
            <g key={`grid-y-${t}`} transform={`translate(0,${yScale(t)})`}>
              <line x1={0} y1={0} x2={innerW} y2={0} stroke="#1B2C3E" strokeOpacity={0.55} strokeDasharray="2 4" />
              <line x1={-4} y1={0} x2={0} y2={0} stroke="#2B4259" />
              <text x={-9} y={3} textAnchor="end" className="fill-[#7F97AE] font-mono text-[10px]">
                {Math.round(t)}
              </text>
            </g>
          ))}

          {/* Ground-truth labelled episode band */}
          {attackBands.map((b, idx) => (
            <rect
              key={`atk-band-${idx}`}
              x={xScale(b.start)}
              y={0}
              width={Math.max(2, xScale(b.end) - xScale(b.start))}
              height={innerH}
              fill="#F17E86"
              fillOpacity={0.055}
            />
          ))}

          {/* Future Prediction Horizon shaded region [activeStep .. activeStep + K] */}
          <rect
            x={horizonX1}
            y={0}
            width={Math.max(4, horizonX2 - horizonX1)}
            height={innerH}
            fill="#65DDF5"
            fillOpacity={0.12}
            stroke="#65DDF5"
            strokeOpacity={0.35}
            strokeDasharray="3 3"
          />
          <text
            x={Math.min(innerW - 76, horizonX1 + 6)}
            y={12}
            className="fill-[#65DDF5] font-mono text-[9px]"
          >
            HORIZON +{replay.horizon * 5}s
          </text>

          {/* Divergence area regions (Warning Amber / Critical Coral) */}
          {warningBands.map((d, idx) => (
            <path key={`warn-area-${idx}`} d={d} fill="#F3BD68" fillOpacity={0.22} />
          ))}
          {criticalBands.map((d, idx) => (
            <path key={`crit-area-${idx}`} d={d} fill="#F17E86" fillOpacity={0.28} />
          ))}

          {/* Axes */}
          <line x1={0} y1={innerH} x2={innerW} y2={innerH} stroke={isLight ? "#94A3B8" : "#2B4259"} strokeWidth={1} />
          <line x1={0} y1={0} x2={0} y2={innerH} stroke={isLight ? "#94A3B8" : "#2B4259"} strokeWidth={1} />

          {/* X ticks */}
          {xTicks.map((t) => (
            <g key={`xt-${t}`} transform={`translate(${xScale(t)},${innerH})`}>
              <line x1={0} y1={0} x2={0} y2={4} stroke={isLight ? "#94A3B8" : "#2B4259"} />
              <text x={0} y={17} textAnchor="middle" className="fill-[#7F97AE] font-mono text-[10px]">
                w{Math.round(t)}
              </text>
            </g>
          ))}

          {/* Predicted trajectory: Dashed Electric Cyan / Deep Cerulean */}
          <path
            d={predPath}
            fill="none"
            stroke={isLight ? "#0284C7" : "#65DDF5"}
            strokeWidth={1.8}
            strokeDasharray="5 3"
          />

          {/* Observed network state: Solid Ice White / Deep Slate */}
          <path d={obsPath} fill="none" stroke={isLight ? "#0F172A" : "#DCEAF4"} strokeWidth={1.9} />

          {/* Active vertical event marker */}
          <line
            x1={horizonX1}
            y1={0}
            x2={horizonX1}
            y2={innerH}
            stroke={isCritCurrent ? (isLight ? "#BE123C" : "#F17E86") : isLight ? "#0284C7" : "#65DDF5"}
            strokeWidth={1.5}
            strokeOpacity={0.9}
          />

          {/* Hover vertical guide */}
          {hoverStep !== null && hoverStep !== clampedStep && (
            <line
              x1={xScale(hoverStep)}
              y1={0}
              x2={xScale(hoverStep)}
              y2={innerH}
              stroke={isLight ? "#0F172A" : "#DCEAF4"}
              strokeOpacity={0.4}
              strokeDasharray="2 3"
            />
          )}

          {/* Direct end-of-line labels */}
          {lastFrame && (
            <>
              <text
                x={xScale(lastFrame.step) + 6}
                y={yScale(lastFrame.observed_flow_count) + 3}
                className="fill-[#DCEAF4] font-mono text-[10px]"
              >
                Observed
              </text>
              <text
                x={xScale(lastFrame.step) + 6}
                y={
                  Math.abs(yScale(lastFrame.forecast_flow_count) - yScale(lastFrame.observed_flow_count)) < 13
                    ? yScale(lastFrame.observed_flow_count) + 16
                    : yScale(lastFrame.forecast_flow_count) + 3
                }
                className="fill-[#65DDF5] font-mono text-[10px]"
              >
                Predicted
              </text>
            </>
          )}

          {/* Interactive scrub area */}
          {frames.length > 1 && (
            <rect
              x={0}
              y={0}
              width={innerW}
              height={innerH}
              fill="transparent"
              className="cursor-crosshair"
              onMouseMove={(e) => {
                const box = e.currentTarget.getBoundingClientRect();
                const ratio = Math.max(0, Math.min(1, (e.clientX - box.left) / box.width));
                setHoverStep(Math.round(ratio * (frames.length - 1)));
              }}
              onMouseLeave={() => setHoverStep(null)}
              onClick={(e) => {
                const box = e.currentTarget.getBoundingClientRect();
                const ratio = Math.max(0, Math.min(1, (e.clientX - box.left) / box.width));
                onSelectStep(Math.round(ratio * (frames.length - 1)));
              }}
            />
          )}

          {/* Clickable anomaly alert markers (on top of scrub area so clicking investigates) */}
          {alertFrames.map((f) => {
            const cx = xScale(f.step);
            const cy = yScale(f.observed_flow_count);
            const isActive = f.step === clampedStep;
            return (
              <g
                key={`marker-${f.step}`}
                className="cursor-pointer"
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectStep(f.step);
                  onInvestigateStep?.(f.step);
                }}
              >
                <title>
                  {`w${f.step} (${f.timestamp}) · p_div ${(f.world_model_p_div * 100).toFixed(1)}% · Click to investigate`}
                </title>
                <polygon
                  points={`${cx},${cy - (isActive ? 7 : 5)} ${cx + (isActive ? 6 : 4.5)},${cy} ${cx},${cy + (isActive ? 7 : 5)} ${cx - (isActive ? 6 : 4.5)},${cy}`}
                  fill="#F17E86"
                  stroke="#070D16"
                  strokeWidth={1.2}
                />
              </g>
            );
          })}
        </g>
      </svg>

      {/* Legend + Synchronized Timeline Scrubber */}
      <div className="mt-3 space-y-3 border-t border-[#1B2C3E] pt-3">
        <div className="flex flex-wrap items-center justify-between gap-3 text-[11px] text-[#7F97AE]">
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5">
              <span className={`h-0.5 w-4 ${isLight ? "bg-[#0F172A]" : "bg-[#DCEAF4]"}`} /> Observed
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className={`h-0.5 w-4 border-t-2 border-dashed ${isLight ? "border-[#0284C7]" : "border-[#65DDF5]"}`} /> Predicted
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-3 border border-[#65DDF5]/50 bg-[#65DDF5]/20" /> Prediction Horizon
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-3 bg-[#F3BD68]/45" /> Warning Divergence
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-3 bg-[#F17E86]/50" /> Critical Anomaly (Click Marker)
            </span>
          </div>
          <span className="font-mono-tabular text-[11px]">
            Threshold τ = {effectiveThreshold.toFixed(2)}
          </span>
        </div>

        {/* Timeline scrubber */}
        <div className="flex flex-wrap items-center gap-3">
          <label className="mono-label flex flex-1 items-center gap-3 text-[10px] text-[#7F97AE]">
            Timeline Scrub
            <input
              type="range"
              aria-label="Forecast Horizon timeline scrubber"
              min={0}
              max={Math.max(frames.length - 1, 0)}
              value={clampedStep}
              onChange={(e) => onSelectStep(Number(e.target.value))}
              className="w-full accent-[#65DDF5]"
            />
          </label>
          {onInvestigateStep && (
            <button
              type="button"
              onClick={() => onInvestigateStep(clampedStep)}
              className="mono-label cursor-pointer border border-[#65DDF5]/60 bg-[#65DDF5]/10 px-3 py-1.5 text-[10px] text-[#65DDF5] transition-colors hover:bg-[#65DDF5]/20"
            >
              Investigate w{clampedStep} →
            </button>
          )}
        </div>

        {/* Synchronized event rail */}
        {alertFrames.length > 0 && (
          <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
            <span className="mono-label shrink-0 text-[9px] text-[#7F97AE]">Event Rail:</span>
            {alertFrames.slice(0, 14).map((ev) => (
              <button
                key={`rail-${ev.step}`}
                type="button"
                onClick={() => onSelectStep(ev.step)}
                className={`font-mono-tabular shrink-0 cursor-pointer border px-2 py-0.5 text-[10px] transition-colors ${
                  ev.step === clampedStep
                    ? "border-[#F17E86] bg-[#F17E86]/20 text-[#F17E86]"
                    : "border-[#1B2C3E] bg-[#070D16]/70 text-[#8DA5BB] hover:border-[#F17E86]/50 hover:text-[#DCEAF4]"
                }`}
              >
                w{ev.step}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
