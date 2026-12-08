import * as d3 from "d3";
import { useMemo, useState } from "react";
import type { ReplayFrame } from "@/types/data";

// Hand-built D3-scaled SVG replay chart: observed vs forecast flow rate + attack bands + live hover crosshair.
interface ReplayChartProps {
  frames: ReplayFrame[];
  activeStep: number;
  onSelectStep?: (step: number) => void;
  compact?: boolean;
  /** Optional interactive threshold override on world_model_p_div. */
  effectiveThreshold?: number;
}

export function ReplayChart({
  frames,
  activeStep,
  onSelectStep,
  compact = false,
  effectiveThreshold,
}: ReplayChartProps) {
  const [hoverStep, setHoverStep] = useState<number | null>(null);

  const width = 760;
  const height = compact ? 230 : 320;
  const margin = { top: 20, right: 86, bottom: 32, left: 46 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const {
    xScale,
    yScale,
    obsPath,
    forecastPath,
    yTicks,
    xTicks,
    attackBands,
    normalBands,
    alertPoints,
    lastObsPoint,
    lastForecastPoint,
  } = useMemo(() => {
    const maxStep = Math.max(frames.length - 1, 1);
    const maxFlow = Math.max(
      10,
      d3.max(frames, (d) => Math.max(d.observed_flow_count, d.forecast_flow_count)) ?? 10,
    );

    const xs = d3.scaleLinear().domain([0, maxStep]).range([0, innerW]);
    const ys = d3.scaleLinear().domain([0, maxFlow * 1.1]).nice().range([innerH, 0]);

    const lineObs = d3
      .line<ReplayFrame>()
      .x((d) => xs(d.step))
      .y((d) => ys(d.observed_flow_count));

    const lineForecast = d3
      .line<ReplayFrame>()
      .x((d) => xs(d.step))
      .y((d) => ys(d.forecast_flow_count));

    // Contiguous normal and attack spans for translucent background bands
    const atkSpans: Array<{ start: number; end: number }> = [];
    const normSpans: Array<{ start: number; end: number }> = [];
    let curStart = 0;
    let curAtk = frames[0]?.ground_truth_attack === 1;
    for (let i = 1; i <= frames.length; i++) {
      const nextAtk = i < frames.length ? frames[i].ground_truth_attack === 1 : !curAtk;
      if (i === frames.length || nextAtk !== curAtk) {
        const span = { start: curStart, end: Math.min(i, frames.length - 1) };
        if (curAtk) atkSpans.push(span);
        else normSpans.push(span);
        curStart = i;
        curAtk = nextAtk;
      }
    }

    const alerts = frames.filter((f) =>
      effectiveThreshold !== undefined
        ? f.world_model_p_div >= effectiveThreshold
        : f.world_model_alert === 1,
    );
    const lastFrame = frames[frames.length - 1];

    return {
      xScale: xs,
      yScale: ys,
      obsPath: lineObs(frames) ?? "",
      forecastPath: lineForecast(frames) ?? "",
      yTicks: ys.ticks(4),
      xTicks: xs.ticks(compact ? 4 : 6),
      attackBands: atkSpans,
      normalBands: normSpans,
      alertPoints: alerts,
      lastObsPoint: lastFrame
        ? { x: xs(lastFrame.step), y: ys(lastFrame.observed_flow_count) }
        : { x: 0, y: 0 },
      lastForecastPoint: lastFrame
        ? { x: xs(lastFrame.step), y: ys(lastFrame.forecast_flow_count) }
        : { x: 0, y: 0 },
    };
  }, [frames, innerW, innerH, compact, effectiveThreshold]);

  const clampedStep = Math.max(0, Math.min(activeStep, Math.max(frames.length - 1, 0)));
  const playheadX = xScale(clampedStep);
  const activeFrame = frames[clampedStep];
  const hoveredFrame =
    hoverStep !== null && hoverStep >= 0 && hoverStep < frames.length ? frames[hoverStep] : null;
  const hoverX = hoveredFrame ? xScale(hoveredFrame.step) : 0;

  return (
    <div className="relative">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-auto w-full select-none overflow-visible"
        role="img"
        aria-label={`Observed versus forecast flow count across ${frames.length} five-second windows. Active window ${clampedStep}.`}
      >
        <g transform={`translate(${margin.left},${margin.top})`}>
          {/* Normal regions: verdigris at 6% opacity */}
          {normalBands.map((b, idx) => (
            <rect
              key={`norm-${idx}`}
              x={xScale(b.start)}
              y={0}
              width={Math.max(1, xScale(b.end) - xScale(b.start))}
              height={innerH}
              fill="#6FA99A"
              fillOpacity={0.06}
            />
          ))}

          {/* Attack regions: garnet at 10% opacity */}
          {attackBands.map((b, idx) => (
            <rect
              key={`atk-${idx}`}
              x={xScale(b.start)}
              y={0}
              width={Math.max(2, xScale(b.end) - xScale(b.start))}
              height={innerH}
              fill="#B5483A"
              fillOpacity={0.1}
            />
          ))}

          {/* Hairline axes */}
          <line x1={0} y1={innerH} x2={innerW} y2={innerH} stroke="#2B2E31" strokeWidth={1} />
          <line x1={0} y1={0} x2={0} y2={innerH} stroke="#2B2E31" strokeWidth={1} />

          {/* Y-axis 1px tick marks + mono labels */}
          {yTicks.map((t) => (
            <g key={`yt-${t}`} transform={`translate(0,${yScale(t)})`}>
              <line x1={-4} y1={0} x2={0} y2={0} stroke="#2B2E31" strokeWidth={1} />
              <text
                x={-8}
                y={3}
                textAnchor="end"
                className="fill-[#8E8A7E] font-mono text-[10px]"
              >
                {Math.round(t)}
              </text>
            </g>
          ))}

          {/* X-axis 1px tick marks + mono window index */}
          {xTicks.map((t) => (
            <g key={`xt-${t}`} transform={`translate(${xScale(t)},${innerH})`}>
              <line x1={0} y1={0} x2={0} y2={4} stroke="#2B2E31" strokeWidth={1} />
              <text
                x={0}
                y={16}
                textAnchor="middle"
                className="fill-[#8E8A7E] font-mono text-[10px]"
              >
                w{Math.round(t)}
              </text>
            </g>
          ))}

          {/* Forecast line: champagne dashed */}
          <path
            d={forecastPath}
            fill="none"
            stroke="#D9B878"
            strokeWidth={1.5}
            strokeDasharray="4 3"
          />

          {/* Observed line: ivory solid */}
          <path d={obsPath} fill="none" stroke="#F1ECE0" strokeWidth={1.6} />

          {/* Alert markers: small garnet diamonds */}
          {alertPoints.map((pt) => {
            const cx = xScale(pt.step);
            const cy = yScale(pt.observed_flow_count);
            return (
              <polygon
                key={`alert-${pt.step}`}
                points={`${cx},${cy - 5} ${cx + 4},${cy} ${cx},${cy + 5} ${cx - 4},${cy}`}
                fill="#B5483A"
                stroke="#0A0B0C"
                strokeWidth={0.8}
              />
            );
          })}

          {/* Direct line end-labels */}
          <text
            x={lastObsPoint.x + 6}
            y={lastObsPoint.y + 3}
            className="fill-[#F1ECE0] font-mono text-[10px]"
          >
            Observed
          </text>
          <text
            x={lastForecastPoint.x + 6}
            y={Math.abs(lastForecastPoint.y - lastObsPoint.y) < 12 ? lastObsPoint.y + 15 : lastForecastPoint.y + 3}
            className="fill-[#D9B878] font-mono text-[10px]"
          >
            Forecast
          </text>

          {/* Subtle interactive hover hairline */}
          {hoveredFrame && hoveredFrame.step !== clampedStep && (
            <>
              <line
                x1={hoverX}
                y1={0}
                x2={hoverX}
                y2={innerH}
                stroke="#67D5EB"
                strokeWidth={1}
                strokeOpacity={0.45}
                strokeDasharray="2 3"
              />
              <circle
                cx={hoverX}
                cy={yScale(hoveredFrame.observed_flow_count)}
                r={3}
                fill="#67D5EB"
                fillOpacity={0.85}
              />
            </>
          )}

          {/* Champagne playhead */}
          <line
            x1={playheadX}
            y1={0}
            x2={playheadX}
            y2={innerH}
            stroke="#D9B878"
            strokeWidth={1.2}
            strokeOpacity={0.85}
          />
          {activeFrame && (
            <circle
              cx={playheadX}
              cy={yScale(activeFrame.observed_flow_count)}
              r={3.5}
              fill="#D9B878"
              stroke="#0A0B0C"
              strokeWidth={1}
            />
          )}

          {/* Clickable + hoverable scrub overlay */}
          {frames.length > 1 && (
            <rect
              x={0}
              y={0}
              width={innerW}
              height={innerH}
              fill="transparent"
              className={onSelectStep ? "cursor-crosshair" : ""}
              onMouseMove={(e) => {
                const box = e.currentTarget.getBoundingClientRect();
                const ratio = Math.max(0, Math.min(1, (e.clientX - box.left) / box.width));
                setHoverStep(Math.round(ratio * (frames.length - 1)));
              }}
              onMouseLeave={() => setHoverStep(null)}
              onClick={(e) => {
                if (!onSelectStep) return;
                const box = e.currentTarget.getBoundingClientRect();
                const ratio = Math.max(0, Math.min(1, (e.clientX - box.left) / box.width));
                onSelectStep(Math.round(ratio * (frames.length - 1)));
              }}
            />
          )}
        </g>
      </svg>

      {/* Precision hover readout bar */}
      {hoveredFrame && !compact && (
        <div
          aria-live="off"
          className="pointer-events-none mt-2 flex flex-wrap items-center justify-between gap-2 border border-[#2B2E31] bg-[#0A0B0C]/90 px-3 py-1.5 font-mono-tabular text-[11px] text-[#8E8A7E]"
        >
          <span>
            Hover <span className="text-[#67D5EB]">w{hoveredFrame.step}</span> ({hoveredFrame.timestamp})
          </span>
          <span>
            Obs <span className="text-[#F1ECE0]">{hoveredFrame.observed_flow_count.toFixed(0)}</span> · Fcst{" "}
            <span className="text-[#D9B878]">{hoveredFrame.forecast_flow_count.toFixed(0)}</span> · p_div{" "}
            <span className="text-[#F1ECE0]">{(hoveredFrame.world_model_p_div * 100).toFixed(1)}%</span> · Truth:{" "}
            <span className={hoveredFrame.ground_truth_attack === 1 ? "text-[#B5483A]" : "text-[#6FA99A]"}>
              {hoveredFrame.ground_truth_label}
            </span>
          </span>
        </div>
      )}
    </div>
  );
}
