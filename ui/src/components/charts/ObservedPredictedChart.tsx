import * as d3 from "d3";
import { useMemo } from "react";
import { useTheme } from "@/context/ThemeContext";
import type { ReplayEpisode, ReplayFrame } from "@/types/data";

interface ObservedPredictedChartProps {
  replay: ReplayEpisode;
  focusStep: number;
  contextWindows?: number;
}

/**
 * Local zoom window around a selected anomaly event:
 * renders the preceding 12 context windows + future horizon [focusStep..focusStep+K]
 * comparing Predicted (Electric Cyan) vs Observed (Ice White).
 */
export function ObservedPredictedChart({
  replay,
  focusStep,
  contextWindows = 12,
}: ObservedPredictedChartProps) {
  const { theme } = useTheme();
  const isLight = theme === "light";
  const frames = replay.frames;
  const startIdx = Math.max(0, focusStep - contextWindows);
  const endIdx = Math.min(frames.length - 1, focusStep + replay.horizon + 4);
  const localFrames = useMemo(
    () => frames.slice(startIdx, endIdx + 1),
    [frames, startIdx, endIdx],
  );

  const width = 620;
  const height = 220;
  const margin = { top: 18, right: 64, bottom: 28, left: 42 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const { xScale, yScale, obsPath, predPath, divAreaPath, yTicks } = useMemo(() => {
    const xDomain: [number, number] = [startIdx, Math.max(startIdx + 1, endIdx)];
    const maxY = Math.max(
      10,
      d3.max(localFrames, (d) => Math.max(d.observed_flow_count, d.forecast_flow_count)) ?? 10,
    );
    const xs = d3.scaleLinear().domain(xDomain).range([0, innerW]);
    const ys = d3.scaleLinear().domain([0, maxY * 1.15]).nice().range([innerH, 0]);

    const lineObs = d3
      .line<ReplayFrame>()
      .x((d) => xs(d.step))
      .y((d) => ys(d.observed_flow_count));
    const linePred = d3
      .line<ReplayFrame>()
      .x((d) => xs(d.step))
      .y((d) => ys(d.forecast_flow_count));
    const areaDiv = d3
      .area<ReplayFrame>()
      .x((d) => xs(d.step))
      .y0((d) => ys(Math.min(d.observed_flow_count, d.forecast_flow_count)))
      .y1((d) => ys(Math.max(d.observed_flow_count, d.forecast_flow_count)));

    const postEvent = localFrames.filter((f) => f.step >= focusStep);

    return {
      xScale: xs,
      yScale: ys,
      obsPath: lineObs(localFrames) ?? "",
      predPath: linePred(localFrames) ?? "",
      divAreaPath: postEvent.length >= 2 ? (areaDiv(postEvent) ?? "") : "",
      yTicks: ys.ticks(4),
    };
  }, [localFrames, startIdx, endIdx, focusStep, innerW, innerH]);

  const horizonEnd = Math.min(endIdx, focusStep + replay.horizon);

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      className="h-auto w-full select-none overflow-visible"
      role="img"
      aria-label={`Local trajectory comparison around window ${focusStep}`}
    >
      <g transform={`translate(${margin.left},${margin.top})`}>
        {yTicks.map((t) => (
          <g key={t} transform={`translate(0,${yScale(t)})`}>
            <line x1={0} y1={0} x2={innerW} y2={0} stroke="#1B2C3E" strokeOpacity={0.5} strokeDasharray="2 4" />
            <text x={-8} y={3} textAnchor="end" className="fill-[#7F97AE] font-mono text-[9px]">
              {Math.round(t)}
            </text>
          </g>
        ))}

        {/* Context band vs Prediction Horizon band */}
        <rect
          x={xScale(startIdx)}
          y={0}
          width={Math.max(1, xScale(focusStep) - xScale(startIdx))}
          height={innerH}
          fill="#DCEAF4"
          fillOpacity={0.03}
        />
        <rect
          x={xScale(focusStep)}
          y={0}
          width={Math.max(4, xScale(horizonEnd) - xScale(focusStep))}
          height={innerH}
          fill="#65DDF5"
          fillOpacity={0.12}
          stroke="#65DDF5"
          strokeOpacity={0.35}
          strokeDasharray="3 3"
        />

        {divAreaPath && <path d={divAreaPath} fill="#F17E86" fillOpacity={0.26} />}

        <line x1={0} y1={innerH} x2={innerW} y2={innerH} stroke={isLight ? "#94A3B8" : "#2B4259"} />
        <line x1={xScale(focusStep)} y1={0} x2={xScale(focusStep)} y2={innerH} stroke={isLight ? "#BE123C" : "#F17E86"} strokeWidth={1.5} />

        <path d={predPath} fill="none" stroke={isLight ? "#0284C7" : "#65DDF5"} strokeWidth={1.8} strokeDasharray="4 3" />
        <path d={obsPath} fill="none" stroke={isLight ? "#0F172A" : "#DCEAF4"} strokeWidth={2} />

        {localFrames.map((f) => (
          <text
            key={f.step}
            x={xScale(f.step)}
            y={innerH + 15}
            textAnchor="middle"
            className={`font-mono text-[9px] ${f.step === focusStep ? "fill-[#F17E86]" : "fill-[#7F97AE]"}`}
          >
            {f.step % 3 === 0 || f.step === focusStep ? `w${f.step}` : ""}
          </text>
        ))}
      </g>
    </svg>
  );
}
