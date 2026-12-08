import * as d3 from "d3";
import { useMemo, useState } from "react";
import { useTheme } from "@/context/ThemeContext";
import type { StreamFrame } from "@/types/live";

function movingAverage(vals: number[], win = 5): number[] {
  return vals.map((_, i) => {
    const start = Math.max(0, i - win + 1);
    const slice = vals.slice(start, i + 1);
    return slice.reduce((a, b) => a + b, 0) / Math.max(slice.length, 1);
  });
}

function useChartColors() {
  const { theme } = useTheme();
  const isLight = theme === "light";
  return {
    isLight,
    grid: isLight ? "#CBD7E6" : "#1B2C3E",
    axisText: isLight ? "#475569" : "#7F97AE",
    observed: isLight ? "#0F172A" : "#DCEAF4",
    predicted: isLight ? "#0284C7" : "#65DDF5",
    teal: isLight ? "#0F766E" : "#5EDAC0",
    amber: isLight ? "#B45309" : "#F3BD68",
    coral: isLight ? "#BE123C" : "#F17E86",
    cardBg: isLight ? "#FFFFFF" : "#070D16",
  };
}

/* =========================================================================
 * GRAPH A: NETWORK ACTIVITY TIMELINE (Flows/5s, Packets/s, KB/s + MA-5)
 * ========================================================================= */
export function NetworkActivityChart({
  frames,
  showMovingAvg,
  onSelectFrame,
}: {
  frames: StreamFrame[];
  showMovingAvg: boolean;
  onSelectFrame: (f: StreamFrame) => void;
}) {
  const colors = useChartColors();
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [metric, setMetric] = useState<"flows" | "packets" | "bytes">("flows");

  const width = 560;
  const height = 215;
  const m = { top: 20, right: 16, bottom: 28, left: 48 };
  const iw = width - m.left - m.right;
  const ih = height - m.top - m.bottom;

  const { pathMain, pathMa, xs, ys, unit, rawVals } = useMemo(() => {
    const vals = frames.map((f) =>
      metric === "flows"
        ? f.observed_flow_count
        : metric === "packets"
          ? f.packet_rate
          : f.byte_rate / 1024,
    );
    const ma = movingAverage(vals, 5);
    const maxV = Math.max(1, d3.max(vals) ?? 1) * 1.15;
    const xScale = d3.scaleLinear().domain([0, Math.max(frames.length - 1, 1)]).range([0, iw]);
    const yScale = d3.scaleLinear().domain([0, maxV]).nice().range([ih, 0]);
    const lineGen = d3
      .line<number>()
      .x((_, i) => xScale(i))
      .y((v) => yScale(v));
    return {
      pathMain: vals.length > 1 ? lineGen(vals) ?? "" : "",
      pathMa: ma.length > 1 ? lineGen(ma) ?? "" : "",
      xs: xScale,
      ys: yScale,
      unit: metric === "flows" ? "flows/5s" : metric === "packets" ? "pkts/s" : "KB/s",
      rawVals: vals,
    };
  }, [frames, metric, iw, ih]);

  const activePoint = hoverIdx !== null && frames[hoverIdx] ? frames[hoverIdx] : frames[frames.length - 1];
  const activeVal = hoverIdx !== null && rawVals[hoverIdx] !== undefined ? rawVals[hoverIdx] : rawVals[rawVals.length - 1];

  return (
    <div className="vault-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-2">
        <div>
          <span className="mono-label text-[#65DDF5]">Graph A · Network Activity Timeline</span>
          <p className="font-mono-tabular text-[11px] text-[#7F97AE]">
            {activePoint ? `${activePoint.timestamp} · ${activeVal?.toFixed(1) ?? "0.0"} ${unit}` : "Waiting for stream data"}
          </p>
        </div>
        <div className="flex gap-1">
          {(
            [
              ["flows", "Flows/5s"],
              ["packets", "Pkts/s"],
              ["bytes", "KB/s"],
            ] as const
          ).map(([id, lbl]) => (
            <button
              key={id}
              type="button"
              onClick={() => setMetric(id)}
              className={`font-mono-tabular cursor-pointer border px-2 py-0.5 text-[10px] ${
                metric === id ? "border-[#65DDF5] bg-[#65DDF5]/15 text-[#65DDF5]" : "border-[#1B2C3E] text-[#7F97AE]"
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="mt-2 h-52 w-full">
        <g transform={`translate(${m.left},${m.top})`}>
          {ys.ticks(4).map((t) => (
            <g key={t} transform={`translate(0,${ys(t)})`}>
              <line x1={0} x2={iw} stroke={colors.grid} strokeOpacity={0.4} strokeDasharray="2 3" />
              <text x={-6} y={3} textAnchor="end" fontSize="9" fill={colors.axisText} className="font-mono-tabular">
                {t >= 1000 ? `${(t / 1000).toFixed(1)}k` : t}
              </text>
            </g>
          ))}
          {pathMain && <path d={pathMain} fill="none" stroke={colors.observed} strokeWidth="2" />}
          {showMovingAvg && pathMa && (
            <path d={pathMa} fill="none" stroke={colors.teal} strokeWidth="1.5" strokeDasharray="4 3" />
          )}
          {frames.map((f, idx) => (
            <rect
              key={f.step}
              x={xs(idx) - iw / Math.max(frames.length * 2, 2)}
              y={0}
              width={iw / Math.max(frames.length, 1)}
              height={ih}
              fill="transparent"
              className="cursor-pointer"
              onMouseEnter={() => setHoverIdx(idx)}
              onMouseLeave={() => setHoverIdx(null)}
              onClick={() => onSelectFrame(f)}
            />
          ))}
          {hoverIdx !== null && rawVals[hoverIdx] !== undefined && (
            <circle cx={xs(hoverIdx)} cy={ys(rawVals[hoverIdx])} r={4} fill={colors.predicted} />
          )}
        </g>
      </svg>
    </div>
  );
}

/* =========================================================================
 * GRAPH B: PREDICTED VS OBSERVED FEATURE BEHAVIOUR
 * ========================================================================= */
export function PredictedObservedFeatureChart({
  frames,
  featureIndex,
  featureName,
  showResidualBand,
}: {
  frames: StreamFrame[];
  featureIndex: number;
  featureName: string;
  showResidualBand: boolean;
}) {
  const colors = useChartColors();
  const width = 560;
  const height = 215;
  const m = { top: 20, right: 16, bottom: 28, left: 44 };
  const iw = width - m.left - m.right;
  const ih = height - m.top - m.bottom;

  const { obsPath, predPath, bandPath, ys, latestObs, latestPred } = useMemo(() => {
    const obsVals = frames.map((f) => f.observed_scaled[featureIndex] ?? 0);
    const predVals = frames.map((f) => f.predicted_scaled[featureIndex] ?? 0);
    const scales = frames.map((f) => f.err_scale[featureIndex] ?? 0.5);
    const allV = [...obsVals, ...predVals, -1.5, 1.5];
    const minV = (d3.min(allV) ?? -2) - 0.5;
    const maxV = (d3.max(allV) ?? 2) + 0.5;
    const xScale = d3.scaleLinear().domain([0, Math.max(frames.length - 1, 1)]).range([0, iw]);
    const yScale = d3.scaleLinear().domain([minV, maxV]).nice().range([ih, 0]);
    const lineGen = d3
      .line<number>()
      .x((_, i) => xScale(i))
      .y((v) => yScale(v));
    const areaGen = d3
      .area<number>()
      .x((_, i) => xScale(i))
      .y0((v, i) => yScale(v - 1.96 * scales[i]))
      .y1((v, i) => yScale(v + 1.96 * scales[i]));
    return {
      obsPath: obsVals.length > 1 ? lineGen(obsVals) ?? "" : "",
      predPath: predVals.length > 1 ? lineGen(predVals) ?? "" : "",
      bandPath: predVals.length > 1 ? areaGen(predVals) ?? "" : "",
      ys: yScale,
      latestObs: obsVals[obsVals.length - 1] ?? 0,
      latestPred: predVals[predVals.length - 1] ?? 0,
    };
  }, [frames, featureIndex, iw, ih]);

  return (
    <div className="vault-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-2">
        <div>
          <span className="mono-label text-[#65DDF5]">Graph B · Predicted vs Observed ({featureName})</span>
          <p className="font-mono-tabular text-[11px] text-[#7F97AE]">
            obs z={latestObs.toFixed(2)} · pred z={latestPred.toFixed(2)} · residual={(latestObs - latestPred).toFixed(2)}
          </p>
        </div>
        <span className="font-mono-tabular text-[10px] text-[#7F97AE]">Solid=Observed · Dashed=Predicted (z)</span>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="mt-2 h-52 w-full">
        <g transform={`translate(${m.left},${m.top})`}>
          {ys.ticks(4).map((t) => (
            <g key={t} transform={`translate(0,${ys(t)})`}>
              <line x1={0} x2={iw} stroke={colors.grid} strokeOpacity={0.4} strokeDasharray="2 3" />
              <text x={-6} y={3} textAnchor="end" fontSize="9" fill={colors.axisText} className="font-mono-tabular">
                {t.toFixed(1)}
              </text>
            </g>
          ))}
          {showResidualBand && bandPath && <path d={bandPath} fill={colors.predicted} fillOpacity={0.11} />}
          {predPath && <path d={predPath} fill="none" stroke={colors.predicted} strokeWidth="1.8" strokeDasharray="5 3" />}
          {obsPath && <path d={obsPath} fill="none" stroke={colors.observed} strokeWidth="2" />}
        </g>
      </svg>
    </div>
  );
}

/* =========================================================================
 * GRAPH C: ANOMALY SCORE TIMELINE (Score + Threshold + Crossing Markers)
 * ========================================================================= */
export function AnomalyScoreChart({
  frames,
  threshold,
  onSelectFrame,
}: {
  frames: StreamFrame[];
  threshold: number;
  onSelectFrame: (f: StreamFrame) => void;
}) {
  const colors = useChartColors();
  const width = 560;
  const height = 215;
  const m = { top: 20, right: 16, bottom: 28, left: 44 };
  const iw = width - m.left - m.right;
  const ih = height - m.top - m.bottom;

  const { scorePath, xs, ys, crossings, latest } = useMemo(() => {
    const vals = frames.map((f) => f.active_score);
    const xScale = d3.scaleLinear().domain([0, Math.max(frames.length - 1, 1)]).range([0, iw]);
    const yScale = d3.scaleLinear().domain([0, 1]).range([ih, 0]);
    const lineGen = d3
      .line<number>()
      .x((_, i) => xScale(i))
      .y((v) => yScale(v));
    const hits = frames
      .map((f, idx) => ({ f, idx }))
      .filter(({ f }) => f.active_score >= threshold);
    return {
      scorePath: vals.length > 1 ? lineGen(vals) ?? "" : "",
      xs: xScale,
      ys: yScale,
      crossings: hits,
      latest: frames[frames.length - 1],
    };
  }, [frames, threshold, iw, ih]);

  return (
    <div className="vault-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-2">
        <div>
          <span className="mono-label text-[#F3BD68]">Graph C · Anomaly Score Timeline</span>
          <p className="font-mono-tabular text-[11px] text-[#7F97AE]">
            {latest
              ? `Score ${(latest.active_score * 100).toFixed(1)}% (z=${latest.world_model_z_div >= 0 ? "+" : ""}${latest.world_model_z_div.toFixed(2)}) · τ=${threshold.toFixed(2)}`
              : "Awaiting scored windows"}
          </p>
        </div>
        <span className="font-mono-tabular text-[10px] text-[#F17E86]">
          Crossings: {crossings.length}
        </span>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="mt-2 h-52 w-full">
        <g transform={`translate(${m.left},${m.top})`}>
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t} transform={`translate(0,${ys(t)})`}>
              <line x1={0} x2={iw} stroke={colors.grid} strokeOpacity={0.35} strokeDasharray="2 3" />
              <text x={-6} y={3} textAnchor="end" fontSize="9" fill={colors.axisText} className="font-mono-tabular">
                {t.toFixed(2)}
              </text>
            </g>
          ))}
          <line x1={0} x2={iw} y1={ys(threshold)} y2={ys(threshold)} stroke={colors.amber} strokeWidth="1.4" strokeDasharray="4 3" />
          {scorePath && <path d={scorePath} fill="none" stroke={colors.predicted} strokeWidth="2" />}
          {crossings.map(({ f, idx }) => (
            <circle
              key={f.step}
              cx={xs(idx)}
              cy={ys(f.active_score)}
              r={4}
              fill={f.severity === "Suspected Malicious Activity" ? colors.coral : colors.amber}
              className="cursor-pointer"
              onClick={() => onSelectFrame(f)}
            />
          ))}
        </g>
      </svg>
    </div>
  );
}

/* =========================================================================
 * GRAPH D: LIVE FORECAST HORIZON (Recent Context + K=3 or K=5 Rollout)
 * ========================================================================= */
export function LiveHorizonChart({
  frames,
  horizon,
}: {
  frames: StreamFrame[];
  horizon: 3 | 5;
}) {
  const colors = useChartColors();
  const latest = frames[frames.length - 1];
  const recent = frames.slice(-12);
  const future = latest?.future_forecast_horizon ?? [];

  const width = 560;
  const height = 215;
  const m = { top: 20, right: 16, bottom: 28, left: 48 };
  const iw = width - m.left - m.right;
  const ih = height - m.top - m.bottom;

  const { histPath, futPath, xs, ys, xSplit } = useMemo(() => {
    const hVals = recent.map((f) => f.observed_flow_count);
    const fVals = future.map((p) => p.forecast_flow_count);
    const maxY = Math.max(10, d3.max([...hVals, ...fVals]) ?? 10) * 1.15;
    const totalPts = Math.max(recent.length + future.length - 1, 1);
    const xScale = d3.scaleLinear().domain([0, totalPts]).range([0, iw]);
    const yScale = d3.scaleLinear().domain([0, maxY]).nice().range([ih, 0]);
    const hLine = d3.line<number>().x((_, i) => xScale(i)).y((v) => yScale(v));
    const futJoined = hVals.length > 0 && fVals.length > 0 ? [hVals[hVals.length - 1], ...fVals] : [];
    const fLine = d3
      .line<number>()
      .x((_, i) => xScale(Math.max(hVals.length - 1, 0) + i))
      .y((v) => yScale(v));
    return {
      histPath: hVals.length > 1 ? hLine(hVals) ?? "" : "",
      futPath: futJoined.length > 1 ? fLine(futJoined) ?? "" : "",
      xs: xScale,
      ys: yScale,
      xSplit: xScale(Math.max(hVals.length - 1, 0)),
    };
  }, [recent, future, iw, ih]);

  return (
    <div className="vault-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-2">
        <div>
          <span className="mono-label text-[#65DDF5]">Graph D · Forecast Horizon Rollout (K={horizon} / {horizon * 5}s)</span>
          <p className="font-mono-tabular text-[11px] text-[#7F97AE]">
            {future.length > 0
              ? `Next ${future.length} windows forecasted (~${future[0].forecast_flow_count.toFixed(0)} → ${future[future.length - 1].forecast_flow_count.toFixed(0)} flows/5s)`
              : `Warming 12-window context (${latest?.context_progress ?? "0/12"})`}
          </p>
        </div>
        <span className="font-mono-tabular border border-[#65DDF5]/40 bg-[#65DDF5]/10 px-2 py-0.5 text-[9px] text-[#65DDF5] uppercase">
          FORECASTS (NOT OBSERVATIONS)
        </span>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="mt-2 h-52 w-full">
        <g transform={`translate(${m.left},${m.top})`}>
          {ys.ticks(4).map((t) => (
            <g key={t} transform={`translate(0,${ys(t)})`}>
              <line x1={0} x2={iw} stroke={colors.grid} strokeOpacity={0.35} strokeDasharray="2 3" />
              <text x={-6} y={3} textAnchor="end" fontSize="9" fill={colors.axisText} className="font-mono-tabular">
                {t}
              </text>
            </g>
          ))}
          {future.length > 0 && (
            <rect x={xSplit} y={0} width={Math.max(iw - xSplit, 4)} height={ih} fill={colors.predicted} fillOpacity={0.08} />
          )}
          <line x1={xSplit} x2={xSplit} y1={0} y2={ih} stroke={colors.amber} strokeWidth="1" strokeDasharray="3 2" />
          {histPath && <path d={histPath} fill="none" stroke={colors.observed} strokeWidth="2" />}
          {futPath && <path d={futPath} fill="none" stroke={colors.predicted} strokeWidth="2.2" strokeDasharray="5 3" />}
          {future.map((p, idx) => (
            <circle key={p.step} cx={xs(recent.length + idx)} cy={ys(p.forecast_flow_count)} r={3.5} fill={colors.predicted} />
          ))}
        </g>
      </svg>
    </div>
  );
}

/* =========================================================================
 * GRAPH E: FEATURE RESIDUAL BEHAVIOUR TIMELINE (Obs - Pred Z Residual)
 * ========================================================================= */
export function FeatureResidualChart({
  frames,
  featureIndex,
  featureName,
}: {
  frames: StreamFrame[];
  featureIndex: number;
  featureName: string;
}) {
  const colors = useChartColors();
  const width = 560;
  const height = 190;
  const m = { top: 18, right: 16, bottom: 26, left: 44 };
  const iw = width - m.left - m.right;
  const ih = height - m.top - m.bottom;

  const { bars, ys, yZero } = useMemo(() => {
    const resVals = frames.map(
      (f) => (f.observed_scaled[featureIndex] ?? 0) - (f.predicted_scaled[featureIndex] ?? 0),
    );
    const maxAbs = Math.max(1.5, d3.max(resVals, (v) => Math.abs(v)) ?? 1.5) * 1.15;
    const xScale = d3.scaleLinear().domain([0, Math.max(frames.length, 1)]).range([0, iw]);
    const yScale = d3.scaleLinear().domain([-maxAbs, maxAbs]).nice().range([ih, 0]);
    const bw = Math.max(2, iw / Math.max(frames.length, 1) - 1);
    return {
      bars: resVals.map((v, i) => ({
        i,
        v,
        x: xScale(i),
        y: v >= 0 ? yScale(v) : yScale(0),
        h: Math.max(1, Math.abs(yScale(v) - yScale(0))),
        bw,
      })),
      ys: yScale,
      yZero: yScale(0),
    };
  }, [frames, featureIndex, iw, ih]);

  return (
    <div className="vault-panel p-4">
      <div className="flex items-center justify-between border-b border-[#1B2C3E] pb-2">
        <span className="mono-label text-[#DCEAF4]">Graph E · Feature Residual ({featureName})</span>
        <span className="font-mono-tabular text-[10px] text-[#7F97AE]">Observed z − Predicted z</span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="mt-2 h-44 w-full">
        <g transform={`translate(${m.left},${m.top})`}>
          {ys.ticks(4).map((t) => (
            <g key={t} transform={`translate(0,${ys(t)})`}>
              <line x1={0} x2={iw} stroke={colors.grid} strokeOpacity={0.35} />
              <text x={-6} y={3} textAnchor="end" fontSize="9" fill={colors.axisText} className="font-mono-tabular">
                {t.toFixed(1)}
              </text>
            </g>
          ))}
          <line x1={0} x2={iw} y1={yZero} y2={yZero} stroke={colors.axisText} strokeOpacity={0.5} />
          {bars.map((b) => (
            <rect
              key={b.i}
              x={b.x}
              y={b.y}
              width={b.bw}
              height={b.h}
              fill={Math.abs(b.v) >= 2 ? colors.coral : b.v >= 0 ? colors.amber : colors.teal}
              fillOpacity={0.85}
            />
          ))}
        </g>
      </svg>
    </div>
  );
}
