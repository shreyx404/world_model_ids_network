import * as d3 from "d3";
import { useMemo } from "react";
import { useTheme } from "@/context/ThemeContext";

interface TrainingCurveChartProps {
  trainHuber: number[];
  valHuber: number[];
  valMse: number[];
}

/** Real pretraining convergence curves from artifacts/reports/phase2_world_model_report.json */
export function TrainingCurveChart({ trainHuber, valHuber, valMse }: TrainingCurveChartProps) {
  const { theme } = useTheme();
  const isLight = theme === "light";
  const width = 560;
  const height = 210;
  const margin = { top: 16, right: 20, bottom: 28, left: 42 };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;

  const { xScale, yScale, trainPath, valPath, msePath, yTicks, xTicks } = useMemo(() => {
    const epochs = Math.max(trainHuber.length, valHuber.length, valMse.length, 1);
    const allVals = [...trainHuber, ...valHuber, ...valMse];
    const maxY = Math.max(0.5, (d3.max(allVals) ?? 1) * 1.1);

    const xs = d3.scaleLinear().domain([1, epochs]).range([0, innerW]);
    const ys = d3.scaleLinear().domain([0, maxY]).nice().range([innerH, 0]);

    const mkLine = (arr: number[]) =>
      d3
        .line<number>()
        .x((_, i) => xs(i + 1))
        .y((d) => ys(d))(arr) ?? "";

    return {
      xScale: xs,
      yScale: ys,
      trainPath: mkLine(trainHuber),
      valPath: mkLine(valHuber),
      msePath: mkLine(valMse),
      yTicks: ys.ticks(4),
      xTicks: xs.ticks(6),
    };
  }, [trainHuber, valHuber, valMse, innerW, innerH]);

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full select-none" role="img" aria-label="World model pretraining convergence curves">
      <g transform={`translate(${margin.left},${margin.top})`}>
        {yTicks.map((t) => (
          <g key={t} transform={`translate(0,${yScale(t)})`}>
            <line x1={0} y1={0} x2={innerW} y2={0} stroke="#1B2C3E" strokeOpacity={0.5} strokeDasharray="2 4" />
            <text x={-8} y={3} textAnchor="end" className="fill-[#7F97AE] font-mono text-[9px]">
              {t.toFixed(2)}
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} x={xScale(t)} y={innerH + 16} textAnchor="middle" className="fill-[#7F97AE] font-mono text-[9px]">
            ep{Math.round(t)}
          </text>
        ))}
        <line x1={0} y1={innerH} x2={innerW} y2={innerH} stroke={isLight ? "#94A3B8" : "#2B4259"} />
        <line x1={0} y1={0} x2={0} y2={innerH} stroke={isLight ? "#94A3B8" : "#2B4259"} />
        <path d={msePath} fill="none" stroke={isLight ? "#D97706" : "#F3BD68"} strokeWidth={1.6} strokeDasharray="4 3" />
        <path d={valPath} fill="none" stroke={isLight ? "#0284C7" : "#65DDF5"} strokeWidth={1.8} />
        <path d={trainPath} fill="none" stroke={isLight ? "#0F172A" : "#DCEAF4"} strokeWidth={1.5} />
      </g>
    </svg>
  );
}
