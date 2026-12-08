import { useMemo, useState } from "react";
import { ForecastHorizon } from "@/components/charts/ForecastHorizon";
import { useObservatory } from "@/context/ObservatoryContext";
import { exportJsonArtifact, exportReplayToCsv, exportWindowJson } from "@/lib/export";

function computeWhatIfMetrics(
  frames: Array<{ world_model_p_div: number; ground_truth_attack: number }>,
  thr: number,
  windowSeconds: number,
) {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (const f of frames) {
    const pred = f.world_model_p_div >= thr ? 1 : 0;
    const gt = f.ground_truth_attack === 1 ? 1 : 0;
    if (pred === 1 && gt === 1) tp += 1;
    else if (pred === 1 && gt === 0) fp += 1;
    else if (pred === 0 && gt === 0) tn += 1;
    else fn += 1;
  }
  const nBen = fp + tn;
  const nAtk = tp + fn;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = nAtk > 0 ? tp / nAtk : 0;
  const fpr = nBen > 0 ? fp / nBen : 0;
  const faHr = fpr * (3600 / Math.max(windowSeconds, 1));
  return { tp, fp, tn, fn, precision, recall, fpr, faHr, alerts: tp + fp };
}

/**
 * PAGE 06 — REPLAY CONSOLE & THRESHOLD SENSITIVITY LAB
 * Synchronized transport bar, operator presets, WHAT-IF threshold sensitivity simulation
 * (A vs B comparison + SVG curves), CSV/JSON exports, and distinct score breakdown.
 */
export function ReplayConsole({
  onToggleBackdrop,
  backdropMode,
}: {
  backdropMode: "hexagonal-vault" | "circuit-flash";
  onToggleBackdrop: (mode: "hexagonal-vault" | "circuit-flash") => void;
}) {
  const {
    data,
    allReplays,
    activeReplay,
    activeStep,
    activeFrame,
    setActiveStep,
    selectReplay,
    setHorizon,
    customThreshold,
    setCustomThreshold,
    compareThreshold,
    setCompareThreshold,
    effectiveThreshold,
    isPlaying,
    setIsPlaying,
    playbackSpeedMs,
    setPlaybackSpeedMs,
    presets,
    savePreset,
    loadPreset,
    deletePreset,
    isUploadedRunActive,
    investigateStep,
    nearestShap,
  } = useObservatory();

  const [baselineCompare, setBaselineCompare] = useState<"all" | "lr" | "lstm">("all");
  const [presetDraft, setPresetDraft] = useState("");

  const whatIfA = useMemo(() => {
    if (!activeReplay) return null;
    return computeWhatIfMetrics(activeReplay.frames, effectiveThreshold, activeReplay.window_seconds);
  }, [activeReplay, effectiveThreshold]);

  const whatIfB = useMemo(() => {
    if (!activeReplay || compareThreshold === null) return null;
    return computeWhatIfMetrics(activeReplay.frames, compareThreshold, activeReplay.window_seconds);
  }, [activeReplay, compareThreshold]);

  if (!data || !activeReplay || !activeFrame) return null;

  const frames = activeReplay.frames;
  const alertSteps = frames
    .filter((f) => f.world_model_p_div >= effectiveThreshold)
    .map((f) => f.step);

  const prevEvent = () => {
    setIsPlaying(false);
    const prev = [...alertSteps].reverse().find((s) => s < activeStep);
    setActiveStep(prev !== undefined ? prev : Math.max(0, activeStep - 1));
  };

  const nextEvent = () => {
    setIsPlaying(false);
    const next = alertSteps.find((s) => s > activeStep);
    setActiveStep(next !== undefined ? next : Math.min(frames.length - 1, activeStep + 1));
  };

  const wmAlert = activeFrame.world_model_p_div >= effectiveThreshold;
  const curve = data.researchAddons?.threshold_sensitivity?.curve_k5 ?? [];

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="mono-label text-[#65DDF5]">Page 06 · Analysis Instrument</span>
            <span
              className={`font-mono-tabular border px-2 py-0.5 text-[10px] tracking-[0.14em] uppercase ${
                isUploadedRunActive
                  ? "border-[#5EDAC0]/50 bg-[#5EDAC0]/10 text-[#5EDAC0]"
                  : "border-[#F3BD68]/50 bg-[#F3BD68]/10 text-[#F3BD68]"
              }`}
            >
              {isUploadedRunActive ? "UPLOADED CSV RUN" : "OFFLINE REPLAY"}
            </span>
          </div>
          <h1 className="font-display mt-1 text-3xl font-semibold tracking-tight text-[#DCEAF4]">
            REPLAY CONSOLE &amp; THRESHOLD LAB
          </h1>
          <p className="mt-1 text-sm text-[#7F97AE]">
            {isUploadedRunActive
              ? `Live PyTorch inference timeline for ${activeReplay.day_id} (K=${activeReplay.horizon}).`
              : "Step through stored test-segment predictions from CIC-IDS-2018 (Wednesday, Thursday, Friday). Not live network sniffing."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => exportReplayToCsv(activeReplay)}
            className="mono-label cursor-pointer border border-[#1B2C3E] px-2.5 py-1.5 text-[10px] text-[#5EDAC0] hover:border-[#5EDAC0]"
          >
            Export CSV
          </button>
          <button
            type="button"
            onClick={() => exportWindowJson(activeReplay, activeFrame)}
            className="mono-label cursor-pointer border border-[#1B2C3E] px-2.5 py-1.5 text-[10px] text-[#65DDF5] hover:border-[#65DDF5]"
          >
            Export Window JSON
          </button>
          <button
            type="button"
            onClick={() =>
              exportJsonArtifact(`${activeReplay.replay_id}_chart_data.json`, {
                replay_id: activeReplay.replay_id,
                series: frames.map((f) => ({
                  step: f.step,
                  timestamp: f.timestamp,
                  observed: f.observed_flow_count,
                  predicted: f.forecast_flow_count,
                  p_div: f.world_model_p_div,
                  z_div: f.world_model_z_div,
                })),
              })
            }
            className="mono-label cursor-pointer border border-[#1B2C3E] px-2.5 py-1.5 text-[10px] text-[#9BB2C7] hover:border-[#65DDF5]"
          >
            Export Chart JSON
          </button>
          <button
            type="button"
            onClick={() =>
              onToggleBackdrop(backdropMode === "hexagonal-vault" ? "circuit-flash" : "hexagonal-vault")
            }
            className="font-mono-tabular cursor-pointer border border-[#1B2C3E] bg-[#0C1724] px-3 py-1.5 text-[11px] text-[#65DDF5] hover:border-[#65DDF5]"
          >
            {backdropMode === "circuit-flash" ? "Circuit Flash Active" : "Use Circuit Flash"}
          </button>
        </div>
      </div>

      {/* Stored + Uploaded Replay Selector + Transport Bar */}
      <div className="vault-panel flex flex-wrap items-center justify-between gap-3 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <label className="mono-label flex items-center gap-2 text-[10px] text-[#7F97AE]">
            Replay ({allReplays.length})
            <select
              aria-label="Select precomputed attack replay"
              value={activeReplay.replay_id}
              onChange={(e) => {
                setIsPlaying(false);
                selectReplay(e.target.value);
              }}
              className="border border-[#1B2C3E] bg-[#070D16] px-2.5 py-1.5 font-mono text-xs text-[#DCEAF4]"
            >
              {allReplays.map((r) => (
                <option key={r.replay_id} value={r.replay_id}>
                  {r.replay_id} ({r.n_attack_frames}/{r.n_frames} atk)
                </option>
              ))}
            </select>
          </label>

          <div className="flex items-center gap-1">
            {([3, 5] as const).map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => {
                  setIsPlaying(false);
                  setHorizon(k);
                }}
                className={`font-mono-tabular cursor-pointer border px-2.5 py-1 text-xs ${
                  activeReplay.horizon === k
                    ? "border-[#65DDF5] bg-[#65DDF5]/15 text-[#65DDF5]"
                    : "border-[#1B2C3E] text-[#7F97AE]"
                }`}
              >
                K={k}
              </button>
            ))}
          </div>
        </div>

        {/* Transport buttons: Play / Pause / Stop / Prev Event / Next Event / Speed */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={prevEvent}
            className="mono-label cursor-pointer border border-[#1B2C3E] px-2.5 py-1.5 text-[10px] text-[#DCEAF4] hover:border-[#65DDF5]"
          >
            ← Prev Event
          </button>
          <button
            type="button"
            onClick={() => setIsPlaying((p) => !p)}
            className="mono-label cursor-pointer border border-[#65DDF5]/70 bg-[#65DDF5]/15 px-3 py-1.5 text-[10px] text-[#65DDF5] hover:bg-[#65DDF5]/25"
          >
            {isPlaying ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            onClick={() => {
              setIsPlaying(false);
              setActiveStep(0);
            }}
            className="mono-label cursor-pointer border border-[#1B2C3E] px-2.5 py-1.5 text-[10px] text-[#F17E86] hover:border-[#F17E86]"
          >
            Stop
          </button>
          <button
            type="button"
            onClick={nextEvent}
            className="mono-label cursor-pointer border border-[#1B2C3E] px-2.5 py-1.5 text-[10px] text-[#DCEAF4] hover:border-[#65DDF5]"
          >
            Next Event →
          </button>

          <label className="mono-label ml-1 flex items-center gap-1.5 text-[10px] text-[#7F97AE]">
            Speed
            <select
              aria-label="Replay playback speed"
              value={playbackSpeedMs}
              onChange={(e) => setPlaybackSpeedMs(Number(e.target.value))}
              className="border border-[#1B2C3E] bg-[#070D16] px-2 py-1 font-mono text-xs text-[#DCEAF4]"
            >
              <option value={650}>0.5x</option>
              <option value={350}>1x</option>
              <option value={150}>2.5x</option>
            </select>
          </label>
        </div>
      </div>

      {/* Main Forecast Horizon + Side Telemetry */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[1.65fr_1fr]">
        <ForecastHorizon
          replay={activeReplay}
          activeStep={activeStep}
          effectiveThreshold={effectiveThreshold}
          onSelectStep={(s) => {
            setIsPlaying(false);
            setActiveStep(s);
          }}
          onInvestigateStep={investigateStep}
        />

        {/* Telemetry & Model Comparison Panel */}
        <aside className="space-y-4">
          <div className="vault-panel p-5">
            <div className="flex items-center justify-between border-b border-[#1B2C3E] pb-2">
              <span className="mono-label text-[#65DDF5]">Distinct Score Breakdown</span>
              <span className="font-mono-tabular text-[11px] text-[#7F97AE]">
                w{activeFrame.step}/{frames.length - 1}
              </span>
            </div>

            <dl className="mt-3 space-y-2 text-xs">
              <div className="flex justify-between">
                <dt className="text-[#7F97AE]">Timestamp</dt>
                <dd className="font-mono-tabular text-[#DCEAF4]">{activeFrame.timestamp}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#7F97AE]">Normalized Z-Divergence</dt>
                <dd className="font-mono-tabular text-[#65DDF5]">
                  {activeFrame.world_model_z_div >= 0 ? "+" : ""}{activeFrame.world_model_z_div.toFixed(3)}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#7F97AE]">Divergence Score (p_div)</dt>
                <dd className={`font-mono-tabular font-medium ${wmAlert ? "text-[#F17E86]" : "text-[#5EDAC0]"}`}>
                  {(activeFrame.world_model_p_div * 100).toFixed(1)}% ({wmAlert ? "ALERT" : "NORMAL"})
                </dd>
              </div>
              {"benign_tail_pvalue" in activeFrame && activeFrame.benign_tail_pvalue !== undefined && (
                <div className="flex justify-between">
                  <dt className="text-[#7F97AE]">Benign-Tail p-value</dt>
                  <dd className="font-mono-tabular text-[#F3BD68]">
                    p = {Number(activeFrame.benign_tail_pvalue).toFixed(4)}
                  </dd>
                </div>
              )}
              <div className="flex justify-between">
                <dt className="text-[#7F97AE]">Ground Truth</dt>
                <dd className="font-mono-tabular text-[#DCEAF4]">{activeFrame.ground_truth_label}</dd>
              </div>
            </dl>
            <p className="mt-2 text-[10px] text-[#7F97AE]">
              Benign-only divergence &amp; empirical p-value measure anomaly surprise against normal traffic, not calibrated infiltration probability.
            </p>
          </div>

          {/* Baseline Comparison Selector */}
          <div className="vault-panel p-5">
            <div className="flex items-center justify-between border-b border-[#1B2C3E] pb-2">
              <span className="mono-label text-[#DCEAF4]">Model Comparison</span>
              <select
                aria-label="Select baseline comparison mode"
                value={baselineCompare}
                onChange={(e) => setBaselineCompare(e.target.value as "all" | "lr" | "lstm")}
                className="border border-[#1B2C3E] bg-[#070D16] px-2 py-0.5 font-mono text-[11px] text-[#DCEAF4]"
              >
                <option value="all">All Detectors</option>
                <option value="lr">vs Logistic Regression</option>
                <option value="lstm">vs Plain LSTM</option>
              </select>
            </div>

            <div className="mt-3 space-y-2.5 text-xs">
              <div className="flex items-center justify-between border-l-2 border-[#65DDF5] pl-2.5">
                <span className="text-[#DCEAF4]">World Model (benign-only)</span>
                <span className={`font-mono-tabular ${wmAlert ? "text-[#F17E86]" : "text-[#5EDAC0]"}`}>
                  {wmAlert ? "ALERT" : "NORMAL"} ({(activeFrame.world_model_p_div * 100).toFixed(1)}%)
                </span>
              </div>

              {baselineCompare !== "lstm" && (
                <div className="flex items-center justify-between border-l-2 border-[#7F97AE] pl-2.5">
                  <span className="text-[#9BB2C7]">Logistic Regression</span>
                  <span className={`font-mono-tabular ${activeFrame.lr_alert === 1 ? "text-[#F17E86]" : "text-[#5EDAC0]"}`}>
                    {activeFrame.lr_alert === 1 ? "ALERT" : "NORMAL"} ({(activeFrame.lr_p_infil * 100).toFixed(1)}%)
                  </span>
                </div>
              )}

              {baselineCompare !== "lr" && (
                <div className="flex items-center justify-between border-l-2 border-[#7F97AE] pl-2.5">
                  <span className="text-[#9BB2C7]">Plain LSTM (no rollout)</span>
                  <span className={`font-mono-tabular ${activeFrame.plain_lstm_alert === 1 ? "text-[#F17E86]" : "text-[#5EDAC0]"}`}>
                    {activeFrame.plain_lstm_alert === 1 ? "ALERT" : "NORMAL"} ({(activeFrame.plain_lstm_p_infil * 100).toFixed(1)}%)
                  </span>
                </div>
              )}

              <div className="flex items-center justify-between border-l-2 border-[#F3BD68]/70 pl-2.5">
                <span className="text-[#9BB2C7]">WM + supervised head (uncalibrated)</span>
                <span className={`font-mono-tabular ${activeFrame.supervised_head_alert === 1 ? "text-[#F17E86]" : "text-[#5EDAC0]"}`}>
                  {activeFrame.supervised_head_alert === 1 ? "ALERT" : "NORMAL"} ({(activeFrame.supervised_head_p_infil * 100).toFixed(1)}%)
                </span>
              </div>
            </div>

            {nearestShap.shap && (
              <p className="mt-3 border-t border-[#1B2C3E] pt-2.5 text-[11px] text-[#7F97AE]">
                Nearest SHAP anchor: <span className="font-mono-tabular text-[#DCEAF4]">w{nearestShap.shapStep}</span> · Top driver:{" "}
                <span className="font-mono-tabular text-[#65DDF5]">
                  {nearestShap.shap.top_features[0]?.feature}
                </span>
              </p>
            )}
          </div>
        </aside>
      </div>

      {/* Interactive WHAT-IF Threshold Sensitivity Lab & Operator Presets */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <section aria-label="What-If Threshold Sensitivity Lab" className="vault-panel border-l-2 border-l-[#F3BD68] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-2.5">
            <div>
              <span className="mono-label text-[#F3BD68]">WHAT-IF DETECTOR SIMULATIONS · Threshold Lab</span>
              <p className="mt-0.5 text-[11px] text-[#7F97AE]">
                Simulates alert classifications on this replay only (not new training or held-out benchmarks).
              </p>
            </div>
            {customThreshold !== null && (
              <button
                type="button"
                onClick={() => setCustomThreshold(null)}
                className="mono-label cursor-pointer border border-[#F3BD68]/50 px-2 py-1 text-[10px] text-[#F3BD68]"
              >
                Reset ({activeReplay.world_model_threshold.toFixed(2)})
              </button>
            )}
          </div>

          <div className="mt-3 grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <div className="flex justify-between text-xs">
                <span className="mono-label text-[10px] text-[#65DDF5]">Active Threshold τ_A</span>
                <span className="font-mono-tabular text-[#65DDF5]">{effectiveThreshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                aria-label="Replay console alert threshold"
                min={0.15}
                max={0.95}
                step={0.01}
                value={effectiveThreshold}
                onChange={(e) => setCustomThreshold(Number(e.target.value))}
                className="mt-1.5 w-full accent-[#65DDF5]"
              />
              {whatIfA && (
                <p className="mt-1.5 font-mono-tabular text-[11px] text-[#DCEAF4]">
                  TP {whatIfA.tp} · FP {whatIfA.fp} · TN {whatIfA.tn} · FN {whatIfA.fn} · Prec {(whatIfA.precision * 100).toFixed(1)}% · Rec {(whatIfA.recall * 100).toFixed(1)}% · FA/hr {whatIfA.faHr.toFixed(1)}
                </p>
              )}
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <span className="mono-label text-[10px] text-[#F3BD68]">Compare Policy τ_B</span>
                <span className="font-mono-tabular text-[#F3BD68]">{(compareThreshold ?? 0.65).toFixed(2)}</span>
              </div>
              <input
                type="range"
                aria-label="Comparison threshold B"
                min={0.15}
                max={0.95}
                step={0.01}
                value={compareThreshold ?? 0.65}
                onChange={(e) => setCompareThreshold(Number(e.target.value))}
                className="mt-1.5 w-full accent-[#F3BD68]"
              />
              {whatIfB && (
                <p className="mt-1.5 font-mono-tabular text-[11px] text-[#9BB2C7]">
                  TP {whatIfB.tp} · FP {whatIfB.fp} · TN {whatIfB.tn} · FN {whatIfB.fn} · Prec {(whatIfB.precision * 100).toFixed(1)}% · Rec {(whatIfB.recall * 100).toFixed(1)}% · FA/hr {whatIfB.faHr.toFixed(1)}
                </p>
              )}
            </div>
          </div>

          {curve.length > 0 && (
            <div className="mt-4">
              <span className="mono-label text-[10px] text-[#7F97AE]">
                Full Test-Split Sensitivity Curve: Recall (cyan) vs FPR (coral) across τ
              </span>
              <svg viewBox="0 0 320 96" className="mt-1.5 h-24 w-full border border-[#1B2C3E] bg-[#070D16]/80">
                <polyline
                  fill="none"
                  stroke="#65DDF5"
                  strokeWidth="1.8"
                  points={curve.map((c, idx) => `${(idx / Math.max(curve.length - 1, 1)) * 300 + 10},${88 - c.recall * 76}`).join(" ")}
                />
                <polyline
                  fill="none"
                  stroke="#F17E86"
                  strokeWidth="1.6"
                  strokeDasharray="3 2"
                  points={curve.map((c, idx) => `${(idx / Math.max(curve.length - 1, 1)) * 300 + 10},${88 - c.fpr * 76}`).join(" ")}
                />
                <line
                  x1={10 + ((effectiveThreshold - 0.05) / 0.9) * 300}
                  x2={10 + ((effectiveThreshold - 0.05) / 0.9) * 300}
                  y1={6}
                  y2={90}
                  stroke="#F3BD68"
                  strokeWidth="1.2"
                />
              </svg>
            </div>
          )}
        </section>

        {/* Saved Operator Presets */}
        <section aria-label="Saved Operator Presets" className="vault-panel p-5">
          <span className="mono-label text-[#65DDF5]">Operator Control Presets (localStorage)</span>
          <p className="mt-1 text-xs text-[#7F97AE]">
            Save or switch non-sensitive workspace presets (replay, horizon, threshold, speed, chart mode).
          </p>

          <div className="mt-3 flex gap-2">
            <input
              type="text"
              value={presetDraft}
              onChange={(e) => setPresetDraft(e.target.value)}
              placeholder="New preset name…"
              aria-label="New operator preset name"
              className="flex-1 border border-[#1B2C3E] bg-[#070D16] px-2.5 py-1.5 text-xs text-[#DCEAF4] outline-none focus:border-[#65DDF5]"
            />
            <button
              type="button"
              onClick={() => {
                savePreset(presetDraft);
                setPresetDraft("");
              }}
              className="mono-label cursor-pointer border border-[#5EDAC0]/60 bg-[#5EDAC0]/15 px-3 py-1.5 text-[10px] text-[#5EDAC0]"
            >
              Save Preset
            </button>
          </div>

          <ul className="mt-3 space-y-1.5 text-xs">
            {presets.map((p) => (
              <li
                key={p.id}
                className="flex items-center justify-between border border-[#1B2C3E] bg-[#070D16]/60 px-2.5 py-1.5"
              >
                <button
                  type="button"
                  onClick={() => loadPreset(p.id)}
                  className="cursor-pointer text-left font-mono-tabular text-[11px] text-[#DCEAF4] hover:text-[#65DDF5]"
                >
                  {p.name} (K={p.horizon}, τ={p.threshold !== null ? p.threshold.toFixed(2) : "auto"})
                </button>
                {!p.id.startsWith("preset-c") && !p.id.startsWith("preset-h") && !p.id.startsWith("preset-m") && !p.id.startsWith("preset-r") && (
                  <button
                    type="button"
                    onClick={() => deletePreset(p.id)}
                    className="font-mono-tabular cursor-pointer text-[10px] text-[#F17E86] hover:underline"
                  >
                    Delete
                  </button>
                )}
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}
