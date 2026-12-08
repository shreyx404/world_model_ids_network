import { useState } from "react";
import { useObservatory } from "@/context/ObservatoryContext";
import { formatMetric, formatPercent } from "@/lib/format";

/**
 * PAGE 15 — GENERALISATION, DRIFT, CALIBRATION & STAGE FORECASTING OBSERVATORY
 * Consolidates CTU-13 cross-dataset status, domain-shift PSI/KS/JSD, validation-only calibration,
 * multi-prevalence sweep, and scoped EXPERIMENTAL STAGE FORECASTING.
 */
export function GeneralisationObservatory() {
  const { data } = useObservatory();
  const addons = data?.researchAddons;
  const evalData = data?.evalData;

  const pairKeys = addons?.drift_monitoring?.detailed_pairs ? Object.keys(addons.drift_monitoring.detailed_pairs) : [];
  const [selectedPair, setSelectedPair] = useState<string>("");
  const activePairKey = selectedPair && pairKeys.includes(selectedPair) ? selectedPair : pairKeys[0] ?? "";
  const activePair = activePairKey && addons?.drift_monitoring?.detailed_pairs ? addons.drift_monitoring.detailed_pairs[activePairKey] : null;

  if (!data || !evalData) return null;

  const ctu = evalData.cross_dataset_ctu13;
  const ctuCompat = addons?.ctu13?.compatibility as
    | {
        unsupported_dimensions?: string[];
        mappings?: Array<Record<string, unknown>>;
      }
    | undefined;

  return (
    <div className="space-y-6">
      <div>
        <p className="mono-label text-[#65DDF5]">Page 15 · Generalisation &amp; Research Extensions</p>
        <h1 className="font-display mt-1 text-3xl font-semibold tracking-tight text-[#DCEAF4]">
          DRIFT, CTU-13, CALIBRATION &amp; STAGE FORECASTING
        </h1>
        <p className="mt-1 text-sm text-[#7F97AE]">
          Scientific boundary monitoring: DATA DRIFT vs MODEL PERFORMANCE DRIFT vs ANOMALOUS NETWORK BEHAVIOUR.
        </p>
      </div>

      {/* 1. CTU-13 Cross-Dataset Evaluation */}
      <div className="vault-panel border-l-2 border-l-[#F3BD68] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-3">
          <div>
            <span className="mono-label text-[#F3BD68]">CTU-13 Cross-Dataset Validation (CIC-IDS-2018 → CTU-13)</span>
            <p className="mt-1 text-xs text-[#9BB2C7]">{ctu.reason}</p>
          </div>
          <span className="font-mono-tabular border border-[#F3BD68]/50 bg-[#F3BD68]/10 px-3 py-1 text-xs font-semibold text-[#F3BD68] uppercase">
            {ctu.status === "pending" ? "DATASET NOT PROVIDED — EVALUATION PENDING" : "EVALUATION COMPLETED"}
          </span>
        </div>

        {ctuCompat?.mappings && (
          <div className="mt-4 overflow-x-auto">
            <p className="mono-label mb-2 text-[10px] text-[#7F97AE]">
              Feature Compatibility Audit · Unsupported Dimensions:{" "}
              <span className="text-[#F17E86]">
                {(ctuCompat.unsupported_dimensions ?? []).join(", ")}
              </span>
            </p>
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#1B2C3E] text-[#7F97AE]">
                  <th className="mono-label py-2 pr-3">CTU-13 Source Field</th>
                  <th className="mono-label py-2 px-2">Target 35-Dim Feature</th>
                  <th className="mono-label py-2 px-2">Transformation</th>
                  <th className="mono-label py-2 pl-2 text-right">Confidence</th>
                </tr>
              </thead>
              <tbody>
                {ctuCompat.mappings.map((m, i) => (
                  <tr key={i} className="border-b border-[#1B2C3E]/50">
                    <td className="py-2 pr-3 font-mono-tabular text-[#65DDF5]">{String(m.source_field)}</td>
                    <td className="py-2 px-2 font-mono-tabular text-[#DCEAF4]">{String(m.target_feature)}</td>
                    <td className="py-2 px-2 text-[#9BB2C7]">{String(m.transformation)}</td>
                    <td className="py-2 pl-2 text-right font-mono-tabular uppercase text-[#F3BD68]">
                      {String(m.mapping_confidence)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* 2. Domain Shift & Feature Drift Observatory */}
      {addons && (
        <div className="vault-panel p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1B2C3E] pb-3">
            <div>
              <span className="mono-label text-[#65DDF5]">Domain Shift &amp; Benign Baseline Drift (PSI / KS / JSD)</span>
              <p className="mt-1 text-xs text-[#7F97AE]">
                Compares benign 5-second windows across CIC-IDS-2018 capture days without conflating baseline traffic shift with attacks.
              </p>
            </div>
            {pairKeys.length > 0 && (
              <select
                aria-label="Select capture day pair to compare"
                value={activePairKey}
                onChange={(e) => setSelectedPair(e.target.value)}
                className="border border-[#1B2C3E] bg-[#070D16] px-2.5 py-1.5 font-mono text-xs text-[#DCEAF4]"
              >
                {pairKeys.map((k) => (
                  <option key={k} value={k}>
                    {k.replace("__vs__", " vs ")}
                  </option>
                ))}
              </select>
            )}
          </div>

          <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
            {Object.entries(addons.drift_monitoring.separation_pillars).map(([pillar, desc]) => (
              <div key={pillar} className="border border-[#1B2C3E] bg-[#070D16]/75 p-3 text-xs">
                <span className="mono-label text-[10px] text-[#5EDAC0]">{pillar.replace(/_/g, " ")}</span>
                <p className="mt-1 text-[#9BB2C7]">{desc}</p>
              </div>
            ))}
          </div>

          {activePair && (
            <div className="mt-4 overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#1B2C3E] text-[#7F97AE]">
                    <th className="mono-label py-2 pr-3">Feature</th>
                    <th className="mono-label py-2 px-2 text-right">PSI</th>
                    <th className="mono-label py-2 px-2 text-right">KS Stat</th>
                    <th className="mono-label py-2 px-2 text-right">JSD</th>
                    <th className="mono-label py-2 px-2 text-right">OOR |z|≥5</th>
                    <th className="mono-label py-2 pl-2 text-right">Severity</th>
                  </tr>
                </thead>
                <tbody>
                  {((activePair.top_drifting_features as Array<Record<string, unknown>>) ?? []).slice(0, 8).map((f) => (
                    <tr key={String(f.feature)} className="border-b border-[#1B2C3E]/50 font-mono-tabular">
                      <td className="py-2 pr-3 text-[#DCEAF4]">{String(f.feature)}</td>
                      <td className="py-2 px-2 text-right text-[#65DDF5]">{Number(f.psi).toFixed(3)}</td>
                      <td className="py-2 px-2 text-right text-[#9BB2C7]">{Number(f.ks_stat).toFixed(3)}</td>
                      <td className="py-2 px-2 text-right text-[#9BB2C7]">{Number(f.jsd).toFixed(3)}</td>
                      <td className="py-2 px-2 text-right text-[#7F97AE]">{formatPercent(Number(f.out_of_range_clip_rate), 1)}</td>
                      <td className="py-2 pl-2 text-right uppercase text-[#F3BD68]">{String(f.drift_severity)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* 3. Validation-Only Calibration & Prevalence Sweep */}
      {addons && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="vault-panel p-5">
            <span className="mono-label text-[#65DDF5]">Validation-Only Calibration &amp; Benign-Tail Surprise</span>
            <p className="mt-1 text-xs text-[#7F97AE]">
              Platt and Isotonic regression fit strictly on validation data. Benign-only models report empirical benign-tail p-values, never attack probabilities.
            </p>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#1B2C3E] text-[#7F97AE]">
                    <th className="mono-label py-2 pr-2">Model</th>
                    <th className="mono-label py-2 px-2 text-right">Raw Brier/ECE</th>
                    <th className="mono-label py-2 px-2 text-right">Platt</th>
                    <th className="mono-label py-2 pl-2 text-right">Isotonic</th>
                  </tr>
                </thead>
                <tbody>
                  {addons.calibration.summary_rows.map((r) => (
                    <tr key={String(r.model)} className="border-b border-[#1B2C3E]/50 font-mono-tabular">
                      <td className="py-2 pr-2 font-sans text-[#DCEAF4]">{String(r.model)}</td>
                      <td className="py-2 px-2 text-right text-[#9BB2C7]">
                        {formatMetric(Number(r.raw_brier), 3)} / {formatMetric(Number(r.raw_ece), 3)}
                      </td>
                      <td className="py-2 px-2 text-right text-[#65DDF5]">
                        {r.platt_brier != null ? `${formatMetric(Number(r.platt_brier), 3)} / ${formatMetric(Number(r.platt_ece), 3)}` : "—"}
                      </td>
                      <td className="py-2 pl-2 text-right text-[#5EDAC0]">
                        {r.isotonic_brier != null ? `${formatMetric(Number(r.isotonic_brier), 3)} / ${formatMetric(Number(r.isotonic_ece), 3)}` : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="vault-panel p-5">
            <span className="mono-label text-[#F3BD68]">Multi-Prevalence Stress Sweep (World Model K=5)</span>
            <p className="mt-1 text-xs text-[#7F97AE]">
              Measures precision, recall, and false-alert burden across 1%, 5%, 10%, and original test prevalence.
            </p>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#1B2C3E] text-[#7F97AE]">
                    <th className="mono-label py-2 pr-2">Regime</th>
                    <th className="mono-label py-2 px-2 text-right">Benign/Atk</th>
                    <th className="mono-label py-2 px-2 text-right">PR-AUC</th>
                    <th className="mono-label py-2 px-2 text-right">Recall</th>
                    <th className="mono-label py-2 pl-2 text-right">FA/hr</th>
                  </tr>
                </thead>
                <tbody>
                  {addons.prevalence_sweep_k5.map((p) => (
                    <tr key={String(p.regime)} className="border-b border-[#1B2C3E]/50 font-mono-tabular">
                      <td className="py-2 pr-2 text-[#DCEAF4]">{String(p.regime)}</td>
                      <td className="py-2 px-2 text-right text-[#9BB2C7]">
                        {String(p.n_benign)} / {String(p.n_attack)}
                      </td>
                      <td className="py-2 px-2 text-right text-[#65DDF5]">{formatMetric(Number(p.pr_auc), 3)}</td>
                      <td className="py-2 px-2 text-right text-[#F3BD68]">{formatPercent(Number(p.recall), 1)}</td>
                      <td className="py-2 pl-2 text-right text-[#9BB2C7]">{Number(p.false_alerts_per_hour).toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* 4. Scoped EXPERIMENTAL STAGE FORECASTING */}
      {addons?.stage_forecasting && (
        <div className="vault-panel border-l-2 border-l-[#F17E86] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-3">
            <span className="mono-label text-[#F17E86]">{addons.stage_forecasting.label}</span>
            <span className="font-mono-tabular border border-[#F17E86]/40 px-2.5 py-0.5 text-[10px] text-[#F17E86] uppercase">
              Secondary Only · Not Verified Campaign Chains
            </span>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-[#9BB2C7]">
            {addons.stage_forecasting.dataset_limitation}
          </p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#1B2C3E] text-[#7F97AE]">
                  <th className="mono-label py-2 pr-3">Variant</th>
                  <th className="mono-label py-2 px-2 text-right">Top-1 Acc</th>
                  <th className="mono-label py-2 px-2 text-right">Top-2 Acc</th>
                  <th className="mono-label py-2 px-2 text-right">Stage Macro-F1</th>
                  <th className="mono-label py-2 px-2 text-right">Abstention</th>
                  <th className="mono-label py-2 pl-2 text-right">Stability</th>
                </tr>
              </thead>
              <tbody>
                {addons.stage_forecasting.evaluations.map((ev) => (
                  <tr key={String(ev.variant)} className="border-b border-[#1B2C3E]/50 font-mono-tabular">
                    <td className="py-2 pr-3 font-sans text-[#DCEAF4]">{String(ev.variant)}</td>
                    <td className="py-2 px-2 text-right text-[#9BB2C7]">{formatPercent(Number(ev.top1_accuracy), 1)}</td>
                    <td className="py-2 px-2 text-right text-[#65DDF5]">{formatPercent(Number(ev.top2_accuracy), 1)}</td>
                    <td className="py-2 px-2 text-right text-[#DCEAF4]">{formatMetric(Number(ev.stage_macro_f1), 3)}</td>
                    <td className="py-2 px-2 text-right text-[#F3BD68]">{formatPercent(Number(ev.abstention_rate), 1)}</td>
                    <td className="py-2 pl-2 text-right text-[#5EDAC0]">{formatPercent(Number(ev.temporal_stability_rate), 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
