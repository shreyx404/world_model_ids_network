import { useState } from "react";
import {
  formatConfidenceInterval,
  formatMetric,
  formatPercent,
  formatRelativeDelay,
  isIntervalWide,
} from "@/lib/format";
import type { CrosswalkData, EvalData, EvalModelRow } from "@/types/data";

// §3 Results: clickable journal table, prevalence toggle, threshold transfer & MITRE ATT&CK explorer.
interface ResultsTableProps {
  evalData: EvalData;
  crosswalk?: CrosswalkData;
}

export function ResultsTable({ evalData, crosswalk }: ResultsTableProps) {
  const [useFivePct, setUseFivePct] = useState(false);
  const [selectedKey, setSelectedKey] = useState<string>("world_model_benign_k5");
  const [detailTab, setDetailTab] = useState<"transfer" | "crosswalk">("transfer");
  const [tacticFilter, setTacticFilter] = useState<string>("All");

  const rows: EvalModelRow[] = useFivePct ? evalData.rows_5pct : evalData.rows_full;
  const wbc = useFivePct ? evalData.windows_by_class_5pct : evalData.windows_by_class;

  const selectedRow = rows.find((r) => r.key === selectedKey) ?? rows[0];

  const bestRoc = Math.max(...rows.map((r) => r.roc_auc));
  const bestPr = Math.max(...rows.map((r) => r.pr_auc));
  const bestF1 = Math.max(...rows.map((r) => r.macro_f1));
  const bestFpr = Math.min(...rows.map((r) => r.fpr));
  const bestFa = Math.min(...rows.map((r) => r.false_alerts_per_hour));

  const validDelays = rows
    .map((r) => r.median_relative_delay_windows)
    .filter((v): v is number => v !== null);
  const bestDelay = validDelays.length > 0 ? Math.max(...validDelays) : null;

  const hasWideCI = rows.some(
    (r) => isIntervalWide(r.macro_f1_ci) || isIntervalWide(r.pr_auc_ci),
  );

  const crosswalkTactics = crosswalk ? ["All", ...crosswalk.tactics] : ["All"];
  const filteredMappings =
    crosswalk?.mappings.filter((m) => tacticFilter === "All" || m.tactic === tacticFilter) ?? [];

  return (
    <section id="sec-3" className="border-t border-[#2B2E31] py-16 sm:py-20">
      <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="mono-label text-[#D9B878]">§3 Evaluation</p>
          <h2 className="font-display mt-2 text-3xl font-light tracking-tight text-[#F1ECE0] sm:text-4xl">
            Empirical comparison across <span className="italic">five detectors</span>
          </h2>
          <p className="mt-1.5 text-xs text-[#8E8A7E]">
            Click any model row to inspect full per-detector metrics below.
          </p>
        </div>

        <button
          type="button"
          role="switch"
          aria-checked={useFivePct}
          onClick={() => setUseFivePct((v) => !v)}
          className={`mono-label cursor-pointer border px-3 py-2 transition-colors duration-300 ${
            useFivePct
              ? "border-[#D9B878] bg-[#131518] text-[#D9B878]"
              : "border-[#2B2E31] text-[#8E8A7E] hover:text-[#F1ECE0]"
          }`}
        >
          {useFivePct ? "◆ 5% Attack Prevalence (On)" : "○ 5% Attack Prevalence (Off)"}
        </button>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-t border-[#F1ECE0]/40">
              <th className="mono-label py-3 pr-4 text-[#8E8A7E]">Model (K=5 where applicable)</th>
              <th className="mono-label py-3 px-3 text-right text-[#8E8A7E]">ROC-AUC</th>
              <th className="mono-label py-3 px-3 text-right text-[#8E8A7E]">PR-AUC [95% CI]</th>
              <th className="mono-label py-3 px-3 text-right text-[#8E8A7E]">Macro-F1 [95% CI]</th>
              <th className="mono-label py-3 px-3 text-right text-[#8E8A7E]">FPR</th>
              <th className="mono-label py-3 px-3 text-right text-[#8E8A7E]">FA / hr</th>
              <th className="mono-label py-3 pl-3 text-right text-[#8E8A7E]">Med. Rel. Delay</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, idx) => {
              const isLast = idx === rows.length - 1;
              const isHeadline = r.key === "world_model_benign_k5";
              const isSelected = r.key === selectedRow?.key;
              return (
                <tr
                  key={r.key}
                  onClick={() => setSelectedKey(r.key)}
                  className={`cursor-pointer transition-colors ${
                    isLast ? "border-b border-[#F1ECE0]/40" : "border-b border-[#2B2E31]/50"
                  } ${isSelected ? "bg-[#131518]/85" : "hover:bg-[#131518]/45"}`}
                >
                  <td
                    className={`py-3.5 pr-4 text-sm ${
                      isSelected
                        ? "border-l-2 border-[#D9B878] pl-2.5 font-medium text-[#D9B878]"
                        : isHeadline
                          ? "font-medium text-[#D9B878]"
                          : "text-[#F1ECE0]"
                    }`}
                  >
                    {r.label}
                  </td>
                  <td className="font-mono-tabular py-3.5 px-3 text-right text-sm">
                    <span className={r.roc_auc === bestRoc ? "border-b border-[#D9B878] pb-0.5 text-[#F1ECE0]" : "text-[#8E8A7E]"}>
                      {formatMetric(r.roc_auc, 3)}
                    </span>
                  </td>
                  <td className="font-mono-tabular py-3.5 px-3 text-right text-sm">
                    <span className={r.pr_auc === bestPr ? "border-b border-[#D9B878] pb-0.5 text-[#F1ECE0]" : "text-[#8E8A7E]"}>
                      {formatConfidenceInterval(r.pr_auc, r.pr_auc_ci, 2)}
                    </span>
                  </td>
                  <td className="font-mono-tabular py-3.5 px-3 text-right text-sm">
                    <span className={r.macro_f1 === bestF1 ? "border-b border-[#D9B878] pb-0.5 text-[#F1ECE0]" : "text-[#8E8A7E]"}>
                      {formatConfidenceInterval(r.macro_f1, r.macro_f1_ci, 2)}
                    </span>
                  </td>
                  <td className="font-mono-tabular py-3.5 px-3 text-right text-sm">
                    <span className={r.fpr === bestFpr ? "border-b border-[#D9B878] pb-0.5 text-[#F1ECE0]" : "text-[#8E8A7E]"}>
                      {formatPercent(r.fpr, 1)}
                    </span>
                  </td>
                  <td className="font-mono-tabular py-3.5 px-3 text-right text-sm">
                    <span className={r.false_alerts_per_hour === bestFa ? "border-b border-[#D9B878] pb-0.5 text-[#F1ECE0]" : "text-[#8E8A7E]"}>
                      {formatMetric(r.false_alerts_per_hour, 2)}
                    </span>
                  </td>
                  <td className="font-mono-tabular py-3.5 pl-3 text-right text-sm">
                    <span
                      className={
                        bestDelay !== null && r.median_relative_delay_windows === bestDelay
                          ? "border-b border-[#D9B878] pb-0.5 text-[#F1ECE0]"
                          : "text-[#8E8A7E]"
                      }
                    >
                      {formatRelativeDelay(
                        r.median_relative_delay_windows,
                        r.median_relative_delay_seconds,
                        r.both_detected_episodes,
                        r.total_episodes,
                      )}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Interactive Selected Model Breakdown */}
      {selectedRow && (
        <div className="mt-5 grid grid-cols-2 gap-4 border border-[#2B2E31] bg-[#131518]/65 p-4 sm:grid-cols-5">
          <div className="col-span-2 sm:col-span-1">
            <p className="mono-label text-[#D9B878]">Inspecting Detector</p>
            <p className="mt-1 text-sm font-medium text-[#F1ECE0]">{selectedRow.label}</p>
          </div>
          <div>
            <p className="mono-label text-[#8E8A7E]">Precision</p>
            <p className="font-mono-tabular mt-1 text-base text-[#F1ECE0]">
              {formatPercent(selectedRow.precision, 1)}
            </p>
          </div>
          <div>
            <p className="mono-label text-[#8E8A7E]">Recall</p>
            <p className="font-mono-tabular mt-1 text-base text-[#F1ECE0]">
              {formatPercent(selectedRow.recall, 1)}
            </p>
          </div>
          <div>
            <p className="mono-label text-[#8E8A7E]">FPR @ 80% Recall</p>
            <p className="font-mono-tabular mt-1 text-base text-[#F1ECE0]">
              {formatPercent(selectedRow.fpr_at_80_recall, 1)}
            </p>
          </div>
          <div>
            <p className="mono-label text-[#8E8A7E]">Episodes Caught</p>
            <p className="font-mono-tabular mt-1 text-base text-[#F1ECE0]">
              {selectedRow.detected_episodes !== null && selectedRow.total_episodes !== null
                ? `${selectedRow.detected_episodes}/${selectedRow.total_episodes}`
                : "—"}
            </p>
          </div>
        </div>
      )}

      <p className="mt-4 border-l border-[#2B2E31] pl-3 text-sm text-[#8E8A7E]">
        Table 1 — Causal test split across Wednesday, Thursday, and Friday ({wbc.benign} benign, {wbc.attack} attack, {wbc.total} total windows; {formatPercent(wbc.attack_prevalence, 1)} attack prevalence; train/val/test split).
        {hasWideCI && " Note: wide 95% block-bootstrap intervals reflect small sample block counts across days."}
      </p>

      {/* Forecast MSE vs Persistence summary */}
      <div className="mt-8 grid grid-cols-1 gap-6 border-t border-[#2B2E31] pt-6 sm:grid-cols-2">
        <div>
          <p className="mono-label text-[#8E8A7E]">Benign Forecast MSE vs. Persistence</p>
          <p className="font-mono-tabular mt-2 text-sm text-[#F1ECE0]">
            K=3: LSTM {evalData.forecast_mse_vs_persistence.k3.test_lstm_mse.toFixed(4)} vs Persistence {evalData.forecast_mse_vs_persistence.k3.test_persistence_mse.toFixed(4)} (val {evalData.forecast_mse_vs_persistence.k3.val_lstm_mse.toFixed(4)} vs {evalData.forecast_mse_vs_persistence.k3.val_persistence_mse.toFixed(4)})
          </p>
          <p className="font-mono-tabular mt-1 text-sm text-[#F1ECE0]">
            K=5: LSTM {evalData.forecast_mse_vs_persistence.k5.test_lstm_mse.toFixed(4)} vs Persistence {evalData.forecast_mse_vs_persistence.k5.test_persistence_mse.toFixed(4)} (val {evalData.forecast_mse_vs_persistence.k5.val_lstm_mse.toFixed(4)} vs {evalData.forecast_mse_vs_persistence.k5.val_persistence_mse.toFixed(4)})
          </p>
        </div>

        <div>
          <p className="mono-label text-[#8E8A7E]">Generalisation &amp; Threshold Transfer</p>
          <p className="mt-2 text-sm text-[#8E8A7E]">
            Same-day leave-one-attack-out ({evalData.leave_one_attack_out_same_day.shared_day_id}, unseen {evalData.leave_one_attack_out_same_day.excluded_unseen_attack_class}):{" "}
            {evalData.leave_one_attack_out_same_day.windows_by_class?.benign ?? 0} benign / {evalData.leave_one_attack_out_same_day.windows_by_class?.attack ?? 0} attack windows.{" "}
            Unseen day+attack stress case ({evalData.unseen_day_plus_attack_stress_case.excluded_attack_class}):{" "}
            {evalData.unseen_day_plus_attack_stress_case.windows_by_class.benign} benign / {evalData.unseen_day_plus_attack_stress_case.windows_by_class.attack} attack windows.
          </p>
        </div>
      </div>

      {/* Interactive Threshold Transfer / MITRE ATT&CK Crosswalk Explorer */}
      <div className="mt-8 border border-[#2B2E31] bg-[#131518]/50 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#2B2E31] pb-3">
          <div className="flex items-center gap-4" role="tablist" aria-label="Evaluation details">
            <button
              type="button"
              role="tab"
              aria-selected={detailTab === "transfer"}
              onClick={() => setDetailTab("transfer")}
              className={`mono-label cursor-pointer border-b pb-1 transition-colors ${
                detailTab === "transfer"
                  ? "border-[#D9B878] text-[#D9B878]"
                  : "border-transparent text-[#8E8A7E] hover:text-[#F1ECE0]"
              }`}
            >
              Cross-Day Threshold Transfer
            </button>
            {crosswalk && (
              <button
                type="button"
                role="tab"
                aria-selected={detailTab === "crosswalk"}
                onClick={() => setDetailTab("crosswalk")}
                className={`mono-label cursor-pointer border-b pb-1 transition-colors ${
                  detailTab === "crosswalk"
                    ? "border-[#D9B878] text-[#D9B878]"
                    : "border-transparent text-[#8E8A7E] hover:text-[#F1ECE0]"
                }`}
              >
                MITRE ATT&amp;CK Crosswalk ({crosswalk.mappings.length})
              </button>
            )}
          </div>
          <span className="mono-label text-[10px] text-[#8E8A7E]">
            {detailTab === "transfer"
              ? `Pooled p95 z=${evalData.threshold_transfer.pooled_calibration.pooled_p95_z_threshold.toFixed(2)} (${evalData.threshold_transfer.pooled_calibration.total_benign_windows} benign win)`
              : "Approximate Label Mapping"}
          </span>
        </div>

        {detailTab === "transfer" ? (
          <div className="mt-4">
            <p className="mb-3 text-xs leading-relaxed text-[#8E8A7E]">
              {evalData.threshold_transfer.note}
            </p>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#2B2E31] text-[#8E8A7E]">
                    <th className="mono-label py-2 pr-3">Calibrated Day</th>
                    <th className="mono-label py-2 px-3">Source p95 z</th>
                    <th className="mono-label py-2 px-3">Evaluated Day</th>
                    <th className="mono-label py-2 px-3 text-right">Benign Win</th>
                    <th className="mono-label py-2 px-3 text-right">Target FPR</th>
                    <th className="mono-label py-2 pl-3 text-right">Target FA / hr</th>
                  </tr>
                </thead>
                <tbody>
                  {evalData.threshold_transfer.cross_day_transfer.map((entry, idx) => (
                    <tr key={idx} className="border-b border-[#2B2E31]/40 text-[#F1ECE0]">
                      <td className="py-2 pr-3 font-mono-tabular">{entry.calibrated_on_day}</td>
                      <td className="py-2 px-3 font-mono-tabular text-[#D9B878]">
                        {entry.source_p95_z_threshold.toFixed(2)}
                      </td>
                      <td className="py-2 px-3 font-mono-tabular">{entry.evaluated_on_day}</td>
                      <td className="py-2 px-3 text-right font-mono-tabular">{entry.target_benign_windows}</td>
                      <td className="py-2 px-3 text-right font-mono-tabular">{formatPercent(entry.target_fpr, 1)}</td>
                      <td className="py-2 pl-3 text-right font-mono-tabular">
                        {formatMetric(entry.target_false_alerts_per_hour, 2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          crosswalk && (
            <div className="mt-4">
              <p className="mb-3 text-xs leading-relaxed text-[#8E8A7E]">{crosswalk.note}</p>
              <div className="mb-4 flex flex-wrap gap-2">
                {crosswalkTactics.map((tactic) => (
                  <button
                    key={tactic}
                    type="button"
                    onClick={() => setTacticFilter(tactic)}
                    className={`mono-label cursor-pointer border px-2.5 py-1 text-[10px] transition-colors ${
                      tacticFilter === tactic
                        ? "border-[#D9B878] bg-[#D9B878]/10 text-[#D9B878]"
                        : "border-[#2B2E31] text-[#8E8A7E] hover:text-[#F1ECE0]"
                    }`}
                  >
                    {tactic}
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {filteredMappings.map((item) => (
                  <div key={`${item.dataset_label}-${item.technique_id}`} className="border border-[#2B2E31] bg-[#0A0B0C]/65 p-3">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="text-sm font-medium text-[#F1ECE0]">{item.dataset_label}</span>
                      <span className="font-mono-tabular text-[11px] text-[#D9B878]">
                        {item.tactic} · {item.technique_id}
                      </span>
                    </div>
                    <p className="mt-0.5 text-xs text-[#6FA99A]">
                      {item.technique_name} {item.approximate ? "(approximate)" : "(baseline)"}
                    </p>
                    <p className="mt-1.5 text-xs leading-relaxed text-[#8E8A7E]">{item.rationale}</p>
                  </div>
                ))}
              </div>
            </div>
          )
        )}
      </div>

      {/* Explicit "What did not work" block directly from eval.json */}
      <div className="mt-8 border border-[#2B2E31] bg-[#131518]/60 p-5">
        <p className="mono-label text-[#B5483A]">What did not work</p>
        <ul className="mt-3 space-y-2 text-sm leading-relaxed text-[#F1ECE0]">
          {evalData.what_did_not_work.map((line, idx) => (
            <li key={idx} className="prose-measure">
              — {line}
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
