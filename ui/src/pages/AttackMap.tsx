import { useState } from "react";
import { useObservatory } from "@/context/ObservatoryContext";

/**
 * PAGE 10 — MITRE ATT&CK MAP
 * ATTACK BEHAVIOUR MAPPING: Explores data/attack_crosswalk.json with explicit
 * distinction between approximate inferred tags and verified attribution, plus direct links to Investigation.
 */
export function AttackMap() {
  const { data, alerts, investigateEvent } = useObservatory();
  const [selectedTactic, setSelectedTactic] = useState<string>("All");

  if (!data) return null;
  const cw = data.crosswalk;
  const tactics = ["All", ...cw.tactics];
  const filtered = cw.mappings.filter(
    (m) => selectedTactic === "All" || m.tactic === selectedTactic,
  );

  return (
    <div className="space-y-6">
      <div>
        <p className="mono-label text-[#F3BD68]">Page 10 · Behavioural Crosswalk</p>
        <h1 className="font-display mt-1 text-3xl font-semibold tracking-tight text-[#DCEAF4]">
          ATTACK BEHAVIOUR MAPPING
        </h1>
        <p className="mt-1 text-sm text-[#7F97AE]">
          Hand-curated, approximate MITRE ATT&amp;CK mapping backed by <code className="font-mono-tabular text-[#65DDF5]">data/attack_crosswalk.json</code>.
        </p>
      </div>

      {/* Explicit Attribution Boundary Disclaimer */}
      <div role="note" className="vault-panel border-l-2 border-l-[#F3BD68] p-4 text-xs leading-relaxed text-[#9BB2C7]">
        <span className="mono-label text-[#F3BD68]">Attribution Boundary · </span>
        {cw.note} The model detects divergence from normal dynamics; it does not independently determine attacker identity or adversary intent.
      </div>

      {/* Tactic Filter Pills */}
      <div className="flex flex-wrap gap-2">
        {tactics.map((tactic) => (
          <button
            key={tactic}
            type="button"
            onClick={() => setSelectedTactic(tactic)}
            className={`font-mono-tabular cursor-pointer border px-3 py-1.5 text-[11px] transition-colors ${
              selectedTactic === tactic
                ? "border-[#65DDF5] bg-[#65DDF5]/15 text-[#65DDF5]"
                : "border-[#1B2C3E] bg-[#0C1724]/70 text-[#8DA5BB] hover:text-[#DCEAF4]"
            }`}
          >
            {tactic}
          </button>
        ))}
      </div>

      {/* Crosswalk Grid */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {filtered.map((entry) => {
          const matchingAlerts = alerts.filter(
            (a) =>
              a.crosswalk_technique.includes(entry.technique_id) ||
              a.ground_truth_label.toLowerCase() === entry.dataset_label.toLowerCase(),
          );
          const leadAlert = matchingAlerts.find((a) => a.world_model_alert === 1) ?? matchingAlerts[0];

          return (
            <div key={`${entry.dataset_label}-${entry.technique_id}`} className="vault-panel flex flex-col justify-between p-5">
              <div>
                <div className="flex flex-wrap items-start justify-between gap-2 border-b border-[#1B2C3E] pb-2.5">
                  <div>
                    <span className="mono-label text-[10px] text-[#65DDF5]">{entry.tactic}</span>
                    <h2 className="font-display mt-0.5 text-lg font-semibold text-[#DCEAF4]">
                      {entry.dataset_label}
                    </h2>
                  </div>
                  <div className="text-right">
                    <span className="font-mono-tabular block text-xs font-medium text-[#F3BD68]">
                      {entry.technique_id} · {entry.technique_name}
                    </span>
                    <span
                      className={`font-mono-tabular mt-1 inline-block border px-1.5 py-0.5 text-[9px] uppercase ${
                        entry.approximate
                          ? "border-[#F3BD68]/45 text-[#F3BD68]"
                          : "border-[#5EDAC0]/45 text-[#5EDAC0]"
                      }`}
                    >
                      {entry.approximate ? "Approximate Tag" : "Baseline Label"}
                    </span>
                  </div>
                </div>

                <p className="mt-3 text-xs leading-relaxed text-[#9BB2C7]">{entry.rationale}</p>
                <p className="font-mono-tabular mt-2 text-[11px] text-[#7F97AE]">
                  Dataset source: {entry.dataset}
                </p>
              </div>

              <div className="mt-4 flex items-center justify-between border-t border-[#1B2C3E] pt-3 text-xs">
                <span className="font-mono-tabular text-[#7F97AE]">
                  {matchingAlerts.length > 0
                    ? `${matchingAlerts.length} matching replay events`
                    : "No replay alert events on this day subset"}
                </span>
                {leadAlert && (
                  <button
                    type="button"
                    onClick={() => investigateEvent(leadAlert)}
                    className="mono-label cursor-pointer text-[10px] text-[#65DDF5] hover:underline"
                  >
                    Investigate {leadAlert.event_id} →
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
