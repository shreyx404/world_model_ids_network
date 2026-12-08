// §4 Limits: three numbered notes plus footer with exact CLI commands.

export function LimitsNote() {
  const notes = [
    {
      numeral: "I.",
      title: "What it detects",
      body: "Sustained or abrupt deviations from learned normal 5-second traffic rhythms—such as infiltration sweeps and flow bursts—raising alerts with plain-language SHAP attributions and 15–25 seconds of trajectory lookahead (K=3–5).",
    },
    {
      numeral: "II.",
      title: "What it does not",
      body: "It does not predict attacks before they happen, and with no actions it is a passive sequence-forecasting model rather than a control agent. Benign baselines drift across capture days, CTU-13 cross-dataset validation remains pending, and CIC-IDS-2018 isolates attacks per day rather than spanning multi-day campaigns.",
    },
    {
      numeral: "III.",
      title: "What comes next",
      body: "Run cross-dataset evaluation once local CTU-13 captures are added, calibrate adaptive per-subnet baseline thresholds, and layer optional packet-header metadata (TTL variance, window evolution) on top of flow statistics.",
    },
  ];

  return (
    <section id="sec-4" className="border-t border-[#2B2E31] py-16 sm:py-20">
      <div className="mb-10">
        <p className="mono-label text-[#D9B878]">§4 Limits &amp; Provenance</p>
        <h2 className="font-display mt-2 text-3xl font-light tracking-tight text-[#F1ECE0] sm:text-4xl">
          Boundary conditions &amp; <span className="italic">honest scope</span>
        </h2>
      </div>

      <div className="grid grid-cols-1 gap-8 md:grid-cols-3">
        {notes.map((n) => (
          <div key={n.numeral} className="border-t border-[#2B2E31] pt-4">
            <span className="font-display text-xl italic text-[#D9B878]">{n.numeral}</span>
            <h3 className="mono-label mt-2 text-[#F1ECE0]">{n.title}</h3>
            <p className="prose-measure mt-3 text-sm text-[#8E8A7E]">{n.body}</p>
          </div>
        ))}
      </div>

      <footer className="mt-16 border-t border-[#2B2E31] pt-8 text-xs text-[#8E8A7E]">
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <div>
            <p className="mono-label text-[#F1ECE0]">Reproduce &amp; Export</p>
            <pre className="font-mono-tabular mt-2 overflow-x-auto border border-[#2B2E31] bg-[#131518]/70 p-3 text-[11px] leading-relaxed text-[#F1ECE0]">
{`python scripts/run_phase1.py --days wednesday thursday friday
python scripts/run_phase2.py
python scripts/run_phase3.py
python scripts/run_phase4.py
python scripts/export_ui_data.py`}
            </pre>
          </div>
          <div className="flex flex-col justify-between gap-3">
            <div>
              <p className="mono-label text-[#F1ECE0]">Repository &amp; Data Notes</p>
              <p className="mt-2 leading-relaxed">
                Package: <code className="font-mono-tabular text-[#D9B878]">world_model_ids_net</code> ·
                Static JSON source: <code className="font-mono-tabular">ui/public/data/</code> ·
                Zero live inference required in this interface.
              </p>
            </div>
            <p className="mono-label text-[#8E8A7E]">
              Academic / Research Prototype · CSE-CIC-IDS2018 &amp; MITRE ATT&amp;CK Crosswalk (Approximate)
            </p>
          </div>
        </div>
      </footer>
    </section>
  );
}
