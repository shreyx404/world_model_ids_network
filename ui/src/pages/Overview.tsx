import { ForecastHorizon } from "@/components/charts/ForecastHorizon";
import { useObservatory } from "@/context/ObservatoryContext";

/**
 * PAGE 02 — MAIN OVERVIEW
 * Centers THE FORECAST HORIZON as the unmistakable signature visualization,
 * framed by dataset telemetry and the 4-stage pipeline.
 */
export function Overview() {
  const {
    data,
    observatory,
    activeReplay,
    activeStep,
    setActiveStep,
    setHorizon,
    effectiveThreshold,
    investigateStep,
    alerts,
    investigateEvent,
    navigate,
  } = useObservatory();

  if (!data || !activeReplay) return null;

  const totalFlows = data.summary.total_flows_loaded.toLocaleString();
  const captureDays = data.summary.datasets.length;
  const totalWindows = observatory
    ? (
        observatory.dataset.windows_per_split.train +
        observatory.dataset.windows_per_split.val +
        observatory.dataset.windows_per_split.test
      ).toLocaleString()
    : "1,228";
  const featureDim = observatory?.dataset.state_dim ?? 35;

  const wmAlerts = alerts.filter((a) => a.world_model_alert === 1);

  return (
    <div className="space-y-6">
      {/* Page Title & Subheading */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="mono-label text-[#65DDF5]">Page 02 · Mission Control</p>
          <h1 className="font-display mt-1 text-3xl font-semibold tracking-tight text-[#DCEAF4] sm:text-4xl">
            NETWORK INTELLIGENCE OVERVIEW
          </h1>
          <p className="mt-1 text-sm text-[#7F97AE]">
            Learn what normal looks like.
          </p>
        </div>

        {/* Compact dataset telemetry metrics (explicitly dataset metadata, not live ops) */}
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {[
            { label: "Flows Loaded", value: totalFlows },
            { label: "Capture Days", value: `${captureDays} Days` },
            { label: "5s Windows", value: totalWindows },
            { label: "State Features", value: `${featureDim} Dim` },
          ].map((m) => (
            <div key={m.label} className="vault-panel-subtle px-3.5 py-2">
              <span className="mono-label block text-[9px] text-[#7F97AE]">{m.label}</span>
              <span className="font-display font-mono-tabular mt-0.5 block text-lg font-medium text-[#DCEAF4]">
                {m.value}
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* CENTRAL SIGNATURE VISUALIZATION: THE FORECAST HORIZON */}
      <ForecastHorizon
        replay={activeReplay}
        activeStep={activeStep}
        effectiveThreshold={effectiveThreshold}
        onSelectStep={setActiveStep}
        onChangeHorizon={setHorizon}
        onInvestigateStep={investigateStep}
      />

      {/* OBSERVE -> FORECAST -> COMPARE -> EXPLAIN */}
      <section aria-label="World Model IDS four-stage pipeline" className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {[
          {
            step: "01",
            name: "OBSERVE",
            accent: "text-[#DCEAF4]",
            desc: "Aggregate raw flows into 35-dim 5-second windows; keep last 12 windows (60s context).",
            route: "world-model" as const,
          },
          {
            step: "02",
            name: "FORECAST",
            accent: "text-[#65DDF5]",
            desc: `Benign-trained LSTM rolls out K=${activeReplay.horizon} future steps (${activeReplay.lookahead_seconds}s horizon).`,
            route: "world-model" as const,
          },
          {
            step: "03",
            name: "COMPARE",
            accent: "text-[#F3BD68]",
            desc: "Measure normalised prediction-vs-reality divergence against pooled benign calibration.",
            route: "replay-console" as const,
          },
          {
            step: "04",
            name: "EXPLAIN",
            accent: "text-[#F17E86]",
            desc: "Surface top-5 plain-language SHAP drivers and approximate MITRE ATT&CK tags.",
            route: "investigation" as const,
          },
        ].map((stage, idx) => (
          <button
            key={stage.name}
            type="button"
            onClick={() => navigate(stage.route)}
            className="vault-panel group cursor-pointer p-4 text-left transition-colors hover:border-[#65DDF5]/60"
          >
            <div className="flex items-center justify-between">
              <span className={`font-display text-sm font-semibold tracking-wider ${stage.accent}`}>
                {stage.step} · {stage.name}
              </span>
              {idx < 3 && <span className="font-mono text-xs text-[#65DDF5]/60">→</span>}
            </div>
            <p className="mt-2 text-xs leading-relaxed text-[#8DA5BB] group-hover:text-[#DCEAF4]">
              {stage.desc}
            </p>
          </button>
        ))}
      </section>

      {/* Bottom Observatory Grid: Replays, Recent Anomalies, Model Status, Dataset Status */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Recent Replay Activity & Dataset Status */}
        <div className="vault-panel p-5">
          <div className="flex items-center justify-between border-b border-[#1B2C3E] pb-2.5">
            <span className="mono-label text-[#65DDF5]">Recent Replay Activity</span>
            <button
              type="button"
              onClick={() => navigate("replay-console")}
              className="mono-label cursor-pointer text-[10px] text-[#7F97AE] hover:text-[#65DDF5]"
            >
              Open Console →
            </button>
          </div>
          <div className="mt-3 space-y-2">
            {data.replays.replays.filter((r) => r.horizon === 5).map((r) => (
              <div
                key={r.replay_id}
                className="flex items-center justify-between border border-[#1B2C3E] bg-[#070D16]/65 px-3 py-2 text-xs"
              >
                <div>
                  <span className="font-mono-tabular font-medium text-[#DCEAF4]">{r.day_id}</span>
                  <span className="ml-2 text-[#7F97AE]">
                    {r.n_frames} win · {r.n_attack_frames} attack
                  </span>
                </div>
                <span className="font-mono-tabular text-[11px] text-[#65DDF5]">
                  K={r.horizon} · thr {r.world_model_threshold.toFixed(2)}
                </span>
              </div>
            ))}
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 border-t border-[#1B2C3E] pt-3 text-xs">
            <div>
              <span className="mono-label block text-[9px] text-[#7F97AE]">Model Status</span>
              <span className="font-mono-tabular mt-1 inline-block text-[#5EDAC0]">
                ● Benign LSTM Ready (h=32)
              </span>
            </div>
            <div>
              <span className="mono-label block text-[9px] text-[#7F97AE]">Cross-Dataset (CTU-13)</span>
              <span className="font-mono-tabular mt-1 inline-block text-[#F3BD68]">
                ◐ Pending Local Captures
              </span>
            </div>
          </div>
        </div>

        {/* Recent Anomaly Events */}
        <div className="vault-panel p-5">
          <div className="flex items-center justify-between border-b border-[#1B2C3E] pb-2.5">
            <span className="mono-label text-[#F17E86]">Recent Divergence Events ({wmAlerts.length} WM Alerts)</span>
            <button
              type="button"
              onClick={() => navigate("alerts")}
              className="mono-label cursor-pointer text-[10px] text-[#7F97AE] hover:text-[#65DDF5]"
            >
              Alert Center →
            </button>
          </div>
          <div className="mt-3 space-y-2">
            {wmAlerts.slice(0, 4).map((ev) => (
              <button
                key={ev.event_id}
                type="button"
                onClick={() => investigateEvent(ev)}
                className="flex w-full cursor-pointer items-center justify-between border border-[#1B2C3E] bg-[#070D16]/65 px-3 py-2 text-left text-xs transition-colors hover:border-[#F17E86]/60"
              >
                <div>
                  <span className="font-mono-tabular font-medium text-[#DCEAF4]">{ev.event_id}</span>
                  <span className="ml-2 text-[#7F97AE]">{ev.timestamp}</span>
                  <span className="ml-2 text-[#F3BD68]">{ev.ground_truth_label}</span>
                </div>
                <span className="font-mono-tabular text-[#F17E86]">
                  p_div {(ev.world_model_p_div * 100).toFixed(0)}% →
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
