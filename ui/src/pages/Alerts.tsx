import { useMemo, useState } from "react";
import { useObservatory } from "@/context/ObservatoryContext";
import type { AlertSeverity, InvestigationState } from "@/types/data";

/**
 * PAGE 07 — ALERTS
 * SECURITY ALERTS: Analyst queue generated strictly from stored replay events
 * (never fabricating IP addresses or live alerts).
 */
export function Alerts() {
  const { data, alerts, alertStatuses, setAlertStatus, investigateEvent } = useObservatory();

  const [severityFilter, setSeverityFilter] = useState<"all" | AlertSeverity>("all");
  const [replayFilter, setReplayFilter] = useState<string>("all");
  const [statusFilter, setStatusFilter] = useState<"all" | InvestigationState>("all");
  const [timeQuery, setTimeQuery] = useState<string>("");

  const filtered = useMemo(() => {
    const q = timeQuery.trim().toLowerCase();
    return alerts.filter((ev) => {
      const state = alertStatuses[ev.event_id] ?? "Open";
      if (severityFilter !== "all" && ev.severity !== severityFilter) return false;
      if (replayFilter !== "all" && ev.replay_id !== replayFilter) return false;
      if (statusFilter !== "all" && state !== statusFilter) return false;
      if (q && !ev.timestamp.toLowerCase().includes(q) && !ev.event_id.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [alerts, alertStatuses, severityFilter, replayFilter, statusFilter, timeQuery]);

  if (!data) return null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="mono-label text-[#F17E86]">Page 07 · Triage Queue</p>
          <h1 className="font-display mt-1 text-3xl font-semibold tracking-tight text-[#DCEAF4]">
            SECURITY ALERTS
          </h1>
          <p className="mt-1 text-sm text-[#7F97AE]">
            Windowed detection events extracted from offline CIC-IDS-2018 replays. Click any row to open its full Investigation.
          </p>
        </div>

        <span className="font-mono-tabular border border-[#1B2C3E] bg-[#0C1724] px-3 py-1.5 text-xs text-[#DCEAF4]">
          Showing {filtered.length} / {alerts.length} events
        </span>
      </div>

      {/* Filters */}
      <div className="vault-panel grid grid-cols-1 gap-3 p-4 sm:grid-cols-2 lg:grid-cols-4">
        <label className="mono-label text-[10px] text-[#7F97AE]">
          Severity
          <select
            aria-label="Filter alerts by severity"
            value={severityFilter}
            onChange={(e) => setSeverityFilter(e.target.value as "all" | AlertSeverity)}
            className="mt-1 block w-full border border-[#1B2C3E] bg-[#070D16] px-2.5 py-2 font-mono text-xs text-[#DCEAF4]"
          >
            <option value="all">All Severities</option>
            <option value="critical">Critical (WM High Divergence)</option>
            <option value="warning">Warning (WM Alert)</option>
            <option value="info">Info (Baseline Only)</option>
          </select>
        </label>

        <label className="mono-label text-[10px] text-[#7F97AE]">
          Replay Segment
          <select
            aria-label="Filter alerts by replay"
            value={replayFilter}
            onChange={(e) => setReplayFilter(e.target.value)}
            className="mt-1 block w-full border border-[#1B2C3E] bg-[#070D16] px-2.5 py-2 font-mono text-xs text-[#DCEAF4]"
          >
            <option value="all">All Stored Replays</option>
            {data.replays.replays.map((r) => (
              <option key={r.replay_id} value={r.replay_id}>
                {r.replay_id}
              </option>
            ))}
          </select>
        </label>

        <label className="mono-label text-[10px] text-[#7F97AE]">
          Investigation State
          <select
            aria-label="Filter alerts by investigation state"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as "all" | InvestigationState)}
            className="mt-1 block w-full border border-[#1B2C3E] bg-[#070D16] px-2.5 py-2 font-mono text-xs text-[#DCEAF4]"
          >
            <option value="all">All States</option>
            <option value="Open">Open</option>
            <option value="Investigating">Investigating</option>
            <option value="Reviewed">Reviewed</option>
          </select>
        </label>

        <label className="mono-label text-[10px] text-[#7F97AE]">
          Time Window / Event ID
          <input
            type="search"
            value={timeQuery}
            onChange={(e) => setTimeQuery(e.target.value)}
            placeholder="e.g. 14:00 or THU-K5"
            className="mt-1 block w-full border border-[#1B2C3E] bg-[#070D16] px-2.5 py-2 font-mono text-xs text-[#DCEAF4] placeholder-[#526B82]"
          />
        </label>
      </div>

      {/* Honest Metadata Note */}
      <p className="border-l-2 border-[#65DDF5]/60 pl-3 text-xs text-[#8DA5BB]">
        Note: Public CSE-CIC-IDS2018 flow CSV summaries anonymise/omit host IP columns in the window vectors, so events below report capture day, replay segment, window timestamp, and aggregate flow rates without fabricated IPs.
      </p>

      {/* Alert Table */}
      <div className="vault-panel overflow-x-auto p-4">
        <table className="w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-[#1B2C3E] text-[#7F97AE]">
              <th className="mono-label py-2.5 pr-3">Severity</th>
              <th className="mono-label py-2.5 px-3">Event ID</th>
              <th className="mono-label py-2.5 px-3">Timestamp</th>
              <th className="mono-label py-2.5 px-3">Replay / Metadata</th>
              <th className="mono-label py-2.5 px-3 text-right">Anomaly Score</th>
              <th className="mono-label py-2.5 px-3">Status</th>
              <th className="mono-label py-2.5 pl-3 text-right">Action</th>
            </tr>
          </thead>
          <tbody>
            {filtered.slice(0, 60).map((ev) => {
              const state = alertStatuses[ev.event_id] ?? "Open";
              return (
                <tr key={ev.event_id} className="border-b border-[#1B2C3E]/50 hover:bg-[#070D16]/65">
                  <td className="py-2.5 pr-3">
                    <span
                      className={`font-mono-tabular inline-block border px-2 py-0.5 text-[10px] uppercase ${
                        ev.severity === "critical"
                          ? "border-[#F17E86]/60 bg-[#F17E86]/15 text-[#F17E86]"
                          : ev.severity === "warning"
                            ? "border-[#F3BD68]/60 bg-[#F3BD68]/15 text-[#F3BD68]"
                            : "border-[#65DDF5]/50 bg-[#65DDF5]/10 text-[#65DDF5]"
                      }`}
                    >
                      {ev.severity}
                    </span>
                  </td>
                  <td className="font-mono-tabular py-2.5 px-3 font-medium text-[#DCEAF4]">
                    {ev.event_id}
                  </td>
                  <td className="font-mono-tabular py-2.5 px-3 text-[#9BB2C7]">{ev.timestamp}</td>
                  <td className="py-2.5 px-3 text-[#9BB2C7]">
                    <span className="font-mono-tabular text-[#DCEAF4]">{ev.day_id}</span> ·{" "}
                    <span>{ev.ground_truth_label}</span> ·{" "}
                    <span className="font-mono-tabular text-[#7F97AE]">
                      {ev.observed_flow_count.toFixed(0)} flows/5s
                    </span>
                  </td>
                  <td className="font-mono-tabular py-2.5 px-3 text-right">
                    <span className={ev.world_model_alert === 1 ? "text-[#F17E86]" : "text-[#7F97AE]"}>
                      {(ev.world_model_p_div * 100).toFixed(1)}% (z {ev.world_model_z_div >= 0 ? "+" : ""}{ev.world_model_z_div.toFixed(1)})
                    </span>
                  </td>
                  <td className="py-2.5 px-3">
                    <select
                      aria-label={`Investigation state for ${ev.event_id}`}
                      value={state}
                      onChange={(e) => setAlertStatus(ev.event_id, e.target.value as InvestigationState)}
                      className="border border-[#1B2C3E] bg-[#070D16] px-2 py-1 font-mono text-[11px] text-[#DCEAF4]"
                    >
                      <option value="Open">Open</option>
                      <option value="Investigating">Investigating</option>
                      <option value="Reviewed">Reviewed</option>
                    </select>
                  </td>
                  <td className="py-2.5 pl-3 text-right">
                    <button
                      type="button"
                      onClick={() => investigateEvent(ev)}
                      className="mono-label cursor-pointer border border-[#65DDF5]/50 bg-[#65DDF5]/10 px-2.5 py-1 text-[10px] text-[#65DDF5] hover:bg-[#65DDF5]/20"
                    >
                      Investigate →
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
