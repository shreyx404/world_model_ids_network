import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AnomalyScoreChart,
  FeatureResidualChart,
  LiveHorizonChart,
  NetworkActivityChart,
  PredictedObservedFeatureChart,
} from "@/components/charts/LiveCharts";
import { exportJsonArtifact } from "@/lib/export";
import type {
  StreamAlert,
  StreamCatalog,
  StreamConnectionState,
  StreamFrame,
  StreamLogEntry,
  StreamSessionSnapshot,
  StreamSourceMode,
} from "@/types/live";

const MAX_CLIENT_FRAMES = 120;

const CONNECTION_BADGE: Record<StreamConnectionState, { label: string; cls: string }> = {
  connected: { label: "CONNECTED", cls: "border-[#5EDAC0]/60 bg-[#5EDAC0]/15 text-[#5EDAC0]" },
  connecting: { label: "CONNECTING…", cls: "border-[#65DDF5]/60 bg-[#65DDF5]/15 text-[#65DDF5]" },
  reconnecting: { label: "RECONNECTING…", cls: "border-[#F3BD68]/60 bg-[#F3BD68]/15 text-[#F3BD68]" },
  paused: { label: "PAUSED", cls: "border-[#F3BD68]/60 bg-[#F3BD68]/15 text-[#F3BD68]" },
  stopped: { label: "MONITORING STOPPED", cls: "border-[#7F97AE]/50 bg-[#0C1724] text-[#9BB2C7]" },
  disconnected: { label: "DISCONNECTED", cls: "border-[#F17E86]/60 bg-[#F17E86]/15 text-[#F17E86]" },
  model_unavailable: { label: "MODEL UNAVAILABLE", cls: "border-[#F17E86]/60 bg-[#F17E86]/15 text-[#F17E86]" },
  source_unavailable: { label: "DATA SOURCE UNAVAILABLE", cls: "border-[#F17E86]/60 bg-[#F17E86]/15 text-[#F17E86]" },
};

/**
 * PAGE 01 — LIVE RUNTIME OBSERVATORY
 * Real-time SSE streaming monitor wired to FastAPI LiveStreamEngine & PyTorch LSTMWorldModel checkpoints.
 */
export function LiveMonitor() {
  const [catalog, setCatalog] = useState<StreamCatalog | null>(null);
  const [snapshot, setSnapshot] = useState<StreamSessionSnapshot | null>(null);
  const [frames, setFrames] = useState<StreamFrame[]>([]);
  const [alerts, setAlerts] = useState<StreamAlert[]>([]);
  const [logs, setLogs] = useState<StreamLogEntry[]>([]);

  const [connState, setConnState] = useState<StreamConnectionState>("connecting");
  const [connError, setConnError] = useState<string | null>(null);

  // Interactive Controls State
  const [sourceMode, setSourceMode] = useState<StreamSourceMode>("dataset_replay");
  const [replayDay, setReplayDay] = useState<string>("all");
  const [modelKey, setModelKey] = useState<string>("world_model_benign_k5");
  const [speedMs, setSpeedMs] = useState<number>(350);
  const [sessionThreshold, setSessionThreshold] = useState<number>(0.5);
  const [cooldownWin, setCooldownWin] = useState<number>(3);
  const [selectedFeatureIdx, setSelectedFeatureIdx] = useState<number>(0);
  const [windowRange, setWindowRange] = useState<30 | 60 | 120>(60);
  const [showMovingAvg, setShowMovingAvg] = useState<boolean>(true);
  const [showResidualBand, setShowResidualBand] = useState<boolean>(false);
  const [visibleGraphs, setVisibleGraphs] = useState({
    a: true,
    b: true,
    c: true,
    d: true,
    e: true,
  });

  // Alert & Investigation & Event Console state
  const [selectedFrame, setSelectedFrame] = useState<StreamFrame | null>(null);
  const [selectedAlert, setSelectedAlert] = useState<StreamAlert | null>(null);
  const [alertSevFilter, setAlertSevFilter] = useState<string>("all");
  const [alertStatusFilter, setAlertStatusFilter] = useState<string>("all");
  const [shapLoadingId, setShapLoadingId] = useState<string | null>(null);
  const [logSearch, setLogSearch] = useState<string>("");
  const [logCatFilter, setLogCatFilter] = useState<string>("ALL");
  const [pauseScroll, setPauseScroll] = useState<boolean>(false);

  const eventSourceRef = useRef<EventSource | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const reconnectAttemptRef = useRef<number>(0);
  const pendingControlRef = useRef<boolean>(false);
  const logBoxRef = useRef<HTMLDivElement | null>(null);

  const applySnapshot = useCallback((snap: StreamSessionSnapshot) => {
    setSnapshot(snap);
    setFrames(snap.frames.slice(-MAX_CLIENT_FRAMES));
    setAlerts(snap.alerts);
    setLogs(snap.event_log);
    setSessionThreshold(snap.threshold);
    if (snap.status === "model_unavailable") setConnState("model_unavailable");
    else if (snap.status === "source_unavailable") setConnState("source_unavailable");
    else if (snap.status === "paused") setConnState("paused");
    else if (snap.status === "stopped") setConnState("stopped");
    else if (snap.status === "running") setConnState("connected");
  }, []);

  const connectSse = useCallback(
    (sessionId: string) => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
        eventSourceRef.current = null;
      }
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }

      const es = new EventSource(`/api/v1/stream/sessions/${sessionId}/events`);
      eventSourceRef.current = es;

      es.addEventListener("session_state", (ev) => {
        reconnectAttemptRef.current = 0;
        const parsed = JSON.parse((ev as MessageEvent).data) as StreamSessionSnapshot;
        applySnapshot(parsed);
      });

      es.addEventListener("analysis_event", (ev) => {
        reconnectAttemptRef.current = 0;
        const bundle = JSON.parse((ev as MessageEvent).data) as {
          status: StreamSessionSnapshot["status"];
          frame: StreamFrame;
          alert: StreamAlert | null;
          recent_logs: StreamLogEntry[];
        };
        setConnState(bundle.status === "running" ? "connected" : bundle.status);
        setFrames((prev) => [...prev.slice(-(MAX_CLIENT_FRAMES - 1)), bundle.frame]);
        if (bundle.alert) {
          setAlerts((prev) => [bundle.alert!, ...prev].slice(0, 120));
        }
        setLogs((prev) => {
          const existingIds = new Set(prev.map((l) => l.id));
          const added = bundle.recent_logs.filter((l) => !existingIds.has(l.id));
          return [...prev, ...added].slice(-200);
        });
      });

      es.onerror = () => {
        es.close();
        if (reconnectAttemptRef.current >= 4) {
          setConnState("disconnected");
          setConnError("SSE stream lost connection after reconnect retries. Verify scripts/run_api.py is running.");
          return;
        }
        reconnectAttemptRef.current += 1;
        setConnState("reconnecting");
        const delay = Math.min(6000, 1200 * reconnectAttemptRef.current);
        reconnectTimerRef.current = window.setTimeout(() => connectSse(sessionId), delay);
      };
    },
    [applySnapshot],
  );

  // Initialize catalog & stream session cleanly on mount
  useEffect(() => {
    let active = true;
    const init = async () => {
      setConnState("connecting");
      setConnError(null);
      try {
        const catRes = await fetch("/api/v1/stream/catalog");
        if (!catRes.ok) throw new Error(`HTTP ${catRes.status}`);
        const cat = (await catRes.json()) as StreamCatalog;
        if (!active) return;
        setCatalog(cat);

        const sessRes = await fetch("/api/v1/stream/sessions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            source_mode: "dataset_replay",
            model_key: "world_model_benign_k5",
            replay_day: "all",
            speed_ms: 350,
            cooldown_windows: 3,
          }),
        });
        if (!sessRes.ok) throw new Error(`Session init failed (HTTP ${sessRes.status})`);
        const snap = (await sessRes.json()) as StreamSessionSnapshot;
        if (!active) return;
        applySnapshot(snap);
        connectSse(snap.session_id);
      } catch (e: unknown) {
        if (!active) return;
        setConnState("disconnected");
        setConnError(
          e instanceof Error
            ? `Streaming backend unreachable (${e.message}). Start FastAPI server (scripts/run_api.py).`
            : "Streaming backend unreachable.",
        );
      }
    };
    void init();

    return () => {
      active = false;
      if (eventSourceRef.current) eventSourceRef.current.close();
      if (reconnectTimerRef.current !== null) window.clearTimeout(reconnectTimerRef.current);
    };
  }, [applySnapshot, connectSse]);

  useEffect(() => {
    if (!pauseScroll && logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [logs, pauseScroll]);

  const sendControl = async (
    action: "start" | "pause" | "resume" | "stop" | "reset" | "step" | "seek" | "update_config",
    extra?: Record<string, unknown>,
  ) => {
    if (!snapshot || pendingControlRef.current) return;
    pendingControlRef.current = true;
    try {
      const res = await fetch(`/api/v1/stream/sessions/${snapshot.session_id}/control`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, ...extra }),
      });
      if (!res.ok) {
        const err = (await res.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(err?.detail || `HTTP ${res.status}`);
      }
      const next = (await res.json()) as StreamSessionSnapshot;
      applySnapshot(next);
      setConnError(null);
    } catch (e: unknown) {
      setConnError(e instanceof Error ? e.message : "Control action failed.");
    } finally {
      pendingControlRef.current = false;
    }
  };

  const handleAlertStatus = async (alertId: string, status: StreamAlert["status"]) => {
    if (!snapshot) return;
    const res = await fetch(`/api/v1/stream/sessions/${snapshot.session_id}/alerts/${alertId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }),
    });
    if (res.ok) {
      const updated = (await res.json()) as StreamAlert;
      setAlerts((prev) => prev.map((a) => (a.alert_id === alertId ? updated : a)));
      if (selectedAlert?.alert_id === alertId) setSelectedAlert(updated);
    }
  };

  const handleExplainAlert = async (alertObj: StreamAlert) => {
    if (!snapshot) return;
    setSelectedAlert(alertObj);
    if (alertObj.shap_explanation) return;
    setShapLoadingId(alertObj.alert_id);
    try {
      const res = await fetch(`/api/v1/stream/sessions/${snapshot.session_id}/alerts/${alertObj.alert_id}/explain`);
      if (res.ok) {
        const shap = (await res.json()) as StreamAlert["shap_explanation"];
        setAlerts((prev) =>
          prev.map((a) => (a.alert_id === alertObj.alert_id ? { ...a, shap_explanation: shap } : a)),
        );
        setSelectedAlert({ ...alertObj, shap_explanation: shap });
      }
    } finally {
      setShapLoadingId(null);
    }
  };

  const handleManualExternalIngest = async () => {
    if (!snapshot || !catalog) return;
    const featNames = catalog.features;
    const winPayload: Record<string, number | string> = {
      timestamp: new Date().toISOString(),
    };
    for (const f of featNames) {
      winPayload[f] = f === "flow_count" ? 185 : f === "syn_flag_cnt_sum" ? 18 : f === "proto_tcp" ? 1 : 0;
    }
    const res = await fetch(`/api/v1/stream/sessions/${snapshot.session_id}/ingest`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ window: winPayload }),
    });
    if (res.ok) {
      const snapRes = await fetch(`/api/v1/stream/sessions/${snapshot.session_id}/snapshot`);
      if (snapRes.ok) applySnapshot((await snapRes.json()) as StreamSessionSnapshot);
    }
  };

  const visibleFrames = useMemo(() => frames.slice(-windowRange), [frames, windowRange]);
  const featureList = catalog?.features ?? ["flow_count"];
  const activeFeatureName = featureList[selectedFeatureIdx] ?? "flow_count";
  const latestFrame = visibleFrames[visibleFrames.length - 1] ?? null;

  const filteredAlerts = useMemo(
    () =>
      alerts.filter(
        (a) =>
          (alertSevFilter === "all" || a.severity === alertSevFilter) &&
          (alertStatusFilter === "all" || a.status === alertStatusFilter),
      ),
    [alerts, alertSevFilter, alertStatusFilter],
  );

  const filteredLogs = useMemo(() => {
    const q = logSearch.trim().toLowerCase();
    return logs.filter(
      (l) =>
        (logCatFilter === "ALL" || l.category === logCatFilter) &&
        (!q || l.message.toLowerCase().includes(q) || l.category.toLowerCase().includes(q)),
    );
  }, [logs, logCatFilter, logSearch]);

  const badge = CONNECTION_BADGE[connState];
  const inspectedFrame = selectedFrame ?? latestFrame;

  return (
    <div className="space-y-5">
      {/* Header & Honest Connection / Data Source Indicators */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="mono-label text-[#65DDF5]">Page 01 · Real-Time Stream Observatory</span>
            <span className={`font-mono-tabular border px-2 py-0.5 text-[10px] tracking-[0.14em] uppercase ${badge.cls}`}>
              ● {badge.label}
            </span>
            <span
              className={`font-mono-tabular border px-2 py-0.5 text-[10px] tracking-[0.12em] uppercase ${
                sourceMode === "demo_synthetic"
                  ? "border-[#F3BD68]/60 bg-[#F3BD68]/15 text-[#F3BD68]"
                  : sourceMode === "external_ingest"
                    ? "border-[#5EDAC0]/60 bg-[#5EDAC0]/15 text-[#5EDAC0]"
                    : "border-[#65DDF5]/50 bg-[#65DDF5]/10 text-[#65DDF5]"
              }`}
            >
              {sourceMode === "demo_synthetic"
                ? "DEMONSTRATION STREAM · SYNTHETIC TRAFFIC"
                : sourceMode === "external_ingest"
                  ? "EXTERNAL TELEMETRY INGEST API"
                  : "CIC-IDS-2018 DATASET REPLAY"}
            </span>
          </div>
          <h1 className="font-display mt-1 text-3xl font-semibold tracking-tight text-[#DCEAF4]">
            LIVE NETWORK MONITORING &amp; FORECASTING
          </h1>
          <p className="mt-1 text-sm text-[#7F97AE]">
            Causal SSE pipeline executing saved PyTorch LSTM rollouts window-by-window with live residuals and deduplicated alerting.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {snapshot?.status !== "running" ? (
            <button
              type="button"
              onClick={() => void sendControl(snapshot?.status === "paused" ? "resume" : "start")}
              className="mono-label cursor-pointer border border-[#5EDAC0] bg-[#5EDAC0]/15 px-3 py-2 text-xs font-semibold text-[#5EDAC0] hover:bg-[#5EDAC0]/25"
            >
              {snapshot?.status === "paused" ? "▶ Resume Monitoring" : "▶ Start Monitoring"}
            </button>
          ) : (
            <button
              type="button"
              onClick={() => void sendControl("pause")}
              className="mono-label cursor-pointer border border-[#F3BD68] bg-[#F3BD68]/15 px-3 py-2 text-xs font-semibold text-[#F3BD68]"
            >
              ⏸ Pause Monitoring
            </button>
          )}
          <button
            type="button"
            onClick={() => void sendControl("step")}
            className="mono-label cursor-pointer border border-[#65DDF5]/60 bg-[#65DDF5]/10 px-3 py-2 text-xs text-[#65DDF5] hover:bg-[#65DDF5]/20"
          >
            Step +1 Window
          </button>
          <button
            type="button"
            onClick={() => void sendControl("stop")}
            className="mono-label cursor-pointer border border-[#F17E86]/60 px-3 py-2 text-xs text-[#F17E86] hover:bg-[#F17E86]/15"
          >
            ■ Stop
          </button>
          <button
            type="button"
            onClick={() => void sendControl("reset")}
            className="mono-label cursor-pointer border border-[#1B2C3E] px-3 py-2 text-xs text-[#9BB2C7] hover:border-[#65DDF5]"
          >
            Reset Session
          </button>
        </div>
      </div>

      {connError && (
        <div role="alert" className="vault-panel border-[#F17E86] p-3 text-xs text-[#F17E86]">
          {connError}
        </div>
      )}

      {/* Interactive Controls Deck */}
      <div className="vault-panel grid grid-cols-1 gap-3 p-4 sm:grid-cols-2 lg:grid-cols-5">
        <label className="text-xs">
          <span className="mono-label block text-[10px] text-[#7F97AE]">Data Source Mode</span>
          <select
            aria-label="Stream data source mode"
            value={sourceMode}
            onChange={(e) => {
              const mode = e.target.value as StreamSourceMode;
              setSourceMode(mode);
              void sendControl("update_config", { source_mode: mode });
            }}
            className="mt-1 w-full border border-[#1B2C3E] bg-[#070D16] px-2 py-1.5 font-mono text-xs text-[#DCEAF4]"
          >
            {(catalog?.sources ?? []).map((s) => (
              <option key={s.key} value={s.key} disabled={!s.available}>
                {s.label}
              </option>
            ))}
          </select>
        </label>

        <label className="text-xs">
          <span className="mono-label block text-[10px] text-[#7F97AE]">Model Checkpoint &amp; Horizon</span>
          <select
            aria-label="Stream model checkpoint"
            value={modelKey}
            onChange={(e) => {
              const mk = e.target.value;
              setModelKey(mk);
              void sendControl("update_config", { model_key: mk });
            }}
            className="mt-1 w-full border border-[#1B2C3E] bg-[#070D16] px-2 py-1.5 font-mono text-xs text-[#DCEAF4]"
          >
            {(catalog?.models ?? []).map((m) => (
              <option key={m.key} value={m.key} disabled={!m.available}>
                {m.label}
              </option>
            ))}
          </select>
        </label>

        <label className="text-xs">
          <span className="mono-label block text-[10px] text-[#7F97AE]">Inspected Feature (Graphs B &amp; E)</span>
          <select
            aria-label="Inspect stream state feature"
            value={selectedFeatureIdx}
            onChange={(e) => setSelectedFeatureIdx(Number(e.target.value))}
            className="mt-1 w-full border border-[#1B2C3E] bg-[#070D16] px-2 py-1.5 font-mono text-xs text-[#DCEAF4]"
          >
            {featureList.map((fname, idx) => (
              <option key={fname} value={idx}>
                [{idx}] {fname}
              </option>
            ))}
          </select>
        </label>

        <label className="text-xs">
          <span className="mono-label block text-[10px] text-[#7F97AE]">Replay Speed / Capture Day</span>
          <div className="mt-1 flex gap-1.5">
            <select
              aria-label="Stream speed"
              value={speedMs}
              onChange={(e) => {
                const sp = Number(e.target.value);
                setSpeedMs(sp);
                void sendControl("update_config", { speed_ms: sp });
              }}
              className="w-1/2 border border-[#1B2C3E] bg-[#070D16] px-2 py-1.5 font-mono text-xs text-[#DCEAF4]"
            >
              <option value={800}>0.5x</option>
              <option value={400}>1x</option>
              <option value={200}>2.5x</option>
              <option value={120}>5x</option>
            </select>
            <select
              aria-label="Stream replay day"
              value={replayDay}
              onChange={(e) => {
                const d = e.target.value;
                setReplayDay(d);
                void sendControl("update_config", { replay_day: d });
              }}
              className="w-1/2 border border-[#1B2C3E] bg-[#070D16] px-2 py-1.5 font-mono text-xs text-[#DCEAF4]"
            >
              <option value="all">All Days</option>
              <option value="Wednesday-14-02-2018">Wed 14-02</option>
              <option value="Thursday-01-03-2018">Thu 01-03</option>
              <option value="Friday-02-03-2018">Fri 02-03</option>
            </select>
          </div>
        </label>

        <div className="text-xs">
          <div className="flex justify-between">
            <span className="mono-label text-[10px] text-[#F3BD68]">Session Threshold τ (temp)</span>
            <span className="font-mono-tabular text-[#65DDF5]">{sessionThreshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            aria-label="Temporary session alert threshold"
            min={0.15}
            max={0.95}
            step={0.05}
            value={sessionThreshold}
            onChange={(e) => {
              const t = Number(e.target.value);
              setSessionThreshold(t);
              void sendControl("update_config", { threshold: t });
            }}
            className="mt-2 w-full accent-[#65DDF5]"
          />
          <p className="text-[9px] text-[#7F97AE]">Temporary session setting (non-persistent)</p>
        </div>
      </div>

      {/* Sub-Controls: Seek + Time Range + Visibility Toggles + Cooldown */}
      <div className="vault-panel flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <span className="mono-label text-[10px] text-[#7F97AE]">Range:</span>
          {([30, 60, 120] as const).map((r) => (
            <button
              key={r}
              type="button"
              onClick={() => setWindowRange(r)}
              className={`font-mono-tabular cursor-pointer border px-2 py-0.5 text-[10px] ${
                windowRange === r ? "border-[#65DDF5] bg-[#65DDF5]/15 text-[#65DDF5]" : "border-[#1B2C3E] text-[#7F97AE]"
              }`}
            >
              {r}w ({r * 5}s)
            </button>
          ))}
          <label className="flex cursor-pointer items-center gap-1 text-[11px] text-[#9BB2C7]">
            <input type="checkbox" checked={showMovingAvg} onChange={(e) => setShowMovingAvg(e.target.checked)} />
            MA-5
          </label>
          <label className="flex cursor-pointer items-center gap-1 text-[11px] text-[#9BB2C7]">
            <input type="checkbox" checked={showResidualBand} onChange={(e) => setShowResidualBand(e.target.checked)} />
            Residual Scale Band (±1.96σ)
          </label>
          {(["a", "b", "c", "d", "e"] as const).map((g) => (
            <label key={g} className="flex cursor-pointer items-center gap-1 text-[11px] uppercase text-[#9BB2C7]">
              <input
                type="checkbox"
                checked={visibleGraphs[g]}
                onChange={(e) => setVisibleGraphs((prev) => ({ ...prev, [g]: e.target.checked }))}
              />
              {g}
            </label>
          ))}
        </div>

        <div className="flex items-center gap-3">
          {snapshot?.total_source_windows && sourceMode !== "external_ingest" && (
            <label className="flex items-center gap-2 font-mono-tabular text-[11px] text-[#7F97AE]">
              Seek {snapshot.source_cursor}/{snapshot.total_source_windows}
              <input
                type="range"
                aria-label="Seek stream cursor"
                min={0}
                max={Math.max(0, snapshot.total_source_windows - 1)}
                value={snapshot.source_cursor}
                onChange={(e) => void sendControl("seek", { seek_index: Number(e.target.value) })}
                className="w-28 accent-[#65DDF5]"
              />
            </label>
          )}
          <label className="flex items-center gap-1 font-mono-tabular text-[11px] text-[#7F97AE]">
            Cooldown
            <select
              aria-label="Alert deduplication cooldown"
              value={cooldownWin}
              onChange={(e) => {
                const c = Number(e.target.value);
                setCooldownWin(c);
                void sendControl("update_config", { cooldown_windows: c });
              }}
              className="border border-[#1B2C3E] bg-[#070D16] px-1.5 py-0.5 text-[11px] text-[#DCEAF4]"
            >
              <option value={0}>0w</option>
              <option value={3}>3w</option>
              <option value={5}>5w</option>
            </select>
          </label>
          {sourceMode === "external_ingest" && (
            <button
              type="button"
              onClick={() => void handleManualExternalIngest()}
              className="mono-label cursor-pointer border border-[#5EDAC0]/60 bg-[#5EDAC0]/15 px-2.5 py-1 text-[10px] text-[#5EDAC0]"
            >
              Post Operator Test Window
            </button>
          )}
        </div>
      </div>

      {/* 5 Live Analytical Graphs Grid */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {visibleGraphs.a && (
          <NetworkActivityChart frames={visibleFrames} showMovingAvg={showMovingAvg} onSelectFrame={setSelectedFrame} />
        )}
        {visibleGraphs.b && (
          <PredictedObservedFeatureChart
            frames={visibleFrames}
            featureIndex={selectedFeatureIdx}
            featureName={activeFeatureName}
            showResidualBand={showResidualBand}
          />
        )}
        {visibleGraphs.c && (
          <AnomalyScoreChart frames={visibleFrames} threshold={sessionThreshold} onSelectFrame={setSelectedFrame} />
        )}
        {visibleGraphs.d && <LiveHorizonChart frames={visibleFrames} horizon={snapshot?.horizon ?? 5} />}
      </div>
      {visibleGraphs.e && (
        <FeatureResidualChart frames={visibleFrames} featureIndex={selectedFeatureIdx} featureName={activeFeatureName} />
      )}

      {/* Bottom Split: Real-Time Deduplicated Alert Stream + Live Attribution Inspector + Event Log */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[1.25fr_1fr]">
        {/* Deduplicated Alert Stream */}
        <section aria-label="Live alert stream" className="vault-panel p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-3">
            <span className="mono-label text-[#F17E86]">
              Live Deduplicated Alert Stream ({filteredAlerts.length})
            </span>
            <div className="flex flex-wrap gap-1.5">
              <select
                aria-label="Filter stream alerts severity"
                value={alertSevFilter}
                onChange={(e) => setAlertSevFilter(e.target.value)}
                className="border border-[#1B2C3E] bg-[#070D16] px-2 py-1 font-mono text-[10px] text-[#DCEAF4]"
              >
                <option value="all">All Severities</option>
                <option value="Statistical Anomaly">Statistical Anomaly</option>
                <option value="Suspected Malicious Activity">Suspected Malicious</option>
              </select>
              <select
                aria-label="Filter stream alerts status"
                value={alertStatusFilter}
                onChange={(e) => setAlertStatusFilter(e.target.value)}
                className="border border-[#1B2C3E] bg-[#070D16] px-2 py-1 font-mono text-[10px] text-[#DCEAF4]"
              >
                <option value="all">All Status</option>
                <option value="open">Open</option>
                <option value="acknowledged">Acknowledged</option>
                <option value="resolved">Resolved</option>
                <option value="confirmed_attack">Confirmed Attack</option>
              </select>
              {alerts.length > 0 && (
                <button
                  type="button"
                  onClick={() => exportJsonArtifact("live_stream_alerts.json", filteredAlerts)}
                  className="mono-label cursor-pointer border border-[#1B2C3E] px-2 py-1 text-[10px] text-[#65DDF5]"
                >
                  Export
                </button>
              )}
            </div>
          </div>

          {filteredAlerts.length === 0 ? (
            <p className="mt-4 text-xs text-[#7F97AE]">
              No threshold crossings yet in current session. Start monitoring or step forward through windows.
            </p>
          ) : (
            <div className="mt-3 max-h-72 space-y-2 overflow-y-auto pr-1">
              {filteredAlerts.map((a) => (
                <div
                  key={a.alert_id}
                  className={`border p-3 text-xs ${
                    selectedAlert?.alert_id === a.alert_id
                      ? "border-[#65DDF5] bg-[#65DDF5]/10"
                      : "border-[#1B2C3E] bg-[#070D16]/65"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono-tabular font-semibold text-[#DCEAF4]">
                      {a.alert_id} · {a.timestamp}
                    </span>
                    <span
                      className={`font-mono-tabular border px-1.5 py-0.5 text-[10px] ${
                        a.severity === "Suspected Malicious Activity"
                          ? "border-[#F17E86]/60 text-[#F17E86]"
                          : "border-[#F3BD68]/60 text-[#F3BD68]"
                      }`}
                    >
                      {a.severity}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-[#9BB2C7]">{a.explanation}</p>
                  <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono-tabular text-[10px] text-[#7F97AE]">
                      Status: <strong className="text-[#5EDAC0]">{a.status}</strong>
                      {a.ground_truth_label ? ` · GT tag: ${a.ground_truth_label}` : ""}
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      <button
                        type="button"
                        onClick={() => void handleExplainAlert(a)}
                        className="mono-label cursor-pointer border border-[#65DDF5]/60 px-2 py-0.5 text-[10px] text-[#65DDF5]"
                      >
                        {shapLoadingId === a.alert_id ? "SHAP…" : "Explain"}
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleAlertStatus(a.alert_id, "acknowledged")}
                        className="mono-label cursor-pointer border border-[#1B2C3E] px-2 py-0.5 text-[10px] text-[#DCEAF4]"
                      >
                        Ack
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleAlertStatus(a.alert_id, "resolved")}
                        className="mono-label cursor-pointer border border-[#1B2C3E] px-2 py-0.5 text-[10px] text-[#5EDAC0]"
                      >
                        Resolve
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Selected Alert / Frame Attribution Panel */}
          {(selectedAlert || inspectedFrame) && (
            <div className="mt-4 border-t border-[#1B2C3E] pt-3">
              <span className="mono-label text-[#65DDF5]">
                Live Attribution ({selectedAlert ? selectedAlert.alert_id : `Window w${inspectedFrame?.step}`})
              </span>
              <p className="mt-1 text-[11px] text-[#7F97AE]">
                {selectedAlert?.shap_explanation
                  ? `${selectedAlert.shap_explanation.backend} (${selectedAlert.shap_explanation.attribution_disclaimer ?? "model attribution"})`
                  : "Top residual drivers comparing observed vs predicted 35-dim vector (model attribution, not causal proof):"}
              </p>
              <ul className="mt-2 space-y-1 text-xs font-mono-tabular">
                {(selectedAlert?.shap_explanation?.top_features ?? selectedAlert?.top_residuals ?? inspectedFrame?.top_residuals ?? []).map(
                  (item, idx) => (
                    <li key={`${item.feature}-${idx}`} className="flex justify-between border-b border-[#1B2C3E]/40 py-1">
                      <span className="text-[#DCEAF4]">
                        {item.feature} <span className="text-[10px] text-[#7F97AE]">[{item.feature_group}]</span>
                      </span>
                      <span className="text-[#F3BD68]">
                        {"shap_value" in item && item.shap_value !== undefined
                          ? `SHAP ${item.shap_value >= 0 ? "+" : ""}${item.shap_value.toFixed(4)} (${item.share_pct?.toFixed(1)}%)`
                          : `obs=${item.observed_raw} vs pred=${item.predicted_raw} (Δz=${item.residual_z?.toFixed(2)})`}
                      </span>
                    </li>
                  ),
                )}
              </ul>
            </div>
          )}
        </section>

        {/* Continuously Updating Event Console */}
        <section aria-label="Live event log" className="vault-panel p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-3">
            <span className="mono-label text-[#65DDF5]">Live Event Console ({filteredLogs.length})</span>
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={() => setPauseScroll((v) => !v)}
                className="mono-label cursor-pointer border border-[#1B2C3E] px-2 py-1 text-[10px] text-[#9BB2C7]"
              >
                {pauseScroll ? "Resume Scroll" : "Pause Scroll"}
              </button>
              <button
                type="button"
                onClick={() => exportJsonArtifact("live_event_console.json", filteredLogs)}
                className="mono-label cursor-pointer border border-[#1B2C3E] px-2 py-1 text-[10px] text-[#5EDAC0]"
              >
                Export
              </button>
            </div>
          </div>

          <div className="mt-2.5 flex gap-2">
            <input
              type="search"
              value={logSearch}
              onChange={(e) => setLogSearch(e.target.value)}
              placeholder="Filter console messages…"
              aria-label="Filter event console"
              className="flex-1 border border-[#1B2C3E] bg-[#070D16] px-2.5 py-1.5 font-mono text-xs text-[#DCEAF4]"
            />
            <select
              aria-label="Filter event log category"
              value={logCatFilter}
              onChange={(e) => setLogCatFilter(e.target.value)}
              className="border border-[#1B2C3E] bg-[#070D16] px-2 py-1.5 font-mono text-xs text-[#DCEAF4]"
            >
              <option value="ALL">All Events</option>
              <option value="SYSTEM">SYSTEM</option>
              <option value="MODEL_PREDICTION">PREDICTION</option>
              <option value="ANOMALY">ANOMALY</option>
              <option value="GROUND_TRUTH">GROUND_TRUTH</option>
            </select>
          </div>

          <div
            ref={logBoxRef}
            className="mt-3 h-80 space-y-1.5 overflow-y-auto border border-[#1B2C3E] bg-[#070D16]/75 p-2.5 font-mono-tabular text-[11px]"
          >
            {filteredLogs.map((l) => (
              <div
                key={l.id}
                onClick={() => {
                  if (l.step !== null) {
                    const hit = frames.find((f) => f.step === l.step);
                    if (hit) setSelectedFrame(hit);
                  }
                }}
                className="cursor-pointer border-b border-[#1B2C3E]/40 pb-1 hover:bg-[#65DDF5]/10"
              >
                <span className="text-[#7F97AE]">{l.timestamp.slice(-8)} </span>
                <span
                  className={
                    l.category === "ANOMALY"
                      ? "text-[#F17E86]"
                      : l.category === "GROUND_TRUTH"
                        ? "text-[#F3BD68]"
                        : l.category === "SYSTEM"
                          ? "text-[#5EDAC0]"
                          : "text-[#65DDF5]"
                  }
                >
                  [{l.category}]
                </span>{" "}
                <span className="text-[#DCEAF4]">{l.message}</span>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
