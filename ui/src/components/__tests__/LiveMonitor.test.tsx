// @vitest-environment jsdom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ThemeProvider } from "../../context/ThemeContext";
import { LiveMonitor } from "../../pages/LiveMonitor";
import type { StreamAlert, StreamFrame, StreamSessionSnapshot } from "../../types/live";

const FEATURES = Array.from({ length: 35 }, (_, i) =>
  i === 0 ? "flow_count" : i === 9 ? "byte_rate_mean" : i === 11 ? "pkt_rate_mean" : `feature_${i}`,
);

function makeFrame(step: number, score: number, alertTriggered: boolean): StreamFrame {
  const vec = FEATURES.map((_, idx) => (idx === 0 ? 12 + step : 0.4));
  const pred = FEATURES.map((_, idx) => (idx === 0 ? 10 : 0.2));
  return {
    step,
    timestamp: `2018-03-01T10:0${step}:00+00:00`,
    subsegment_id: "Thursday-01-03-2018_seg3_mixed",
    context_ready: true,
    context_progress: "12/12",
    source_mode: "dataset_replay",
    model_key: "world_model_benign_k5",
    horizon: 5,
    observed_flow_count: 14 + step * 5,
    forecast_flow_count: 11,
    packet_rate: 120 + step * 30,
    byte_rate: 8192 + step * 2048,
    fwd_packets: 10,
    bwd_packets: 4,
    raw_divergence: score * 1.4,
    world_model_z_div: score * 4.0,
    world_model_p_div: score,
    benign_tail_pvalue: 1 - score,
    supervised_head_p_infil: score * 0.85,
    active_score: score,
    threshold: 0.5,
    alert_triggered: alertTriggered,
    severity: alertTriggered ? "Suspected Malicious Activity" : null,
    ground_truth_attack: alertTriggered ? 1 : 0,
    ground_truth_label: alertTriggered ? "Infilteration" : "Benign",
    observed_scaled: vec.map((v) => v * 0.1),
    predicted_scaled: pred.map((v) => v * 0.1),
    observed_raw: vec,
    predicted_raw: pred,
    err_scale: FEATURES.map(() => 1.0),
    top_residuals: [
      {
        feature: "flow_count",
        feature_group: "Flow stats",
        observed_z: 2.8,
        predicted_z: 0.3,
        residual_z: 2.5,
        observed_raw: 19,
        predicted_raw: 11,
        err_scale: 1.0,
        scaled_err: 2.5,
      },
    ],
    future_forecast_horizon: [1, 2, 3, 4, 5].map((h) => ({
      horizon_step: h,
      step: step + h,
      seconds_ahead: h * 5,
      forecast_flow_count: 11 + h * 0.5,
      forecast_packet_rate: 110,
      forecast_byte_rate: 7600,
    })),
  };
}

function makeAlert(step: number): StreamAlert {
  return {
    alert_id: `ALT-MOCK-W000${step}`,
    step,
    timestamp: `2018-03-01T10:0${step}:00+00:00`,
    score: 0.86,
    z_divergence: 3.44,
    threshold: 0.5,
    severity: "Suspected Malicious Activity",
    top_feature: "flow_count",
    feature_group: "Flow stats",
    observed_value: 24,
    predicted_value: 11,
    residual: 2.5,
    model_key: "world_model_benign_k5",
    source_mode: "dataset_replay",
    status: "open",
    ground_truth_label: "Infilteration",
    explanation: "Forecast divergence p_div=0.860 exceeded threshold.",
    top_residuals: makeFrame(step, 0.86, true).top_residuals,
    shap_explanation: null,
  };
}

class MockEventSource {
  static latest: MockEventSource | null = null;
  url: string;
  onerror: ((ev: Event) => void) | null = null;
  listeners: Record<string, Array<(ev: MessageEvent) => void>> = {};
  closed = false;

  constructor(url: string) {
    this.url = url;
    MockEventSource.latest = this;
  }

  addEventListener(name: string, cb: (ev: MessageEvent) => void) {
    if (!this.listeners[name]) this.listeners[name] = [];
    this.listeners[name].push(cb);
  }

  removeEventListener() {}

  close() {
    this.closed = true;
  }

  emit(name: string, data: unknown) {
    const ev = { data: JSON.stringify(data) } as MessageEvent;
    for (const cb of this.listeners[name] ?? []) cb(ev);
  }
}

describe("LiveMonitor SSE Observatory", () => {
  let container: HTMLDivElement;
  let root: Root;
  let controlCalls: Array<{ action: string; body: Record<string, unknown> }>;
  let sessionState: StreamSessionSnapshot;

  beforeEach(() => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    controlCalls = [];
    MockEventSource.latest = null;

    sessionState = {
      session_id: "stream_test01",
      source_mode: "dataset_replay",
      model_key: "world_model_benign_k5",
      horizon: 5,
      replay_day: "all",
      threshold: 0.5,
      speed_ms: 350,
      cooldown_windows: 3,
      status: "stopped",
      status_reason: "Ready to stream.",
      step_counter: 0,
      total_source_windows: 60,
      source_cursor: 0,
      frames: [],
      alerts: [],
      event_log: [
        {
          id: "log_init",
          category: "SYSTEM",
          source: "dataset_replay",
          timestamp: "2018-03-01T10:00:00Z",
          score: null,
          alert_id: null,
          step: null,
          message: "Initialized session stream_test01.",
        },
      ],
    };

    vi.stubGlobal("EventSource", MockEventSource);
    vi.stubGlobal("URL", {
      createObjectURL: vi.fn(() => "blob:mock-export"),
      revokeObjectURL: vi.fn(),
    });

    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
        const s = String(url);
        if (s.includes("/api/v1/stream/catalog")) {
          return {
            ok: true,
            json: async () => ({
              scaler_ready: true,
              models: [
                {
                  key: "world_model_benign_k5",
                  label: "World Model (benign-only, K=5 / 25s)",
                  horizon: 5,
                  benign_only: true,
                  available: true,
                  default_threshold: 0.5,
                },
                {
                  key: "world_model_benign_k3",
                  label: "World Model (benign-only, K=3 / 15s)",
                  horizon: 3,
                  benign_only: true,
                  available: true,
                  default_threshold: 0.48,
                },
              ],
              sources: [
                {
                  key: "dataset_replay",
                  label: "Mode B · CIC-IDS-2018 Dataset Replay",
                  available: true,
                  detail: "Processed CIC-IDS-2018 test windows.",
                },
                {
                  key: "demo_synthetic",
                  label: "Mode C · Demonstration Stream (Synthetic)",
                  available: true,
                  detail: "Synthetic burst stream.",
                },
                {
                  key: "external_ingest",
                  label: "Mode A · Authorized Telemetry Ingest Buffer",
                  available: true,
                  detail: "Push external telemetry.",
                },
              ],
              features: FEATURES,
            }),
          } as Response;
        }

        if (s.endsWith("/api/v1/stream/sessions")) {
          return { ok: true, json: async () => sessionState } as Response;
        }

        if (s.includes("/control")) {
          const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
          const action = String(body.action);
          controlCalls.push({ action, body });
          if (action === "start" || action === "resume") {
            sessionState = { ...sessionState, status: "running" };
          } else if (action === "pause") {
            sessionState = { ...sessionState, status: "paused" };
          } else if (action === "stop") {
            sessionState = { ...sessionState, status: "stopped" };
          } else if (action === "reset") {
            sessionState = { ...sessionState, status: "stopped", frames: [], alerts: [], step_counter: 0 };
          } else if (action === "step") {
            const nextStep = sessionState.step_counter + 1;
            const frame = makeFrame(nextStep, 0.25, false);
            sessionState = {
              ...sessionState,
              step_counter: nextStep,
              source_cursor: nextStep,
              frames: [...sessionState.frames, frame],
            };
          } else if (action === "update_config") {
            sessionState = {
              ...sessionState,
              source_mode: (body.source_mode as StreamSessionSnapshot["source_mode"]) ?? sessionState.source_mode,
              model_key: (body.model_key as string) ?? sessionState.model_key,
              horizon: body.model_key === "world_model_benign_k3" ? 3 : sessionState.horizon,
              threshold: typeof body.threshold === "number" ? body.threshold : sessionState.threshold,
            };
          }
          return { ok: true, json: async () => sessionState } as Response;
        }

        if (s.includes("/explain")) {
          return {
            ok: true,
            json: async () => ({
              backend: "ResidualAttributionFallback",
              attribution_disclaimer: "Model attribution, not causal proof.",
              top_features: [
                {
                  feature: "flow_count",
                  feature_group: "Flow stats",
                  shap_value: 0.421,
                  share_pct: 64.5,
                },
              ],
            }),
          } as Response;
        }

        if (s.includes("/alerts/")) {
          const body = JSON.parse(String(init?.body ?? "{}")) as { status: StreamAlert["status"] };
          const base = sessionState.alerts[0] ?? makeAlert(2);
          return { ok: true, json: async () => ({ ...base, status: body.status }) } as Response;
        }

        return { ok: true, json: async () => sessionState } as Response;
      }),
    );
  });

  afterEach(async () => {
    await act(async () => {
      root.unmount();
    });
    container.remove();
    vi.unstubAllGlobals();
  });

  it("streams live SSE updates across all 5 charts, switches controls, and performs alert triage & SHAP explainability", async () => {
    await act(async () => {
      root.render(
        <ThemeProvider>
          <LiveMonitor />
        </ThemeProvider>,
      );
    });
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(container.textContent).toContain("LIVE NETWORK MONITORING & FORECASTING");
    expect(MockEventSource.latest?.url).toBe("/api/v1/stream/sessions/stream_test01/events");

    // Emit initial running state + 2 SSE analysis frames (one benign, one anomaly alert)
    const alertObj = makeAlert(2);
    sessionState = { ...sessionState, alerts: [alertObj] };
    await act(async () => {
      MockEventSource.latest?.emit("session_state", {
        ...sessionState,
        status: "running",
        alerts: [],
      });
      MockEventSource.latest?.emit("analysis_event", {
        status: "running",
        frame: makeFrame(1, 0.22, false),
        alert: null,
        recent_logs: [
          {
            id: "log_w1",
            category: "MODEL_PREDICTION",
            source: "dataset_replay",
            timestamp: "2018-03-01T10:01:00Z",
            score: 0.22,
            alert_id: null,
            step: 1,
            message: "Window 1 scored benign (p_div=0.220).",
          },
        ],
      });
      MockEventSource.latest?.emit("analysis_event", {
        status: "running",
        frame: makeFrame(2, 0.86, true),
        alert: alertObj,
        recent_logs: [
          {
            id: "log_w2",
            category: "ANOMALY",
            source: "dataset_replay",
            timestamp: "2018-03-01T10:02:00Z",
            score: 0.86,
            alert_id: alertObj.alert_id,
            step: 2,
            message: "Alert triggered ALT-MOCK-W0002 (Suspected Malicious Activity).",
          },
        ],
      });
    });

    expect(container.textContent).toContain("CONNECTED");
    expect(container.textContent).toContain("Graph A · Network Activity Timeline");
    expect(container.textContent).toContain("Graph B · Predicted vs Observed (flow_count)");
    expect(container.textContent).toContain("Graph C · Anomaly Score Timeline");
    expect(container.textContent).toContain("Graph D · Forecast Horizon Rollout (K=5 / 25s)");
    expect(container.textContent).toContain("FORECASTS (NOT OBSERVATIONS)");
    expect(container.textContent).toContain("Graph E · Feature Residual (flow_count)");
    expect(container.textContent).toContain(alertObj.alert_id);
    expect(container.textContent).toContain("Suspected Malicious Activity");

    // Click Explain -> fetch SHAP / fallback attribution
    const explainBtn = Array.from(container.querySelectorAll<HTMLButtonElement>("button")).find(
      (b) => b.textContent?.trim() === "Explain",
    )!;
    await act(async () => {
      explainBtn.click();
    });
    expect(container.textContent).toContain("ResidualAttributionFallback");
    expect(container.textContent).toContain("SHAP +0.4210 (64.5%)");

    // Acknowledge Alert
    const ackBtn = Array.from(container.querySelectorAll<HTMLButtonElement>("button")).find(
      (b) => b.textContent?.trim() === "Ack",
    )!;
    await act(async () => {
      ackBtn.click();
    });
    expect(container.textContent).toContain("acknowledged");

    // Filter Event Console to ANOMALY category
    const catSelect = container.querySelector<HTMLSelectElement>('select[aria-label="Filter event log category"]')!;
    await act(async () => {
      catSelect.value = "ANOMALY";
      catSelect.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(container.textContent).toContain("Live Event Console (1)");

    // Control actions: Pause, Step, Switch to demo_synthetic & K=3
    const pauseBtn = Array.from(container.querySelectorAll<HTMLButtonElement>("button")).find((b) =>
      b.textContent?.includes("Pause Monitoring"),
    )!;
    await act(async () => {
      pauseBtn.click();
    });
    expect(controlCalls.some((c) => c.action === "pause")).toBe(true);
    expect(container.textContent).toContain("PAUSED");

    const sourceSelect = container.querySelector<HTMLSelectElement>('select[aria-label="Stream data source mode"]')!;
    await act(async () => {
      sourceSelect.value = "demo_synthetic";
      sourceSelect.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(container.textContent).toContain("DEMONSTRATION STREAM · SYNTHETIC TRAFFIC");
    expect(controlCalls.some((c) => c.action === "update_config" && c.body.source_mode === "demo_synthetic")).toBe(
      true,
    );

    const modelSelect = container.querySelector<HTMLSelectElement>('select[aria-label="Stream model checkpoint"]')!;
    await act(async () => {
      modelSelect.value = "world_model_benign_k3";
      modelSelect.dispatchEvent(new Event("change", { bubbles: true }));
    });
    expect(container.textContent).toContain("Graph D · Forecast Horizon Rollout (K=3 / 15s)");

    // SSE error transitions honestly to RECONNECTING…
    await act(async () => {
      MockEventSource.latest?.onerror?.(new Event("error"));
    });
    expect(container.textContent).toContain("RECONNECTING…");
  });
});
