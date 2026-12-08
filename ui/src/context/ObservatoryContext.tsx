import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { deriveReplayAlerts, loadAllUIData, loadObservatoryData, loadResearchAddons } from "@/lib/data";
import type {
  AllUIData,
  DerivedAlertEvent,
  DetectorId,
  InvestigationState,
  ObservatoryData,
  OperatorPreset,
  ReplayEpisode,
  ReplayFrame,
  ShapExplanation,
  UploadedInferenceRun,
  VisibleChartLayers,
} from "@/types/data";

export type AppRoute =
  | "login"
  | "live"
  | "overview"
  | "world-model"
  | "replay-console"
  | "alerts"
  | "investigation"
  | "attack-map"
  | "generalisation"
  | "provenance";

export const VALID_ROUTES: ReadonlyArray<AppRoute> = [
  "login",
  "live",
  "overview",
  "world-model",
  "replay-console",
  "alerts",
  "investigation",
  "attack-map",
  "generalisation",
  "provenance",
];

function parseRouteFromHash(hash: string): AppRoute {
  const cleaned = hash.replace(/^#\/?/, "").split("?")[0].trim() as AppRoute;
  if (!cleaned || cleaned === "login") return "login";
  if (VALID_ROUTES.includes(cleaned)) return cleaned;
  // Redirect deleted module hashes or stale aliases gracefully to the overview page
  return "overview";
}

export interface SessionInfo {
  authenticated: boolean;
  email: string | null;
  demoMode: boolean;
}

const DEFAULT_LAYERS: VisibleChartLayers = {
  observed: true,
  predicted: true,
  horizon: true,
  amberDivergence: true,
  criticalMarkers: true,
  episodes: true,
};

const DEFAULT_PRESETS: OperatorPreset[] = [
  {
    id: "preset-conservative",
    name: "CONSERVATIVE INVESTIGATION",
    horizon: 5,
    threshold: 0.65,
    detector: "world_model_benign",
    chartMode: "forecast",
    speedMs: 400,
    visibleLayers: DEFAULT_LAYERS,
  },
  {
    id: "preset-high-sens",
    name: "HIGH-SENSITIVITY EXPLORATION",
    horizon: 5,
    threshold: 0.35,
    detector: "world_model_benign",
    chartMode: "divergence",
    speedMs: 350,
    visibleLayers: DEFAULT_LAYERS,
  },
  {
    id: "preset-compare",
    name: "MODEL COMPARISON",
    horizon: 5,
    threshold: 0.5,
    detector: "world_model_benign",
    chartMode: "forecast",
    speedMs: 350,
    visibleLayers: DEFAULT_LAYERS,
  },
  {
    id: "preset-research",
    name: "RESEARCH PRESENTATION",
    horizon: 5,
    threshold: null,
    detector: "world_model_benign",
    chartMode: "forecast",
    speedMs: 550,
    visibleLayers: DEFAULT_LAYERS,
  },
];

interface ObservatoryContextValue {
  route: AppRoute;
  navigate: (next: AppRoute) => void;
  session: SessionInfo;
  signInDemo: (email: string) => void;
  signOutDemo: () => void;
  loading: boolean;
  error: string | null;
  data: AllUIData | null;
  observatory: ObservatoryData | null;
  alerts: DerivedAlertEvent[];
  activeReplay: ReplayEpisode | null;
  allReplays: ReplayEpisode[];
  uploadedRun: UploadedInferenceRun | null;
  setUploadedRun: (run: UploadedInferenceRun | null) => void;
  isUploadedRunActive: boolean;
  activeStep: number;
  activeFrame: ReplayFrame | null;
  setActiveStep: (step: number | ((prev: number) => number)) => void;
  selectReplay: (replayId: string, jumpToStep?: number) => void;
  setHorizon: (horizon: 3 | 5) => void;
  customThreshold: number | null;
  setCustomThreshold: (val: number | null) => void;
  compareThreshold: number | null;
  setCompareThreshold: (val: number | null) => void;
  effectiveThreshold: number;
  selectedDetector: DetectorId;
  setSelectedDetector: (d: DetectorId) => void;
  isPlaying: boolean;
  setIsPlaying: (p: boolean | ((prev: boolean) => boolean)) => void;
  playbackSpeedMs: number;
  setPlaybackSpeedMs: (ms: number) => void;
  chartMode: "forecast" | "divergence";
  setChartMode: (m: "forecast" | "divergence") => void;
  visibleLayers: VisibleChartLayers;
  setVisibleLayers: (layers: VisibleChartLayers) => void;
  presets: OperatorPreset[];
  savePreset: (name: string) => void;
  renamePreset: (id: string, name: string) => void;
  loadPreset: (id: string) => void;
  deletePreset: (id: string) => void;
  resetWorkspace: () => void;
  commandPaletteOpen: boolean;
  setCommandPaletteOpen: (open: boolean | ((prev: boolean) => boolean)) => void;
  shortcutsHelpOpen: boolean;
  setShortcutsHelpOpen: (open: boolean | ((prev: boolean) => boolean)) => void;
  selectedEvent: DerivedAlertEvent | null;
  investigateEvent: (event: DerivedAlertEvent) => void;
  investigateStep: (step: number) => void;
  alertStatuses: Record<string, InvestigationState>;
  setAlertStatus: (eventId: string, status: InvestigationState) => void;
  nearestShap: { shapStep: number | null; shap: ShapExplanation | null };
}

const ObservatoryContext = createContext<ObservatoryContextValue | null>(null);

const SESSION_KEY = "wm_ids_demo_session";
const STATUS_KEY = "wm_ids_alert_triage_map";
const PRESETS_KEY = "wm_ids_operator_presets_v1";

function runToReplayEpisode(run: UploadedInferenceRun): ReplayEpisode {
  return {
    replay_id: run.run_id,
    day_id: run.validation.filename,
    segment_id: `${run.run_id}_uploaded`,
    horizon: run.horizon,
    lookahead_seconds: run.lookahead_seconds,
    window_seconds: run.window_seconds,
    world_model_threshold: run.summary.threshold,
    supervised_head_threshold: run.summary.supervised_threshold,
    lr_threshold: 0.5,
    plain_lstm_threshold: 0.5,
    n_frames: run.frames.length,
    n_attack_frames: run.frames.filter((f) => f.ground_truth_attack === 1).length,
    relative_delay_vs_lr: {
      definition: "Uploaded run (LR baseline inactive on single unseen capture)",
      window_seconds: run.window_seconds,
      total_episodes: 0,
      wm_detected_episodes: 0,
      baseline_detected_episodes: 0,
      both_detected_episodes: 0,
      wm_only_detected_episodes: 0,
      baseline_only_detected_episodes: 0,
      n_positive_episodes: 0,
      n_zero_episodes: 0,
      n_negative_episodes: 0,
      median_relative_delay_windows: null,
      median_relative_delay_seconds: null,
      mean_relative_delay_windows: null,
      mean_relative_delay_seconds: null,
      median_wm_delay_windows: null,
      median_baseline_delay_windows: null,
    },
    relative_delay_vs_plain_lstm: {
      definition: "Uploaded run",
      window_seconds: run.window_seconds,
      total_episodes: 0,
      wm_detected_episodes: 0,
      baseline_detected_episodes: 0,
      both_detected_episodes: 0,
      wm_only_detected_episodes: 0,
      baseline_only_detected_episodes: 0,
      n_positive_episodes: 0,
      n_zero_episodes: 0,
      n_negative_episodes: 0,
      median_relative_delay_windows: null,
      median_relative_delay_seconds: null,
      mean_relative_delay_windows: null,
      mean_relative_delay_seconds: null,
      median_wm_delay_windows: null,
      median_baseline_delay_windows: null,
    },
    shap_explanations: {},
    frames: run.frames,
  };
}

export function ObservatoryProvider({ children }: { children: ReactNode }) {
  const [route, setRoute] = useState<AppRoute>(() =>
    typeof window !== "undefined" ? parseRouteFromHash(window.location.hash) : "login",
  );

  const [session, setSession] = useState<SessionInfo>(() => {
    try {
      const saved = window.sessionStorage.getItem(SESSION_KEY);
      if (saved) {
        return { authenticated: true, email: saved, demoMode: true };
      }
    } catch {
      // Ignore storage access errors.
    }
    return { authenticated: false, email: null, demoMode: true };
  });

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<AllUIData | null>(null);
  const [observatory, setObservatory] = useState<ObservatoryData | null>(null);

  const [uploadedRun, setUploadedRunState] = useState<UploadedInferenceRun | null>(null);
  const [selectedReplayId, setSelectedReplayId] = useState<string>("");
  const [activeStep, setActiveStepState] = useState<number>(0);
  const [customThreshold, setCustomThreshold] = useState<number | null>(null);
  const [compareThreshold, setCompareThreshold] = useState<number | null>(0.65);
  const [selectedDetector, setSelectedDetector] = useState<DetectorId>("world_model_benign");
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeedMs, setPlaybackSpeedMs] = useState(350);
  const [chartMode, setChartMode] = useState<"forecast" | "divergence">("forecast");
  const [visibleLayers, setVisibleLayers] = useState<VisibleChartLayers>(DEFAULT_LAYERS);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [shortcutsHelpOpen, setShortcutsHelpOpen] = useState(false);

  const [presets, setPresets] = useState<OperatorPreset[]>(() => {
    try {
      const raw = window.localStorage.getItem(PRESETS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as OperatorPreset[];
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // Fallback to defaults
    }
    return DEFAULT_PRESETS;
  });

  const [selectedEventId, setSelectedEventId] = useState<string | null>(null);

  const [alertStatuses, setAlertStatuses] = useState<Record<string, InvestigationState>>(() => {
    try {
      const raw = window.sessionStorage.getItem(STATUS_KEY);
      if (raw) return JSON.parse(raw) as Record<string, InvestigationState>;
    } catch {
      // Ignore storage read errors.
    }
    return {};
  });

  useEffect(() => {
    const handleHash = () => {
      const parsed = parseRouteFromHash(window.location.hash);
      setRoute(parsed);
    };
    window.addEventListener("hashchange", handleHash);
    return () => window.removeEventListener("hashchange", handleHash);
  }, []);

  useEffect(() => {
    let cancelled = false;
    Promise.all([loadAllUIData("/data"), loadObservatoryData("/data"), loadResearchAddons("/data")])
      .then(([core, obs, addons]) => {
        if (cancelled) return;
        setData({ ...core, researchAddons: addons });
        setObservatory(obs);

        const def =
          core.replays.replays.find((r) => r.replay_id === core.summary.default_replay_id) ??
          core.replays.replays[0];
        if (def) {
          setSelectedReplayId(def.replay_id);
          const firstAlert = def.frames.find((f) => f.world_model_alert === 1);
          setActiveStepState(firstAlert ? firstAlert.step : 0);
        }
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Failed to load project datasets.");
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const persistPresets = useCallback((next: OperatorPreset[]) => {
    setPresets(next);
    try {
      window.localStorage.setItem(PRESETS_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage write errors
    }
  }, []);

  const navigate = useCallback((next: AppRoute) => {
    setRoute(next);
    const targetHash = `#/${next}`;
    if (typeof window !== "undefined" && window.location.hash !== targetHash) {
      window.location.hash = targetHash;
    }
    if (typeof window !== "undefined") {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
  }, []);

  const signInDemo = useCallback(
    (email: string) => {
      try {
        window.sessionStorage.setItem(SESSION_KEY, email);
      } catch {
        // Ignore storage write errors.
      }
      setSession({ authenticated: true, email, demoMode: true });
      navigate("overview");
    },
    [navigate],
  );

  const signOutDemo = useCallback(() => {
    try {
      window.sessionStorage.removeItem(SESSION_KEY);
    } catch {
      // Ignore storage write errors.
    }
    setSession({ authenticated: false, email: null, demoMode: true });
    navigate("login");
  }, [navigate]);

  const setUploadedRun = useCallback((run: UploadedInferenceRun | null) => {
    setUploadedRunState(run);
    if (run) {
      setSelectedReplayId(run.run_id);
      setCustomThreshold(null);
      const firstHit = run.frames.find((f) => f.world_model_alert === 1);
      setActiveStepState(firstHit ? firstHit.step : 0);
    }
  }, []);

  const allReplays = useMemo(() => {
    const base = data?.replays.replays ?? [];
    if (!uploadedRun) return base;
    return [runToReplayEpisode(uploadedRun), ...base];
  }, [data, uploadedRun]);

  const alerts = useMemo(() => deriveReplayAlerts(allReplays), [allReplays]);

  const activeReplay = useMemo(() => {
    if (allReplays.length === 0) return null;
    return allReplays.find((r) => r.replay_id === selectedReplayId) ?? allReplays[0] ?? null;
  }, [allReplays, selectedReplayId]);

  const isUploadedRunActive = Boolean(uploadedRun && activeReplay && activeReplay.replay_id === uploadedRun.run_id);

  const clampedStep = useMemo(() => {
    if (!activeReplay || activeReplay.frames.length === 0) return 0;
    return Math.max(0, Math.min(activeStep, activeReplay.frames.length - 1));
  }, [activeReplay, activeStep]);

  const activeFrame = activeReplay?.frames[clampedStep] ?? null;
  const effectiveThreshold = customThreshold ?? activeReplay?.world_model_threshold ?? 0.5;

  const setActiveStep = useCallback((step: number | ((prev: number) => number)) => {
    setActiveStepState((prev) => Math.max(0, typeof step === "function" ? step(prev) : step));
  }, []);

  const selectReplay = useCallback(
    (replayId: string, jumpToStep?: number) => {
      setSelectedReplayId(replayId);
      setCustomThreshold(null);
      if (jumpToStep !== undefined) {
        setActiveStepState(jumpToStep);
      } else {
        const rep = allReplays.find((r) => r.replay_id === replayId);
        const firstHit = rep?.frames.find((f) => f.world_model_alert === 1);
        setActiveStepState(firstHit ? firstHit.step : 0);
      }
    },
    [allReplays],
  );

  const setHorizon = useCallback(
    (horizon: 3 | 5) => {
      if (!activeReplay) return;
      const target = allReplays.find(
        (r) => r.segment_id === activeReplay.segment_id && r.horizon === horizon,
      ) ?? allReplays.find((r) => r.horizon === horizon);
      if (target) {
        setSelectedReplayId(target.replay_id);
        setCustomThreshold(null);
        setActiveStepState((prev) => Math.min(prev, Math.max(0, target.frames.length - 1)));
      }
    },
    [allReplays, activeReplay],
  );

  const selectedEvent = useMemo(() => {
    if (alerts.length === 0) return null;
    if (selectedEventId) {
      const exact = alerts.find((a) => a.event_id === selectedEventId);
      if (exact) return exact;
    }
    if (activeReplay) {
      const nearest =
        alerts.find((a) => a.replay_id === activeReplay.replay_id && a.step === clampedStep) ??
        alerts.find((a) => a.replay_id === activeReplay.replay_id);
      if (nearest) return nearest;
    }
    return alerts[0];
  }, [alerts, selectedEventId, activeReplay, clampedStep]);

  const investigateEvent = useCallback(
    (ev: DerivedAlertEvent) => {
      setSelectedReplayId(ev.replay_id);
      setActiveStepState(ev.step);
      setSelectedEventId(ev.event_id);
      navigate("investigation");
    },
    [navigate],
  );

  const investigateStep = useCallback(
    (step: number) => {
      setActiveStepState(step);
      if (activeReplay) {
        const match = alerts.find((a) => a.replay_id === activeReplay.replay_id && a.step === step);
        if (match) setSelectedEventId(match.event_id);
      }
      navigate("investigation");
    },
    [activeReplay, alerts, navigate],
  );

  const setAlertStatus = useCallback((eventId: string, status: InvestigationState) => {
    setAlertStatuses((prev) => {
      const next = { ...prev, [eventId]: status };
      try {
        window.sessionStorage.setItem(STATUS_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage write errors.
      }
      return next;
    });
  }, []);

  const nearestShap = useMemo(() => {
    if (!activeReplay) return { shapStep: null, shap: null };
    const map = activeReplay.shap_explanations;
    const keys = Object.keys(map).map(Number).sort((a, b) => a - b);
    if (keys.length === 0) return { shapStep: null, shap: null };
    let best = keys[0];
    for (const k of keys) {
      if (Math.abs(k - clampedStep) < Math.abs(best - clampedStep)) best = k;
    }
    return { shapStep: best, shap: map[String(best)] };
  }, [activeReplay, clampedStep]);

  const savePreset = useCallback(
    (name: string) => {
      const clean = name.trim();
      if (!clean) return;
      const item: OperatorPreset = {
        id: `preset-${Date.now()}`,
        name: clean,
        replayId: activeReplay?.replay_id,
        horizon: (activeReplay?.horizon === 3 ? 3 : 5) as 3 | 5,
        threshold: customThreshold,
        detector: selectedDetector,
        chartMode,
        speedMs: playbackSpeedMs,
        visibleLayers,
      };
      persistPresets([item, ...presets]);
    },
    [activeReplay, chartMode, customThreshold, persistPresets, playbackSpeedMs, presets, selectedDetector, visibleLayers],
  );

  const renamePreset = useCallback(
    (id: string, name: string) => {
      const clean = name.trim();
      if (!clean) return;
      persistPresets(presets.map((p) => (p.id === id ? { ...p, name: clean } : p)));
    },
    [persistPresets, presets],
  );

  const loadPreset = useCallback(
    (id: string) => {
      const p = presets.find((item) => item.id === id);
      if (!p) return;
      setSelectedDetector(p.detector);
      setChartMode(p.chartMode);
      setPlaybackSpeedMs(p.speedMs);
      setVisibleLayers(p.visibleLayers);
      if (p.replayId && allReplays.some((r) => r.replay_id === p.replayId)) {
        selectReplay(p.replayId);
      } else {
        setHorizon(p.horizon);
      }
      setCustomThreshold(p.threshold);
    },
    [allReplays, presets, selectReplay, setHorizon],
  );

  const deletePreset = useCallback(
    (id: string) => {
      persistPresets(presets.filter((p) => p.id !== id));
    },
    [persistPresets, presets],
  );

  const resetWorkspace = useCallback(() => {
    setIsPlaying(false);
    setCustomThreshold(null);
    setSelectedDetector("world_model_benign");
    setChartMode("forecast");
    setVisibleLayers(DEFAULT_LAYERS);
    setPlaybackSpeedMs(350);
    if (data?.summary.default_replay_id) {
      selectReplay(data.summary.default_replay_id);
    }
  }, [data, selectReplay]);

  // Playback interval shared across workspace
  useEffect(() => {
    if (!isPlaying || !activeReplay || activeReplay.frames.length === 0) return;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduced) return;
    const n = activeReplay.frames.length;
    const id = window.setInterval(() => {
      setActiveStepState((prev) => (prev + 1) % n);
    }, playbackSpeedMs);
    return () => window.clearInterval(id);
  }, [isPlaying, activeReplay, playbackSpeedMs]);

  // Global keyboard shortcuts (Ctrl+K, ?, Space, Arrows, Shift+Arrows, Home, End, Esc)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tgt = e.target as HTMLElement | null;
      const tag = tgt?.tagName?.toLowerCase();
      const inInput = tag === "input" || tag === "textarea" || tag === "select" || tgt?.isContentEditable;

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandPaletteOpen((v) => !v);
        setShortcutsHelpOpen(false);
        return;
      }
      if (e.key === "Escape") {
        if (commandPaletteOpen || shortcutsHelpOpen) {
          setCommandPaletteOpen(false);
          setShortcutsHelpOpen(false);
        }
        return;
      }
      if (inInput || route === "login") return;

      if (e.key === "?") {
        e.preventDefault();
        setShortcutsHelpOpen((v) => !v);
        setCommandPaletteOpen(false);
        return;
      }
      if (!activeReplay || activeReplay.frames.length === 0) return;
      const maxIdx = activeReplay.frames.length - 1;

      if (e.code === "Space" && tag !== "button") {
        e.preventDefault();
        setIsPlaying((p) => !p);
      } else if (e.key === "ArrowRight" && e.shiftKey) {
        e.preventDefault();
        setIsPlaying(false);
        const nxt = activeReplay.frames.find(
          (f) => f.step > clampedStep && f.world_model_p_div >= effectiveThreshold,
        );
        if (nxt) setActiveStepState(nxt.step);
      } else if (e.key === "ArrowLeft" && e.shiftKey) {
        e.preventDefault();
        setIsPlaying(false);
        const prv = [...activeReplay.frames]
          .reverse()
          .find((f) => f.step < clampedStep && f.world_model_p_div >= effectiveThreshold);
        if (prv) setActiveStepState(prv.step);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        setIsPlaying(false);
        setActiveStepState((s) => Math.min(maxIdx, s + 1));
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        setIsPlaying(false);
        setActiveStepState((s) => Math.max(0, s - 1));
      } else if (e.key === "Home") {
        e.preventDefault();
        setIsPlaying(false);
        setActiveStepState(0);
      } else if (e.key === "End") {
        e.preventDefault();
        setIsPlaying(false);
        setActiveStepState(maxIdx);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeReplay, clampedStep, commandPaletteOpen, effectiveThreshold, route, shortcutsHelpOpen]);

  const value: ObservatoryContextValue = {
    route,
    navigate,
    session,
    signInDemo,
    signOutDemo,
    loading,
    error,
    data,
    observatory,
    alerts,
    activeReplay,
    allReplays,
    uploadedRun,
    setUploadedRun,
    isUploadedRunActive,
    activeStep: clampedStep,
    activeFrame,
    setActiveStep,
    selectReplay,
    setHorizon,
    customThreshold,
    setCustomThreshold,
    compareThreshold,
    setCompareThreshold,
    effectiveThreshold,
    selectedDetector,
    setSelectedDetector,
    isPlaying,
    setIsPlaying,
    playbackSpeedMs,
    setPlaybackSpeedMs,
    chartMode,
    setChartMode,
    visibleLayers,
    setVisibleLayers,
    presets,
    savePreset,
    renamePreset,
    loadPreset,
    deletePreset,
    resetWorkspace,
    commandPaletteOpen,
    setCommandPaletteOpen,
    shortcutsHelpOpen,
    setShortcutsHelpOpen,
    selectedEvent,
    investigateEvent,
    investigateStep,
    alertStatuses,
    setAlertStatus,
    nearestShap,
  };

  return <ObservatoryContext.Provider value={value}>{children}</ObservatoryContext.Provider>;
}

export function useObservatory(): ObservatoryContextValue {
  const ctx = useContext(ObservatoryContext);
  if (!ctx) {
    throw new Error("useObservatory must be used inside ObservatoryProvider");
  }
  return ctx;
}
