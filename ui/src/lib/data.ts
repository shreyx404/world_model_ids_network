import type {
  AllUIData,
  CrosswalkData,
  DerivedAlertEvent,
  EvalData,
  ObservatoryData,
  ReplayEpisode,
  ReplaysData,
  ResearchAddonsData,
  SummaryData,
} from "@/types/data";

// Fetch static JSON artifacts from ui/public/data/ with explicit error context.
export async function fetchJsonArtifact<T>(path: string, fetcher: typeof fetch = fetch): Promise<T> {
  const res = await fetcher(path);
  if (!res.ok) {
    throw new Error(`Failed to load ${path}: HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export async function loadAllUIData(
  basePath = "/data",
  fetcher: typeof fetch = fetch,
): Promise<AllUIData> {
  const [summary, replays, evalData, crosswalk] = await Promise.all([
    fetchJsonArtifact<SummaryData>(`${basePath}/summary.json`, fetcher),
    fetchJsonArtifact<ReplaysData>(`${basePath}/replays.json`, fetcher),
    fetchJsonArtifact<EvalData>(`${basePath}/eval.json`, fetcher),
    fetchJsonArtifact<CrosswalkData>(`${basePath}/crosswalk.json`, fetcher),
  ]);
  return { summary, replays, evalData, crosswalk };
}

export async function loadResearchAddons(
  basePath = "/data",
  fetcher: typeof fetch = fetch,
): Promise<ResearchAddonsData | null> {
  try {
    const res = await fetcher(`${basePath}/research_addons.json`);
    if (res && res.ok) {
      const parsed = (await res.json()) as ResearchAddonsData;
      return parsed && parsed.schema_version ? parsed : null;
    }
  } catch {
    // Optional add-ons JSON; ignore when unavailable.
  }
  return null;
}

export async function loadObservatoryData(
  basePath = "/data",
  fetcher: typeof fetch = fetch,
): Promise<ObservatoryData> {
  return fetchJsonArtifact<ObservatoryData>(`${basePath}/observatory.json`, fetcher);
}

/** Build deterministic analyst alert events strictly from real replay frames. */
export function deriveReplayAlerts(replays: ReplayEpisode[]): DerivedAlertEvent[] {
  const events: DerivedAlertEvent[] = [];
  for (const rep of replays) {
    const dayPrefix = rep.day_id.slice(0, 3).toUpperCase();
    for (const f of rep.frames) {
      if (f.world_model_alert !== 1 && f.lr_alert !== 1 && f.plain_lstm_alert !== 1) {
        continue;
      }
      const severity: DerivedAlertEvent["severity"] =
        f.world_model_alert === 1 && (f.world_model_z_div >= 3.0 || f.world_model_p_div >= 0.78)
          ? "critical"
          : f.world_model_alert === 1
            ? "warning"
            : "info";

      events.push({
        event_id: `${dayPrefix}-K${rep.horizon}-W${String(f.step).padStart(3, "0")}`,
        replay_id: rep.replay_id,
        day_id: rep.day_id,
        horizon: rep.horizon,
        step: f.step,
        timestamp: f.timestamp,
        severity,
        ground_truth_attack: f.ground_truth_attack,
        ground_truth_label: f.ground_truth_label,
        world_model_p_div: f.world_model_p_div,
        world_model_z_div: f.world_model_z_div,
        world_model_alert: f.world_model_alert,
        lr_alert: f.lr_alert,
        lr_p_infil: f.lr_p_infil,
        plain_lstm_alert: f.plain_lstm_alert,
        observed_flow_count: f.observed_flow_count,
        forecast_flow_count: f.forecast_flow_count,
        predicted_attack_stage: f.predicted_attack_stage,
        crosswalk_technique: f.crosswalk_technique,
        crosswalk_approximate: f.crosswalk_approximate,
        crosswalk_rationale: f.crosswalk_rationale,
      });
    }
  }
  return events;
}
