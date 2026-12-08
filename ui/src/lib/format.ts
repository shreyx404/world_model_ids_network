// Formatting helpers matching scientific journal typography and strict precision.

export function formatMetric(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "—";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatConfidenceInterval(
  value: number,
  ci: [number, number] | undefined,
  digits = 2,
): string {
  if (!ci || ci.length !== 2) {
    return formatMetric(value, digits);
  }
  return `${value.toFixed(digits)} [${ci[0].toFixed(digits)}, ${ci[1].toFixed(digits)}]`;
}

export function formatRelativeDelay(
  windows: number | null | undefined,
  seconds: number | null | undefined,
  bothEpisodes?: number | null,
  totalEpisodes?: number | null,
): string {
  if (windows === null || windows === undefined || seconds === null || seconds === undefined) {
    return "—";
  }
  const signW = windows > 0 ? `+${windows.toFixed(1)}` : windows.toFixed(1);
  const signS = seconds > 0 ? `+${seconds.toFixed(0)}s` : `${seconds.toFixed(0)}s`;
  const epNote =
    bothEpisodes !== null && bothEpisodes !== undefined && totalEpisodes
      ? ` (${bothEpisodes}/${totalEpisodes} ep.)`
      : "";
  return `${signW} win (${signS})${epNote}`;
}

export function isIntervalWide(ci: [number, number] | undefined, threshold = 0.2): boolean {
  if (!ci || ci.length !== 2) return false;
  return ci[1] - ci[0] >= threshold;
}
