import { describe, expect, it, vi } from "vitest";
import { fetchJsonArtifact, loadAllUIData } from "../data";
import {
  formatConfidenceInterval,
  formatMetric,
  formatPercent,
  formatRelativeDelay,
  isIntervalWide,
} from "../format";

describe("format helpers", () => {
  it("formats metrics and percentages cleanly", () => {
    expect(formatMetric(0.841, 2)).toBe("0.84");
    expect(formatMetric(null, 2)).toBe("—");
    expect(formatPercent(0.0122, 1)).toBe("1.2%");
    expect(formatPercent(undefined)).toBe("—");
  });

  it("formats journal confidence intervals and detects wide intervals", () => {
    expect(formatConfidenceInterval(0.3228, [0.1903, 0.4363], 2)).toBe("0.32 [0.19, 0.44]");
    expect(isIntervalWide([0.1903, 0.4363], 0.2)).toBe(true);
    expect(isIntervalWide([0.45, 0.5], 0.2)).toBe(false);
  });

  it("formats relative detection delay including negative values and episode counts", () => {
    expect(formatRelativeDelay(49, 245, 1, 4)).toBe("+49.0 win (+245s) (1/4 ep.)");
    expect(formatRelativeDelay(-3, -15, 1, 4)).toBe("-3.0 win (-15s) (1/4 ep.)");
    expect(formatRelativeDelay(null, null)).toBe("—");
  });
});

describe("data loaders", () => {
  it("fetches and parses JSON artifacts", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ project: "World Model IDS (Network)" }),
    } as Response);
    const data = await fetchJsonArtifact<{ project: string }>("/data/summary.json", mockFetch);
    expect(data.project).toBe("World Model IDS (Network)");
  });

  it("throws on non-OK HTTP status", async () => {
    const mockFetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 404,
    } as Response);
    await expect(fetchJsonArtifact("/data/missing.json", mockFetch)).rejects.toThrow("HTTP 404");
  });

  it("loads all four static datasets in parallel", async () => {
    const mockFetch = vi.fn(async (url: string | URL | Request) => ({
      ok: true,
      json: async () => ({ url: String(url) }),
    })) as unknown as typeof fetch;

    const all = await loadAllUIData("/data", mockFetch);
    expect(mockFetch).toHaveBeenCalledTimes(4);
    expect(all.summary).toBeDefined();
    expect(all.replays).toBeDefined();
    expect(all.evalData).toBeDefined();
    expect(all.crosswalk).toBeDefined();
  });
});
