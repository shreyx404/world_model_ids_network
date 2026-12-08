import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { Backdrop } from "../Backdrop";
import {
  HEX_VAULT_DEFAULTS,
  HexagonalVault,
  buildVertexOffsets,
  computeGlowFalloff,
  computeHexGrid,
  parseRgb,
} from "../HexagonalVault";

describe("HexagonalVault helpers", () => {
  it("parses hex and rgb color inputs with safe fallbacks", () => {
    expect(parseRgb("#080B10", [0, 0, 0])).toEqual([8, 11, 16]);
    expect(parseRgb("#ABC", [0, 0, 0])).toEqual([170, 187, 204]);
    expect(parseRgb("rgba(184, 236, 250, 0.8)", [0, 0, 0])).toEqual([184, 236, 250]);
    expect(parseRgb("invalid-color", [38, 50, 66])).toEqual([38, 50, 66]);
  });

  it("computes regular hexagon geometry and full-bleed viewport tessellation", () => {
    const offsets = buildVertexOffsets(36);
    expect(offsets).toHaveLength(6);
    for (const [vx, vy] of offsets) {
      expect(Math.hypot(vx, vy)).toBeCloseTo(36, 4);
    }

    const grid = computeHexGrid(1440, 900, 36);
    expect(grid.length).toBeGreaterThan(200);
    // Row -1 starts off-top-left so edges never expose blank background margins.
    expect(grid[0].x).toBeLessThan(0);
    expect(grid[0].y).toBeLessThan(0);
    const last = grid[grid.length - 1];
    expect(last.x).toBeGreaterThan(1440);
    expect(last.y).toBeGreaterThan(900);
  });

  it("computes smooth monotonic radial falloff reaching 0 outside glowRadius", () => {
    expect(computeGlowFalloff(0, 320)).toBeCloseTo(1, 5);
    const mid = computeGlowFalloff(160, 320);
    const far = computeGlowFalloff(280, 320);
    expect(mid).toBeGreaterThan(far);
    expect(far).toBeGreaterThan(0);
    expect(computeGlowFalloff(320, 320)).toBe(0);
    expect(computeGlowFalloff(500, 320)).toBe(0);
  });
});

describe("HexagonalVault & Backdrop markup", () => {
  it("renders a pointer-transparent decorative canvas with default and custom props", () => {
    expect(HEX_VAULT_DEFAULTS.backgroundColor).toBe("#080B10");

    const html = renderToStaticMarkup(
      <HexagonalVault
        backgroundColor="#080B10"
        hexagonSize={40}
        gridLineColor="#263242"
        glowColor="#B8ECFA"
        glowRadius={280}
        glowIntensity={0.65}
        animationSpeed={0.12}
        className="opacity-95"
      />,
    );

    expect(html).toContain("<canvas");
    expect(html).toContain('aria-hidden="true"');
    expect(html).toContain('data-testid="hexagonal-vault-canvas"');
    expect(html).toContain("pointer-events-none");
    expect(html).toContain("opacity-95");
  });

  it("integrates HexagonalVault cleanly inside fixed Backdrop behind foreground content", () => {
    const backdropHtml = renderToStaticMarkup(<Backdrop />);
    expect(backdropHtml).toContain("fixed inset-0 z-0");
    expect(backdropHtml).toContain("pointer-events-none");
    expect(backdropHtml).toContain('data-testid="hexagonal-vault-canvas"');
  });
});
