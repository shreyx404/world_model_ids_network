import { useEffect, useRef } from "react";

export interface HexagonalVaultProps {
  /** Base canvas background fill color (default: near-black charcoal #080B10). */
  backgroundColor?: string;
  /** Circumradius of each regular hexagon in CSS pixels (default: 36). */
  hexagonSize?: number;
  /** Subtle baseline color for hexagon outlines (default: muted slate #263242). */
  gridLineColor?: string;
  /** Cool-white / cyan illumination color around the cursor (default: #B8ECFA). */
  glowColor?: string;
  /** Radius of the soft radial illumination field in CSS pixels (default: 320). */
  glowRadius?: number;
  /** Peak intensity multiplier for radial border and surface illumination (default: 0.75). */
  glowIntensity?: number;
  /** Smoothing factor per 60fps frame for cursor interpolation (0.01 - 1, default: 0.1). */
  animationSpeed?: number;
  /** Optional utility classes merged onto the canvas element. */
  className?: string;
}

export type RgbTuple = readonly [number, number, number];

export interface HexCenter {
  x: number;
  y: number;
}

export const HEX_VAULT_DEFAULTS = {
  backgroundColor: "#080B10",
  hexagonSize: 36,
  gridLineColor: "#263242",
  glowColor: "#B8ECFA",
  glowRadius: 320,
  glowIntensity: 0.75,
  animationSpeed: 0.1,
} as const;

const DEFAULT_GRID_RGB: RgbTuple = [38, 50, 66];
const DEFAULT_GLOW_RGB: RgbTuple = [184, 236, 250];

/** Parse #RGB, #RRGGBB, or rgb()/rgba() strings once when props update. */
export function parseRgb(color: string, fallback: RgbTuple): RgbTuple {
  const trimmed = color.trim();
  if (trimmed.startsWith("#")) {
    const hex = trimmed.slice(1);
    if (hex.length === 3) {
      const r = Number.parseInt(hex[0] + hex[0], 16);
      const g = Number.parseInt(hex[1] + hex[1], 16);
      const b = Number.parseInt(hex[2] + hex[2], 16);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        return [r, g, b];
      }
    } else if (hex.length >= 6) {
      const r = Number.parseInt(hex.slice(0, 2), 16);
      const g = Number.parseInt(hex.slice(2, 4), 16);
      const b = Number.parseInt(hex.slice(4, 6), 16);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        return [r, g, b];
      }
    }
    return fallback;
  }

  const match = trimmed.match(/rgba?\(\s*(\d+)\s*[,\s]\s*(\d+)\s*[,\s]\s*(\d+)/i);
  if (match) {
    const r = Math.min(255, Math.max(0, Number(match[1])));
    const g = Math.min(255, Math.max(0, Number(match[2])));
    const b = Math.min(255, Math.max(0, Number(match[3])));
    return [r, g, b];
  }

  return fallback;
}

/** Precompute vertex offsets for a pointy-top regular hexagon of given circumradius. */
export function buildVertexOffsets(radius: number): ReadonlyArray<readonly [number, number]> {
  const offsets: Array<readonly [number, number]> = [];
  for (let i = 0; i < 6; i += 1) {
    const angle = (Math.PI / 3) * i - Math.PI / 6;
    offsets.push([radius * Math.cos(angle), radius * Math.sin(angle)]);
  }
  return offsets;
}

/** Generate seamless full-bleed centers covering the viewport including edges. */
export function computeHexGrid(width: number, height: number, hexRadius: number): HexCenter[] {
  const safeRadius = Math.max(12, hexRadius);
  const horizStep = Math.sqrt(3) * safeRadius;
  const vertStep = 1.5 * safeRadius;
  const cols = Math.ceil(Math.max(1, width) / horizStep) + 3;
  const rows = Math.ceil(Math.max(1, height) / vertStep) + 3;

  const centers: HexCenter[] = [];
  for (let row = -1; row < rows; row += 1) {
    const cy = row * vertStep;
    const xOffset = (row & 1) !== 0 ? horizStep * 0.5 : 0;
    for (let col = -1; col < cols; col += 1) {
      centers.push({
        x: col * horizStep + xOffset,
        y: cy,
      });
    }
  }
  return centers;
}

/** Smooth normalized radial falloff in [0, 1] with zero abrupt ring edges. */
export function computeGlowFalloff(distance: number, glowRadius: number): number {
  if (glowRadius <= 0 || distance >= glowRadius) {
    return 0;
  }
  const linear = Math.max(0, 1 - Math.max(0, distance) / glowRadius);
  return linear * linear * (1.2 - 0.2 * linear);
}

function traceHexagon(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  offsets: ReadonlyArray<readonly [number, number]>,
) {
  ctx.moveTo(cx + offsets[0][0], cy + offsets[0][1]);
  for (let i = 1; i < 6; i += 1) {
    ctx.lineTo(cx + offsets[i][0], cy + offsets[i][1]);
  }
  ctx.closePath();
}

/**
 * Custom Canvas-rendered Hexagonal Vault background with smooth, eased
 * cursor-reactive radial illumination and zero per-frame React re-renders.
 */
export function HexagonalVault({
  backgroundColor = HEX_VAULT_DEFAULTS.backgroundColor,
  hexagonSize = HEX_VAULT_DEFAULTS.hexagonSize,
  gridLineColor = HEX_VAULT_DEFAULTS.gridLineColor,
  glowColor = HEX_VAULT_DEFAULTS.glowColor,
  glowRadius = HEX_VAULT_DEFAULTS.glowRadius,
  glowIntensity = HEX_VAULT_DEFAULTS.glowIntensity,
  animationSpeed = HEX_VAULT_DEFAULTS.animationSpeed,
  className = "",
}: HexagonalVaultProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    const safeRadius = Math.max(12, hexagonSize);
    const safeGlowRadius = Math.max(40, glowRadius);
    const safeIntensity = Math.max(0, Math.min(1.5, glowIntensity));
    const safeSpeed = Math.max(0.01, Math.min(1, animationSpeed));

    const [gridR, gridG, gridB] = parseRgb(gridLineColor, DEFAULT_GRID_RGB);
    const [glowR, glowG, glowB] = parseRgb(glowColor, DEFAULT_GLOW_RGB);
    const baseStrokeStyle = `rgba(${gridR}, ${gridG}, ${gridB}, 0.52)`;

    // Slightly inset stroke radius leaves a crisp hairline gap for dimensional bevel depth.
    const outerOffsets = buildVertexOffsets(safeRadius - 0.65);

    const motionQuery =
      typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;
    const coarsePointerQuery =
      typeof window.matchMedia === "function"
        ? window.matchMedia("(pointer: coarse)")
        : null;

    let reducedMotion = motionQuery?.matches ?? false;
    let isCoarsePointer = coarsePointerQuery?.matches ?? false;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let hexCenters: HexCenter[] = [];

    let targetX = 0;
    let targetY = 0;
    let currentX = 0;
    let currentY = 0;
    let targetVisibility = 0;
    let currentVisibility = 0;

    let rafId: number | null = null;
    let lastTimestamp = 0;
    let isUnmounted = false;

    const rebuildGrid = () => {
      const parent = canvas.parentElement;
      const nextWidth = Math.max(1, parent?.clientWidth ?? window.innerWidth);
      const nextHeight = Math.max(1, parent?.clientHeight ?? window.innerHeight);
      dpr = Math.min(window.devicePixelRatio || 1, 2);

      width = nextWidth;
      height = nextHeight;

      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;

      if (currentX === 0 && currentY === 0) {
        currentX = width * 0.5;
        currentY = height * 0.36;
        targetX = currentX;
        targetY = currentY;
      }

      hexCenters = computeHexGrid(width, height, safeRadius);
    };

    const drawFrame = () => {
      if (width <= 0 || height <= 0) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = backgroundColor;
      ctx.fillRect(0, 0, width, height);

      const effectiveGlow = reducedMotion
        ? 0
        : currentVisibility * safeIntensity;

      // Soft ambient illumination pool underneath the hexagonal grid.
      if (effectiveGlow > 0.004) {
        const ambientGrad = ctx.createRadialGradient(
          currentX,
          currentY,
          0,
          currentX,
          currentY,
          safeGlowRadius * 1.15,
        );
        ambientGrad.addColorStop(
          0,
          `rgba(${glowR}, ${glowG}, ${glowB}, ${(0.11 * effectiveGlow).toFixed(4)})`,
        );
        ambientGrad.addColorStop(
          0.45,
          `rgba(${glowR}, ${glowG}, ${glowB}, ${(0.04 * effectiveGlow).toFixed(4)})`,
        );
        ambientGrad.addColorStop(1, `rgba(${glowR}, ${glowG}, ${glowB}, 0)`);
        ctx.fillStyle = ambientGrad;
        ctx.fillRect(0, 0, width, height);
      }

      // Base hexagonal grid drawn in one batched path for minimal Canvas overhead.
      ctx.beginPath();
      for (let i = 0; i < hexCenters.length; i += 1) {
        const hex = hexCenters[i];
        traceHexagon(ctx, hex.x, hex.y, outerOffsets);
      }
      ctx.lineWidth = 1;
      ctx.strokeStyle = baseStrokeStyle;
      ctx.stroke();

      // Local cursor-lit hexagons: subtle cool surface fill + glowing architectural border.
      if (effectiveGlow > 0.004) {
        const maxRadius = safeGlowRadius + safeRadius;
        const maxRadiusSq = maxRadius * maxRadius;

        for (let i = 0; i < hexCenters.length; i += 1) {
          const hex = hexCenters[i];
          const dx = hex.x - currentX;
          const dy = hex.y - currentY;
          const distSq = dx * dx + dy * dy;
          if (distSq >= maxRadiusSq) continue;

          const dist = Math.sqrt(distSq);
          const falloff = computeGlowFalloff(dist, safeGlowRadius);
          if (falloff <= 0) continue;

          const surfaceAlpha = 0.075 * falloff * effectiveGlow;
          const borderAlpha = 0.58 * falloff * effectiveGlow;

          ctx.beginPath();
          traceHexagon(ctx, hex.x, hex.y, outerOffsets);
          ctx.fillStyle = `rgba(${glowR}, ${glowG}, ${glowB}, ${surfaceAlpha.toFixed(4)})`;
          ctx.fill();
          ctx.lineWidth = 1 + 0.45 * falloff;
          ctx.strokeStyle = `rgba(${glowR}, ${glowG}, ${glowB}, ${borderAlpha.toFixed(4)})`;
          ctx.stroke();
        }
      }
    };

    const stopLoop = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      lastTimestamp = 0;
    };

    const tick = (timestamp: number) => {
      rafId = null;
      if (isUnmounted) return;

      const dt =
        lastTimestamp > 0
          ? Math.min(0.05, Math.max(0.001, (timestamp - lastTimestamp) / 1000))
          : 1 / 60;
      lastTimestamp = timestamp;

      // Frame-rate independent exponential smoothing toward cursor target.
      const factor = 1 - Math.pow(1 - safeSpeed, dt * 60);
      const visibilityFactor = 1 - Math.pow(1 - Math.min(0.2, safeSpeed * 0.9), dt * 60);

      currentX += (targetX - currentX) * factor;
      currentY += (targetY - currentY) * factor;
      currentVisibility += (targetVisibility - currentVisibility) * visibilityFactor;

      if (Math.abs(targetVisibility - currentVisibility) < 0.002) {
        currentVisibility = targetVisibility;
      }

      drawFrame();

      const positionSettled =
        Math.abs(targetX - currentX) < 0.35 && Math.abs(targetY - currentY) < 0.35;
      const visibilitySettled = currentVisibility === targetVisibility;

      if (!reducedMotion && (!positionSettled || !visibilitySettled)) {
        rafId = requestAnimationFrame(tick);
      } else {
        lastTimestamp = 0;
      }
    };

    const scheduleLoop = () => {
      if (isUnmounted) return;
      if (reducedMotion) {
        drawFrame();
        return;
      }
      if (rafId === null) {
        rafId = requestAnimationFrame(tick);
      }
    };

    const handlePointerMove = (event: PointerEvent) => {
      if (reducedMotion || isCoarsePointer || event.pointerType === "touch") {
        return;
      }
      const rect = canvas.getBoundingClientRect();
      targetX = event.clientX - rect.left;
      targetY = event.clientY - rect.top;

      // Snap initial entry coordinate if glow was completely faded out so beam enters at pointer.
      if (currentVisibility < 0.01) {
        currentX = targetX;
        currentY = targetY;
      }

      targetVisibility = 1;
      scheduleLoop();
    };

    const handlePointerLeave = () => {
      targetVisibility = 0;
      scheduleLoop();
    };

    const handleResize = () => {
      rebuildGrid();
      drawFrame();
    };

    const handleMotionChange = (event: MediaQueryListEvent) => {
      reducedMotion = event.matches;
      if (reducedMotion) {
        stopLoop();
        targetVisibility = 0;
        currentVisibility = 0;
      }
      drawFrame();
    };

    const handleCoarseChange = (event: MediaQueryListEvent) => {
      isCoarsePointer = event.matches;
      if (isCoarsePointer) {
        targetVisibility = 0;
        scheduleLoop();
      }
    };

    rebuildGrid();
    drawFrame();

    window.addEventListener("pointermove", handlePointerMove, { passive: true });
    document.addEventListener("mouseleave", handlePointerLeave);
    window.addEventListener("blur", handlePointerLeave);
    window.addEventListener("resize", handleResize, { passive: true });

    motionQuery?.addEventListener("change", handleMotionChange);
    coarsePointerQuery?.addEventListener("change", handleCoarseChange);

    const resizeObserver =
      typeof ResizeObserver !== "undefined" && canvas.parentElement
        ? new ResizeObserver(() => handleResize())
        : null;
    if (resizeObserver && canvas.parentElement) {
      resizeObserver.observe(canvas.parentElement);
    }

    return () => {
      isUnmounted = true;
      stopLoop();
      window.removeEventListener("pointermove", handlePointerMove);
      document.removeEventListener("mouseleave", handlePointerLeave);
      window.removeEventListener("blur", handlePointerLeave);
      window.removeEventListener("resize", handleResize);
      motionQuery?.removeEventListener("change", handleMotionChange);
      coarsePointerQuery?.removeEventListener("change", handleCoarseChange);
      resizeObserver?.disconnect();
    };
  }, [
    animationSpeed,
    backgroundColor,
    glowColor,
    glowIntensity,
    glowRadius,
    gridLineColor,
    hexagonSize,
  ]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      data-testid="hexagonal-vault-canvas"
      className={`pointer-events-none block h-full w-full ${className}`.trim()}
    />
  );
}
