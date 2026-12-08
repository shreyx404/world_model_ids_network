import { useEffect, useRef } from "react";

export interface CircuitFlashBackgroundProps {
  /** Color theme adapting surface, dot matrix, traces, vignette, and HUD contrast. */
  theme?: "dark" | "light";
  /** Base canvas background fill color (defaults based on theme). */
  backgroundColor?: string;
  /** Spacing between dot-matrix grid points in CSS px (default: 24). */
  dotSpacing?: number;
  /** Primary accent color for flashes, rays, and tracking brackets (defaults based on theme). */
  accentColor?: string;
  /** Dot color for baseline and highlighted matrix points (defaults based on theme). */
  dotColor?: string;
  /** Radius of cursor illumination field in CSS px (default: 220). */
  cursorRadius?: number;
  /** Disable subtle telemetry coordinate & sector HUD labels if desired (default: true). */
  showTelemetryHud?: boolean;
  /** Optional className merged on root fixed/absolute wrapper. */
  className?: string;
}

type RgbTuple = readonly [number, number, number];

interface DotPoint {
  x: number;
  y: number;
  col: number;
  row: number;
  baseAlpha: number;
}

interface TracePath {
  points: ReadonlyArray<readonly [number, number]>;
  length: number;
  pulseOffset: number;
  pulseSpeed: number;
}

interface TrackerBox {
  x: number;
  y: number;
  targetX: number;
  targetY: number;
  w: number;
  h: number;
  holdUntil: number;
  id: string;
}

const DEFAULT_ACCENT_RGB: RgbTuple = [103, 213, 235];
const DEFAULT_DOT_RGB: RgbTuple = [216, 236, 246];

function parseHexOrRgb(color: string, fallback: RgbTuple): RgbTuple {
  const trimmed = color.trim();
  if (trimmed.startsWith("#")) {
    const hex = trimmed.slice(1);
    if (hex.length === 3) {
      const r = Number.parseInt(hex[0] + hex[0], 16);
      const g = Number.parseInt(hex[1] + hex[1], 16);
      const b = Number.parseInt(hex[2] + hex[2], 16);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) return [r, g, b];
    } else if (hex.length >= 6) {
      const r = Number.parseInt(hex.slice(0, 2), 16);
      const g = Number.parseInt(hex.slice(2, 4), 16);
      const b = Number.parseInt(hex.slice(4, 6), 16);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) return [r, g, b];
    }
    return fallback;
  }
  const match = trimmed.match(/rgba?\(\s*(\d+)\s*[,\s]\s*(\d+)\s*[,\s]\s*(\d+)/i);
  if (match) {
    return [
      Math.min(255, Math.max(0, Number(match[1]))),
      Math.min(255, Math.max(0, Number(match[2]))),
      Math.min(255, Math.max(0, Number(match[3]))),
    ];
  }
  return fallback;
}

/** Deterministic pseudo-random float in [0, 1) from integer grid coordinates. */
function hash2d(x: number, y: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

/** Format non-negative integer with fixed 4-digit zero padding for HUD readouts. */
function pad4(value: number): string {
  const clamped = Math.max(0, Math.min(9999, Math.round(value)));
  return String(clamped).padStart(4, "0");
}

function buildCircuitTraces(width: number, height: number, spacing: number): TracePath[] {
  const traces: TracePath[] = [];
  const cols = Math.max(4, Math.floor(width / spacing));
  const rows = Math.max(4, Math.floor(height / spacing));
  const traceCount = Math.min(14, Math.max(6, Math.round((width * height) / 145000)));

  for (let i = 0; i < traceCount; i += 1) {
    const startCol = Math.floor(hash2d(i + 1, 7) * (cols - 3)) + 1;
    const startRow = Math.floor(hash2d(i + 1, 19) * (rows - 3)) + 1;
    const horizFirst = hash2d(i, 31) > 0.5;
    const run1 = (3 + Math.floor(hash2d(i + 3, 41) * 7)) * (hash2d(i, 53) > 0.5 ? 1 : -1);
    const chamfer = (1 + Math.floor(hash2d(i + 5, 61) * 2)) * (hash2d(i, 71) > 0.5 ? 1 : -1);
    const run2 = (2 + Math.floor(hash2d(i + 7, 83) * 5)) * (hash2d(i, 97) > 0.5 ? 1 : -1);

    const p0: readonly [number, number] = [startCol * spacing, startRow * spacing];
    const p1: readonly [number, number] = horizFirst
      ? [p0[0] + run1 * spacing, p0[1]]
      : [p0[0], p0[1] + run1 * spacing];
    const p2: readonly [number, number] = [
      p1[0] + chamfer * spacing,
      p1[1] + (horizFirst ? chamfer : -chamfer) * spacing,
    ];
    const p3: readonly [number, number] = horizFirst
      ? [p2[0], p2[1] + run2 * spacing]
      : [p2[0] + run2 * spacing, p2[1]];

    const pts = [p0, p1, p2, p3];
    let totalLen = 0;
    for (let k = 1; k < pts.length; k += 1) {
      totalLen += Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]);
    }

    traces.push({
      points: pts,
      length: Math.max(1, totalLen),
      pulseOffset: hash2d(i, 113) * 1000,
      pulseSpeed: 38 + hash2d(i, 127) * 44,
    });
  }

  return traces;
}

function pointAlongTrace(trace: TracePath, distance: number): readonly [number, number] {
  let remaining = distance;
  const pts = trace.points;
  for (let i = 1; i < pts.length; i += 1) {
    const [x1, y1] = pts[i - 1];
    const [x2, y2] = pts[i];
    const segLen = Math.hypot(x2 - x1, y2 - y1);
    if (remaining <= segLen && segLen > 0) {
      const t = remaining / segLen;
      return [x1 + (x2 - x1) * t, y1 + (y2 - y1) * t];
    }
    remaining -= segLen;
  }
  return pts[pts.length - 1];
}

function drawCornerBrackets(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  tickLen: number,
) {
  // Top-left
  ctx.moveTo(x, y + tickLen);
  ctx.lineTo(x, y);
  ctx.lineTo(x + tickLen, y);
  // Top-right
  ctx.moveTo(x + w - tickLen, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + tickLen);
  // Bottom-right
  ctx.moveTo(x + w, y + h - tickLen);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w - tickLen, y + h);
  // Bottom-left
  ctx.moveTo(x + tickLen, y + h);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + h - tickLen);
}

/**
 * Custom Circuit Flash animated background:
 * dot-matrix depth field, chamfered PCB traces with occasional pulse packets,
 * sweeping light rays, autonomous tracking boxes illuminating underlying dots,
 * eased cursor illumination, and zero-rerender DOM coordinate readouts.
 */
export function CircuitFlashBackground({
  theme = "dark",
  backgroundColor,
  dotSpacing = 24,
  accentColor,
  dotColor,
  cursorRadius = 220,
  showTelemetryHud = true,
  className = "",
}: CircuitFlashBackgroundProps) {
  const isLight = theme === "light";
  const resolvedBg = backgroundColor ?? (isLight ? "#F3F6FA" : "#05070A");
  const resolvedAccent = accentColor ?? (isLight ? "#0E7490" : "#67D5EB");
  const resolvedDot = dotColor ?? (isLight ? "#647B94" : "#D8ECF6");

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const cursorHudRef = useRef<HTMLSpanElement | null>(null);
  const trackerHudRef = useRef<HTMLSpanElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    const safeSpacing = Math.max(14, Math.min(48, dotSpacing));
    const safeCursorRadius = Math.max(60, cursorRadius);
    const [accR, accG, accB] = parseHexOrRgb(resolvedAccent, DEFAULT_ACCENT_RGB);
    const [dotR, dotG, dotB] = parseHexOrRgb(resolvedDot, DEFAULT_DOT_RGB);

    const motionQuery =
      typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;
    const coarseQuery =
      typeof window.matchMedia === "function"
        ? window.matchMedia("(pointer: coarse)")
        : null;

    let reducedMotion = motionQuery?.matches ?? false;
    let isCoarsePointer = coarseQuery?.matches ?? false;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let dots: DotPoint[] = [];
    let traces: TracePath[] = [];
    let trackers: TrackerBox[] = [];

    let targetMouseX = 0;
    let targetMouseY = 0;
    let smoothMouseX = 0;
    let smoothMouseY = 0;
    let targetMouseActive = 0;
    let smoothMouseActive = 0;

    let rafId: number | null = null;
    let lastTimestamp = 0;
    let lastHudUpdate = 0;
    let isUnmounted = false;

    const pickSectorTarget = (box: TrackerBox, nowSec: number, seedOffset: number) => {
      const margin = safeSpacing * 2;
      const usableW = Math.max(safeSpacing * 4, width - box.w - margin * 2);
      const usableH = Math.max(safeSpacing * 4, height - box.h - margin * 2);
      const rx = hash2d(Math.floor(nowSec * 3.1) + seedOffset, box.x * 0.03 + 11);
      const ry = hash2d(box.y * 0.03 + 23, Math.floor(nowSec * 2.7) + seedOffset);
      // Snap tracker destinations cleanly to dot-matrix intersections.
      box.targetX = Math.round((margin + rx * usableW) / safeSpacing) * safeSpacing;
      box.targetY = Math.round((margin + ry * usableH) / safeSpacing) * safeSpacing;
      box.holdUntil = nowSec + 2.4 + hash2d(seedOffset, nowSec) * 2.2;
    };

    const rebuildScene = () => {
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

      if (smoothMouseX === 0 && smoothMouseY === 0) {
        smoothMouseX = width * 0.5;
        smoothMouseY = height * 0.45;
        targetMouseX = smoothMouseX;
        targetMouseY = smoothMouseY;
      }

      const cols = Math.ceil(width / safeSpacing) + 1;
      const rows = Math.ceil(height / safeSpacing) + 1;
      const nextDots: DotPoint[] = [];
      for (let row = 0; row < rows; row += 1) {
        const y = row * safeSpacing + safeSpacing * 0.5;
        for (let col = 0; col < cols; col += 1) {
          const x = col * safeSpacing + safeSpacing * 0.5;
          // Subtle stratified depth variation across dots.
          const seed = hash2d(col, row);
          const baseAlpha = seed > 0.86 ? 0.22 : seed > 0.45 ? 0.12 : 0.065;
          nextDots.push({ x, y, col, row, baseAlpha });
        }
      }
      dots = nextDots;
      traces = buildCircuitTraces(width, height, safeSpacing);

      const boxSizeA = safeSpacing * 5;
      const boxSizeB = safeSpacing * 4;
      trackers = [
        {
          id: "TRK-A",
          x: Math.round((width * 0.16) / safeSpacing) * safeSpacing,
          y: Math.round((height * 0.24) / safeSpacing) * safeSpacing,
          targetX: Math.round((width * 0.16) / safeSpacing) * safeSpacing,
          targetY: Math.round((height * 0.24) / safeSpacing) * safeSpacing,
          w: boxSizeA,
          h: boxSizeA * 0.72,
          holdUntil: 1.5,
        },
        {
          id: "TRK-B",
          x: Math.round((width * 0.74) / safeSpacing) * safeSpacing,
          y: Math.round((height * 0.62) / safeSpacing) * safeSpacing,
          targetX: Math.round((width * 0.74) / safeSpacing) * safeSpacing,
          targetY: Math.round((height * 0.62) / safeSpacing) * safeSpacing,
          w: boxSizeB,
          h: boxSizeB,
          holdUntil: 2.8,
        },
      ];
    };

    const updateHudText = (nowMs: number) => {
      if (!showTelemetryHud || nowMs - lastHudUpdate < 55) return;
      lastHudUpdate = nowMs;

      if (cursorHudRef.current) {
        const cx = smoothMouseActive > 0.05 ? smoothMouseX : trackers[0]?.x ?? 0;
        const cy = smoothMouseActive > 0.05 ? smoothMouseY : trackers[0]?.y ?? 0;
        const mode = smoothMouseActive > 0.05 ? "CURSOR" : "SCAN ACTIVE";
        cursorHudRef.current.textContent = `${mode} · X: ${pad4(cx)} Y: ${pad4(cy)}`;
      }
      if (trackerHudRef.current && trackers.length > 0) {
        const primary = trackers[0];
        const secX = Math.max(0, Math.round(primary.x / safeSpacing));
        const secY = Math.max(0, Math.round(primary.y / safeSpacing));
        trackerHudRef.current.textContent = `SCAN ACTIVE · ${primary.id} [${String(secX).padStart(2, "0")}:${String(secY).padStart(2, "0")}]`;
      }
    };

    const drawFrame = (timeSec: number) => {
      if (width <= 0 || height <= 0) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = resolvedBg;
      ctx.fillRect(0, 0, width, height);

      // Subtle atmospheric center-top glow for architectural depth.
      const bgGrad = ctx.createRadialGradient(
        width * 0.5,
        height * 0.35,
        0,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.75,
      );
      bgGrad.addColorStop(0, `rgba(${accR}, ${accG}, ${accB}, ${isLight ? 0.055 : 0.045})`);
      bgGrad.addColorStop(0.55, `rgba(${accR}, ${accG}, ${accB}, ${isLight ? 0.018 : 0.012})`);
      bgGrad.addColorStop(1, isLight ? "rgba(243, 246, 250, 0)" : "rgba(5, 7, 10, 0)");
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, width, height);

      // Subtle moving telemetry light ray sweeping smoothly across the matrix.
      if (!reducedMotion) {
        const rayX = ((timeSec * 42) % (width + 520)) - 260;
        const rayGrad = ctx.createLinearGradient(rayX - 160, 0, rayX + 160, height * 0.45);
        rayGrad.addColorStop(0, `rgba(${accR}, ${accG}, ${accB}, 0)`);
        rayGrad.addColorStop(0.5, `rgba(${accR}, ${accG}, ${accB}, ${isLight ? 0.045 : 0.032})`);
        rayGrad.addColorStop(1, `rgba(${accR}, ${accG}, ${accB}, 0)`);
        ctx.fillStyle = rayGrad;
        ctx.fillRect(0, 0, width, height);
      }

      // Faint chamfered circuit traces + restrained traveling flash pulses.
      ctx.lineWidth = 1;
      for (let i = 0; i < traces.length; i += 1) {
        const trace = traces[i];
        const pts = trace.points;

        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let k = 1; k < pts.length; k += 1) {
          ctx.lineTo(pts[k][0], pts[k][1]);
        }
        ctx.strokeStyle = `rgba(${accR}, ${accG}, ${accB}, ${isLight ? 0.14 : 0.065})`;
        ctx.stroke();

        // Subtle terminal node pads at start/end of trace.
        ctx.fillStyle = `rgba(${accR}, ${accG}, ${accB}, ${isLight ? 0.24 : 0.14})`;
        ctx.fillRect(pts[0][0] - 1.5, pts[0][1] - 1.5, 3, 3);
        ctx.fillRect(pts[pts.length - 1][0] - 1.5, pts[pts.length - 1][1] - 1.5, 3, 3);

        if (!reducedMotion) {
          const cycleLen = trace.length * 3.4;
          const dist = (timeSec * trace.pulseSpeed + trace.pulseOffset) % cycleLen;
          if (dist <= trace.length) {
            const [px, py] = pointAlongTrace(trace, dist);
            const pulseGrad = ctx.createRadialGradient(px, py, 0, px, py, 16);
            pulseGrad.addColorStop(0, `rgba(${accR}, ${accG}, ${accB}, ${isLight ? 0.45 : 0.52})`);
            pulseGrad.addColorStop(1, `rgba(${accR}, ${accG}, ${accB}, 0)`);
            ctx.fillStyle = pulseGrad;
            ctx.beginPath();
            ctx.arc(px, py, 16, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }

      // Soft cursor radial light pool under dots.
      const cursorActive = !reducedMotion && smoothMouseActive > 0.008;
      if (cursorActive) {
        const cGrad = ctx.createRadialGradient(
          smoothMouseX,
          smoothMouseY,
          0,
          smoothMouseX,
          smoothMouseY,
          safeCursorRadius,
        );
        cGrad.addColorStop(0, `rgba(${accR}, ${accG}, ${accB}, ${((isLight ? 0.1 : 0.08) * smoothMouseActive).toFixed(4)})`);
        cGrad.addColorStop(0.55, `rgba(${accR}, ${accG}, ${accB}, ${((isLight ? 0.035 : 0.025) * smoothMouseActive).toFixed(4)})`);
        cGrad.addColorStop(1, `rgba(${accR}, ${accG}, ${accB}, 0)`);
        ctx.fillStyle = cGrad;
        ctx.fillRect(0, 0, width, height);
      }

      // Dot-matrix field with subtle scan, tracker highlight, and cursor illumination.
      const cursorRadSq = safeCursorRadius * safeCursorRadius;
      const scanY = reducedMotion ? -9999 : ((timeSec * 56) % (height + 160)) - 80;
      const baseScale = isLight ? 1.8 : 1;

      for (let i = 0; i < dots.length; i += 1) {
        const dot = dots[i];
        let alpha = dot.baseAlpha * baseScale;
        let cyanMix = 0;

        // Restrained horizontal sweep shimmer across the matrix.
        const dyScan = Math.abs(dot.y - scanY);
        if (dyScan < 44) {
          const scanBoost = (1 - dyScan / 44) * 0.14;
          alpha += scanBoost;
          cyanMix = Math.max(cyanMix, (1 - dyScan / 44) * 0.45);
        }

        // Autonomous tracking boxes gently brighten dots inside their scan frame.
        for (let t = 0; t < trackers.length; t += 1) {
          const box = trackers[t];
          if (
            dot.x >= box.x &&
            dot.x <= box.x + box.w &&
            dot.y >= box.y &&
            dot.y <= box.y + box.h
          ) {
            alpha += 0.24;
            cyanMix = Math.max(cyanMix, 0.72);
          }
        }

        // Cursor light field smoothly illuminates nearby matrix dots.
        if (cursorActive) {
          const dx = dot.x - smoothMouseX;
          const dy = dot.y - smoothMouseY;
          const distSq = dx * dx + dy * dy;
          if (distSq < cursorRadSq) {
            const falloff = 1 - Math.sqrt(distSq) / safeCursorRadius;
            const eased = falloff * falloff;
            alpha += 0.56 * eased * smoothMouseActive;
            cyanMix = Math.max(cyanMix, 0.9 * eased * smoothMouseActive);
          }
        }

        const r = Math.round(dotR + (accR - dotR) * cyanMix);
        const g = Math.round(dotG + (accG - dotG) * cyanMix);
        const b = Math.round(dotB + (accB - dotB) * cyanMix);
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${Math.min(0.92, alpha).toFixed(3)})`;
        const size = cyanMix > 0.35 ? 2 : 1.4;
        ctx.fillRect(dot.x - size * 0.5, dot.y - size * 0.5, size, size);
      }

      // Render precision tracking boxes and tiny sector tags.
      ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
      for (let t = 0; t < trackers.length; t += 1) {
        const box = trackers[t];
        const pulse = reducedMotion ? 0.28 : 0.22 + 0.12 * Math.sin(timeSec * 2.2 + t * 1.7);

        ctx.fillStyle = `rgba(${accR}, ${accG}, ${accB}, 0.025)`;
        ctx.fillRect(box.x, box.y, box.w, box.h);

        ctx.strokeStyle = `rgba(${accR}, ${accG}, ${accB}, 0.11)`;
        ctx.lineWidth = 1;
        ctx.strokeRect(box.x + 0.5, box.y + 0.5, box.w - 1, box.h - 1);

        ctx.beginPath();
        drawCornerBrackets(ctx, box.x + 0.5, box.y + 0.5, box.w - 1, box.h - 1, 9);
        ctx.strokeStyle = `rgba(${accR}, ${accG}, ${accB}, ${pulse.toFixed(3)})`;
        ctx.lineWidth = 1.25;
        ctx.stroke();

        ctx.fillStyle = `rgba(${accR}, ${accG}, ${accB}, ${(pulse + 0.16).toFixed(3)})`;
        ctx.fillText(box.id, box.x + 6, box.y - 5);
      }

      // Minimal restrained cursor crosshair reticle when cursor is inside viewport.
      if (cursorActive) {
        ctx.strokeStyle = `rgba(${accR}, ${accG}, ${accB}, ${(0.28 * smoothMouseActive).toFixed(3)})`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(smoothMouseX - 10, smoothMouseY);
        ctx.lineTo(smoothMouseX - 3, smoothMouseY);
        ctx.moveTo(smoothMouseX + 3, smoothMouseY);
        ctx.lineTo(smoothMouseX + 10, smoothMouseY);
        ctx.moveTo(smoothMouseX, smoothMouseY - 10);
        ctx.lineTo(smoothMouseX, smoothMouseY - 3);
        ctx.moveTo(smoothMouseX, smoothMouseY + 3);
        ctx.lineTo(smoothMouseX, smoothMouseY + 10);
        ctx.stroke();
      }
    };

    const tick = (nowMs: number) => {
      if (isUnmounted || reducedMotion) return;

      const dt =
        lastTimestamp > 0
          ? Math.min(0.05, Math.max(0.001, (nowMs - lastTimestamp) / 1000))
          : 1 / 60;
      lastTimestamp = nowMs;
      const timeSec = nowMs / 1000;

      // Eased cursor interpolation.
      const ptrEase = 1 - Math.pow(1 - 0.12, dt * 60);
      const visEase = 1 - Math.pow(1 - 0.08, dt * 60);
      smoothMouseX += (targetMouseX - smoothMouseX) * ptrEase;
      smoothMouseY += (targetMouseY - smoothMouseY) * ptrEase;
      smoothMouseActive += (targetMouseActive - smoothMouseActive) * visEase;
      if (Math.abs(targetMouseActive - smoothMouseActive) < 0.003) {
        smoothMouseActive = targetMouseActive;
      }

      // Smooth tracker sector transitions.
      const boxEase = 1 - Math.pow(1 - 0.035, dt * 60);
      for (let t = 0; t < trackers.length; t += 1) {
        const box = trackers[t];
        box.x += (box.targetX - box.x) * boxEase;
        box.y += (box.targetY - box.y) * boxEase;
        const settled =
          Math.abs(box.targetX - box.x) < 1 && Math.abs(box.targetY - box.y) < 1;
        if (settled && timeSec >= box.holdUntil) {
          pickSectorTarget(box, timeSec, (t + 1) * 17);
        }
      }

      drawFrame(timeSec);
      updateHudText(nowMs);
      rafId = requestAnimationFrame(tick);
    };

    const startLoop = () => {
      if (isUnmounted) return;
      if (reducedMotion) {
        drawFrame(0);
        updateHudText(performance.now());
        return;
      }
      if (rafId === null) {
        rafId = requestAnimationFrame(tick);
      }
    };

    const stopLoop = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      lastTimestamp = 0;
    };

    const handlePointerMove = (event: PointerEvent) => {
      if (reducedMotion || isCoarsePointer || event.pointerType === "touch") return;
      const rect = canvas.getBoundingClientRect();
      targetMouseX = event.clientX - rect.left;
      targetMouseY = event.clientY - rect.top;
      if (smoothMouseActive < 0.02) {
        smoothMouseX = targetMouseX;
        smoothMouseY = targetMouseY;
      }
      targetMouseActive = 1;
    };

    const handlePointerLeave = () => {
      targetMouseActive = 0;
    };

    const handleResize = () => {
      rebuildScene();
      drawFrame(performance.now() / 1000);
    };

    const handleMotionChange = (event: MediaQueryListEvent) => {
      reducedMotion = event.matches;
      if (reducedMotion) {
        stopLoop();
        targetMouseActive = 0;
        smoothMouseActive = 0;
        drawFrame(0);
      } else {
        startLoop();
      }
    };

    const handleCoarseChange = (event: MediaQueryListEvent) => {
      isCoarsePointer = event.matches;
      if (isCoarsePointer) {
        targetMouseActive = 0;
      }
    };

    rebuildScene();
    startLoop();

    window.addEventListener("pointermove", handlePointerMove, { passive: true });
    document.addEventListener("mouseleave", handlePointerLeave);
    window.addEventListener("blur", handlePointerLeave);
    window.addEventListener("resize", handleResize, { passive: true });
    motionQuery?.addEventListener("change", handleMotionChange);
    coarseQuery?.addEventListener("change", handleCoarseChange);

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
      coarseQuery?.removeEventListener("change", handleCoarseChange);
      resizeObserver?.disconnect();
    };
  }, [resolvedAccent, resolvedBg, cursorRadius, resolvedDot, dotSpacing, isLight, showTelemetryHud]);

  return (
    <div
      aria-hidden="true"
      className={`pointer-events-none fixed inset-0 z-0 overflow-hidden select-none ${className}`.trim()}
    >
      <canvas
        ref={canvasRef}
        data-testid="circuit-flash-canvas"
        className="block h-full w-full"
      />

      {/* Restrained edge vignette preserving contrast in dark and light mode */}
      <div
        className="absolute inset-0"
        style={{
          background: isLight
            ? "radial-gradient(ellipse at center, rgba(243,246,250,0) 40%, rgba(226,234,244,0.65) 88%, #E5EDF6 100%)"
            : "radial-gradient(ellipse at center, rgba(5,7,10,0) 38%, rgba(5,7,10,0.68) 88%, #05070A 100%)",
        }}
      />

      {showTelemetryHud && (
        <>
          <span
            ref={cursorHudRef}
            data-testid="circuit-flash-cursor-hud"
            className={`font-mono-tabular fixed bottom-3 left-5 hidden text-[10px] tracking-[0.18em] uppercase sm:inline ${
              isLight ? "text-[#1E5B70]/70" : "text-[#7AD2E8]/55"
            }`}
          >
            SCAN ACTIVE · X: 0248 Y: 0192
          </span>
          <span
            ref={trackerHudRef}
            data-testid="circuit-flash-tracker-hud"
            className={`font-mono-tabular fixed right-5 bottom-3 hidden text-[10px] tracking-[0.18em] uppercase sm:inline ${
              isLight ? "text-[#1E5B70]/65" : "text-[#7AD2E8]/50"
            }`}
          >
            SCAN ACTIVE · TRK-A [00:00]
          </span>
        </>
      )}
    </div>
  );
}
