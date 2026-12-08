import { HexagonalVault } from "@/components/HexagonalVault";

// Fixed obsidian backdrop combining HexagonalVault, radial edge vignette, and subtle film grain.
export function Backdrop() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 overflow-hidden bg-[#080B10]"
    >
      <HexagonalVault />

      {/* Charcoal edge vignette preserving center vault depth and text contrast */}
      <div
        className="absolute inset-0"
        style={{
          background:
            "radial-gradient(ellipse at center, rgba(8,11,16,0) 38%, rgba(8,11,16,0.68) 86%, #080B10 100%)",
        }}
      />

      {/* Barely visible 3.5% SVG film grain */}
      <svg className="absolute inset-0 h-full w-full opacity-[0.035]" aria-hidden="true">
        <filter id="journal-grain">
          <feTurbulence
            type="fractalNoise"
            baseFrequency="0.85"
            numOctaves="3"
            stitchTiles="stitch"
          />
        </filter>
        <rect width="100%" height="100%" filter="url(#journal-grain)" />
      </svg>
    </div>
  );
}
