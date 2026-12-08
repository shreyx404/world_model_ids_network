# World Model IDS — Frontend (`ui/`)

Static, offline-ready scientific journal UI built with **Vite + React + TypeScript (strict) + Tailwind CSS + D3 SVG**. All metrics and replay traces are loaded directly from `ui/public/data/*.json` (exported by `scripts/export_ui_data.py`).

## Circuit Flash Login Experience (`LoginPage.tsx` · `LoginForm.tsx` · `CircuitFlashBackground.tsx`)

- **Custom Canvas + HUD Backdrop (`src/components/CircuitFlashBackground.tsx`)**: Full-viewport dot-matrix depth field, chamfered circuit traces with traveling pulses, sweeping light rays, autonomous tracking brackets, cursor illumination, and live zero-rerender DOM coordinate readouts (`prefers-reduced-motion` and coarse/touch pointer aware; zero external dependencies or license keys).
- **Secure Access Terminal (`src/components/LoginPage.tsx`, `src/components/LoginForm.tsx`)**: Validates email/username and password inputs locally in a clearly labelled **frontend demonstration flow** (no auth backend attached), supports password visibility toggle, `Remember me` identifier persistence, simulated Google OAuth demo flow, and switches cleanly into the `#/workspace` telemetry view (return anytime via `Lock` in `TopBar`).

## Custom Hexagonal Vault Background (`HexagonalVault.tsx`)

The full-viewport backdrop (`src/components/HexagonalVault.tsx`, integrated in `src/components/Backdrop.tsx`) uses custom HTML5 Canvas 2D + `requestAnimationFrame` rendering with zero external dependencies and no paid license key:

- **Props & Defaults**:
  - `backgroundColor` (`"#080B10"`) — near-black charcoal base fill
  - `hexagonSize` (`36`) — circumradius of each regular hexagon in CSS pixels
  - `gridLineColor` (`"#263242"`) — muted slate/blue-grey baseline outlines
  - `glowColor` (`"#B8ECFA"`) — soft cool-white/cyan radial cursor illumination
  - `glowRadius` (`320`) — radial illumination radius in CSS pixels
  - `glowIntensity` (`0.75`) — peak glow multiplier for nearby cell surfaces and borders
  - `animationSpeed` (`0.1`) — per-frame smoothing factor for eased cursor tracking

## Exact Commands

```powershell
# 1. Install dependencies
cd ui
npm install

# 2. Start development server
npm run dev

# 3. Run Vitest unit tests
npm test

# 4. Type-check and build production bundle
npm run build
```

Linux / macOS:

```bash
cd ui
npm install
npm run dev
npm test
npm run build
```
