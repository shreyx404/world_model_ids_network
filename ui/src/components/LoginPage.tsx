import { CircuitFlashBackground } from "@/components/CircuitFlashBackground";
import { LoginForm, type LoginSuccessPayload } from "@/components/LoginForm";

export interface LoginBrandConfig {
  /** Primary brand display name (easy to replace per deployment). */
  brandName: string;
  /** Short aerospace/facility designation badge. */
  systemDesignation: string;
  /** Secondary facility/node code shown in technical metadata. */
  nodeCode: string;
  /** Atmospheric facility summary shown beside the secure terminal on desktop. */
  facilitySummary: string;
}

export const DEFAULT_LOGIN_BRAND: LoginBrandConfig = {
  brandName: "AETHER // IDS",
  systemDesignation: "SECURE ACCESS NODE",
  nodeCode: "SECTOR-04 · TELEMETRY GATEWAY",
  facilitySummary:
    "Windowed sequence-forecasting intrusion inspection console for CIC-IDS-2018 replay verification and calibrated divergence analysis.",
};

export interface LoginPageProps {
  /** Override branding identity cleanly without editing layout code. */
  brand?: Partial<LoginBrandConfig>;
  /** Called once the frontend demonstration login completes. */
  onAuthenticated?: (payload: LoginSuccessPayload) => void;
  /** Optional shortcut allowing direct inspection of the telemetry workspace. */
  onOpenWorkspaceDirect?: () => void;
  /** Forwarded handshake delay for form transitions/testing. */
  handshakeDelayMs?: number;
}

function AbstractBrandLogo() {
  return (
    <svg
      className="h-9 w-9 shrink-0"
      viewBox="0 0 40 40"
      fill="none"
      aria-hidden="true"
    >
      <polygon
        points="20,3 35,11.5 35,28.5 20,37 5,28.5 5,11.5"
        stroke="#4EA9BE"
        strokeWidth="1.2"
      />
      <polygon
        points="20,9 29.5,14.5 29.5,25.5 20,31 10.5,25.5 10.5,14.5"
        stroke="#92DDF0"
        strokeOpacity="0.45"
        strokeWidth="1"
      />
      <path d="M20 3V11M20 29V37M5 20H12M28 20H35" stroke="#67D5EB" strokeOpacity="0.55" strokeWidth="1.1" />
      <circle cx="20" cy="20" r="2.8" fill="#8BE5F7" />
    </svg>
  );
}

/**
 * Full-viewport Circuit Flash authentication screen combining an animated
 * dot-matrix + trace canvas backdrop with a restrained secure-terminal panel.
 */
export function LoginPage({
  brand,
  onAuthenticated,
  onOpenWorkspaceDirect,
  handshakeDelayMs,
}: LoginPageProps) {
  const activeBrand: LoginBrandConfig = {
    ...DEFAULT_LOGIN_BRAND,
    ...brand,
  };

  return (
    <div className="relative flex min-h-screen flex-col justify-between bg-[#05070A] text-[#E6EEF5]">
      <CircuitFlashBackground />

      {/* Top minimal orbital node strip */}
      <header className="relative z-10 mx-auto flex w-full max-w-[1220px] items-center justify-between px-5 pt-5 sm:px-8 lg:px-12">
        <div className="flex items-center gap-3">
          <AbstractBrandLogo />
          <div>
            <p className="font-mono-tabular text-xs font-medium tracking-[0.2em] text-[#EAF3FA] uppercase">
              {activeBrand.brandName}
            </p>
            <p className="font-mono-tabular text-[10px] tracking-[0.18em] text-[#6CA5BA] uppercase">
              {activeBrand.systemDesignation}
            </p>
          </div>
        </div>

        {/* Restrained animated status indicator */}
        <div
          aria-label="Node status: Online in demonstration mode"
          className="font-mono-tabular inline-flex items-center gap-2 border border-[#1B2B3A] bg-[#080E16]/80 px-3 py-1 text-[10px] tracking-[0.16em] text-[#9AC6D6] uppercase backdrop-blur-xs"
        >
          <span className="relative flex h-2 w-2" aria-hidden="true">
            <span className="absolute inline-flex h-full w-full rounded-full bg-[#67D5EB]/65 motion-safe:animate-ping" />
            <span className="relative inline-flex h-2 w-2 rounded-full bg-[#7BE3F6]" />
          </span>
          <span>NODE READY</span>
        </div>
      </header>

      {/* Main balanced composition */}
      <main className="relative z-10 mx-auto flex w-full max-w-[1220px] flex-1 items-center px-5 py-10 sm:px-8 lg:px-12">
        <div className="grid w-full items-center gap-10 lg:grid-cols-[1.05fr_minmax(380px,450px)] lg:gap-16">
          {/* Left aerospace technical framing */}
          <section aria-label="System access overview" className="max-w-xl">
            <p className="font-mono-tabular text-[11px] tracking-[0.22em] text-[#67D5EB]/85 uppercase">
              {activeBrand.nodeCode}
            </p>

            <h2 className="font-display mt-3 text-4xl leading-[1.08] font-light tracking-tight text-[#F0F6FB] sm:text-5xl">
              Restricted network <span className="italic text-[#88DDF0]">telemetry</span> access.
            </h2>

            <p className="mt-4 max-w-md text-sm leading-relaxed text-[#8DA2B5]">
              {activeBrand.facilitySummary}
            </p>

            {/* Technical telemetry parameters */}
            <dl className="mt-8 grid max-w-md grid-cols-2 gap-4 border-t border-[#182430] pt-5">
              <div>
                <dt className="font-mono-tabular text-[10px] tracking-[0.16em] text-[#637B90] uppercase">
                  Interface Mode
                </dt>
                <dd className="font-mono-tabular mt-1 text-xs text-[#C7DCEB]">
                  Frontend Demo Gate
                </dd>
              </div>
              <div>
                <dt className="font-mono-tabular text-[10px] tracking-[0.16em] text-[#637B90] uppercase">
                  Target Workspace
                </dt>
                <dd className="font-mono-tabular mt-1 text-xs text-[#C7DCEB]">
                  World Model IDS
                </dd>
              </div>
            </dl>

            {onOpenWorkspaceDirect && (
              <div className="mt-6">
                <button
                  type="button"
                  onClick={onOpenWorkspaceDirect}
                  className="font-mono-tabular cursor-pointer border-b border-[#2B4358] pb-0.5 text-[11px] tracking-[0.14em] text-[#83B7CA] uppercase transition-colors hover:border-[#67D5EB] hover:text-[#D5F5FC] focus:outline-none"
                >
                  Skip to Telemetry Replay Workspace →
                </button>
              </div>
            )}
          </section>

          {/* Right secure terminal panel */}
          <section aria-label="Operator authentication terminal" className="relative w-full">
            <div className="relative border border-[#1B2938] bg-[#080C12]/86 p-6 shadow-[0_28px_90px_rgba(0,0,0,0.8)] backdrop-blur-md sm:p-8">
              {/* Precision corner brackets */}
              <span aria-hidden="true" className="pointer-events-none absolute -top-px -left-px h-3 w-3 border-t border-l border-[#67D5EB]/70" />
              <span aria-hidden="true" className="pointer-events-none absolute -top-px -right-px h-3 w-3 border-t border-r border-[#67D5EB]/70" />
              <span aria-hidden="true" className="pointer-events-none absolute -bottom-px -left-px h-3 w-3 border-b border-l border-[#67D5EB]/70" />
              <span aria-hidden="true" className="pointer-events-none absolute -bottom-px -right-px h-3 w-3 border-b border-r border-[#67D5EB]/70" />

              <LoginForm
                onSuccess={onAuthenticated}
                handshakeDelayMs={handshakeDelayMs}
              />
            </div>
          </section>
        </div>
      </main>

      {/* Subtle footer margin */}
      <footer className="relative z-10 mx-auto flex w-full max-w-[1220px] items-center justify-between px-5 pb-5 text-[10px] text-[#5C7084] sm:px-8 sm:pb-10 lg:px-12">
        <span className="font-mono-tabular tracking-[0.16em] uppercase">
          CIRCUIT FLASH TERMINAL · FRONTEND DEMONSTRATION
        </span>
        <span className="font-mono-tabular hidden tracking-[0.16em] uppercase md:inline">
          NO CREDENTIALS PERSISTED BEYOND DEMO HANDLE
        </span>
      </footer>
    </div>
  );
}
