// Sticky slim top bar and left-rail section index matching journal navigation.

interface TopBarProps {
  activeSection?: string;
  operatorId?: string | null;
  onSwitchToLogin?: () => void;
  juryGuideOpen?: boolean;
  onToggleJuryGuide?: () => void;
}

const SECTIONS = [
  { id: "sec-0", label: "§0 Cover" },
  { id: "sec-1", label: "§1 Replay" },
  { id: "sec-2", label: "§2 Method" },
  { id: "sec-3", label: "§3 Results" },
  { id: "sec-4", label: "§4 Limits" },
];

export function TopBar({
  activeSection = "sec-0",
  operatorId,
  onSwitchToLogin,
  juryGuideOpen = false,
  onToggleJuryGuide,
}: TopBarProps) {
  return (
    <>
      <header className="sticky top-0 z-30 border-b border-[#2B2E31] bg-[#0A0B0C]/90 backdrop-blur-xs">
        <div className="mx-auto flex max-w-[1320px] items-center justify-between gap-4 px-4 py-3 sm:px-8 lg:px-14">
          <a
            href="#sec-0"
            className="font-display text-xl tracking-tight text-[#F1ECE0] sm:text-2xl"
          >
            World Model <span className="italic text-[#D9B878]">IDS</span>
          </a>
          <div className="flex flex-wrap items-center gap-3 sm:gap-5">
            <nav aria-label="Primary sections" className="flex flex-wrap items-center gap-4 sm:gap-5">
              {SECTIONS.map((s) => (
                <a
                  key={s.id}
                  href={`#${s.id}`}
                  className={`mono-label journal-link pb-0.5 ${
                    activeSection === s.id ? "border-b border-[#D9B878] text-[#D9B878]" : "text-[#8E8A7E]"
                  }`}
                >
                  {s.label}
                </a>
              ))}
            </nav>

            {onToggleJuryGuide && (
              <button
                type="button"
                aria-pressed={juryGuideOpen}
                onClick={onToggleJuryGuide}
                className={`mono-label cursor-pointer border px-2.5 py-1 transition-colors ${
                  juryGuideOpen
                    ? "border-[#D9B878] bg-[#D9B878]/15 text-[#D9B878]"
                    : "border-[#2B2E31] text-[#8E8A7E] hover:border-[#D9B878]/60 hover:text-[#F1ECE0]"
                }`}
              >
                {juryGuideOpen ? "◆ Jury Cue On" : "Jury Cue"}
              </button>
            )}

            {onSwitchToLogin && (
              <button
                type="button"
                onClick={onSwitchToLogin}
                title={operatorId ? `Demo session: ${operatorId}` : "Return to Access Gate"}
                className="mono-label cursor-pointer border border-[#2B2E31] px-2.5 py-1 text-[#8E8A7E] transition-colors hover:border-[#67D5EB]/70 hover:text-[#B9ECFA]"
              >
                {operatorId ? `Lock (${operatorId})` : "Access Gate"}
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Fixed left section rail on desktop viewports */}
      <aside
        aria-label="Section index"
        className="fixed left-4 top-1/2 z-20 hidden -translate-y-1/2 flex-col gap-3 xl:flex"
      >
        {SECTIONS.map((s) => (
          <a
            key={s.id}
            href={`#${s.id}`}
            title={s.label}
            className={`mono-label transition-colors duration-300 ${
              activeSection === s.id
                ? "text-[#D9B878]"
                : "text-[#8E8A7E]/60 hover:text-[#F1ECE0]"
            }`}
          >
            {s.label.split(" ")[0]}
          </a>
        ))}
      </aside>
    </>
  );
}
