import { type AppRoute, useObservatory } from "@/context/ObservatoryContext";
import { useTheme } from "@/context/ThemeContext";

export interface NavItem {
  route: AppRoute;
  label: string;
  code: string;
  group: "Mission" | "Pipeline" | "Triage" | "Science";
}

export const SIDEBAR_NAV_ITEMS: ReadonlyArray<NavItem> = [
  { route: "live", label: "Live Monitor", code: "01", group: "Mission" },
  { route: "overview", label: "Overview", code: "02", group: "Mission" },
  { route: "replay-console", label: "Replay Console", code: "06", group: "Mission" },
  { route: "world-model", label: "World Model", code: "05", group: "Pipeline" },
  { route: "alerts", label: "Alerts", code: "07", group: "Triage" },
  { route: "investigation", label: "Investigation", code: "08", group: "Triage" },
  { route: "attack-map", label: "ATT&CK Map", code: "10", group: "Triage" },
  { route: "generalisation", label: "Drift & CTU-13", code: "15", group: "Science" },
  { route: "provenance", label: "Provenance", code: "16", group: "Science" },
];

const GROUPS: ReadonlyArray<NavItem["group"]> = ["Mission", "Pipeline", "Triage", "Science"];

interface SidebarProps {
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({ mobileOpen, onCloseMobile }: SidebarProps) {
  const { route, navigate, alerts } = useObservatory();
  const { theme } = useTheme();
  const isLight = theme === "light";
  const wmAlertCount = alerts.filter((a) => a.world_model_alert === 1).length;

  const content = (
    <div className="flex h-full flex-col justify-between px-3 py-4">
      <div className="space-y-5">
        {GROUPS.map((group) => {
          const items = SIDEBAR_NAV_ITEMS.filter((i) => i.group === group);
          return (
            <div key={group}>
              <p className="mono-label mb-1.5 px-2.5 text-[10px] text-[#7F97AE]/75">
                {group}
              </p>
              <nav aria-label={`${group} navigation`} className="space-y-0.5">
                {items.map((item) => {
                  const active = route === item.route;
                  return (
                    <button
                      key={item.route}
                      type="button"
                      onClick={() => {
                        navigate(item.route);
                        onCloseMobile();
                      }}
                      aria-current={active ? "page" : undefined}
                      className={`group flex w-full cursor-pointer items-center justify-between rounded-xs border-l-2 px-2.5 py-2 text-left text-[13px] transition-colors ${
                        active
                          ? isLight
                            ? "border-[#0B7A96] bg-[#0B7A96]/10 font-medium text-[#0F172A]"
                            : "border-[#65DDF5] bg-[#65DDF5]/10 font-medium text-[#DCEAF4]"
                          : isLight
                            ? "border-transparent text-[#475569] hover:border-[#CBD7E6] hover:bg-slate-100 hover:text-[#0F172A]"
                            : "border-transparent text-[#8DA5BB] hover:border-[#1B2C3E] hover:bg-[#0C1724]/70 hover:text-[#DCEAF4]"
                      }`}
                    >
                      <span className="flex items-center gap-2.5">
                        <span
                          className={`font-mono-tabular text-[10px] ${
                            active ? "text-[#65DDF5]" : "text-[#587088] group-hover:text-[#7F97AE]"
                          }`}
                        >
                          {item.code}
                        </span>
                        <span>{item.label}</span>
                      </span>
                      {item.route === "alerts" && wmAlertCount > 0 && (
                        <span className="font-mono-tabular rounded-xs border border-[#F17E86]/40 bg-[#F17E86]/15 px-1.5 py-0.5 text-[10px] text-[#F17E86]">
                          {wmAlertCount}
                        </span>
                      )}
                    </button>
                  );
                })}
              </nav>
            </div>
          );
        })}
      </div>

      <div className="mt-6 border-t border-[#1B2C3E] pt-3 px-2.5">
        <p className="mono-label text-[9px] text-[#5EDAC0]">● OFFLINE ARTIFACTS LOADED</p>
        <p className="mt-1 text-[11px] leading-snug text-[#7F97AE]">
          Learn normal. Forecast next. Explain divergence.
        </p>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop persistent left sidebar */}
      <aside
        aria-label="Observatory modules"
        className={`hidden w-60 shrink-0 border-r backdrop-blur-md transition-colors duration-200 lg:block ${
          isLight
            ? "border-[#CBD7E6] bg-white/80"
            : "border-[#1B2C3E] bg-[#070D16]/75"
        }`}
      >
        <div className="sticky top-14 max-h-[calc(100vh-3.5rem)] overflow-y-auto">
          {content}
        </div>
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation menu">
          <div
            className="fixed inset-0 bg-[#04080F]/80 backdrop-blur-xs"
            onClick={onCloseMobile}
          />
          <div className="relative z-10 w-64 overflow-y-auto border-r border-[#1B2C3E] bg-[#070D16]">
            <div className="flex items-center justify-between border-b border-[#1B2C3E] px-4 py-3">
              <span className="font-display text-sm font-semibold tracking-wider text-[#DCEAF4]">
                WORLD MODEL IDS
              </span>
              <button
                type="button"
                onClick={onCloseMobile}
                aria-label="Close navigation menu"
                className="mono-label cursor-pointer text-[#7F97AE] hover:text-[#DCEAF4]"
              >
                Close
              </button>
            </div>
            {content}
          </div>
        </div>
      )}
    </>
  );
}
