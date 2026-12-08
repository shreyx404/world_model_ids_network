import { useState } from "react";
import { ThemeToggle } from "@/components/layout/ThemeToggle";
import { useObservatory } from "@/context/ObservatoryContext";
import { useTheme } from "@/context/ThemeContext";

interface TopbarProps {
  onOpenMobileNav: () => void;
}

export function Topbar({ onOpenMobileNav }: TopbarProps) {
  const {
    navigate,
    session,
    signOutDemo,
    alerts,
    investigateEvent,
    observatory,
    isUploadedRunActive,
    uploadedRun,
    setCommandPaletteOpen,
    setShortcutsHelpOpen,
  } = useObservatory();
  const { theme } = useTheme();
  const isLight = theme === "light";
  const [notifOpen, setNotifOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);

  const recentAlerts = alerts.filter((a) => a.world_model_alert === 1).slice(0, 5);
  const dayCount = observatory ? Object.keys(observatory.dataset.flows_per_day).length : 3;

  return (
    <header
      className={`sticky top-0 z-30 h-14 border-b backdrop-blur-md transition-colors duration-200 ${
        isLight
          ? "border-[#CBD7E6] bg-white/88 text-[#0F172A]"
          : "border-[#1B2C3E] bg-[#070D16]/88 text-[#DCEAF4]"
      }`}
    >
      <div className="flex h-full items-center justify-between gap-3 px-4 lg:px-6">
        {/* Left: mobile menu + brand */}
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onOpenMobileNav}
            aria-label="Open navigation menu"
            className="inline-flex cursor-pointer items-center justify-center rounded-xs border border-[#1B2C3E] p-1.5 text-[#DCEAF4] hover:border-[#65DDF5] lg:hidden"
          >
            <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
              <path d="M4 6h16M4 12h16M4 18h16" />
            </svg>
          </button>

          <button
            type="button"
            onClick={() => navigate("overview")}
            className="flex cursor-pointer items-center gap-2.5 text-left"
          >
            <svg className="h-6 w-6 shrink-0" viewBox="0 0 40 40" fill="none" aria-hidden="true">
              <circle cx="20" cy="20" r="15" stroke="#65DDF5" strokeOpacity="0.65" strokeWidth="1.4" />
              <ellipse cx="20" cy="20" rx="15" ry="6" stroke="#DCEAF4" strokeOpacity="0.35" strokeWidth="1.1" />
              <circle cx="20" cy="20" r="3" fill="#65DDF5" />
            </svg>
            <div>
              <span className="font-display block text-sm font-semibold tracking-wider text-[#DCEAF4]">
                WORLD MODEL <span className="text-[#65DDF5]">IDS</span>
              </span>
              <span className="font-mono-tabular hidden text-[9px] tracking-[0.16em] text-[#7F97AE] uppercase sm:block">
                Observatory Node · Horizon Intelligence
              </span>
            </div>
          </button>
        </div>

        {/* Center status badges */}
        <div className="hidden items-center gap-2 whitespace-nowrap xl:flex">
          <span
            title={
              isUploadedRunActive && uploadedRun
                ? `${uploadedRun.validation.filename} · K=${uploadedRun.horizon}`
                : `CIC-IDS-2018 · ${dayCount} Days`
            }
            className="max-w-[180px] truncate font-mono-tabular border border-[#1B2C3E] bg-[#0C1724] px-2.5 py-1 text-[10px] tracking-[0.14em] text-[#DCEAF4] uppercase"
          >
            {isUploadedRunActive && uploadedRun
              ? `${uploadedRun.validation.filename} · K=${uploadedRun.horizon}`
              : `CIC-IDS-2018 · ${dayCount} Days`}
          </span>
          <span
            className={`font-mono-tabular border px-2.5 py-1 text-[10px] tracking-[0.14em] uppercase ${
              isUploadedRunActive
                ? "border-[#65DDF5]/40 bg-[#65DDF5]/10 text-[#65DDF5]"
                : "border-[#F3BD68]/40 bg-[#F3BD68]/10 text-[#F3BD68]"
            }`}
          >
            {isUploadedRunActive ? "Uploaded Inference" : "Offline Replay"}
          </span>
          <span className="font-mono-tabular inline-flex items-center gap-1.5 border border-[#5EDAC0]/40 bg-[#5EDAC0]/10 px-2.5 py-1 text-[10px] tracking-[0.14em] text-[#5EDAC0] uppercase">
            <span className="h-1.5 w-1.5 rounded-full bg-[#5EDAC0]" aria-hidden="true" />
            Model Ready
          </span>
        </div>

        {/* Right: shortcuts + command palette + theme toggle + notification icon + operator profile */}
        <div className="relative flex items-center gap-2">
          <button
            type="button"
            onClick={() => setCommandPaletteOpen(true)}
            aria-label="Open command palette"
            className="hidden cursor-pointer items-center gap-1.5 border border-[#1B2C3E] bg-[#0C1724]/80 px-2.5 py-1.5 font-mono-tabular text-[10px] text-[#9BB2C7] hover:border-[#65DDF5] hover:text-[#DCEAF4] sm:inline-flex"
          >
            <span>Ctrl+K</span>
          </button>
          <button
            type="button"
            onClick={() => setShortcutsHelpOpen(true)}
            aria-label="Show keyboard shortcuts"
            className="hidden cursor-pointer border border-[#1B2C3E] bg-[#0C1724]/80 px-2 py-1.5 font-mono-tabular text-[10px] text-[#9BB2C7] hover:border-[#65DDF5] hover:text-[#DCEAF4] sm:inline-flex"
          >
            ?
          </button>
          <ThemeToggle />
          {/* Notification popover */}
          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setNotifOpen((v) => !v);
                setProfileOpen(false);
              }}
              aria-label="Alert notifications"
              aria-expanded={notifOpen}
              className="relative cursor-pointer rounded-xs border border-[#1B2C3E] bg-[#0C1724]/80 p-2 text-[#DCEAF4] transition-colors hover:border-[#65DDF5]"
            >
              <svg className="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6">
                <path d="M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9" />
                <path d="M13.73 21a2 2 0 0 1-3.46 0" />
              </svg>
              {recentAlerts.length > 0 && (
                <span className="absolute -top-1 -right-1 flex h-4 min-w-4 items-center justify-center rounded-full bg-[#F17E86] px-1 font-mono-tabular text-[9px] font-semibold text-[#070D16]">
                  {recentAlerts.length}
                </span>
              )}
            </button>

            {notifOpen && (
              <div
                role="region"
                aria-label="Recent alert notifications"
                className="vault-panel absolute right-0 mt-2 w-80 p-3 shadow-2xl"
              >
                <div className="flex items-center justify-between border-b border-[#1B2C3E] pb-2">
                  <span className="mono-label text-[#65DDF5]">Recent WM Alerts</span>
                  <button
                    type="button"
                    onClick={() => {
                      setNotifOpen(false);
                      navigate("alerts");
                    }}
                    className="mono-label cursor-pointer text-[10px] text-[#7F97AE] hover:text-[#DCEAF4]"
                  >
                    View All →
                  </button>
                </div>
                <ul className="mt-2 space-y-1.5">
                  {recentAlerts.map((ev) => (
                    <li key={ev.event_id}>
                      <button
                        type="button"
                        onClick={() => {
                          setNotifOpen(false);
                          investigateEvent(ev);
                        }}
                        className="flex w-full cursor-pointer items-center justify-between border border-transparent px-2 py-1.5 text-left text-xs transition-colors hover:border-[#1B2C3E] hover:bg-[#070D16]/70"
                      >
                        <span>
                          <span className="font-mono-tabular font-medium text-[#DCEAF4]">{ev.event_id}</span>
                          <span className="ml-2 text-[#7F97AE]">{ev.ground_truth_label}</span>
                        </span>
                        <span className="font-mono-tabular text-[11px] text-[#F17E86]">
                          z {ev.world_model_z_div >= 0 ? "+" : ""}{ev.world_model_z_div.toFixed(1)}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* User profile */}
          <div className="relative">
            <button
              type="button"
              onClick={() => {
                setProfileOpen((v) => !v);
                setNotifOpen(false);
              }}
              aria-label="Operator profile"
              aria-expanded={profileOpen}
              className="flex cursor-pointer items-center gap-2 rounded-xs border border-[#1B2C3E] bg-[#0C1724]/80 px-2.5 py-1.5 text-xs text-[#DCEAF4] transition-colors hover:border-[#65DDF5]"
            >
              <span className="flex h-5 w-5 items-center justify-center rounded-full border border-[#65DDF5]/60 bg-[#65DDF5]/15 font-mono-tabular text-[10px] text-[#65DDF5]">
                {(session.email?.[0] ?? "O").toUpperCase()}
              </span>
              <span className="font-mono-tabular hidden max-w-[140px] truncate text-[11px] sm:inline">
                {session.email ?? "demo-observer"}
              </span>
            </button>

            {profileOpen && (
              <div
                role="region"
                aria-label="Session controls"
                className="vault-panel absolute right-0 mt-2 w-64 p-3 shadow-2xl"
              >
                <p className="mono-label text-[#7F97AE]">Active Session</p>
                <p className="font-mono-tabular mt-1 truncate text-xs text-[#DCEAF4]">
                  {session.email ?? "Observatory Session"}
                </p>
                <p className="mt-1 text-[11px] text-[#5EDAC0]">
                  Operator session active
                </p>
                <div className="mt-3 flex flex-col gap-1.5 border-t border-[#1B2C3E] pt-2.5">
                  <button
                    type="button"
                    onClick={() => {
                      setProfileOpen(false);
                      signOutDemo();
                    }}
                    className="mono-label cursor-pointer px-2 py-1 text-left text-[10px] text-[#F17E86] hover:bg-[#F17E86]/10"
                  >
                    Lock / Return to Login
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
