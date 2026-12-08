import { useState, type ReactNode } from "react";
import { CircuitFlashBackground } from "@/components/CircuitFlashBackground";
import { CommandPaletteModal } from "@/components/CommandPaletteModal";
import { HexagonalVault } from "@/components/HexagonalVault";
import { Sidebar } from "@/components/layout/Sidebar";
import { Topbar } from "@/components/layout/Topbar";
import { useTheme } from "@/context/ThemeContext";

interface AppShellProps {
  children: ReactNode;
  /** Default uses locked HexagonalVault; ReplayConsole can select CircuitFlashBackground. */
  backgroundMode?: "hexagonal-vault" | "circuit-flash";
}

/**
 * Primary multi-page mission-control shell surrounding the theme-adapted
 * HexagonalVault / CircuitFlashBackground layers cleanly at z-0.
 */
export function AppShell({ children, backgroundMode = "hexagonal-vault" }: AppShellProps) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { theme } = useTheme();
  const isLight = theme === "light";

  return (
    <div
      className={`relative flex min-h-screen flex-col transition-colors duration-300 ${
        isLight ? "bg-[#F3F6FA] text-[#0F172A]" : "bg-[#070D16] text-[#DCEAF4]"
      }`}
    >
      {backgroundMode === "circuit-flash" ? (
        <CircuitFlashBackground theme={theme} />
      ) : (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-0 z-0 overflow-hidden"
        >
          <HexagonalVault
            backgroundColor={isLight ? "#F3F6FA" : "#080B10"}
            gridLineColor={isLight ? "#C1CFDF" : "#263242"}
            glowColor={isLight ? "#0E7490" : "#B8ECFA"}
            glowIntensity={isLight ? 0.5 : 0.75}
          />
          <div
            className="absolute inset-0"
            style={{
              background: isLight
                ? "radial-gradient(ellipse at center, rgba(243,246,250,0.08) 40%, rgba(226,234,244,0.65) 88%, rgba(226,234,244,0.88) 100%)"
                : "radial-gradient(ellipse at center, rgba(7,13,22,0.08) 40%, rgba(7,13,22,0.68) 88%, rgba(7,13,22,0.9) 100%)",
            }}
          />
        </div>
      )}

      {/* Foreground Mission Control Interface */}
      <div className="relative z-10 flex min-h-screen flex-col">
        <Topbar onOpenMobileNav={() => setMobileOpen(true)} />
        <CommandPaletteModal />
        <div className="flex flex-1">
          <Sidebar mobileOpen={mobileOpen} onCloseMobile={() => setMobileOpen(false)} />
          <main className="min-w-0 flex-1 px-4 py-6 sm:px-6 lg:px-8">
            <div className="mx-auto max-w-[1280px]">{children}</div>
          </main>
        </div>
      </div>
    </div>
  );
}
