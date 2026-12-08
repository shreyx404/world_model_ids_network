import { useTheme } from "@/context/ThemeContext";

interface ThemeToggleProps {
  className?: string;
}

/**
 * Accessible Sun/Moon Light-Dark Mode toggle button.
 * Persists user preference in localStorage via ThemeContext.
 */
export function ThemeToggle({ className = "" }: ThemeToggleProps) {
  const { theme, toggleTheme } = useTheme();
  const isLight = theme === "light";

  return (
    <button
      type="button"
      onClick={toggleTheme}
      aria-label={isLight ? "Switch to dark mode" : "Switch to light mode"}
      aria-pressed={isLight}
      data-testid="theme-toggle"
      className={`inline-flex cursor-pointer items-center gap-2 rounded-xs border px-2.5 py-1.5 font-mono-tabular text-[11px] tracking-[0.12em] uppercase transition-colors duration-200 ${
        isLight
          ? "border-[#CBD7E6] bg-white/90 text-[#0F172A] shadow-xs hover:border-[#0B7A96] hover:text-[#0B7A96]"
          : "border-[#1B2C3E] bg-[#0C1724]/85 text-[#DCEAF4] hover:border-[#65DDF5] hover:text-[#65DDF5]"
      } ${className}`.trim()}
    >
      {isLight ? (
        <svg className="h-3.5 w-3.5 text-[#0B7A96]" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
          <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z" />
        </svg>
      ) : (
        <svg className="h-3.5 w-3.5 text-[#65DDF5]" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
        </svg>
      )}
      <span className="hidden sm:inline">{isLight ? "Dark" : "Light"}</span>
    </button>
  );
}
