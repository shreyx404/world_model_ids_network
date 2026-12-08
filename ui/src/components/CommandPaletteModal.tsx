import { useMemo, useState } from "react";
import { useObservatory } from "@/context/ObservatoryContext";

interface CommandItem {
  id: string;
  label: string;
  category: string;
  shortcut?: string;
  action: () => void;
}

export function CommandPaletteModal() {
  const {
    commandPaletteOpen,
    setCommandPaletteOpen,
    shortcutsHelpOpen,
    setShortcutsHelpOpen,
    navigate,
    activeReplay,
    activeStep,
    setActiveStep,
    isPlaying,
    setIsPlaying,
    setHorizon,
    setCustomThreshold,
    resetWorkspace,
    effectiveThreshold,
  } = useObservatory();

  const [query, setQuery] = useState("");

  const commands: CommandItem[] = useMemo(() => {
    const frames = activeReplay?.frames ?? [];
    const jumpAttackOnset = () => {
      const hit = frames.find((f) => f.ground_truth_attack === 1);
      if (hit) setActiveStep(hit.step);
    };
    const jumpFirstAlert = () => {
      const hit = frames.find((f) => f.world_model_p_div >= effectiveThreshold);
      if (hit) setActiveStep(hit.step);
    };
    const jumpNextDisagree = () => {
      const hit = frames.find(
        (f) => f.step > activeStep && (f.world_model_p_div >= effectiveThreshold ? 1 : 0) !== f.lr_alert,
      );
      if (hit) setActiveStep(hit.step);
    };

    return [
      { id: "nav-live", label: "Open Live Monitor", category: "Navigation", action: () => navigate("live") },
      { id: "nav-overview", label: "Open Overview", category: "Navigation", action: () => navigate("overview") },
      { id: "nav-replay", label: "Open Replay Console", category: "Navigation", action: () => navigate("replay-console") },
      { id: "nav-wm", label: "Open World Model", category: "Navigation", action: () => navigate("world-model") },
      { id: "nav-alerts", label: "Open Alerts", category: "Triage", action: () => navigate("alerts") },
      { id: "nav-inv", label: "Open Investigation", category: "Triage", action: () => navigate("investigation") },
      { id: "nav-attack", label: "Open ATT&CK Map", category: "Triage", action: () => navigate("attack-map") },
      { id: "nav-gen", label: "Open Drift & CTU-13 Observatory", category: "Research", action: () => navigate("generalisation") },
      { id: "nav-prov", label: "Open Provenance Centre", category: "Research", action: () => navigate("provenance") },
      { id: "step-next", label: "Next Window", category: "Transport", shortcut: "RIGHT", action: () => setActiveStep((s) => Math.min(Math.max(frames.length - 1, 0), s + 1)) },
      { id: "step-prev", label: "Previous Window", category: "Transport", shortcut: "LEFT", action: () => setActiveStep((s) => Math.max(0, s - 1)) },
      { id: "toggle-play", label: isPlaying ? "Pause Replay" : "Play Replay", category: "Transport", shortcut: "SPACE", action: () => setIsPlaying(!isPlaying) },
      { id: "jump-onset", label: "Jump to Attack Onset", category: "Events", action: jumpAttackOnset },
      { id: "jump-alert", label: "Jump to First Alert", category: "Events", action: jumpFirstAlert },
      { id: "jump-disagree", label: "Jump to Next Disagreement", category: "Events", action: jumpNextDisagree },
      { id: "k3", label: "Switch Horizon K=3 (15s)", category: "Model", action: () => setHorizon(3) },
      { id: "k5", label: "Switch Horizon K=5 (25s)", category: "Model", action: () => setHorizon(5) },
      { id: "reset-thr", label: "Reset Threshold to Calibrated", category: "Threshold", action: () => setCustomThreshold(null) },
      { id: "reset-ws", label: "Reset Workspace", category: "Workspace", action: resetWorkspace },
    ];
  }, [activeReplay, activeStep, effectiveThreshold, isPlaying, navigate, resetWorkspace, setActiveStep, setCustomThreshold, setHorizon, setIsPlaying]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter(
      (c) => c.label.toLowerCase().includes(q) || c.category.toLowerCase().includes(q),
    );
  }, [commands, query]);

  if (!commandPaletteOpen && !shortcutsHelpOpen) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={commandPaletteOpen ? "Operator Command Palette" : "Keyboard Shortcuts"}
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 px-4 pt-20 backdrop-blur-xs"
      onClick={() => {
        setCommandPaletteOpen(false);
        setShortcutsHelpOpen(false);
      }}
    >
      <div
        className="vault-panel w-full max-w-lg border border-[#65DDF5]/40 p-5 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {commandPaletteOpen ? (
          <>
            <div className="flex items-center justify-between border-b border-[#1B2C3E] pb-3">
              <span className="mono-label text-[#65DDF5]">Operator Command Palette</span>
              <button
                type="button"
                onClick={() => setCommandPaletteOpen(false)}
                className="font-mono-tabular cursor-pointer text-xs text-[#7F97AE] hover:text-[#DCEAF4]"
              >
                ESC
              </button>
            </div>
            <input
              type="text"
              autoFocus
              aria-label="Filter commands"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Type command (e.g. K=5, Investigation, Attack Onset, Workbench)..."
              className="mt-3 w-full border border-[#1B2C3E] bg-[#070D16] px-3 py-2 text-xs text-[#DCEAF4] outline-none focus:border-[#65DDF5]"
            />
            <ul className="mt-3 max-h-72 space-y-1 overflow-y-auto">
              {filtered.map((cmd) => (
                <li key={cmd.id}>
                  <button
                    type="button"
                    onClick={() => {
                      cmd.action();
                      setCommandPaletteOpen(false);
                      setQuery("");
                    }}
                    className="flex w-full cursor-pointer items-center justify-between border border-transparent px-2.5 py-2 text-left text-xs text-[#DCEAF4] hover:border-[#65DDF5]/40 hover:bg-[#65DDF5]/10"
                  >
                    <span>
                      <span className="mono-label mr-2 text-[9px] text-[#7F97AE]">[{cmd.category}]</span>
                      {cmd.label}
                    </span>
                    {cmd.shortcut && (
                      <kbd className="font-mono-tabular border border-[#1B2C3E] px-1.5 py-0.5 text-[10px] text-[#65DDF5]">
                        {cmd.shortcut}
                      </kbd>
                    )}
                  </button>
                </li>
              ))}
              {filtered.length === 0 && (
                <li className="py-4 text-center text-xs text-[#7F97AE]">No matching command.</li>
              )}
            </ul>
          </>
        ) : (
          <>
            <div className="flex items-center justify-between border-b border-[#1B2C3E] pb-3">
              <span className="mono-label text-[#65DDF5]">Keyboard Shortcuts</span>
              <button
                type="button"
                onClick={() => setShortcutsHelpOpen(false)}
                className="font-mono-tabular cursor-pointer text-xs text-[#7F97AE] hover:text-[#DCEAF4]"
              >
                Close (ESC)
              </button>
            </div>
            <div className="mt-3 grid grid-cols-2 gap-2 text-xs">
              {[
                ["Ctrl+K / Cmd+K", "Open Command Palette"],
                ["SPACE", "Play / Pause replay"],
                ["LEFT / RIGHT", "Previous / Next window"],
                ["SHIFT + LEFT / RIGHT", "Previous / Next alert event"],
                ["HOME / END", "First / Last window"],
                ["ESC", "Close active modal"],
                ["?", "Toggle shortcuts reference"],
              ].map(([k, desc]) => (
                <div key={k} className="flex items-center justify-between border border-[#1B2C3E] p-2">
                  <kbd className="font-mono-tabular text-[11px] text-[#65DDF5]">{k}</kbd>
                  <span className="text-[#9BB2C7]">{desc}</span>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
