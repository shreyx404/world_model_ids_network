import { useState } from "react";
import { AppShell } from "@/components/layout/AppShell";
import { ObservatoryProvider, useObservatory } from "@/context/ObservatoryContext";
import { ThemeProvider } from "@/context/ThemeContext";
import { Alerts } from "@/pages/Alerts";
import { AttackMap } from "@/pages/AttackMap";
import { GeneralisationObservatory } from "@/pages/GeneralisationObservatory";
import { Investigation } from "@/pages/Investigation";
import { LiveMonitor } from "@/pages/LiveMonitor";
import { Login } from "@/pages/Login";
import { Overview } from "@/pages/Overview";
import { ProvenanceCentre } from "@/pages/ProvenanceCentre";
import { ReplayConsole } from "@/pages/ReplayConsole";
import { WorldModel } from "@/pages/WorldModel";

function ObservatoryRouter() {
  const { route, loading, error } = useObservatory();
  const [replayBackdrop, setReplayBackdrop] = useState<"hexagonal-vault" | "circuit-flash">(
    "hexagonal-vault",
  );

  if (route === "login") {
    return <Login />;
  }

  const activeBackground =
    route === "replay-console" ? replayBackdrop : "hexagonal-vault";

  if (loading) {
    return (
      <AppShell backgroundMode={activeBackground}>
        <div className="vault-panel p-8 font-mono-tabular text-xs tracking-[0.18em] text-[#65DDF5] uppercase">
          Loading telemetry artifacts &amp; replay observatory…
        </div>
      </AppShell>
    );
  }

  if (error) {
    return (
      <AppShell backgroundMode={activeBackground}>
        <div className="vault-panel border-[#F17E86] p-6">
          <p className="mono-label text-[#F17E86]">Artifact Load Error</p>
          <p className="mt-2 text-sm text-[#DCEAF4]">{error}</p>
        </div>
      </AppShell>
    );
  }

  return (
    <AppShell backgroundMode={activeBackground}>
      {route === "live" && <LiveMonitor />}
      {route === "overview" && <Overview />}
      {route === "world-model" && <WorldModel />}
      {route === "replay-console" && (
        <ReplayConsole
          backdropMode={replayBackdrop}
          onToggleBackdrop={setReplayBackdrop}
        />
      )}
      {route === "alerts" && <Alerts />}
      {route === "investigation" && <Investigation />}
      {route === "attack-map" && <AttackMap />}
      {route === "generalisation" && <GeneralisationObservatory />}
      {route === "provenance" && <ProvenanceCentre />}
    </AppShell>
  );
}

export function App() {
  return (
    <ThemeProvider>
      <ObservatoryProvider>
        <ObservatoryRouter />
      </ObservatoryProvider>
    </ThemeProvider>
  );
}

export default App;
