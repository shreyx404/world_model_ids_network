import { lazy, Suspense, useEffect, useState } from "react";
import { Figure } from "@/components/Figure";
import { formatMetric } from "@/lib/format";
import type { ReplayEpisode, SummaryData } from "@/types/data";

const ReplayChart = lazy(() =>
  import("@/components/ReplayChart").then((m) => ({ default: m.ReplayChart })),
);

// §0 Cover: serif statement, two large count-up figures, and auto-playing Plate I.
interface CoverProps {
  summary: SummaryData;
  plateReplay: ReplayEpisode;
}

function useCountUp(target: number, durationMs = 700): number {
  const [val, setVal] = useState(target);

  useEffect(() => {
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      setVal(target);
      return;
    }
    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - t, 3);
      setVal(target * eased);
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, durationMs]);

  return val;
}

export function Cover({ summary, plateReplay }: CoverProps) {
  const [step, setStep] = useState(0);
  const prAucCount = useCountUp(summary.headline_metrics_k5.pr_auc);
  const faPerHrCount = useCountUp(summary.headline_metrics_k5.false_alerts_per_hour);

  useEffect(() => {
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (reduced || plateReplay.frames.length === 0) return;
    const id = window.setInterval(() => {
      setStep((s) => (s + 1) % plateReplay.frames.length);
    }, 380);
    return () => window.clearInterval(id);
  }, [plateReplay.frames.length]);

  const hm = summary.headline_metrics_k5;

  return (
    <section id="sec-0" className="pb-16 pt-10 sm:pb-24 sm:pt-16">
      <div className="grid grid-cols-1 items-start gap-12 lg:grid-cols-12">
        <div className="lg:col-span-6">
          <p className="mono-label text-[#D9B878]">
            §0 · CIC-IDS-2018 · {summary.window_seconds}s State Windows
          </p>
          <h1 className="font-display mt-4 text-4xl font-light leading-[1.06] tracking-tight text-[#F1ECE0] sm:text-5xl lg:text-6xl">
            A network that remembers <span className="italic text-[#D9B878]">what normal looks like.</span>
          </h1>
          <p className="prose-measure mt-6 text-base text-[#8E8A7E] sm:text-lg">
            A small model learns the rhythm of ordinary traffic, forecasts the next few windows,
            and raises an alert when reality keeps disagreeing.
          </p>

          <div className="mt-10 grid grid-cols-2 gap-8 border-t border-[#2B2E31] pt-8">
            <div>
              <p className="font-mono-tabular text-4xl font-normal text-[#D9B878] sm:text-5xl">
                {formatMetric(prAucCount, 2)}
              </p>
              <p className="mono-label mt-2 text-[#F1ECE0]">Benign-only PR-AUC</p>
              <p className="mt-1 font-mono-tabular text-xs text-[#8E8A7E]">
                95% CI [{hm.pr_auc_ci[0].toFixed(2)}, {hm.pr_auc_ci[1].toFixed(2)}] · K=5
              </p>
            </div>
            <div>
              <p className="font-mono-tabular text-4xl font-normal text-[#F1ECE0] sm:text-5xl">
                {formatMetric(faPerHrCount, 1)}
              </p>
              <p className="mono-label mt-2 text-[#F1ECE0]">False Alerts / Hour</p>
              <p className="mt-1 font-mono-tabular text-xs text-[#8E8A7E]">
                {(hm.fpr * 100).toFixed(1)}% benign FPR ({hm.windows_by_class.benign} benign win.)
              </p>
            </div>
          </div>
        </div>

        <div className="lg:col-span-6">
          <Figure
            plateNumber={`Plate I · ${plateReplay.day_id} · K=${plateReplay.horizon} (${plateReplay.lookahead_seconds}s lookahead)`}
            caption={`Fig. 1 — Normal versus forecast versus observed flow count, ${plateReplay.segment_id}, K=${plateReplay.horizon}. Shaded garnet: labelled attack; diamonds: World Model alerts.`}
            ariaSummary={`Plate I replay chart showing ${plateReplay.n_frames} five-second windows for ${plateReplay.day_id}.`}
          >
            <Suspense
              fallback={
                <div className="h-[230px] flex items-center justify-center font-mono text-xs text-[#8E8A7E]">
                  Rendering Plate I…
                </div>
              }
            >
              <ReplayChart frames={plateReplay.frames} activeStep={step} compact />
            </Suspense>
          </Figure>
        </div>
      </div>
    </section>
  );
}
