// §2 Method: five hairline hexagonal stages echoing the vault background.

interface StageSpec {
  numeral: string;
  title: string;
  detail: string;
}

const STAGES: StageSpec[] = [
  {
    numeral: "I",
    title: "Windows",
    detail: "Aggregate CIC-IDS-2018 flows into fixed 5-second state vectors (35 features).",
  },
  {
    numeral: "II",
    title: "Normalise",
    detail: "Apply signed log1p, train-only z-scores, and +/-5 winsorisation.",
  },
  {
    numeral: "III",
    title: "Forecast",
    detail: "Roll out K=3 or K=5 future windows (15–25s) from an LSTM trained on benign traffic.",
  },
  {
    numeral: "IV",
    title: "Compare",
    detail: "Compute normalised divergence between forecast and observed traffic.",
  },
  {
    numeral: "V",
    title: "Explain",
    detail: "Attribute alerts to top-5 traffic features via SHAP and an approximate crosswalk.",
  },
];

export function MethodFlow() {
  return (
    <section id="sec-2" className="border-t border-[#2B2E31] py-16 sm:py-20">
      <div className="mb-10">
        <p className="mono-label text-[#D9B878]">§2 Method</p>
        <h2 className="font-display mt-2 text-3xl font-light tracking-tight text-[#F1ECE0] sm:text-4xl">
          Five stages from flow records to <span className="italic">divergence alerts</span>
        </h2>
      </div>

      <figure>
        <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-5">
          {STAGES.map((stage) => (
            <div
              key={stage.numeral}
              className="group relative flex flex-col items-center border border-[#2B2E31] bg-[#131518]/50 px-4 py-6 text-center transition-colors duration-500 hover:border-[#D9B878]"
            >
              {/* Hairline SVG hexagon frame */}
              <svg
                viewBox="0 0 100 112"
                aria-hidden="true"
                className="mb-4 h-16 w-14 stroke-[#2B2E31] transition-colors duration-500 group-hover:stroke-[#D9B878]"
                fill="none"
                strokeWidth="1.25"
              >
                <polygon points="50,3 95,29 95,83 50,109 5,83 5,29" />
                <text
                  x="50"
                  y="62"
                  textAnchor="middle"
                  className="fill-[#D9B878] font-display text-2xl stroke-none"
                >
                  {stage.numeral}
                </text>
              </svg>
              <h3 className="mono-label mb-2 text-[#F1ECE0]">{stage.title}</h3>
              <p className="text-sm leading-relaxed text-[#8E8A7E]">{stage.detail}</p>
            </div>
          ))}
        </div>
        <figcaption className="mt-4 border-l border-[#2B2E31] pl-3 text-sm text-[#8E8A7E]">
          Fig. 3 — The five stages. Only the forecaster is learned; the rest is arithmetic.
        </figcaption>
      </figure>
    </section>
  );
}
