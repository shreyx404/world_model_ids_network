import { useState } from "react";
import { TrainingCurveChart } from "@/components/charts/TrainingCurveChart";
import { useObservatory } from "@/context/ObservatoryContext";

interface ArchStage {
  id: string;
  title: string;
  subtitle: string;
  tensorShape: string;
  details: string;
  moduleRef: string;
}

const ARCH_STAGES: ReadonlyArray<ArchStage> = [
  {
    id: "context",
    title: "12 Past Windows",
    subtitle: "60 seconds history (at 5s bins)",
    tensorShape: "(B, 12, 35)",
    details:
      "Twelve contiguous 5-second state vectors normalised with signed log1p, train-only z-scores, and +/-5 winsorisation. Sequences never cross capture-day or time-gap boundaries.",
    moduleRef: "features/windowing.py · build_sliding_sequences",
  },
  {
    id: "encoder",
    title: "LSTM Encoder",
    subtitle: "hidden_dim = 32 · num_layers = 1",
    tensorShape: "nn.LSTM(35 → 32)",
    details:
      "Compresses the 60-second historical trajectory into final hidden state (h_n, c_n) of dimension 32 without seeing any attack labels during pretraining.",
    moduleRef: "models/world_model.py · self.encoder",
  },
  {
    id: "hidden",
    title: "Hidden Representation",
    subtitle: "Latent normal state summary",
    tensorShape: "(B, 32) h_n, c_n",
    details:
      "Initialises the decoder cell and captures current traffic cadence (packet symmetry, TCP flag cadence, IAT rhythm) learned strictly on benign windows.",
    moduleRef: "models/world_model.py · h_enc_last",
  },
  {
    id: "decoder",
    title: "Autoregressive Decoder",
    subtitle: "LSTMCell + GELU Delta Head",
    tensorShape: "32 → 32 (GELU, p=0.25) → 35",
    details:
      "Uses teacher forcing during pretraining and autoregressive closed-loop rollout at inference: each predicted state S_hat_{t+j} = prev_state + state_delta_head(h_dec) feeds back into step j+1.",
    moduleRef: "models/world_model.py · self.decoder_cell + state_delta_head",
  },
  {
    id: "horizon",
    title: "K Future Windows",
    subtitle: "K=3 (15s) or K=5 (25s) lookahead",
    tensorShape: "(B, K, 35)",
    details:
      "Outputs multi-step expected future traffic states. Horizon K=3 covers 15 seconds and K=5 covers 25 seconds of trajectory lookahead.",
    moduleRef: "models/world_model.py · forward()['forecast']",
  },
  {
    id: "compare",
    title: "Compare vs Observed",
    subtitle: "Feature-scaled trajectory residual",
    tensorShape: "|forecast − observed| / feature_err_scale",
    details:
      "Forecast errors are scaled per-feature by benign validation residual scales and centred against pooled benign training-day mean & standard deviation.",
    moduleRef: "models/world_model.py · compute_divergence",
  },
  {
    id: "score",
    title: "Anomaly Score",
    subtitle: "Benign divergence z & probability",
    tensorShape: "z_div -> p_div ∈ [0, 1]",
    details:
      "Headline detector uses benign-only divergence (no attack labels needed). Auxiliary heads (infil_head and 7-class stage_head over 134-d rollout summary) are tracked strictly as secondary baselines.",
    moduleRef: "models/world_model.py · infil_head / stage_head (secondary)",
  },
];

/**
 * PAGE 05 — WORLD MODEL ARCHITECTURE
 * INSIDE THE WORLD MODEL: Interactive pipeline diagram matching exact PyTorch LSTMWorldModel.
 */
export function WorldModel() {
  const { observatory } = useObservatory();
  const [selectedStageId, setSelectedStageId] = useState<string>("encoder");
  const [horizonTab, setHorizonTab] = useState<"k3" | "k5">("k5");

  if (!observatory) return null;

  const hMeta = observatory.world_model[horizonTab];
  const cfg = hMeta.config;
  const pre = hMeta.pretrain;
  const activeStage = ARCH_STAGES.find((s) => s.id === selectedStageId) ?? ARCH_STAGES[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="mono-label text-[#65DDF5]">Page 05 · Sequence Forecaster Architecture</p>
          <h1 className="font-display mt-1 text-3xl font-semibold tracking-tight text-[#DCEAF4]">
            INSIDE THE WORLD MODEL
          </h1>
          <p className="mt-1 text-sm text-[#7F97AE]">
            Interactive specification of the implemented PyTorch <code className="font-mono-tabular text-[#65DDF5]">LSTMWorldModel</code> (click any stage to inspect).
          </p>
        </div>

        <div className="flex items-center gap-1.5" role="group" aria-label="Inspect model horizon">
          {(["k3", "k5"] as const).map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => setHorizonTab(k)}
              className={`font-mono-tabular cursor-pointer border px-3 py-1.5 text-xs ${
                horizonTab === k
                  ? "border-[#65DDF5] bg-[#65DDF5]/15 text-[#65DDF5]"
                  : "border-[#1B2C3E] text-[#7F97AE] hover:text-[#DCEAF4]"
              }`}
            >
              {k.toUpperCase()} ({observatory.world_model[k].lookahead_seconds}s)
            </button>
          ))}
        </div>
      </div>

      {/* Interactive Vertical/Flow Architecture + Stage Inspector */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-[1.15fr_1fr]">
        <div className="vault-panel p-5">
          <div className="mb-3 flex items-center justify-between border-b border-[#1B2C3E] pb-2">
            <span className="mono-label text-[#65DDF5]">Sequence Data Flow (Interactive)</span>
            <span className="font-mono-tabular text-[11px] text-[#7F97AE]">
              summary_dim = 2×{cfg.hidden_dim} + 2×{cfg.input_dim} = {2 * cfg.hidden_dim + 2 * cfg.input_dim}
            </span>
          </div>

          <div className="space-y-2">
            {ARCH_STAGES.map((stage, idx) => {
              const selected = stage.id === activeStage.id;
              return (
                <div key={stage.id}>
                  <button
                    type="button"
                    onClick={() => setSelectedStageId(stage.id)}
                    className={`flex w-full cursor-pointer items-center justify-between border px-4 py-3 text-left transition-colors ${
                      selected
                        ? "border-[#65DDF5] bg-[#65DDF5]/12"
                        : "border-[#1B2C3E] bg-[#070D16]/75 hover:border-[#65DDF5]/45"
                    }`}
                  >
                    <div>
                      <p className="font-display text-sm font-semibold text-[#DCEAF4]">{stage.title}</p>
                      <p className="text-xs text-[#7F97AE]">{stage.subtitle}</p>
                    </div>
                    <span className="font-mono-tabular text-xs text-[#65DDF5]">{stage.tensorShape}</span>
                  </button>
                  {idx < ARCH_STAGES.length - 1 && (
                    <div className="flex justify-center py-0.5 font-mono text-xs text-[#65DDF5]/50" aria-hidden="true">
                      ↓
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Selected Component Detail & Model Configuration */}
        <div className="space-y-5">
          <aside className="vault-panel p-5" aria-label="Architecture component inspector">
            <span className="mono-label text-[#65DDF5]">Selected Component</span>
            <h2 className="font-display mt-1.5 text-2xl font-semibold text-[#DCEAF4]">
              {activeStage.title}
            </h2>
            <p className="font-mono-tabular mt-1 text-xs text-[#5EDAC0]">{activeStage.tensorShape}</p>
            <p className="mt-3 text-sm leading-relaxed text-[#9BB2C7]">{activeStage.details}</p>
            <p className="font-mono-tabular mt-3 border-t border-[#1B2C3E] pt-2.5 text-[11px] text-[#7F97AE]">
              Source: {activeStage.moduleRef}
            </p>
          </aside>

          {/* Exact Implemented Hyperparameters */}
          <div className="vault-panel p-5">
            <span className="mono-label text-[#DCEAF4]">
              Verified Configuration ({horizonTab.toUpperCase()})
            </span>
            <dl className="mt-3 grid grid-cols-2 gap-3 text-xs">
              {[
                ["Input State Dim", `${cfg.input_dim}`],
                ["Hidden Size", `${cfg.hidden_dim}`],
                ["Encoder Layers", `${cfg.num_layers}`],
                ["Context Length", `${observatory.dataset.seq_len} win (${observatory.dataset.context_seconds}s)`],
                ["Prediction Horizon", `K=${cfg.horizon} (${hMeta.lookahead_seconds}s)`],
                ["Dropout", `${cfg.dropout}`],
                ["Learning Rate", `${pre.lr}`],
                ["Epochs Ran / Best", `${pre.epochs_ran} / ${pre.best_epoch}`],
                ["Benign Train Seq", `${pre.n_benign_train_sequences}`],
                ["Calibrated Threshold", `${pre.calibrated_div_prob_threshold.toFixed(4)}`],
              ].map(([k, v]) => (
                <div key={k} className="border border-[#1B2C3E] bg-[#070D16]/70 p-2.5">
                  <dt className="mono-label text-[9px] text-[#7F97AE]">{k}</dt>
                  <dd className="font-mono-tabular mt-1 text-sm text-[#DCEAF4]">{v}</dd>
                </div>
              ))}
            </dl>
          </div>
        </div>
      </div>

      {/* Real Pretraining Convergence Curves */}
      <div className="vault-panel p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-2.5">
          <div>
            <span className="mono-label text-[#65DDF5]">
              Benign Pretraining Convergence ({horizonTab.toUpperCase()})
            </span>
            <p className="mt-0.5 text-xs text-[#7F97AE]">
              Initial Val Autoregressive MSE {pre.initial_val_mse.toFixed(4)} → Final {pre.final_val_mse.toFixed(4)} (patience {pre.patience})
            </p>
          </div>
          <div className="flex items-center gap-4 font-mono-tabular text-[11px] text-[#7F97AE]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3 bg-[#DCEAF4]" /> Train Huber
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3 bg-[#65DDF5]" /> Val Huber
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3 border-t-2 border-dashed border-[#F3BD68]" /> Val AR MSE
            </span>
          </div>
        </div>
        <TrainingCurveChart
          trainHuber={pre.train_huber_curve}
          valHuber={pre.val_huber_curve}
          valMse={pre.val_mse_autoregressive_curve}
        />
      </div>
    </div>
  );
}
