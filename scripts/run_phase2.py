"""Phase 2 entrypoint: benign-only World Model (headline) + supervised head + persistence MSE check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from world_model_ids_net.config import (
    CROSSWALK_PATH,
    DEFAULT_HORIZONS,
    DEFAULT_SEED,
    DEFAULT_WINDOW_SECONDS,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from world_model_ids_net.features.windowing import (
    SlidingSequences,
    TrainOnlyStandardScaler,
    build_sliding_sequences,
)
from world_model_ids_net.models.baselines import PersistenceForecaster
from world_model_ids_net.models.crosswalk import load_attack_crosswalk
from world_model_ids_net.models.training import (
    _filter_benign_sequences,
    pretrain_world_model,
    train_world_model_pipeline,
)
from world_model_ids_net.models.world_model import (
    LSTMWorldModel,
    WorldModelConfig,
    compute_causal_window_timeline,
)


def _load_npz_sequences(npz_path: Path, windows_csv: Path) -> SlidingSequences:
    arr = np.load(npz_path, allow_pickle=False)
    win_df = pd.read_csv(windows_csv)
    return SlidingSequences(
        X_hist=arr["X_hist"],
        Y_future=arr["Y_future"],
        y_current=arr["y_current"],
        y_future_any=arr["y_future_any"],
        y_future_steps=arr["y_future_steps"],
        attack_label_current=arr["attack_label_current"].astype(object),
        attack_label_horizon=arr["attack_label_horizon"].astype(object),
        meta=win_df.iloc[: len(arr["X_hist"])][
            ["day_id", "segment_id", "subsegment_id", "window_start", "window_idx"]
        ].reset_index(drop=True),
    )


def _benign_forecast_mse(model: LSTMWorldModel, seq: SlidingSequences) -> tuple[float, float, int]:
    """Return (lstm_benign_mse, persistence_benign_mse, n_benign_sequences)."""
    x_b, y_b = _filter_benign_sequences(seq)
    with torch.no_grad():
        preds = model.rollout(x_b)["forecast"].cpu().numpy()
    y_np = y_b.numpy()
    lstm_mse = float(np.mean((preds - y_np) ** 2))
    pers_mse = PersistenceForecaster(horizon=model.cfg.horizon).mse(x_b.numpy(), y_np)
    return round(lstm_mse, 5), round(pers_mse, 5), int(len(x_b))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 World Model training (K=3 and K=5).")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--crosswalk-path", type=Path, default=CROSSWALK_PATH)
    parser.add_argument("--window-seconds", type=int, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--pretrain-epochs", type=int, default=30)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    crosswalk = load_attack_crosswalk(args.crosswalk_path)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    scaler = TrainOnlyStandardScaler.load_npz(args.processed_dir / f"scaler_{args.window_seconds}s.npz")
    train_win_df = pd.read_csv(args.processed_dir / f"windows_{args.window_seconds}s_train.csv")
    val_win_df = pd.read_csv(args.processed_dir / f"windows_{args.window_seconds}s_val.csv")
    test_win_df = pd.read_csv(args.processed_dir / f"windows_{args.window_seconds}s_test.csv")
    test_scaled = scaler.transform(test_win_df)

    # MSE diagnostic on K=5: compare unclipped z-score + lr=1e-3 vs winsorized (±5) + lr=3e-4 + early stopping
    unclipped_scaler = TrainOnlyStandardScaler(clip_z=None).fit(train_win_df)
    seq_len_ref = int(
        np.load(args.processed_dir / f"sequences_{args.window_seconds}s_k5_train.npz", allow_pickle=False)["X_hist"].shape[1]
    )
    unclip_tr = build_sliding_sequences(train_win_df, unclipped_scaler.transform(train_win_df), seq_len=seq_len_ref, horizon=5)
    unclip_va = build_sliding_sequences(val_win_df, unclipped_scaler.transform(val_win_df), seq_len=seq_len_ref, horizon=5)
    unclip_te = build_sliding_sequences(test_win_df, unclipped_scaler.transform(test_win_df), seq_len=seq_len_ref, horizon=5)
    unclip_model = LSTMWorldModel(WorldModelConfig(input_dim=unclip_tr.X_hist.shape[-1], hidden_dim=args.hidden_dim, horizon=5))
    unclip_pre = pretrain_world_model(
        unclip_model, unclip_tr, unclip_va, epochs=20, lr=1e-3, patience=20, seed=args.seed
    )
    unclip_va_mse, unclip_pers_va_mse, _ = _benign_forecast_mse(unclip_model, unclip_va)
    unclip_te_mse, unclip_pers_te_mse, _ = _benign_forecast_mse(unclip_model, unclip_te)

    horizon_reports: dict[str, dict] = {}
    for k in DEFAULT_HORIZONS:
        train_seq = _load_npz_sequences(
            args.processed_dir / f"sequences_{args.window_seconds}s_k{k}_train.npz",
            args.processed_dir / f"windows_{args.window_seconds}s_train.csv",
        )
        val_seq = _load_npz_sequences(
            args.processed_dir / f"sequences_{args.window_seconds}s_k{k}_val.npz",
            args.processed_dir / f"windows_{args.window_seconds}s_val.csv",
        )
        test_seq = _load_npz_sequences(
            args.processed_dir / f"sequences_{args.window_seconds}s_k{k}_test.npz",
            args.processed_dir / f"windows_{args.window_seconds}s_test.csv",
        )

        benign_model, sup_model, rep = train_world_model_pipeline(
            train_seq,
            val_seq,
            test_seq,
            crosswalk,
            horizon=k,
            hidden_dim=args.hidden_dim,
            pretrain_epochs=args.pretrain_epochs,
            finetune_epochs=args.finetune_epochs,
            seed=args.seed,
            device="cpu",
        )

        benign_ckpt = benign_model.save_checkpoint(args.ckpt_dir / f"world_model_benign_k{k}.pt")
        sup_ckpt = sup_model.save_checkpoint(args.ckpt_dir / f"world_model_supervised_k{k}.pt")

        val_lstm_mse, val_pers_mse, n_b_val = _benign_forecast_mse(benign_model, val_seq)
        test_lstm_mse, test_pers_mse, n_b_test = _benign_forecast_mse(benign_model, test_seq)

        # Causal test timeline for both models
        tl_benign = compute_causal_window_timeline(
            benign_model, test_win_df, test_scaled, seq_len=int(train_seq.X_hist.shape[1]), benign_only_score=True
        )
        tl_sup = compute_causal_window_timeline(
            sup_model, test_win_df, test_scaled, seq_len=int(train_seq.X_hist.shape[1]), benign_only_score=False
        )
        vb = tl_benign[tl_benign["valid_score"]]
        vs = tl_sup[tl_sup["valid_score"]]

        rep["checkpoints"] = {
            "world_model_benign_only": benign_ckpt.as_posix(),
            "world_model_plus_supervised_head": sup_ckpt.as_posix(),
        }
        rep["forecast_mse_vs_persistence"] = {
            "val_benign_sequences": n_b_val,
            "val_lstm_mse": val_lstm_mse,
            "val_persistence_mse": val_pers_mse,
            "val_lstm_beats_persistence": bool(val_lstm_mse < val_pers_mse),
            "test_benign_sequences": n_b_test,
            "test_lstm_mse": test_lstm_mse,
            "test_persistence_mse": test_pers_mse,
            "test_lstm_beats_persistence": bool(test_lstm_mse < test_pers_mse),
        }
        rep["causal_test_timeline_benign_only"] = {
            "n_scored_windows": int(len(vb)),
            "benign_mean_p_div": round(float(vb.loc[vb["is_attack"] == 0, "p_infil"].mean()), 4),
            "attack_mean_p_div": round(float(vb.loc[vb["is_attack"] == 1, "p_infil"].mean()), 4),
            "benign_mean_z_div": round(float(vb.loc[vb["is_attack"] == 0, "z_divergence"].mean()), 4),
            "attack_mean_z_div": round(float(vb.loc[vb["is_attack"] == 1, "z_divergence"].mean()), 4),
        }
        rep["causal_test_timeline_supervised_head"] = {
            "n_scored_windows": int(len(vs)),
            "benign_mean_p_infil": round(float(vs.loc[vs["is_attack"] == 0, "p_infil"].mean()), 4),
            "attack_mean_p_infil": round(float(vs.loc[vs["is_attack"] == 1, "p_infil"].mean()), 4),
        }
        horizon_reports[f"k{k}"] = rep

    full_report = {
        "seed": args.seed,
        "window_seconds": args.window_seconds,
        "headline_model_definition": "World Model (benign-only): LSTM encoder-decoder pretrained solely on benign traffic; scores anomalies via normalised forecast-vs-observed divergence.",
        "secondary_model_definition": "World Model + supervised head: benign-pretrained LSTM fine-tuned with binary infiltration and secondary ATT&CK stage heads.",
        "mse_diagnostics_k5": {
            "unclipped_lr_1e-3_no_early_stop": {
                "val_benign_mse": unclip_va_mse,
                "val_persistence_mse": unclip_pers_va_mse,
                "test_benign_mse": unclip_te_mse,
                "test_persistence_mse": unclip_pers_te_mse,
                "epochs_ran": unclip_pre["epochs_ran"],
            },
            "winsorized_z5_lr_3e-4_early_stop": horizon_reports["k5"]["forecast_mse_vs_persistence"],
            "explanation": "Unclipped z-scores allow heavy-tailed flow bursts to create extreme squared residuals, while higher LR overfits small-sample benign dynamics under teacher forcing. Winsorising z-scores at +/-5, lowering LR to 3e-4, and early stopping on benign validation MSE substantially reduces forecast MSE.",
        },
        "horizons": horizon_reports,
    }
    report_path = args.reports_dir / "phase2_world_model_report.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(json.dumps({
        "mse_diagnostics_k5": full_report["mse_diagnostics_k5"],
        "horizons_summary": {
            k: {
                "forecast_mse_vs_persistence": v["forecast_mse_vs_persistence"],
                "benign_world_model_test": v["benign_world_model_test"],
                "supervised_world_model_test": v["supervised_world_model_test"],
            }
            for k, v in horizon_reports.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
