"""Phase 4 entrypoint: compute SHAP explanations and precompute offline demo replays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from world_model_ids_net.config import (
    CROSSWALK_PATH,
    DEFAULT_SEED,
    DEFAULT_SEQ_LEN,
    DEFAULT_WINDOW_SECONDS,
    PROCESSED_DIR,
    REPORTS_DIR,
)
from world_model_ids_net.explainability.replay_builder import build_precomputed_replays
from world_model_ids_net.features.windowing import SlidingSequences, TrainOnlyStandardScaler
from world_model_ids_net.models.crosswalk import load_attack_crosswalk
from world_model_ids_net.models.world_model import LSTMWorldModel


def _load_npz(npz_path: Path, win_df: pd.DataFrame) -> SlidingSequences:
    arr = np.load(npz_path, allow_pickle=False)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 SHAP + precomputed replay generation.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--out-replays", type=Path, default=Path("artifacts/precomputed_replays.json"))
    parser.add_argument("--window-seconds", type=int, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    train_win = pd.read_csv(args.processed_dir / f"windows_{args.window_seconds}s_train.csv")
    val_win = pd.read_csv(args.processed_dir / f"windows_{args.window_seconds}s_val.csv")
    test_win = pd.read_csv(args.processed_dir / f"windows_{args.window_seconds}s_test.csv")
    scaler = TrainOnlyStandardScaler.load_npz(args.processed_dir / f"scaler_{args.window_seconds}s.npz")

    train_seq_k5 = _load_npz(args.processed_dir / f"sequences_{args.window_seconds}s_k5_train.npz", train_win)
    val_seq_k5 = _load_npz(args.processed_dir / f"sequences_{args.window_seconds}s_k5_val.npz", val_win)

    wm_benign_models = {
        3: LSTMWorldModel.load_checkpoint(args.ckpt_dir / "world_model_benign_k3.pt"),
        5: LSTMWorldModel.load_checkpoint(args.ckpt_dir / "world_model_benign_k5.pt"),
    }
    wm_sup_models = {
        3: LSTMWorldModel.load_checkpoint(args.ckpt_dir / "world_model_supervised_k3.pt"),
        5: LSTMWorldModel.load_checkpoint(args.ckpt_dir / "world_model_supervised_k5.pt"),
    }
    crosswalk = load_attack_crosswalk(CROSSWALK_PATH)

    payload = build_precomputed_replays(
        train_win_df=train_win,
        val_win_df=val_win,
        test_win_df=test_win,
        scaler=scaler,
        train_seq_k5=train_seq_k5,
        val_seq_k5=val_seq_k5,
        wm_models=wm_benign_models,
        wm_supervised_models=wm_sup_models,
        crosswalk=crosswalk,
        window_seconds=args.window_seconds,
        seq_len=args.seq_len,
        seed=args.seed,
    )

    args.out_replays.parent.mkdir(parents=True, exist_ok=True)
    args.out_replays.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary = {
        "seed": args.seed,
        "precomputed_replays_path": args.out_replays.as_posix(),
        "n_replays": payload["n_replays"],
        "replays_overview": [
            {
                "replay_id": r["replay_id"],
                "n_frames": r["n_frames"],
                "n_attack_frames": r["n_attack_frames"],
                "relative_delay_vs_lr": r["relative_delay_vs_lr"],
                "relative_delay_vs_plain_lstm": r["relative_delay_vs_plain_lstm"],
                "explained_steps": list(r["shap_explanations"].keys()),
            }
            for r in payload["replays"]
        ],
    }
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    (args.reports_dir / "phase4_explainability_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
