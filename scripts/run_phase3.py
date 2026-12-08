"""Phase 3 entrypoint: baselines, 5% prevalence, CIs, relative delay, A6 & A7."""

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
from world_model_ids_net.data.ctu13_loader import RAW_CTU13_DIR
from world_model_ids_net.evaluation.experiments import (
    run_baseline_comparison,
    run_ctu13_cross_dataset_test,
    run_held_out_attack_test,
    run_leave_one_attack_out_same_day,
    run_threshold_transfer_analysis,
)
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
    parser = argparse.ArgumentParser(description="Run Phase 3 evaluation & baselines.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--ctu-dir", type=Path, default=RAW_CTU13_DIR)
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

    wm_benign_k3 = LSTMWorldModel.load_checkpoint(args.ckpt_dir / "world_model_benign_k3.pt")
    wm_benign_k5 = LSTMWorldModel.load_checkpoint(args.ckpt_dir / "world_model_benign_k5.pt")
    wm_sup_k3 = LSTMWorldModel.load_checkpoint(args.ckpt_dir / "world_model_supervised_k3.pt")
    wm_sup_k5 = LSTMWorldModel.load_checkpoint(args.ckpt_dir / "world_model_supervised_k5.pt")
    crosswalk = load_attack_crosswalk(CROSSWALK_PATH)

    comparison = run_baseline_comparison(
        train_win_df=train_win,
        val_win_df=val_win,
        test_win_df=test_win,
        scaler=scaler,
        train_seq_k5=train_seq_k5,
        val_seq_k5=val_seq_k5,
        wm_benign_k3=wm_benign_k3,
        wm_benign_k5=wm_benign_k5,
        wm_sup_k3=wm_sup_k3,
        wm_sup_k5=wm_sup_k5,
        window_seconds=args.window_seconds,
        seq_len=args.seq_len,
        seed=args.seed,
    )

    same_day_loao = run_leave_one_attack_out_same_day(
        train_win_df=train_win,
        val_win_df=val_win,
        test_win_df=test_win,
        scaler=scaler,
        crosswalk=crosswalk,
        shared_day_id="Wednesday-14-02-2018",
        excluded_attack="SSH-Bruteforce",
        window_seconds=args.window_seconds,
        seq_len=args.seq_len,
        horizon=5,
        seed=args.seed,
    )

    unseen_day_bot = run_held_out_attack_test(
        train_win_df=train_win,
        val_win_df=val_win,
        test_win_df=test_win,
        scaler=scaler,
        crosswalk=crosswalk,
        excluded_attack="Bot",
        target_day_id="Friday-02-03-2018",
        window_seconds=args.window_seconds,
        seq_len=args.seq_len,
        horizon=5,
        seed=args.seed,
    )

    threshold_transfer = run_threshold_transfer_analysis(
        wm_benign=wm_benign_k5,
        val_win_df=val_win,
        test_win_df=test_win,
        scaler=scaler,
        window_seconds=args.window_seconds,
        seq_len=args.seq_len,
    )

    ctu13_eval = run_ctu13_cross_dataset_test(
        wm_model=wm_benign_k5,
        scaler=scaler,
        ctu_dir=args.ctu_dir,
        window_seconds=args.window_seconds,
        seq_len=args.seq_len,
    )

    report = {
        "seed": args.seed,
        "window_seconds": args.window_seconds,
        "baseline_comparison": comparison,
        "leave_one_attack_out_same_day": same_day_loao,
        "unseen_day_plus_attack_stress_case": unseen_day_bot,
        "threshold_transfer": threshold_transfer,
        "cross_dataset_ctu13": ctu13_eval,
    }
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.reports_dir / "phase3_evaluation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({
        "windows_by_class": comparison["windows_by_class"],
        "models_k5_headline": {
            k: comparison["models"][k]
            for k in (
                "logistic_regression",
                "plain_lstm",
                "persistence",
                "world_model_benign_k5",
                "world_model_supervised_k5",
            )
        },
        "relative_delay_benign_k5_vs_lr": {
            k: v for k, v in comparison["relative_detection_delay"]["world_model_benign_k5_vs_logistic_regression"].items()
            if k != "episodes"
        },
        "same_day_loao_status": same_day_loao.get("status"),
        "threshold_transfer_note": threshold_transfer["note"],
        "cross_dataset_ctu13": ctu13_eval,
    }, indent=2))


if __name__ == "__main__":
    main()
