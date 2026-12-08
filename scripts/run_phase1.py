"""Phase 1 entrypoint: load CIC-IDS-2018 flow CSVs, build 5s state sequences, and run 1s/5s/10s ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from world_model_ids_net.config import (
    DEFAULT_HORIZONS,
    DEFAULT_SEED,
    DEFAULT_SEQ_LEN,
    DEFAULT_WINDOW_SECONDS,
    PROCESSED_DIR,
    RAW_CICIDS2018_DIR,
    REPORTS_DIR,
    STATE_FEATURE_COLUMNS,
)
from world_model_ids_net.data.cicids2018_loader import load_cicids2018_dataset
from world_model_ids_net.features.ablation import run_window_size_ablation
from world_model_ids_net.features.windowing import (
    TrainOnlyStandardScaler,
    build_sliding_sequences,
    build_time_windows,
    split_windows_chronological,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 data loading, windowing, and ablation.")
    parser.add_argument("--data-dir", type=Path, default=RAW_CICIDS2018_DIR)
    parser.add_argument(
        "--days",
        nargs="+",
        default=None,
        help="Optional CIC-IDS-2018 day selectors (e.g. wednesday thursday friday).",
    )
    parser.add_argument("--small-sample-rows", type=int, default=40_000)
    parser.add_argument("--full", action="store_true", help="Load full CSVs without small-sample slicing.")
    parser.add_argument("--window-seconds", type=int, default=DEFAULT_WINDOW_SECONDS)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()

    np.random.seed(args.seed)
    max_rows = None if args.full else args.small_sample_rows

    flows_df = load_cicids2018_dataset(
        days=args.days,
        data_dir=args.data_dir,
        small_sample_rows_per_file=max_rows,
        seed=args.seed,
    )

    windows_df = build_time_windows(flows_df, window_seconds=args.window_seconds)
    splits = split_windows_chronological(windows_df)

    scaler = TrainOnlyStandardScaler().fit(splits["train"])
    scaled_splits = {name: scaler.transform(df) for name, df in splits.items()}

    args.processed_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    # Save processed 5s window splits + scaler parameters + K=3, K=5 sliding sequences
    for split_name, split_df in splits.items():
        split_df.to_csv(args.processed_dir / f"windows_{args.window_seconds}s_{split_name}.csv", index=False)

    scaler.save_npz(args.processed_dir / f"scaler_{args.window_seconds}s.npz")

    seq_summary: dict[str, dict[str, list[int]]] = {}
    for horizon in DEFAULT_HORIZONS:
        seq_summary[f"k{horizon}"] = {}
        for split_name, split_df in splits.items():
            seq = build_sliding_sequences(
                split_df,
                scaled_splits[split_name],
                seq_len=args.seq_len,
                horizon=horizon,
            )
            np.savez(
                args.processed_dir / f"sequences_{args.window_seconds}s_k{horizon}_{split_name}.npz",
                X_hist=seq.X_hist,
                Y_future=seq.Y_future,
                y_current=seq.y_current,
                y_future_any=seq.y_future_any,
                y_future_steps=seq.y_future_steps,
                attack_label_current=seq.attack_label_current.astype(str),
                attack_label_horizon=seq.attack_label_horizon.astype(str),
            )
            seq_summary[f"k{horizon}"][split_name] = list(seq.X_hist.shape)

    ablation_report = run_window_size_ablation(
        flows_df,
        seq_len=args.seq_len,
        horizons=DEFAULT_HORIZONS,
        seed=args.seed,
        output_dir=args.reports_dir,
    )

    summary = {
        "seed": args.seed,
        "small_sample_rows_per_file": max_rows,
        "total_flows_loaded": int(len(flows_df)),
        "flows_per_day": {str(k): int(v) for k, v in flows_df["day_id"].value_counts().items()},
        "attack_labels_flow_level": {
            str(k): int(v) for k, v in flows_df["attack_label"].value_counts().items()
        },
        "default_window_seconds": args.window_seconds,
        "state_dim": len(STATE_FEATURE_COLUMNS),
        "state_feature_columns": list(STATE_FEATURE_COLUMNS),
        "windows_per_split": {k: int(len(v)) for k, v in splits.items()},
        "attack_windows_per_split": {
            k: int(v["is_attack"].sum()) for k, v in splits.items()
        },
        "sequence_shapes": seq_summary,
        "ablation_report_path": (args.reports_dir / "phase1_window_ablation.json").as_posix(),
        "ablation_window_seconds": [r["window_seconds"] for r in ablation_report["ablation"]],
    }
    (args.reports_dir / "phase1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
