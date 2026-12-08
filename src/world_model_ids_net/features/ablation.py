"""Window-size ablation (1s / 5s / 10s) and Phase 1 summary report generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score

from world_model_ids_net.config import (
    ABLATION_WINDOW_SECONDS,
    DEFAULT_HORIZONS,
    DEFAULT_SEED,
    DEFAULT_SEQ_LEN,
    REPORTS_DIR,
    STATE_FEATURE_COLUMNS,
)
from world_model_ids_net.features.windowing import (
    TrainOnlyStandardScaler,
    build_sliding_sequences,
    build_time_windows,
    split_windows_chronological,
)


def _compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fpr = float(fp / max(fp + tn, 1))
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(fpr, 4),
    }


def run_window_size_ablation(
    flows_df: pd.DataFrame,
    *,
    window_sizes: Sequence[int] = ABLATION_WINDOW_SECONDS,
    seq_len: int = DEFAULT_SEQ_LEN,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    seed: int = DEFAULT_SEED,
    output_dir: str | Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Run Phase 1 1s / 5s / 10s window-size ablation on CIC-IDS-2018 flows."""
    rows: list[dict[str, Any]] = []

    for w_sec in window_sizes:
        windows_df = build_time_windows(flows_df, window_seconds=w_sec)
        splits = split_windows_chronological(windows_df)

        scaler = TrainOnlyStandardScaler().fit(splits["train"])
        x_train = scaler.transform(splits["train"])
        x_val = scaler.transform(splits["val"])
        x_test = scaler.transform(splits["test"])

        y_train = splits["train"]["is_attack"].to_numpy(dtype=np.int64)
        y_val = splits["val"]["is_attack"].to_numpy(dtype=np.int64)
        y_test = splits["test"]["is_attack"].to_numpy(dtype=np.int64)

        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        if len(np.unique(y_train)) >= 2:
            clf.fit(x_train, y_train)
            val_metrics = _compute_binary_metrics(y_val, clf.predict(x_val))
            test_metrics = _compute_binary_metrics(y_test, clf.predict(x_test))
        else:
            val_metrics = {"macro_f1": 0.0, "precision": 0.0, "recall": 0.0, "fpr": 0.0}
            test_metrics = {"macro_f1": 0.0, "precision": 0.0, "recall": 0.0, "fpr": 0.0}

        seq_counts: dict[str, dict[str, int]] = {}
        for h in horizons:
            seq_tr = build_sliding_sequences(splits["train"], x_train, seq_len=seq_len, horizon=h)
            seq_va = build_sliding_sequences(splits["val"], x_val, seq_len=seq_len, horizon=h)
            seq_te = build_sliding_sequences(splits["test"], x_test, seq_len=seq_len, horizon=h)
            seq_counts[f"k{h}"] = {
                "train": int(len(seq_tr.X_hist)),
                "val": int(len(seq_va.X_hist)),
                "test": int(len(seq_te.X_hist)),
            }

        flow_counts = windows_df["flow_count"].to_numpy(dtype=np.float64)
        non_empty = flow_counts[flow_counts > 0]
        rows.append(
            {
                "window_seconds": int(w_sec),
                "history_seconds": int(seq_len * w_sec),
                "total_windows": int(len(windows_df)),
                "non_empty_windows": int(len(non_empty)),
                "empty_window_rate": round(float(np.mean(flow_counts == 0)), 4),
                "mean_flows_per_nonempty_window": round(
                    float(np.mean(non_empty)) if len(non_empty) else 0.0, 2
                ),
                "median_flows_per_nonempty_window": round(
                    float(np.median(non_empty)) if len(non_empty) else 0.0, 2
                ),
                "split_windows": {
                    "train": int(len(splits["train"])),
                    "val": int(len(splits["val"])),
                    "test": int(len(splits["test"])),
                },
                "split_attack_windows": {
                    "train": int(y_train.sum()),
                    "val": int(y_val.sum()),
                    "test": int(y_test.sum()),
                },
                "sequence_counts": seq_counts,
                "lr_probe_val": val_metrics,
                "lr_probe_test": test_metrics,
            }
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": int(seed),
        "state_dim": len(STATE_FEATURE_COLUMNS),
        "seq_len": int(seq_len),
        "horizons": [int(h) for h in horizons],
        "ablation": rows,
    }
    report_path = out_dir / "phase1_window_ablation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
