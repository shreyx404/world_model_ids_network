"""Export static JSON files to ui/public/data/ strictly from generated reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_eval_rows(
    models_dict: dict[str, Any],
    rel_delays: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    row_specs = [
        ("logistic_regression", "Logistic Regression", "lr", None),
        ("plain_lstm", "Plain LSTM", "lstm", None),
        ("persistence", "Persistence", "pers", None),
        (
            "world_model_benign_k5",
            "World Model (benign-only)",
            "wm_benign",
            "world_model_benign_k5_vs_logistic_regression",
        ),
        (
            "world_model_supervised_k5",
            "World Model + supervised head",
            "wm_sup",
            "world_model_supervised_k5_vs_logistic_regression",
        ),
    ]
    rows: list[dict[str, Any]] = []
    for key, label, short_id, delay_key in row_specs:
        m = models_dict[key]
        ci = m.get("ci_95", {})
        med_w = None
        med_s = None
        both_ep = None
        total_ep = None
        wm_ep = None
        if rel_delays is not None and delay_key and delay_key in rel_delays:
            d = rel_delays[delay_key]
            med_w = d.get("median_relative_delay_windows")
            med_s = d.get("median_relative_delay_seconds")
            both_ep = d.get("both_detected_episodes")
            total_ep = d.get("total_episodes")
            wm_ep = d.get("wm_detected_episodes")
        elif rel_delays is not None and key == "logistic_regression":
            med_w = 0.0
            med_s = 0.0
            d_ref = rel_delays.get("world_model_benign_k5_vs_logistic_regression", {})
            both_ep = d_ref.get("baseline_detected_episodes")
            total_ep = d_ref.get("total_episodes")
            wm_ep = both_ep
        rows.append(
            {
                "id": short_id,
                "key": key,
                "label": label,
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "pr_auc_ci": ci.get("pr_auc_ci", [m["pr_auc"], m["pr_auc"]]),
                "macro_f1": m["macro_f1"],
                "macro_f1_ci": ci.get("macro_f1_ci", [m["macro_f1"], m["macro_f1"]]),
                "precision": m["precision"],
                "recall": m["recall"],
                "fpr": m["fpr"],
                "fpr_at_80_recall": m["fpr_at_80_recall"],
                "false_alerts_per_hour": m["false_alerts_per_hour"],
                "tp": m.get("tp"),
                "fp": m.get("fp"),
                "tn": m.get("tn"),
                "fn": m.get("fn"),
                "threshold": m.get("threshold"),
                "median_relative_delay_windows": med_w,
                "median_relative_delay_seconds": med_s,
                "both_detected_episodes": both_ep,
                "detected_episodes": wm_ep,
                "total_episodes": total_ep,
                "windows_by_class": m["windows_by_class"],
            }
        )
    return rows


def export_all(
    *,
    reports_dir: Path = Path("artifacts/reports"),
    replays_path: Path = Path("artifacts/precomputed_replays.json"),
    crosswalk_path: Path = Path("data/attack_crosswalk.json"),
    out_dir: Path = Path("ui/public/data"),
) -> dict[str, str]:
    p1 = _load_json(reports_dir / "phase1_summary.json")
    p1_ab = _load_json(reports_dir / "phase1_window_ablation.json")
    p2 = _load_json(reports_dir / "phase2_world_model_report.json")
    p3 = _load_json(reports_dir / "phase3_evaluation_report.json")
    replays_raw = _load_json(replays_path)
    crosswalk_raw = _load_json(crosswalk_path)

    out_dir.mkdir(parents=True, exist_ok=True)

    comp = p3["baseline_comparison"]
    rows_full = _build_eval_rows(comp["models"], comp["relative_detection_delay"])
    rows_5pct = _build_eval_rows(comp["models_5pct_prevalence"], None)

    wm_benign_k5 = comp["models"]["world_model_benign_k5"]
    lr_m = comp["models"]["logistic_regression"]
    rel_lr = comp["relative_detection_delay"]["world_model_benign_k5_vs_logistic_regression"]
    rel_lstm = comp["relative_detection_delay"]["world_model_benign_k5_vs_plain_lstm"]
    tt = p3["threshold_transfer"]
    ctu = p3["cross_dataset_ctu13"]

    what_did_not_work: list[str] = []
    if lr_m["macro_f1"] > wm_benign_k5["macro_f1"]:
        what_did_not_work.append(
            f"Logistic Regression achieved higher Macro-F1 ({lr_m['macro_f1']:.4f}) than the benign-only World Model ({wm_benign_k5['macro_f1']:.4f}) on the full test split."
        )
    if rel_lr["median_relative_delay_windows"] is not None and rel_lr["median_relative_delay_windows"] <= 0:
        what_did_not_work.append(
            f"On shared episodes ({rel_lr['both_detected_episodes']}/{rel_lr['total_episodes']}), the benign-only World Model (K=5) had median relative delay {rel_lr['median_relative_delay_windows']:+.1f} windows ({rel_lr['median_relative_delay_seconds']:+.1f}s) vs Logistic Regression (positive = WM earlier)."
        )
    if tt["fpr_drift_span_across_days"] > 0.02:
        what_did_not_work.append(
            f"Benign FPR at a pooled threshold drifted by {tt['fpr_drift_span_across_days']:.4f} across capture days, showing day-to-day baseline shift."
        )
    if ctu.get("status") == "pending":
        what_did_not_work.append(
            "Cross-dataset evaluation on CTU-13 remains pending because no local CTU-13 captures are present."
        )

    replays_list = replays_raw["replays"]
    # Pick a K=5 replay with attacks and alerts as the default cover/demo replay
    default_replay = next(
        (
            r["replay_id"]
            for r in replays_list
            if r["horizon"] == 5 and r["n_attack_frames"] > 0 and any(f["world_model_alert"] == 1 for f in r["frames"])
        ),
        replays_list[0]["replay_id"] if replays_list else "",
    )

    summary_payload = {
        "project": "World Model IDS (Network)",
        "headline_model": "World Model (benign-only)",
        "secondary_model": "World Model + supervised head",
        "window_seconds": int(p3["window_seconds"]),
        "lookahead_k3_seconds": 15,
        "lookahead_k5_seconds": 25,
        "datasets": sorted(list(p1["flows_per_day"].keys())),
        "total_flows_loaded": int(p1["total_flows_loaded"]),
        "attack_labels_flow_level": p1["attack_labels_flow_level"],
        "headline_metrics_k5": {
            "pr_auc": wm_benign_k5["pr_auc"],
            "pr_auc_ci": wm_benign_k5["ci_95"]["pr_auc_ci"],
            "roc_auc": wm_benign_k5["roc_auc"],
            "macro_f1": wm_benign_k5["macro_f1"],
            "macro_f1_ci": wm_benign_k5["ci_95"]["macro_f1_ci"],
            "fpr": wm_benign_k5["fpr"],
            "false_alerts_per_hour": wm_benign_k5["false_alerts_per_hour"],
            "windows_by_class": wm_benign_k5["windows_by_class"],
        },
        "default_replay_id": default_replay,
        "ctu13_status": ctu.get("status", "pending"),
    }

    eval_payload = {
        "seed": int(p3["seed"]),
        "window_seconds": int(p3["window_seconds"]),
        "windows_by_class": comp["windows_by_class"],
        "windows_by_class_5pct": comp["windows_by_class_5pct"],
        "rows_full": rows_full,
        "rows_5pct": rows_5pct,
        "relative_detection_delay": {
            "benign_k5_vs_lr": {k: v for k, v in rel_lr.items() if k != "episodes"},
            "benign_k5_vs_plain_lstm": {k: v for k, v in rel_lstm.items() if k != "episodes"},
            "all_comparisons": {
                name: {k: v for k, v in val.items() if k != "episodes"}
                for name, val in comp["relative_detection_delay"].items()
            },
        },
        "forecast_mse_vs_persistence": {
            "k3": p2["horizons"]["k3"]["forecast_mse_vs_persistence"],
            "k5": p2["horizons"]["k5"]["forecast_mse_vs_persistence"],
            "mse_diagnostics_k5": p2["mse_diagnostics_k5"],
        },
        "window_ablation": p1_ab["ablation"],
        "leave_one_attack_out_same_day": p3["leave_one_attack_out_same_day"],
        "unseen_day_plus_attack_stress_case": p3["unseen_day_plus_attack_stress_case"],
        "threshold_transfer": tt,
        "cross_dataset_ctu13": ctu,
        "what_did_not_work": what_did_not_work,
    }

    from world_model_ids_net.config import (
        CICIDS_REQUIRED_COLUMNS,
        DEFAULT_CLIP_Z,
        FLOW_STAT_FEATURES,
        IAT_STAT_FEATURES,
        PROTOCOL_ONEHOT_FEATURES,
        STATE_FEATURE_COLUMNS,
        TCP_FLAG_FEATURES,
    )
    from world_model_ids_net.explainability.shap_explainer import FEATURE_PLAIN_LABELS

    feature_catalog: list[dict[str, Any]] = []
    group_specs = (
        ("Flow Statistics", FLOW_STAT_FEATURES, True),
        ("TCP Flags", TCP_FLAG_FEATURES, True),
        ("Timing / IAT Statistics", IAT_STAT_FEATURES, True),
        ("Protocol Indicators", PROTOCOL_ONEHOT_FEATURES, False),
    )
    for group_name, cols, continuous in group_specs:
        for col in cols:
            high_desc, low_desc = FEATURE_PLAIN_LABELS.get(col, (col, col))
            feature_catalog.append(
                {
                    "name": col,
                    "group": group_name,
                    "continuous": continuous,
                    "transform": "signed_log1p + train_zscore (±5 clip)" if continuous else "binary_onehot_passthrough",
                    "high_description": high_desc,
                    "low_description": low_desc,
                    "index": STATE_FEATURE_COLUMNS.index(col),
                }
            )

    def _compact_horizon(h_obj: dict[str, Any]) -> dict[str, Any]:
        pre = h_obj["pretrain"]
        return {
            "horizon": h_obj["horizon"],
            "lookahead_seconds": h_obj["lookahead_seconds_at_5s"],
            "config": h_obj["config"],
            "pretrain": {
                "lr": pre["lr"],
                "patience": pre["patience"],
                "epochs_ran": pre["epochs_ran"],
                "best_epoch": pre["best_epoch"],
                "n_benign_train_sequences": pre["n_benign_train_sequences"],
                "n_benign_val_sequences": pre["n_benign_val_sequences"],
                "train_huber_curve": pre["train_huber_curve"],
                "val_huber_curve": pre["val_huber_curve"],
                "val_mse_autoregressive_curve": pre["val_mse_autoregressive_curve"],
                "initial_val_mse": pre["initial_val_mse"],
                "final_val_mse": pre["final_val_mse"],
                "calibrated_div_prob_threshold": pre["calibrated_div_prob_threshold"],
            },
            "checkpoints": h_obj.get("checkpoints", {}),
        }

    observatory_payload = {
        "dataset": {
            "name": "CSE-CIC-IDS2018",
            "seed": int(p1["seed"]),
            "small_sample_rows_per_file": int(p1["small_sample_rows_per_file"]),
            "total_flows_loaded": int(p1["total_flows_loaded"]),
            "flows_per_day": p1["flows_per_day"],
            "attack_labels_flow_level": p1["attack_labels_flow_level"],
            "default_window_seconds": int(p1["default_window_seconds"]),
            "seq_len": int(replays_raw.get("seq_len", 12)),
            "context_seconds": int(replays_raw.get("seq_len", 12)) * int(p1["default_window_seconds"]),
            "state_dim": int(p1["state_dim"]),
            "windows_per_split": p1["windows_per_split"],
            "attack_windows_per_split": p1["attack_windows_per_split"],
            "sequence_shapes": p1["sequence_shapes"],
            "clip_z": float(DEFAULT_CLIP_Z),
            "required_csv_columns": list(CICIDS_REQUIRED_COLUMNS),
        },
        "features": {
            "total_count": len(feature_catalog),
            "group_counts": {
                "Flow Statistics": len(FLOW_STAT_FEATURES),
                "TCP Flags": len(TCP_FLAG_FEATURES),
                "Timing / IAT Statistics": len(IAT_STAT_FEATURES),
                "Protocol Indicators": len(PROTOCOL_ONEHOT_FEATURES),
            },
            "items": feature_catalog,
        },
        "world_model": {
            "k3": _compact_horizon(p2["horizons"]["k3"]),
            "k5": _compact_horizon(p2["horizons"]["k5"]),
        },
        "runtime": {
            "mode": "offline_precomputed",
            "backend_api_connected": False,
            "ctu13_status": ctu.get("status", "pending"),
            "ctu13_reason": ctu.get("reason", ""),
            "last_completed_phase": "Phase 4 · Precomputed Replays & SHAP Export",
            "artifact_files": {
                "phase1_summary": str(reports_dir / "phase1_summary.json"),
                "phase1_ablation": str(reports_dir / "phase1_window_ablation.json"),
                "phase2_report": str(reports_dir / "phase2_world_model_report.json"),
                "phase3_report": str(reports_dir / "phase3_evaluation_report.json"),
                "replays": str(replays_path),
                "crosswalk": str(crosswalk_path),
            },
        },
    }

    written: dict[str, str] = {}
    export_pairs: list[tuple[str, Any]] = [
        ("summary.json", summary_payload),
        ("replays.json", replays_raw),
        ("eval.json", eval_payload),
        ("crosswalk.json", crosswalk_raw),
        ("observatory.json", observatory_payload),
    ]
    addons_file = reports_dir / "research_addons_report.json"
    manifest_file = reports_dir / "experiment_manifest.json"
    if addons_file.exists():
        addons_obj = _load_json(addons_file)
        if manifest_file.exists():
            addons_obj["manifest"] = _load_json(manifest_file)
        export_pairs.append(("research_addons.json", addons_obj))

    for fname, obj in export_pairs:
        dest = out_dir / fname
        dest.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        written[fname] = dest.as_posix()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Export static JSON files for ui/public/data/.")
    parser.add_argument("--reports-dir", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--replays-path", type=Path, default=Path("artifacts/precomputed_replays.json"))
    parser.add_argument("--crosswalk-path", type=Path, default=Path("data/attack_crosswalk.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("ui/public/data"))
    args = parser.parse_args()

    written = export_all(
        reports_dir=args.reports_dir,
        replays_path=args.replays_path,
        crosswalk_path=args.crosswalk_path,
        out_dir=args.out_dir,
    )
    print(json.dumps(written, indent=2))


if __name__ == "__main__":
    main()
