"""Non-destructive runner for Master Add-On research experiments (no overwriting of Phase 1-3 baselines)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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
from world_model_ids_net.data.ctu13_loader import RAW_CTU13_DIR, get_ctu13_compatibility_report
from world_model_ids_net.data.pcap_extension import inspect_pcap_support
from world_model_ids_net.evaluation.calibration import (
    compute_threshold_sensitivity_curve,
    evaluate_calibration_experiment,
    select_validation_threshold_policies,
)
from world_model_ids_net.evaluation.drift import analyze_cross_day_drift
from world_model_ids_net.evaluation.experiments import run_ctu13_cross_dataset_test
from world_model_ids_net.evaluation.metrics import compute_classification_metrics, resample_prevalence_indices
from world_model_ids_net.evaluation.stage_forecasting import evaluate_stage_forecasting_scope
from world_model_ids_net.explainability.shap_explainer import WorldModelShapExplainer, verify_shap_attributions
from world_model_ids_net.features.windowing import SlidingSequences, TrainOnlyStandardScaler
from world_model_ids_net.models.baselines import LogisticRegressionBaseline, score_plain_lstm_timeline, train_plain_lstm_classifier
from world_model_ids_net.models.crosswalk import load_attack_crosswalk
from world_model_ids_net.models.world_model import LSTMWorldModel, compute_causal_window_timeline
from world_model_ids_net.reproducibility import (
    build_experiment_manifest,
    save_experiment_manifest,
    verify_experiment_manifest,
)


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


def run_addons(
    *,
    processed_dir: Path = PROCESSED_DIR,
    ckpt_dir: Path = Path("artifacts/checkpoints"),
    reports_dir: Path = REPORTS_DIR,
    ctu_dir: Path = RAW_CTU13_DIR,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    train_win = pd.read_csv(processed_dir / f"windows_{window_seconds}s_train.csv")
    val_win = pd.read_csv(processed_dir / f"windows_{window_seconds}s_val.csv")
    test_win = pd.read_csv(processed_dir / f"windows_{window_seconds}s_test.csv")
    scaler = TrainOnlyStandardScaler.load_npz(processed_dir / f"scaler_{window_seconds}s.npz")

    x_tr = scaler.transform(train_win)
    x_va = scaler.transform(val_win)
    x_te = scaler.transform(test_win)

    train_seq_k5 = _load_npz(processed_dir / f"sequences_{window_seconds}s_k5_train.npz", train_win)
    val_seq_k5 = _load_npz(processed_dir / f"sequences_{window_seconds}s_k5_val.npz", val_win)
    test_seq_k5 = _load_npz(processed_dir / f"sequences_{window_seconds}s_k5_test.npz", test_win)

    wm_b3 = LSTMWorldModel.load_checkpoint(ckpt_dir / "world_model_benign_k3.pt")
    wm_b5 = LSTMWorldModel.load_checkpoint(ckpt_dir / "world_model_benign_k5.pt")
    wm_s5 = LSTMWorldModel.load_checkpoint(ckpt_dir / "world_model_supervised_k5.pt")
    crosswalk = load_attack_crosswalk(CROSSWALK_PATH)

    # Validation & Test causal timelines (test remains strictly untouched during calibrator fit)
    val_b5 = compute_causal_window_timeline(wm_b5, val_win, x_va, seq_len=seq_len, benign_only_score=True)
    test_b5 = compute_causal_window_timeline(wm_b5, test_win, x_te, seq_len=seq_len, benign_only_score=True)
    val_b3 = compute_causal_window_timeline(wm_b3, val_win, x_va, seq_len=seq_len, benign_only_score=True)
    test_b3 = compute_causal_window_timeline(wm_b3, test_win, x_te, seq_len=seq_len, benign_only_score=True)
    val_s5 = compute_causal_window_timeline(wm_s5, val_win, x_va, seq_len=seq_len, benign_only_score=False)
    test_s5 = compute_causal_window_timeline(wm_s5, test_win, x_te, seq_len=seq_len, benign_only_score=False)

    vm_val = val_b5["valid_score"].to_numpy(dtype=bool)
    vm_test = test_b5["valid_score"].to_numpy(dtype=bool)
    yv_val = val_b5.loc[vm_val, "is_attack"].to_numpy(dtype=np.int64)
    yv_test = test_b5.loc[vm_test, "is_attack"].to_numpy(dtype=np.int64)
    subsegs_test = test_b5.loc[vm_test, "subsegment_id"].astype(str).tolist()
    labels_test = test_b5.loc[vm_test, "dominant_attack_label"].astype(str).tolist()

    lr = LogisticRegressionBaseline(seed=seed).fit(
        x_tr,
        train_win["is_attack"].to_numpy(dtype=np.int64),
        x_va,
        val_win["is_attack"].to_numpy(dtype=np.int64),
    )
    lr_val = lr.predict_proba(x_va)[vm_val]
    lr_test = lr.predict_proba(x_te)[vm_test]

    plain_lstm, _ = train_plain_lstm_classifier(train_seq_k5, val_seq_k5, hidden_dim=32, epochs=15, seed=seed)
    lstm_val = score_plain_lstm_timeline(plain_lstm, val_win, x_va, seq_len=seq_len)[vm_val]
    lstm_test = score_plain_lstm_timeline(plain_lstm, test_win, x_te, seq_len=seq_len)[vm_test]

    # 1. Calibration experiments (Platt + Isotonic fit ONLY on validation + empirical benign-tail p-value)
    val_benign_z_k5 = val_b5.loc[vm_val & (val_b5["is_attack"].to_numpy() == 0), "z_divergence"].to_numpy()
    val_benign_z_k3 = val_b3.loc[vm_val & (val_b3["is_attack"].to_numpy() == 0), "z_divergence"].to_numpy()

    cal_experiments = [
        evaluate_calibration_experiment(
            model_name="World Model (benign-only, K=5)",
            val_scores=val_b5.loc[vm_val, "p_divergence"].to_numpy(),
            y_val=yv_val,
            test_scores=test_b5.loc[vm_test, "p_divergence"].to_numpy(),
            y_test=yv_test,
            test_labels=labels_test,
            is_benign_only_anomaly=True,
            val_benign_z=val_benign_z_k5,
            test_z=test_b5.loc[vm_test, "z_divergence"].to_numpy(),
            seed=seed,
        ),
        evaluate_calibration_experiment(
            model_name="World Model (benign-only, K=3)",
            val_scores=val_b3.loc[vm_val, "p_divergence"].to_numpy(),
            y_val=yv_val,
            test_scores=test_b3.loc[vm_test, "p_divergence"].to_numpy(),
            y_test=yv_test,
            test_labels=labels_test,
            is_benign_only_anomaly=True,
            val_benign_z=val_benign_z_k3,
            test_z=test_b3.loc[vm_test, "z_divergence"].to_numpy(),
            seed=seed,
        ),
        evaluate_calibration_experiment(
            model_name="World Model + supervised head (K=5)",
            val_scores=val_s5.loc[vm_val, "p_infil"].to_numpy(),
            y_val=yv_val,
            test_scores=test_s5.loc[vm_test, "p_infil"].to_numpy(),
            y_test=yv_test,
            test_labels=labels_test,
            is_benign_only_anomaly=False,
            seed=seed,
        ),
        evaluate_calibration_experiment(
            model_name="Logistic Regression",
            val_scores=lr_val,
            y_val=yv_val,
            test_scores=lr_test,
            y_test=yv_test,
            test_labels=labels_test,
            is_benign_only_anomaly=False,
            seed=seed,
        ),
        evaluate_calibration_experiment(
            model_name="Plain LSTM (no rollout)",
            val_scores=lstm_val,
            y_val=yv_val,
            test_scores=lstm_test,
            y_test=yv_test,
            test_labels=labels_test,
            is_benign_only_anomaly=False,
            seed=seed,
        ),
    ]
    cal_summary_rows = [
        {
            "model": c["model"],
            "score_kind": c["score_kind"],
            "test_roc_auc": c["test_roc_auc"],
            "raw_brier": c["uncalibrated"]["brier_score"],
            "raw_ece": c["uncalibrated"]["ece"],
            "platt_brier": c.get("platt_calibrated", {}).get("brier_score"),
            "platt_ece": c.get("platt_calibrated", {}).get("ece"),
            "isotonic_brier": c.get("isotonic_calibrated", {}).get("brier_score"),
            "isotonic_ece": c.get("isotonic_calibrated", {}).get("ece"),
            "defensible": c["probability_calibration_defensible"],
            "recommendation": c["honest_recommendation"],
        }
        for c in cal_experiments
    ]

    # 2. Multi-prevalence sweep (1%, 5%, 10%, original test)
    wm_b5_scores = test_b5.loc[vm_test, "p_divergence"].to_numpy()
    wm_b5_thr = float(wm_b5.decision_threshold.item())
    prevalence_sweep: list[dict[str, Any]] = []
    for target_p in (0.01, 0.05, 0.10, None):
        if target_p is None:
            idx = np.arange(len(yv_test))
            tag = "original_test"
        else:
            idx = resample_prevalence_indices(yv_test, target_prevalence=target_p, seed=seed)
            tag = f"{int(target_p * 100)}%"
        yt_sub = yv_test[idx]
        ys_sub = wm_b5_scores[idx]
        yp_sub = (ys_sub >= wm_b5_thr).astype(np.int64)
        m = compute_classification_metrics(yt_sub, yp_sub, ys_sub, window_seconds=window_seconds)
        prevalence_sweep.append(
            {
                "regime": tag,
                "n_benign": m.windows_by_class["benign"],
                "n_attack": m.windows_by_class["attack"],
                "actual_prevalence": m.windows_by_class["attack_prevalence"],
                "roc_auc": m.roc_auc,
                "pr_auc": m.pr_auc,
                "precision": m.precision,
                "recall": m.recall,
                "fpr": m.fpr,
                "false_alerts_per_hour": m.false_alerts_per_hour,
            }
        )

    # 3. Threshold sensitivity curves & policies
    threshold_curve_k5 = compute_threshold_sensitivity_curve(
        yv_test, wm_b5_scores, group_ids=subsegs_test, window_seconds=window_seconds
    )
    threshold_policies_k5 = select_validation_threshold_policies(
        val_b5.loc[vm_val, "p_divergence"].to_numpy(),
        yv_val,
        original_threshold=wm_b5_thr,
        window_seconds=window_seconds,
    )

    # 4. Domain shift & drift monitoring across capture days
    all_win = pd.concat([train_win, val_win, test_win], ignore_index=True)
    x_all = np.vstack([x_tr, x_va, x_te])
    drift_monitoring = analyze_cross_day_drift(all_win, x_all, benign_only=True)

    # 5. Scoped experimental stage forecasting audit
    stage_audit = evaluate_stage_forecasting_scope(
        wm_benign_k3=wm_b3,
        wm_benign_k5=wm_b5,
        wm_supervised_k5=wm_s5,
        val_seq_X=val_seq_k5.X_hist,
        val_labels=val_seq_k5.attack_label_current,
        test_seq_X=test_seq_k5.X_hist,
        test_labels=test_seq_k5.attack_label_current,
        crosswalk=crosswalk,
    )

    # 6. SHAP Attribution Verification
    benign_bg = train_seq_k5.X_hist[train_seq_k5.y_current == 0]
    shap_exp = WorldModelShapExplainer(wm_b5, benign_bg, benign_only=True, seed=seed)
    sample_idx = int(np.flatnonzero(test_seq_k5.y_current == 1)[0]) if np.any(test_seq_k5.y_current == 1) else 0
    shap_validation = verify_shap_attributions(shap_exp, test_seq_k5.X_hist[sample_idx])

    # 7. CTU-13 compatibility & P2 PCAP inspection
    ctu_status = run_ctu13_cross_dataset_test(wm_model=wm_b5, scaler=scaler, ctu_dir=ctu_dir, window_seconds=window_seconds, seq_len=seq_len)
    ctu_compat = get_ctu13_compatibility_report()
    pcap_status = inspect_pcap_support()

    report_path = reports_dir / "research_addons_report.json"
    addons_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "calibration": {
            "validation_fit_only": True,
            "summary_rows": cal_summary_rows,
            "experiments": cal_experiments,
        },
        "prevalence_sweep_k5": prevalence_sweep,
        "threshold_sensitivity": {
            "policies": threshold_policies_k5,
            "curve_k5": threshold_curve_k5,
        },
        "drift_monitoring": drift_monitoring,
        "stage_forecasting": stage_audit,
        "shap_validation": shap_validation,
        "ctu13": {
            "evaluation": ctu_status,
            "compatibility": ctu_compat,
        },
        "pcap_extension": pcap_status,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(addons_payload, indent=2), encoding="utf-8")

    # 8. Build & save cryptographic provenance manifest AFTER writing report
    manifest = build_experiment_manifest(extra_artifact_paths=[report_path])
    manifest_path = save_experiment_manifest(manifest, reports_dir / "experiment_manifest.json")
    verification = verify_experiment_manifest(manifest)

    return {
        "report_path": report_path.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "verification": verification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run World Model IDS Master Add-On research experiments.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--ctu-dir", type=Path, default=RAW_CTU13_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    out = run_addons(
        processed_dir=args.processed_dir,
        ckpt_dir=args.ckpt_dir,
        reports_dir=args.reports_dir,
        ctu_dir=args.ctu_dir,
        seed=args.seed,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
