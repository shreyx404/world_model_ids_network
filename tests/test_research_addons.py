"""Comprehensive tests for Master Add-On modules (CSV pipeline, calibration, drift, SHAP, CTU-13, provenance)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from world_model_ids_net.config import STATE_FEATURE_COLUMNS
from world_model_ids_net.data.ctu13_loader import get_ctu13_compatibility_report
from world_model_ids_net.data.pcap_extension import inspect_pcap_support
from world_model_ids_net.evaluation.calibration import (
    compute_empirical_benign_tail_pvalue,
    compute_threshold_sensitivity_curve,
    evaluate_calibration_experiment,
)
from world_model_ids_net.evaluation.drift import analyze_cross_day_drift, compare_window_distributions
from world_model_ids_net.evaluation.experiments import run_ctu13_cross_dataset_test
from world_model_ids_net.explainability.shap_explainer import WorldModelShapExplainer, verify_shap_attributions
from world_model_ids_net.features.windowing import TrainOnlyStandardScaler, build_time_windows
from world_model_ids_net.inference_service import (
    _sample_schema_template_csv,
    compute_run_threshold_whatif,
    compute_run_window_shap,
    run_csv_inference_pipeline,
    validate_and_prepare_csv,
)
from world_model_ids_net.models.world_model import LSTMWorldModel, WorldModelConfig
from world_model_ids_net.reproducibility import (
    build_experiment_manifest,
    verify_experiment_manifest,
)


def _synthetic_cicids_bytes(n_rows: int = 90, *, include_label: bool = True) -> bytes:
    ts = pd.date_range("2018-03-01 10:00:00", periods=n_rows, freq="1s")
    data: dict[str, object] = {
        "Dst Port": [22 if i >= 55 else 443 for i in range(n_rows)],
        "Protocol": [6] * n_rows,
        "Timestamp": ts.strftime("%d/%m/%Y %H:%M:%S"),
        "Flow Duration": [15000] * n_rows,
        "Tot Fwd Pkts": [25 if i >= 55 else 5 for i in range(n_rows)],
        "Tot Bwd Pkts": [4] * n_rows,
        "TotLen Fwd Pkts": [2000 if i >= 55 else 500 for i in range(n_rows)],
        "TotLen Bwd Pkts": [300] * n_rows,
        "Flow Byts/s": [35000.0 if i >= 55 else 1500.0 for i in range(n_rows)],
        "Flow Pkts/s": [300.0 if i >= 55 else 12.0 for i in range(n_rows)],
        "Flow IAT Mean": [200.0] * n_rows,
        "Flow IAT Std": [30.0] * n_rows,
        "Flow IAT Max": [450.0] * n_rows,
        "Flow IAT Min": [10.0] * n_rows,
        "Fwd IAT Mean": [180.0] * n_rows,
        "Fwd IAT Std": [25.0] * n_rows,
        "Bwd IAT Mean": [190.0] * n_rows,
        "Bwd IAT Std": [28.0] * n_rows,
        "Pkt Len Mean": [90.0] * n_rows,
        "Pkt Len Std": [20.0] * n_rows,
        "FIN Flag Cnt": [1] * n_rows,
        "SYN Flag Cnt": [5 if i >= 55 else 1 for i in range(n_rows)],
        "RST Flag Cnt": [0] * n_rows,
        "PSH Flag Cnt": [1] * n_rows,
        "ACK Flag Cnt": [2] * n_rows,
        "URG Flag Cnt": [0] * n_rows,
        "Down/Up Ratio": [1.0] * n_rows,
        "Active Mean": [100.0] * n_rows,
        "Idle Mean": [240.0] * n_rows,
    }
    if include_label:
        data["Label"] = ["SSH-Bruteforce" if i >= 55 else "Benign" for i in range(n_rows)]
    return pd.DataFrame(data).to_csv(index=False).encode("utf-8")


def test_csv_validation_rejects_bad_and_handles_edge_cases() -> None:
    # 1. Missing required columns rejected
    bad_df, bad_rep = validate_and_prepare_csv(b"Dst Port,Protocol\n80,6\n", "bad.csv")
    assert bad_df is None
    assert bad_rep["compatible"] is False
    assert "Timestamp" in bad_rep["missing_columns"]

    # 2. Sample template validates cleanly
    tmpl_bytes = _sample_schema_template_csv().encode("utf-8")
    ok_df, ok_rep = validate_and_prepare_csv(tmpl_bytes, "template.csv")
    assert ok_df is not None and ok_rep["compatible"] is True
    assert len(ok_rep["unexpected_columns"]) == 0

    # 3. Unlabeled CSV allowed without leaking Label into features
    unlabeled_bytes = _synthetic_cicids_bytes(80, include_label=False)
    u_df, u_rep = validate_and_prepare_csv(unlabeled_bytes, "unlabeled.csv")
    assert u_df is not None
    assert u_rep["label_column_present"] is False
    assert u_rep["ground_truth_available"] is False


def test_end_to_end_csv_inference_k3_k5_shap_and_threshold(tmp_path: Path) -> None:
    raw_bytes = _synthetic_cicids_bytes(100, include_label=True)
    # Use local synthetic scaler + checkpoint inside tmp_path so test is isolated
    df, _ = validate_and_prepare_csv(raw_bytes, "synth.csv")
    assert df is not None
    win_df = build_time_windows(df, window_seconds=5)
    scaler = TrainOnlyStandardScaler().fit(win_df)
    scaler_path = tmp_path / "scaler_5s.npz"
    scaler.save_npz(scaler_path)

    ckpt_dir = tmp_path / "ckpts"
    for h in (3, 5):
        m = LSTMWorldModel(WorldModelConfig(input_dim=35, hidden_dim=16, num_layers=1, horizon=h))
        m.save_checkpoint(ckpt_dir / f"world_model_benign_k{h}.pt")

    for horizon in (3, 5):
        payload, meta = run_csv_inference_pipeline(
            raw_bytes,
            "synth.csv",
            horizon=horizon,
            scaler_path=scaler_path,
            ckpt_dir=ckpt_dir,
            processed_dir=tmp_path,
        )
        assert meta["status_code"] == 200
        assert payload is not None
        assert payload["horizon"] == horizon
        assert payload["summary"]["feature_dim"] == len(STATE_FEATURE_COLUMNS)
        assert len(payload["frames"]) > 0
        f0 = payload["frames"][0]
        assert {"raw_divergence", "world_model_z_div", "world_model_p_div", "benign_tail_pvalue"} <= set(f0.keys())
        assert len(f0["raw_state_vector"]) == 35

        # Event-specific SHAP + threshold what-if simulation
        exp = compute_run_window_shap(payload, 0, detector="world_model_benign", top_k=5)
        assert len(exp["top_features"]) == 5
        assert exp["score_explained"] == "world_model_p_div"
        assert "feature_group" in exp["top_features"][0]

        whatif = compute_run_threshold_whatif(payload["frames"], threshold=0.45)
        assert whatif["label"] == "WHAT-IF DETECTOR SIMULATION"
        assert len(whatif["curve"]) == 19

    # Missing model error handling
    miss_payload, miss_meta = run_csv_inference_pipeline(
        raw_bytes,
        "synth.csv",
        horizon=5,
        scaler_path=scaler_path,
        ckpt_dir=tmp_path / "missing_ckpts",
        processed_dir=tmp_path,
    )
    assert miss_payload is None
    assert miss_meta["status_code"] == 503


def test_calibration_isolation_drift_ctu_shap_and_provenance(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    val_scores = np.concatenate([rng.uniform(0.05, 0.35, 30), rng.uniform(0.55, 0.9, 30)])
    y_val = np.array([0] * 30 + [1] * 30)
    test_scores = np.concatenate([rng.uniform(0.05, 0.35, 25), rng.uniform(0.55, 0.9, 25)])
    y_test = np.array([0] * 25 + [1] * 25)

    cal = evaluate_calibration_experiment(
        model_name="Synthetic Test Detector",
        val_scores=val_scores,
        y_val=y_val,
        test_scores=test_scores,
        y_test=y_test,
        is_benign_only_anomaly=True,
        val_benign_z=rng.normal(0.0, 1.0, 30),
        test_z=np.concatenate([rng.normal(0.0, 1.0, 25), rng.normal(3.0, 1.0, 25)]),
    )
    assert cal["probability_calibration_defensible"] is False
    assert "benign_tail_anomaly" in cal
    pvals = compute_empirical_benign_tail_pvalue(np.array([0.0, 1.0, 2.0]), np.array([3.0, -1.0]))
    assert pvals[0] < pvals[1]

    curve = compute_threshold_sensitivity_curve(y_test, test_scores)
    assert len(curve) == 19

    # Drift test
    df1 = pd.DataFrame({c: rng.normal(0.0, 1.0, 40) for c in STATE_FEATURE_COLUMNS})
    df2 = pd.DataFrame({c: rng.normal(2.5, 1.0, 40) for c in STATE_FEATURE_COLUMNS})
    df1["day_id"], df1["is_attack"] = "DayA", 0
    df2["day_id"], df2["is_attack"] = "DayB", 0
    drift = compare_window_distributions(df1, df2)
    assert drift["high_drift_features_count"] > 0
    cross = analyze_cross_day_drift(pd.concat([df1, df2], ignore_index=True), np.zeros((80, 35)))
    assert len(cross["pairwise_day_drift"]) == 1

    # CTU-13 pending + compatibility report + PCAP scope
    compat = get_ctu13_compatibility_report()
    assert "idle_mean_avg" in compat["unsupported_dimensions"]
    m_dummy = LSTMWorldModel(WorldModelConfig(input_dim=35, hidden_dim=16, num_layers=1, horizon=5))
    scaler_dummy = TrainOnlyStandardScaler().fit(df1)
    ctu_pending = run_ctu13_cross_dataset_test(wm_model=m_dummy, scaler=scaler_dummy, ctu_dir=tmp_path / "empty_ctu")
    assert ctu_pending["status"] == "pending"
    assert ctu_pending["status_banner"] == "DATASET NOT PROVIDED — EVALUATION PENDING"
    assert inspect_pcap_support()["compatible_for_direct_world_model_inference"] is False

    # SHAP attribution verification
    bg = rng.normal(0.0, 1.0, (8, 12, 35)).astype(np.float32)
    exp = WorldModelShapExplainer(m_dummy, bg, benign_only=True)
    v = verify_shap_attributions(exp, bg[0])
    assert v["all_finite"] is True
    assert v["feature_order_verified"] is True
    assert v["repeatable"] is True

    # Manifest verification + tamper detection
    sample_file = tmp_path / "artifact.json"
    sample_file.write_text('{"ok": true}', encoding="utf-8")
    manifest = build_experiment_manifest(root_dir=tmp_path, extra_artifact_paths=[sample_file])
    res_ok = verify_experiment_manifest(manifest, root_dir=tmp_path)
    assert res_ok["status"] == "INTEGRITY VERIFIED"

    sample_file.write_text('{"ok": false}', encoding="utf-8")
    res_bad = verify_experiment_manifest(manifest, root_dir=tmp_path)
    assert res_bad["status"] == "INTEGRITY CHECK FAILED"
    assert len(res_bad["mismatched_artifacts"]) == 1
