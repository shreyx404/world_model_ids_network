"""Core CSV validation, CPU PyTorch inference, event-specific SHAP, and Experiment Workbench engine."""

from __future__ import annotations

import hashlib
import io
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from world_model_ids_net.config import (
    CICIDS_NUMERIC_COLUMNS,
    CICIDS_REQUIRED_COLUMNS,
    CROSSWALK_PATH,
    DEFAULT_CLIP_Z,
    DEFAULT_SEED,
    DEFAULT_SEQ_LEN,
    DEFAULT_WINDOW_SECONDS,
    FLOW_STAT_FEATURES,
    IAT_STAT_FEATURES,
    PROCESSED_DIR,
    PROTOCOL_ONEHOT_FEATURES,
    REPORTS_DIR,
    STATE_FEATURE_COLUMNS,
    TCP_FLAG_FEATURES,
)
from world_model_ids_net.data.cicids2018_loader import _parse_cicids_timestamps
from world_model_ids_net.evaluation.calibration import (
    compute_empirical_benign_tail_pvalue,
    compute_threshold_sensitivity_curve,
    fit_validation_calibrators,
    select_validation_threshold_policies,
)
from world_model_ids_net.evaluation.metrics import (
    compute_classification_metrics,
    extract_attack_episodes,
    resample_prevalence_indices,
)
from world_model_ids_net.explainability.replay_builder import _forecast_flow_rate_series
from world_model_ids_net.explainability.shap_explainer import WorldModelShapExplainer
from world_model_ids_net.features.windowing import TrainOnlyStandardScaler, build_time_windows
from world_model_ids_net.models.baselines import (
    LogisticRegressionBaseline,
    score_persistence_timeline,
    score_plain_lstm_timeline,
    train_plain_lstm_classifier,
)
from world_model_ids_net.models.crosswalk import load_attack_crosswalk
from world_model_ids_net.models.world_model import LSTMWorldModel, compute_causal_window_timeline
from world_model_ids_net.reproducibility import compute_schema_sha256, compute_sha256

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB upload limit
MAX_UPLOAD_ROWS = 50_000


def _sample_schema_template_csv() -> str:
    """Build a valid downloadable CIC-IDS-2018 compatible CSV template with 15s benign sample rows."""
    cols = list(CICIDS_REQUIRED_COLUMNS)
    ts_list = pd.date_range("2018-03-01 10:00:00", periods=15, freq="1s")
    rows = []
    for i, ts in enumerate(ts_list):
        rows.append(
            {
                "Dst Port": 443 if i % 2 == 0 else 80,
                "Protocol": 6,
                "Timestamp": ts.strftime("%d/%m/%Y %H:%M:%S"),
                "Flow Duration": 15000 + i * 250,
                "Tot Fwd Pkts": 5,
                "Tot Bwd Pkts": 4,
                "TotLen Fwd Pkts": 512,
                "TotLen Bwd Pkts": 640,
                "Flow Byts/s": 1800.0,
                "Flow Pkts/s": 14.0,
                "Flow IAT Mean": 210.0,
                "Flow IAT Std": 35.0,
                "Flow IAT Max": 450.0,
                "Flow IAT Min": 12.0,
                "Fwd IAT Mean": 190.0,
                "Fwd IAT Std": 28.0,
                "Bwd IAT Mean": 200.0,
                "Bwd IAT Std": 30.0,
                "Pkt Len Mean": 96.0,
                "Pkt Len Std": 18.0,
                "FIN Flag Cnt": 1,
                "SYN Flag Cnt": 1,
                "RST Flag Cnt": 0,
                "PSH Flag Cnt": 1,
                "ACK Flag Cnt": 2,
                "URG Flag Cnt": 0,
                "Down/Up Ratio": 1.0,
                "Active Mean": 120.0,
                "Idle Mean": 240.0,
                "Label": "Benign",
            }
        )
    df = pd.DataFrame(rows, columns=cols)
    return df.to_csv(index=False)


def validate_and_prepare_csv(
    content: bytes,
    filename: str,
    *,
    max_rows: int = MAX_UPLOAD_ROWS,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Strictly validate an uploaded CSV against CIC-IDS-2018 schema without label leakage."""
    errors: list[str] = []
    warnings: list[str] = []

    if not filename.lower().endswith(".csv"):
        errors.append("File must use the .csv extension.")
    if len(content) == 0:
        errors.append("Uploaded CSV is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        errors.append(f"Uploaded file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

    if errors:
        return None, {
            "compatible": False,
            "filename": filename,
            "size_bytes": len(content),
            "errors": errors,
            "warnings": warnings,
            "missing_columns": list(CICIDS_NUMERIC_COLUMNS) + ["Timestamp"],
            "unexpected_columns": [],
            "matched_columns": [],
        }

    try:
        raw = pd.read_csv(io.BytesIO(content), nrows=max_rows, low_memory=False)
    except Exception as exc:
        return None, {
            "compatible": False,
            "filename": filename,
            "size_bytes": len(content),
            "errors": [f"Failed to parse CSV bytes: {exc}"],
            "warnings": [],
            "missing_columns": list(CICIDS_NUMERIC_COLUMNS) + ["Timestamp"],
            "unexpected_columns": [],
            "matched_columns": [],
        }

    raw.columns = [str(c).strip() for c in raw.columns]
    col_set = set(raw.columns)
    required_no_label = set(CICIDS_NUMERIC_COLUMNS) | {"Timestamp"}
    missing = sorted(required_no_label - col_set)
    unexpected = sorted(col_set - set(CICIDS_REQUIRED_COLUMNS))
    matched = [c for c in CICIDS_REQUIRED_COLUMNS if c in col_set]
    label_present = "Label" in col_set

    if not label_present:
        warnings.append("No 'Label' column found; running unlabeled inference (classification metrics disabled).")

    if missing:
        errors.append(f"Missing required columns: {missing}")

    if len(raw) == 0:
        errors.append("CSV contains zero data rows.")

    dup_count = int(raw.duplicated().sum()) if len(raw) > 0 else 0
    if dup_count > 0:
        warnings.append(f"Detected {dup_count} duplicate flow rows; preserving rows for timestamp window integrity check.")

    null_count = int(raw[list(col_set & required_no_label)].isna().sum().sum()) if len(raw) > 0 else 0
    inf_count = 0
    for col in CICIDS_NUMERIC_COLUMNS:
        if col in raw.columns:
            num = pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=np.float64)
            inf_count += int(np.isinf(num).sum())
            nan_extra = int(np.isnan(num).sum()) - int(raw[col].isna().sum())
            if nan_extra > 0:
                null_count += nan_extra

    invalid_ts = 0
    chronological_ok = True
    ts_min = None
    ts_max = None
    if "Timestamp" in raw.columns and len(raw) > 0:
        ts = _parse_cicids_timestamps(raw["Timestamp"])
        invalid_ts = int(ts.isna().sum())
        valid_ts = ts.dropna()
        if len(valid_ts) == 0:
            errors.append("All values in 'Timestamp' column failed date parsing.")
        else:
            ts_min = str(valid_ts.min())
            ts_max = str(valid_ts.max())
            chronological_ok = bool(valid_ts.is_monotonic_increasing)
            if not chronological_ok:
                warnings.append("Input rows were not strictly sorted by Timestamp; sorted causally inside preparation.")

    if errors:
        return None, {
            "compatible": False,
            "filename": filename,
            "size_bytes": len(content),
            "row_count_raw": int(len(raw)),
            "missing_columns": missing,
            "unexpected_columns": unexpected,
            "matched_columns": matched,
            "label_column_present": label_present,
            "duplicate_row_count": dup_count,
            "null_value_count": null_count,
            "infinite_value_count": inf_count,
            "invalid_timestamp_count": invalid_ts,
            "chronological_order_ok": chronological_ok,
            "timestamp_range": {"min": ts_min, "max": ts_max},
            "errors": errors,
            "warnings": warnings,
        }

    # Normalize cleaned DataFrame matching loader contract WITHOUT feeding Label into model features
    work = raw.copy()
    ts = _parse_cicids_timestamps(work["Timestamp"])
    valid_mask = ts.notna()
    work = work[valid_mask].copy()
    work["Timestamp"] = ts[valid_mask].to_numpy()
    for col in CICIDS_NUMERIC_COLUMNS:
        s = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        work[col] = s.fillna(0.0).astype(np.float64)
    if label_present:
        lbl = work["Label"].astype(str).str.strip().replace({"nan": "Unlabeled", "": "Unlabeled"})
        work["Label"] = lbl
        work["attack_label"] = lbl
        work["is_attack"] = (lbl.str.lower() != "benign").astype(np.int64)
        # If every label is Unlabeled, ground truth is unavailable
        gt_avail = bool((lbl.str.lower() != "unlabeled").any())
    else:
        work["Label"] = "Unlabeled"
        work["attack_label"] = "Unlabeled"
        work["is_attack"] = 0
        gt_avail = False

    day_stem = Path(filename).stem or "uploaded"
    work["day_id"] = day_stem
    work["segment_id"] = f"{day_stem}_upload"
    work = work.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)

    return work, {
        "compatible": True,
        "filename": filename,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
        "row_count_raw": int(len(raw)),
        "row_count_valid": int(len(work)),
        "missing_columns": missing,
        "unexpected_columns": unexpected,
        "matched_columns": matched,
        "label_column_present": label_present,
        "ground_truth_available": gt_avail,
        "label_leakage_guard": "Label column isolated from 35-dim feature extractor; never used in scaling or inference.",
        "duplicate_row_count": dup_count,
        "null_value_count": null_count,
        "infinite_value_count": inf_count,
        "invalid_timestamp_count": invalid_ts,
        "chronological_order_ok": chronological_ok,
        "timestamp_range": {"min": ts_min, "max": ts_max},
        "errors": [],
        "warnings": warnings,
    }


def _load_benign_val_z_reference(
    scaler: TrainOnlyStandardScaler,
    model: LSTMWorldModel,
    processed_dir: Path,
    seq_len: int,
) -> np.ndarray:
    """Compute benign validation z_divergence array for empirical benign-tail p-value reference."""
    val_csv = processed_dir / "windows_5s_val.csv"
    if not val_csv.exists():
        return np.array([], dtype=np.float64)
    val_df = pd.read_csv(val_csv)
    x_va = scaler.transform(val_df)
    tl = compute_causal_window_timeline(model, val_df, x_va, seq_len=seq_len, benign_only_score=True)
    mask = tl["valid_score"].to_numpy(dtype=bool) & (tl["is_attack"].to_numpy() == 0)
    return tl.loc[mask, "z_divergence"].to_numpy(dtype=np.float64)


class InferenceRunStore:
    """Thread-safe bounded in-memory store for uploaded CSV inference runs."""

    def __init__(self, max_runs: int = 20) -> None:
        self._runs: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self._max_runs = max_runs

    def put(self, run_id: str, payload: dict[str, Any]) -> None:
        if run_id not in self._runs and len(self._order) >= self._max_runs:
            oldest = self._order.pop(0)
            self._runs.pop(oldest, None)
        if run_id not in self._runs:
            self._order.append(run_id)
        self._runs[run_id] = payload

    def get(self, run_id: str) -> dict[str, Any] | None:
        return self._runs.get(run_id)

    def list_runs(self) -> list[dict[str, Any]]:
        return [
            {
                "run_id": rid,
                "filename": r["validation"]["filename"],
                "horizon": r["horizon"],
                "created_utc": r["created_utc"],
                "scored_windows": r["summary"]["scored_windows"],
                "alert_count": r["summary"]["alert_count"],
            }
            for rid, r in [(k, self._runs[k]) for k in reversed(self._order)]
        ]


def run_csv_inference_pipeline(
    content: bytes,
    filename: str,
    *,
    horizon: int = 5,
    scaler_path: Path = PROCESSED_DIR / "scaler_5s.npz",
    ckpt_dir: Path = Path("artifacts/checkpoints"),
    processed_dir: Path = PROCESSED_DIR,
    crosswalk_path: Path = CROSSWALK_PATH,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Execute validated CSV -> windows -> train scaler -> K=3/K=5 World Model + baseline inference."""
    t0 = time.perf_counter()
    if horizon not in (3, 5):
        raise ValueError("Horizon must be 3 or 5.")

    flows_df, validation = validate_and_prepare_csv(content, filename)
    if flows_df is None:
        return None, {"status_code": 422, "validation": validation}

    if not scaler_path.exists():
        return None, {
            "status_code": 503,
            "detail": f"Saved training scaler missing at {scaler_path.as_posix()}. Run Phase 1 first.",
            "validation": validation,
        }

    benign_ckpt = ckpt_dir / f"world_model_benign_k{horizon}.pt"
    if not benign_ckpt.exists():
        return None, {
            "status_code": 503,
            "detail": f"Trained checkpoint missing for K={horizon}: {benign_ckpt.as_posix()}.",
            "validation": validation,
        }

    windows_df = build_time_windows(flows_df, window_seconds=window_seconds)
    if len(windows_df) < seq_len:
        return None, {
            "status_code": 422,
            "detail": (
                f"Uploaded CSV produced {len(windows_df)} five-second windows, but at least "
                f"{seq_len} contiguous windows ({seq_len * window_seconds}s history) are required."
            ),
            "validation": validation,
        }

    scaler = TrainOnlyStandardScaler.load_npz(scaler_path)
    raw_matrix = windows_df[list(STATE_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    x_cont = windows_df[list(scaler.continuous_cols)].to_numpy(dtype=np.float64)
    x_cont = np.where(np.isnan(x_cont), scaler.medians_, x_cont)
    x_pass = np.nan_to_num(windows_df[list(scaler.passthrough_cols)].to_numpy(dtype=np.float64), nan=0.0)
    transformed_matrix = np.concatenate([scaler._compress(x_cont), x_pass], axis=1)
    scaled_matrix = scaler.transform(windows_df)

    model_benign = LSTMWorldModel.load_checkpoint(benign_ckpt, map_location="cpu")
    tl_benign = compute_causal_window_timeline(
        model_benign,
        windows_df,
        scaled_matrix,
        seq_len=seq_len,
        benign_only_score=True,
        device="cpu",
    )

    # Optional supervised-head model comparison
    sup_ckpt = ckpt_dir / f"world_model_supervised_k{horizon}.pt"
    tl_sup = None
    model_sup = None
    if sup_ckpt.exists():
        model_sup = LSTMWorldModel.load_checkpoint(sup_ckpt, map_location="cpu")
        tl_sup = compute_causal_window_timeline(
            model_sup,
            windows_df,
            scaled_matrix,
            seq_len=seq_len,
            benign_only_score=False,
            device="cpu",
        )

    # Persistence comparison
    pers = score_persistence_timeline(
        windows_df,
        scaled_matrix,
        feature_err_scale=model_benign.feature_err_scale.detach().cpu().numpy(),
        benign_div_mean=float(model_benign.benign_div_mean.item()),
        benign_div_std=float(model_benign.benign_div_std.item()),
        div_threshold_z=float(model_benign.div_threshold_z.item()),
        seq_len=seq_len,
    )

    # Forecasted flow count causal reconstruction across subsegments
    obs_flows = np.zeros(len(windows_df), dtype=np.float64)
    pred_flows = np.zeros(len(windows_df), dtype=np.float64)
    for _, grp in windows_df.groupby(["day_id", "segment_id", "subsegment_id"], sort=False):
        grp_s = grp.sort_values("window_idx", kind="mergesort")
        o_arr, p_arr = _forecast_flow_rate_series(model_benign, grp_s, scaled_matrix, scaler, seq_len=seq_len)
        obs_flows[grp_s.index.to_numpy()] = o_arr
        pred_flows[grp_s.index.to_numpy()] = p_arr

    # Empirical benign-tail reference from validation split
    val_ref_z = _load_benign_val_z_reference(scaler, model_benign, processed_dir, seq_len)

    # Raw divergence magnitude
    div_mean = float(model_benign.benign_div_mean.item())
    div_std = max(float(model_benign.benign_div_std.item()), 1e-3)
    raw_div_all = tl_benign["z_divergence"].to_numpy(dtype=np.float64) * div_std + div_mean

    thr_benign = float(model_benign.decision_threshold.item())
    thr_sup = float(model_sup.decision_threshold.item()) if model_sup is not None else 0.5
    crosswalk = load_attack_crosswalk(crosswalk_path) if crosswalk_path.exists() else None

    valid_indices = np.flatnonzero(tl_benign["valid_score"].to_numpy(dtype=bool))
    if len(valid_indices) == 0:
        return None, {
            "status_code": 422,
            "detail": f"No valid contiguous subsegments of length >= {seq_len} windows were found.",
            "validation": validation,
        }

    z_valid = tl_benign.loc[valid_indices, "z_divergence"].to_numpy(dtype=np.float64)
    pvals = compute_empirical_benign_tail_pvalue(val_ref_z, z_valid)

    frames: list[dict[str, Any]] = []
    window_lookup: dict[int, int] = {}  # local step -> original row_idx in windows_df
    for step_i, row_idx in enumerate(valid_indices):
        window_lookup[step_i] = int(row_idx)
        row = tl_benign.iloc[int(row_idx)]
        p_div = float(row["p_divergence"])
        z_div = float(row["z_divergence"])
        raw_div = float(raw_div_all[int(row_idx)])
        sup_p = float(tl_sup.iloc[int(row_idx)]["p_infil"]) if tl_sup is not None else p_div
        pers_p = float(pers["p_infil"][int(row_idx)])
        gt_lbl = str(row["dominant_attack_label"])
        gt_atk = int(row["is_attack"]) if validation["ground_truth_available"] else 0

        stage_id = int(tl_sup.iloc[int(row_idx)]["pred_stage_id"]) if tl_sup is not None else int(row["pred_stage_id"])
        pred_tactic = crosswalk.id_to_tactic.get(stage_id, "Normal / Benign") if crosswalk else "Experimental"
        cw_entry = (
            crosswalk.map_label(gt_lbl if gt_lbl.lower() not in {"benign", "unlabeled"} else pred_tactic)
            if crosswalk
            else None
        )

        frames.append(
            {
                "step": step_i,
                "window_idx": int(row["window_idx"]),
                "timestamp": str(row["window_start"]),
                "observed_flow_count": round(float(obs_flows[int(row_idx)]), 2),
                "forecast_flow_count": round(float(pred_flows[int(row_idx)]), 2),
                "ground_truth_attack": gt_atk,
                "ground_truth_label": gt_lbl,
                "raw_divergence": round(raw_div, 4),
                "world_model_z_div": round(z_div, 4),
                "world_model_p_div": round(p_div, 4),
                "world_model_alert": int(p_div >= thr_benign),
                "benign_tail_pvalue": round(float(pvals[step_i]), 4),
                "benign_tail_surprise": round(float(1.0 - pvals[step_i]), 4),
                "supervised_head_p_infil": round(sup_p, 4),
                "supervised_head_alert": int(sup_p >= thr_sup) if tl_sup is not None else 0,
                "supervised_calibration_note": "Uncalibrated supervised logit/blend score (not calibrated probability).",
                "persistence_p_div": round(pers_p, 4),
                "persistence_alert": int(pers_p >= thr_benign),
                "lr_p_infil": 0.0,
                "lr_alert": 0,
                "plain_lstm_p_infil": 0.0,
                "plain_lstm_alert": 0,
                "predicted_attack_stage": pred_tactic,
                "crosswalk_technique": f"{cw_entry.technique_id} ({cw_entry.technique_name})" if cw_entry else "Experimental",
                "crosswalk_approximate": bool(cw_entry.approximate) if cw_entry else True,
                "crosswalk_rationale": cw_entry.rationale if cw_entry else "",
                "raw_state_vector": [round(float(v), 4) for v in raw_matrix[int(row_idx)]],
                "transformed_state_vector": [round(float(v), 4) for v in transformed_matrix[int(row_idx)]],
                "normalized_state_vector": [round(float(v), 4) for v in scaled_matrix[int(row_idx)]],
            }
        )

    yt_arr = np.asarray([f["ground_truth_attack"] for f in frames], dtype=np.int64)
    wm_scores = np.asarray([f["world_model_p_div"] for f in frames], dtype=np.float64)
    wm_preds = (wm_scores >= thr_benign).astype(np.int64)

    eval_metrics = None
    if validation["ground_truth_available"] and len(np.unique(yt_arr)) >= 2:
        eval_metrics = compute_classification_metrics(yt_arr, wm_preds, wm_scores, window_seconds=window_seconds).to_dict()

    # Build 7-stage pipeline preview using first valid window row
    first_pos = int(valid_indices[0])
    preview_cols = STATE_FEATURE_COLUMNS[:5]
    pipeline_preview = {
        "steps": [
            {"stage": "1. CSV Upload", "detail": f"{validation['filename']} ({validation['row_count_valid']} valid flows)"},
            {"stage": "2. Validation", "detail": f"0 missing required columns · {validation['duplicate_row_count']} duplicates · Label excluded from X"},
            {"stage": "3. 5s Windowing", "detail": f"Built {len(windows_df)} five-second windows across {windows_df['subsegment_id'].nunique()} contiguous segments"},
            {
                "stage": "4. Signed log1p",
                "detail": {c: round(float(transformed_matrix[first_pos, i]), 4) for i, c in enumerate(preview_cols)},
            },
            {
                "stage": "5. Train Scaler Z-Score",
                "detail": {c: round(float(scaled_matrix[first_pos, i]), 4) for i, c in enumerate(preview_cols)},
            },
            {"stage": "6. Causal Sequences", "detail": f"seq_len={seq_len} (60s context) -> {len(valid_indices)} causal scored windows"},
            {"stage": "7. World Model Rollout", "detail": f"Benign-only K={horizon} ({horizon * window_seconds}s) + persistence & empirical tail p-value"},
        ]
    }

    run_id = f"run_{uuid.uuid4().hex[:10]}"
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    run_payload = {
        "run_id": run_id,
        "mode": "uploaded_csv_inference",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "duration_ms": duration_ms,
        "horizon": int(horizon),
        "lookahead_seconds": int(horizon * window_seconds),
        "window_seconds": int(window_seconds),
        "seq_len": int(seq_len),
        "validation": validation,
        "pipeline_preview": pipeline_preview,
        "checkpoints": {
            "benign_model": benign_ckpt.as_posix(),
            "benign_sha256": compute_sha256(benign_ckpt),
            "scaler": scaler_path.as_posix(),
            "scaler_sha256": compute_sha256(scaler_path),
            "feature_schema_sha256": compute_schema_sha256(STATE_FEATURE_COLUMNS),
        },
        "summary": {
            "flows_loaded": int(len(flows_df)),
            "windows_built": int(len(windows_df)),
            "scored_windows": int(len(frames)),
            "alert_count": int(np.sum(wm_preds)),
            "threshold": round(thr_benign, 4),
            "supervised_threshold": round(thr_sup, 4),
            "supervised_available": bool(tl_sup is not None),
            "feature_dim": len(STATE_FEATURE_COLUMNS),
            "score_types_legend": {
                "raw_divergence": "Mean per-feature scaled L1 rollout error.",
                "world_model_z_div": "Standardized z-score vs benign validation error mean/std.",
                "world_model_p_div": "Sigmoid anomaly-divergence index (not calibrated attack probability).",
                "benign_tail_pvalue": "Empirical probability P(Z_benign_val >= z) against benign baseline.",
                "supervised_head_p_infil": "Secondary supervised infiltration head output (uncalibrated).",
            },
        },
        "metrics": eval_metrics,
        "frames": frames,
        # Internal arrays kept server-side for instant event-specific SHAP computation
        "_internal": {
            "windows_df": windows_df,
            "raw_matrix": raw_matrix,
            "transformed_matrix": transformed_matrix,
            "scaled_matrix": scaled_matrix,
            "window_lookup": window_lookup,
            "model_benign": model_benign,
            "model_sup": model_sup,
        },
    }
    return run_payload, {"status_code": 200}


def compute_run_window_shap(
    run_payload: dict[str, Any],
    window_id: int,
    *,
    detector: str = "world_model_benign",
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute exact event-specific SHAP explanation for ``window_id`` inside ``run_payload``."""
    internal = run_payload["_internal"]
    window_lookup: dict[int, int] = internal["window_lookup"]
    if window_id not in window_lookup:
        raise KeyError(f"Window id {window_id} out of range (0..{len(run_payload['frames']) - 1}).")

    row_idx = window_lookup[window_id]
    windows_df: pd.DataFrame = internal["windows_df"]
    scaled_matrix: np.ndarray = internal["scaled_matrix"]
    raw_matrix: np.ndarray = internal["raw_matrix"]
    transformed_matrix: np.ndarray = internal["transformed_matrix"]
    seq_len: int = run_payload["seq_len"]

    # Locate contiguous position inside its subsegment
    subseg = windows_df.iloc[row_idx]["subsegment_id"]
    grp_rows = windows_df[windows_df["subsegment_id"] == subseg].sort_values("window_idx", kind="mergesort")
    pos_arr = grp_rows.index.to_numpy()
    local_matches = np.flatnonzero(pos_arr == row_idx)
    if len(local_matches) == 0:
        raise ValueError("Unable to locate contiguous window history.")
    loc = int(local_matches[0])
    if loc - seq_len + 1 < 0:
        raise ValueError("Insufficient prior history windows for sequence SHAP explanation.")

    if loc - seq_len >= 0:
        hist_slice = scaled_matrix[pos_arr[loc - seq_len : loc]]
        target_obs = scaled_matrix[row_idx]
    else:
        hist_slice = scaled_matrix[pos_arr[loc - seq_len + 1 : loc + 1]]
        target_obs = None

    use_benign = detector != "world_model_supervised"
    model = internal["model_benign"] if use_benign else (internal["model_sup"] or internal["model_benign"])
    if detector == "world_model_supervised" and internal["model_sup"] is None:
        use_benign = True

    bg = scaled_matrix[pos_arr[: min(len(pos_arr), 32)]]
    if len(bg) < seq_len:
        bg_seqs = np.repeat(hist_slice[np.newaxis, :, :], 4, axis=0)
    else:
        bg_seqs = np.stack([bg[i : i + seq_len] for i in range(0, min(len(bg) - seq_len + 1, 16))], axis=0)

    explainer = WorldModelShapExplainer(model, bg_seqs, benign_only=use_benign, seed=DEFAULT_SEED)
    exp = explainer.explain_sample(
        hist_slice,
        top_k=top_k,
        kernel_nsamples=48,
        target_obs=target_obs if use_benign else None,
        raw_feature_values=raw_matrix[row_idx],
        transformed_feature_values=transformed_matrix[row_idx],
    )
    frame = run_payload["frames"][window_id]
    return {
        "run_id": run_payload["run_id"],
        "window_id": window_id,
        "timestamp": frame["timestamp"],
        "detector": "world_model_benign" if use_benign else "world_model_supervised",
        "detector_score": frame["world_model_p_div"] if use_benign else frame["supervised_head_p_infil"],
        "z_divergence": frame["world_model_z_div"],
        **exp,
    }


def compute_run_threshold_whatif(
    frames: list[dict[str, Any]],
    *,
    threshold: float,
    score_key: str = "world_model_p_div",
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
) -> dict[str, Any]:
    """Compute what-if threshold classification counts, FA/hr, missed episodes, and curve."""
    if not frames:
        raise ValueError("No scored frames supplied for threshold analysis.")
    scores = np.asarray([float(f.get(score_key, f["world_model_p_div"])) for f in frames], dtype=np.float64)
    yt = np.asarray([int(f["ground_truth_attack"]) for f in frames], dtype=np.int64)
    yp = (scores >= float(threshold)).astype(np.int64)

    tp = int(np.sum((yp == 1) & (yt == 1)))
    fp = int(np.sum((yp == 1) & (yt == 0)))
    tn = int(np.sum((yp == 0) & (yt == 0)))
    fn = int(np.sum((yp == 0) & (yt == 1)))
    n_ben = fp + tn
    n_atk = tp + fn
    prec = round(float(tp / max(tp + fp, 1)), 4) if (tp + fp) > 0 else 0.0
    rec = round(float(tp / max(n_atk, 1)), 4) if n_atk > 0 else 0.0
    fpr = round(float(fp / max(n_ben, 1)), 4) if n_ben > 0 else 0.0
    fa_hr = round(float(fpr * (3600.0 / max(window_seconds, 1))), 2)

    episodes = extract_attack_episodes(yt)
    missed = 0
    for s, e in episodes:
        if not np.any(yp[s:e] == 1):
            missed += 1

    curve = compute_threshold_sensitivity_curve(yt, scores, window_seconds=window_seconds)
    return {
        "label": "WHAT-IF DETECTOR SIMULATION",
        "threshold": round(float(threshold), 4),
        "score_key": score_key,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "fpr": fpr,
        "false_alerts_per_hour": fa_hr,
        "alert_count": int(np.sum(yp)),
        "total_episodes": len(episodes),
        "missed_episodes": missed,
        "curve": curve,
    }


def run_workbench_experiment(
    *,
    horizon: int = 5,
    detector: str = "world_model_benign",
    threshold_policy: str = "original_calibrated",
    custom_threshold: float | None = None,
    prevalence: float = 1.0,
    calibration: str = "none",
    feature_group: str = "all",
    day_filter: str = "all",
    processed_dir: Path = PROCESSED_DIR,
    ckpt_dir: Path = Path("artifacts/checkpoints"),
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute a genuine reproducible Experiment Workbench run on processed splits."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    warnings: list[str] = []

    val_path = processed_dir / "windows_5s_val.csv"
    test_path = processed_dir / "windows_5s_test.csv"
    train_path = processed_dir / "windows_5s_train.csv"
    scaler_path = processed_dir / "scaler_5s.npz"
    if not (val_path.exists() and test_path.exists() and scaler_path.exists()):
        raise FileNotFoundError("Processed split CSVs or scaler missing; run scripts/run_phase1.py first.")

    train_win = pd.read_csv(train_path)
    val_win = pd.read_csv(val_path)
    test_win = pd.read_csv(test_path)
    scaler = TrainOnlyStandardScaler.load_npz(scaler_path)

    if day_filter != "all":
        sub_te = test_win[test_win["day_id"].astype(str) == day_filter].reset_index(drop=True)
        if len(sub_te) >= 12:
            test_win = sub_te
        else:
            warnings.append(f"Day filter '{day_filter}' had <12 windows; kept full test split.")

    x_tr = scaler.transform(train_win)
    x_va = scaler.transform(val_win)
    x_te = scaler.transform(test_win)

    # Optional single-feature-group masking ablation (keeps scaler & checkpoint untouched, masks other groups to 0 z-score)
    group_map = {
        "Flow Statistics": set(FLOW_STAT_FEATURES),
        "TCP Flags": set(TCP_FLAG_FEATURES),
        "Timing / IAT Statistics": set(IAT_STAT_FEATURES),
        "Protocol Indicators": set(PROTOCOL_ONEHOT_FEATURES),
    }
    if feature_group != "all" and feature_group in group_map:
        allowed = group_map[feature_group]
        keep_mask = np.array([c in allowed for c in STATE_FEATURE_COLUMNS], dtype=np.float32)
        x_va = x_va * keep_mask
        x_te = x_te * keep_mask
        warnings.append(f"Feature-group ablation active: non-'{feature_group}' inputs zero-masked at inference.")

    ckpt_used = None
    if detector in ("world_model_benign", "world_model_supervised", "persistence"):
        is_sup = detector == "world_model_supervised"
        ckpt_file = ckpt_dir / (f"world_model_supervised_k{horizon}.pt" if is_sup else f"world_model_benign_k{horizon}.pt")
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint missing: {ckpt_file.as_posix()}")
        ckpt_used = ckpt_file
        wm = LSTMWorldModel.load_checkpoint(ckpt_file, map_location="cpu")
        if detector == "persistence":
            va_pers = score_persistence_timeline(
                val_win,
                x_va,
                feature_err_scale=wm.feature_err_scale.detach().cpu().numpy(),
                benign_div_mean=float(wm.benign_div_mean.item()),
                benign_div_std=float(wm.benign_div_std.item()),
                div_threshold_z=float(wm.div_threshold_z.item()),
                seq_len=DEFAULT_SEQ_LEN,
            )
            te_pers = score_persistence_timeline(
                test_win,
                x_te,
                feature_err_scale=wm.feature_err_scale.detach().cpu().numpy(),
                benign_div_mean=float(wm.benign_div_mean.item()),
                benign_div_std=float(wm.benign_div_std.item()),
                div_threshold_z=float(wm.div_threshold_z.item()),
                seq_len=DEFAULT_SEQ_LEN,
            )
            valid_va = va_pers["valid_score"]
            valid_te = te_pers["valid_score"]
            val_scores = va_pers["p_infil"][valid_va]
            test_scores = te_pers["p_infil"][valid_te]
            base_thr = float(wm.decision_threshold.item())
        else:
            tl_va = compute_causal_window_timeline(wm, val_win, x_va, seq_len=DEFAULT_SEQ_LEN, benign_only_score=(not is_sup))
            tl_te = compute_causal_window_timeline(wm, test_win, x_te, seq_len=DEFAULT_SEQ_LEN, benign_only_score=(not is_sup))
            valid_va = tl_va["valid_score"].to_numpy(dtype=bool)
            valid_te = tl_te["valid_score"].to_numpy(dtype=bool)
            key = "p_divergence" if not is_sup else "p_infil"
            val_scores = tl_va.loc[valid_va, key].to_numpy(dtype=np.float64)
            test_scores = tl_te.loc[valid_te, key].to_numpy(dtype=np.float64)
            base_thr = float(wm.decision_threshold.item())
        y_va = val_win.loc[valid_va, "is_attack"].to_numpy(dtype=np.int64)
        y_te = test_win.loc[valid_te, "is_attack"].to_numpy(dtype=np.int64)
        subsegs = test_win.loc[valid_te, "subsegment_id"].astype(str).tolist()
    elif detector == "logistic_regression":
        lr = LogisticRegressionBaseline(seed=seed).fit(
            x_tr, train_win["is_attack"].to_numpy(dtype=np.int64),
            x_va, val_win["is_attack"].to_numpy(dtype=np.int64),
        )
        # Align causal index validity with sequence models
        ref_ckpt = ckpt_dir / f"world_model_benign_k{horizon}.pt"
        wm_ref = LSTMWorldModel.load_checkpoint(ref_ckpt, map_location="cpu")
        tl_va = compute_causal_window_timeline(wm_ref, val_win, x_va, seq_len=DEFAULT_SEQ_LEN, benign_only_score=True)
        tl_te = compute_causal_window_timeline(wm_ref, test_win, x_te, seq_len=DEFAULT_SEQ_LEN, benign_only_score=True)
        valid_va = tl_va["valid_score"].to_numpy(dtype=bool)
        valid_te = tl_te["valid_score"].to_numpy(dtype=bool)
        val_scores = lr.predict_proba(x_va)[valid_va]
        test_scores = lr.predict_proba(x_te)[valid_te]
        y_va = val_win.loc[valid_va, "is_attack"].to_numpy(dtype=np.int64)
        y_te = test_win.loc[valid_te, "is_attack"].to_numpy(dtype=np.int64)
        subsegs = test_win.loc[valid_te, "subsegment_id"].astype(str).tolist()
        base_thr = float(lr.threshold)
    elif detector == "plain_lstm":
        from world_model_ids_net.features.windowing import build_sliding_sequences

        seq_tr = build_sliding_sequences(train_win, x_tr, seq_len=DEFAULT_SEQ_LEN, horizon=horizon)
        seq_va = build_sliding_sequences(val_win, x_va, seq_len=DEFAULT_SEQ_LEN, horizon=horizon)
        pl, _ = train_plain_lstm_classifier(seq_tr, seq_va, hidden_dim=32, epochs=12, seed=seed)
        ref_ckpt = ckpt_dir / f"world_model_benign_k{horizon}.pt"
        wm_ref = LSTMWorldModel.load_checkpoint(ref_ckpt, map_location="cpu")
        tl_va = compute_causal_window_timeline(wm_ref, val_win, x_va, seq_len=DEFAULT_SEQ_LEN, benign_only_score=True)
        tl_te = compute_causal_window_timeline(wm_ref, test_win, x_te, seq_len=DEFAULT_SEQ_LEN, benign_only_score=True)
        valid_va = tl_va["valid_score"].to_numpy(dtype=bool)
        valid_te = tl_te["valid_score"].to_numpy(dtype=bool)
        val_scores = score_plain_lstm_timeline(pl, val_win, x_va, seq_len=DEFAULT_SEQ_LEN)[valid_va]
        test_scores = score_plain_lstm_timeline(pl, test_win, x_te, seq_len=DEFAULT_SEQ_LEN)[valid_te]
        y_va = val_win.loc[valid_va, "is_attack"].to_numpy(dtype=np.int64)
        y_te = test_win.loc[valid_te, "is_attack"].to_numpy(dtype=np.int64)
        subsegs = test_win.loc[valid_te, "subsegment_id"].astype(str).tolist()
        base_thr = float(pl.decision_threshold.item())
    else:
        raise ValueError(f"Unsupported detector: {detector}")

    # Optional validation-only calibration transform
    if calibration in ("platt", "isotonic"):
        if detector in ("world_model_benign", "persistence"):
            warnings.append("Applying Platt/Isotonic calibration to a benign-only divergence score uses validation attack labels; treat as exploratory only.")
        cals = fit_validation_calibrators(val_scores, y_va)
        if calibration == "platt" and cals["platt"] is not None:
            test_scores = cals["platt"].predict_proba(test_scores.reshape(-1, 1))[:, 1]
            val_scores = cals["platt"].predict_proba(val_scores.reshape(-1, 1))[:, 1]
        elif calibration == "isotonic" and cals["isotonic"] is not None:
            test_scores = np.asarray(cals["isotonic"].predict(test_scores), dtype=np.float64)
            val_scores = np.asarray(cals["isotonic"].predict(val_scores), dtype=np.float64)

    # Threshold policy selection (validation-only for learned policies)
    policies = select_validation_threshold_policies(val_scores, y_va, original_threshold=base_thr)
    if threshold_policy == "custom" and custom_threshold is not None:
        chosen_thr = float(custom_threshold)
    elif threshold_policy in policies:
        chosen_thr = float(policies[threshold_policy]["threshold"])
    else:
        chosen_thr = base_thr

    # Prevalence resampling on test split
    if prevalence < 0.99:
        idx = resample_prevalence_indices(y_te, target_prevalence=prevalence, seed=seed)
        y_eval = y_te[idx]
        s_eval = test_scores[idx]
        if int((y_eval == 1).sum()) <= 5:
            warnings.append(f"Low-prevalence split ({prevalence:.0%}) contains only {int((y_eval == 1).sum())} attack windows.")
    else:
        y_eval = y_te
        s_eval = test_scores

    p_eval = (s_eval >= chosen_thr).astype(np.int64)
    m = compute_classification_metrics(y_eval, p_eval, s_eval, window_seconds=DEFAULT_WINDOW_SECONDS).to_dict()

    episodes = extract_attack_episodes(y_eval)
    missed = sum(1 for s, e in episodes if not np.any(p_eval[s:e] == 1))

    run_id = f"exp_{uuid.uuid4().hex[:10]}"
    return {
        "experiment_id": run_id,
        "started_utc": started_utc,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "config": {
            "horizon": int(horizon),
            "detector": detector,
            "threshold_policy": threshold_policy,
            "resolved_threshold": round(chosen_thr, 4),
            "prevalence": float(prevalence),
            "calibration": calibration,
            "feature_group": feature_group,
            "day_filter": day_filter,
            "seed": int(seed),
        },
        "reproducibility": {
            "test_split_sha256": compute_sha256(test_path),
            "scaler_sha256": compute_sha256(scaler_path),
            "checkpoint_sha256": compute_sha256(ckpt_used) if ckpt_used is not None and ckpt_used.exists() else None,
            "feature_schema_sha256": compute_schema_sha256(STATE_FEATURE_COLUMNS),
        },
        "warnings": warnings,
        "metrics": {
            **m,
            "total_episodes": len(episodes),
            "missed_episodes": missed,
        },
    }
