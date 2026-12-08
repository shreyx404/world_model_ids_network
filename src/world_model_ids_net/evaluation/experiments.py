"""Phase 3 experiments: baselines, 5% prevalence, bootstrap CIs, relative delay, A6 & A7."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from world_model_ids_net.config import DEFAULT_SEED, DEFAULT_SEQ_LEN, DEFAULT_WINDOW_SECONDS
from world_model_ids_net.data.ctu13_loader import (
    RAW_CTU13_DIR,
    discover_ctu13_files,
    get_ctu13_compatibility_report,
    load_ctu13_binetflow,
)
from world_model_ids_net.evaluation.metrics import (
    block_bootstrap_ci,
    compute_classification_metrics,
    compute_relative_detection_delay,
    resample_prevalence_indices,
)
from world_model_ids_net.features.windowing import (
    SlidingSequences,
    TrainOnlyStandardScaler,
    build_sliding_sequences,
    build_time_windows,
)
from world_model_ids_net.models.baselines import (
    LogisticRegressionBaseline,
    score_persistence_timeline,
    score_plain_lstm_timeline,
    train_plain_lstm_classifier,
)
from world_model_ids_net.models.crosswalk import AttackCrosswalk
from world_model_ids_net.models.training import _calibrate_decision_threshold, train_world_model_pipeline
from world_model_ids_net.models.world_model import LSTMWorldModel, compute_causal_window_timeline


def _filter_exclude_attack_class(seq: SlidingSequences, excluded_label: str) -> SlidingSequences:
    excl = excluded_label.strip().lower()
    keep = np.array(
        [
            (str(c).strip().lower() != excl) and (str(h).strip().lower() != excl)
            for c, h in zip(seq.attack_label_current, seq.attack_label_horizon)
        ],
        dtype=bool,
    )
    return SlidingSequences(
        X_hist=seq.X_hist[keep],
        Y_future=seq.Y_future[keep],
        y_current=seq.y_current[keep],
        y_future_any=seq.y_future_any[keep],
        y_future_steps=seq.y_future_steps[keep],
        attack_label_current=seq.attack_label_current[keep],
        attack_label_horizon=seq.attack_label_horizon[keep],
        meta=seq.meta.iloc[keep].reset_index(drop=True),
    )


def _evaluate_model_entry(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    subsegments: list[str],
    window_seconds: int,
    seed: int,
    with_bootstrap: bool = True,
) -> dict[str, Any]:
    metrics = compute_classification_metrics(
        y_true, y_pred, y_score, window_seconds=window_seconds
    ).to_dict()
    if with_bootstrap:
        metrics["ci_95"] = block_bootstrap_ci(
            y_true,
            y_pred,
            y_score,
            segment_ids=subsegments,
            block_size=12,
            n_resamples=1000,
            seed=seed,
        )
    return metrics


def run_baseline_comparison(
    *,
    train_win_df: pd.DataFrame,
    val_win_df: pd.DataFrame,
    test_win_df: pd.DataFrame,
    scaler: TrainOnlyStandardScaler,
    train_seq_k5: SlidingSequences,
    val_seq_k5: SlidingSequences,
    wm_benign_k3: LSTMWorldModel,
    wm_benign_k5: LSTMWorldModel,
    wm_sup_k3: LSTMWorldModel,
    wm_sup_k5: LSTMWorldModel,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compare LR, Plain LSTM, Persistence, World Model (benign-only), and WM + supervised head."""
    x_tr_win = scaler.transform(train_win_df)
    x_va_win = scaler.transform(val_win_df)
    x_te_win = scaler.transform(test_win_df)

    y_tr_win = train_win_df["is_attack"].to_numpy(dtype=np.int64)
    y_va_win = val_win_df["is_attack"].to_numpy(dtype=np.int64)

    # 1. Logistic Regression baseline
    lr_model = LogisticRegressionBaseline(seed=seed).fit(x_tr_win, y_tr_win, x_va_win, y_va_win)
    lr_probs_all = lr_model.predict_proba(x_te_win)
    lr_preds_all = (lr_probs_all >= lr_model.threshold).astype(np.int64)

    # 2. Plain LSTM classifier baseline (no rollout)
    plain_lstm, plain_lstm_info = train_plain_lstm_classifier(
        train_seq_k5, val_seq_k5, hidden_dim=32, epochs=20, seed=seed
    )
    lstm_probs_all = score_plain_lstm_timeline(plain_lstm, test_win_df, x_te_win, seq_len=seq_len)
    lstm_thr = float(plain_lstm.decision_threshold.item())
    lstm_preds_all = (lstm_probs_all >= lstm_thr).astype(np.int64)

    # 3. Persistence baseline (S_{t-1} as forecast for S_t, calibrated against benign validation scale)
    pers_val = score_persistence_timeline(
        val_win_df,
        x_va_win,
        feature_err_scale=wm_benign_k5.feature_err_scale.detach().cpu().numpy(),
        benign_div_mean=float(wm_benign_k5.benign_div_mean.item()),
        benign_div_std=float(wm_benign_k5.benign_div_std.item()),
        div_threshold_z=float(wm_benign_k5.div_threshold_z.item()),
        seq_len=seq_len,
    )
    pers_thr = _calibrate_decision_threshold(pers_val["p_infil"], y_va_win)
    pers_te = score_persistence_timeline(
        test_win_df,
        x_te_win,
        feature_err_scale=wm_benign_k5.feature_err_scale.detach().cpu().numpy(),
        benign_div_mean=float(wm_benign_k5.benign_div_mean.item()),
        benign_div_std=float(wm_benign_k5.benign_div_std.item()),
        div_threshold_z=float(wm_benign_k5.div_threshold_z.item()),
        seq_len=seq_len,
    )
    pers_probs_all = pers_te["p_infil"]
    pers_preds_all = (pers_probs_all >= pers_thr).astype(np.int64)

    # 4 & 5. World Model (benign-only headline) + World Model + supervised head (K=3 and K=5)
    tl_b3 = compute_causal_window_timeline(wm_benign_k3, test_win_df, x_te_win, seq_len=seq_len, benign_only_score=True)
    tl_b5 = compute_causal_window_timeline(wm_benign_k5, test_win_df, x_te_win, seq_len=seq_len, benign_only_score=True)
    tl_s3 = compute_causal_window_timeline(wm_sup_k3, test_win_df, x_te_win, seq_len=seq_len, benign_only_score=False)
    tl_s5 = compute_causal_window_timeline(wm_sup_k5, test_win_df, x_te_win, seq_len=seq_len, benign_only_score=False)

    valid_mask = tl_b5["valid_score"].to_numpy(dtype=bool)
    y_true = tl_b5.loc[valid_mask, "is_attack"].to_numpy(dtype=np.int64)
    subsegs = tl_b5.loc[valid_mask, "subsegment_id"].astype(str).tolist()

    model_vectors: dict[str, tuple[np.ndarray, np.ndarray, float]] = {
        "logistic_regression": (
            lr_preds_all[valid_mask],
            lr_probs_all[valid_mask],
            lr_model.threshold,
        ),
        "plain_lstm": (
            lstm_preds_all[valid_mask],
            lstm_probs_all[valid_mask],
            lstm_thr,
        ),
        "persistence": (
            pers_preds_all[valid_mask],
            pers_probs_all[valid_mask],
            pers_thr,
        ),
        "world_model_benign_k3": (
            (tl_b3.loc[valid_mask, "p_infil"].to_numpy() >= float(wm_benign_k3.decision_threshold.item())).astype(np.int64),
            tl_b3.loc[valid_mask, "p_infil"].to_numpy(),
            float(wm_benign_k3.decision_threshold.item()),
        ),
        "world_model_benign_k5": (
            (tl_b5.loc[valid_mask, "p_infil"].to_numpy() >= float(wm_benign_k5.decision_threshold.item())).astype(np.int64),
            tl_b5.loc[valid_mask, "p_infil"].to_numpy(),
            float(wm_benign_k5.decision_threshold.item()),
        ),
        "world_model_supervised_k3": (
            (tl_s3.loc[valid_mask, "p_infil"].to_numpy() >= float(wm_sup_k3.decision_threshold.item())).astype(np.int64),
            tl_s3.loc[valid_mask, "p_infil"].to_numpy(),
            float(wm_sup_k3.decision_threshold.item()),
        ),
        "world_model_supervised_k5": (
            (tl_s5.loc[valid_mask, "p_infil"].to_numpy() >= float(wm_sup_k5.decision_threshold.item())).astype(np.int64),
            tl_s5.loc[valid_mask, "p_infil"].to_numpy(),
            float(wm_sup_k5.decision_threshold.item()),
        ),
    }

    models_full: dict[str, Any] = {}
    for name, (yp, ys, thr) in model_vectors.items():
        entry = _evaluate_model_entry(
            y_true=y_true,
            y_pred=yp,
            y_score=ys,
            subsegments=subsegs,
            window_seconds=window_seconds,
            seed=seed,
            with_bootstrap=True,
        )
        entry["threshold"] = round(float(thr), 4)
        if name == "plain_lstm":
            entry["best_val_roc_auc"] = plain_lstm_info["best_val_roc_auc"]
        models_full[name] = entry

    # Resampled benign-heavy test split (5% attack prevalence)
    idx_5pct = resample_prevalence_indices(y_true, target_prevalence=0.05, seed=seed)
    y_true_5 = y_true[idx_5pct]
    subsegs_5 = [subsegs[i] for i in idx_5pct]
    models_5pct: dict[str, Any] = {}
    for name, (yp, ys, thr) in model_vectors.items():
        entry_5 = _evaluate_model_entry(
            y_true=y_true_5,
            y_pred=yp[idx_5pct],
            y_score=ys[idx_5pct],
            subsegments=subsegs_5,
            window_seconds=window_seconds,
            seed=seed,
            with_bootstrap=True,
        )
        entry_5["threshold"] = round(float(thr), 4)
        models_5pct[name] = entry_5

    # Relative detection delay comparisons (A4)
    lr_p = model_vectors["logistic_regression"][0]
    lstm_p = model_vectors["plain_lstm"][0]
    pers_p = model_vectors["persistence"][0]
    b3_p = model_vectors["world_model_benign_k3"][0]
    b5_p = model_vectors["world_model_benign_k5"][0]
    s5_p = model_vectors["world_model_supervised_k5"][0]

    relative_delay_comparisons = {
        "world_model_benign_k3_vs_logistic_regression": compute_relative_detection_delay(
            y_true, b3_p, lr_p, window_seconds=window_seconds, group_ids=subsegs
        ),
        "world_model_benign_k3_vs_plain_lstm": compute_relative_detection_delay(
            y_true, b3_p, lstm_p, window_seconds=window_seconds, group_ids=subsegs
        ),
        "world_model_benign_k5_vs_logistic_regression": compute_relative_detection_delay(
            y_true, b5_p, lr_p, window_seconds=window_seconds, group_ids=subsegs
        ),
        "world_model_benign_k5_vs_plain_lstm": compute_relative_detection_delay(
            y_true, b5_p, lstm_p, window_seconds=window_seconds, group_ids=subsegs
        ),
        "world_model_benign_k5_vs_persistence": compute_relative_detection_delay(
            y_true, b5_p, pers_p, window_seconds=window_seconds, group_ids=subsegs
        ),
        "world_model_supervised_k5_vs_logistic_regression": compute_relative_detection_delay(
            y_true, s5_p, lr_p, window_seconds=window_seconds, group_ids=subsegs
        ),
        "world_model_supervised_k5_vs_plain_lstm": compute_relative_detection_delay(
            y_true, s5_p, lstm_p, window_seconds=window_seconds, group_ids=subsegs
        ),
    }

    return {
        "n_evaluated_windows": int(valid_mask.sum()),
        "window_seconds": int(window_seconds),
        "windows_by_class": {
            "benign": int((y_true == 0).sum()),
            "attack": int((y_true == 1).sum()),
            "total": int(len(y_true)),
            "attack_prevalence": round(float((y_true == 1).mean()), 4),
        },
        "windows_by_class_5pct": {
            "benign": int((y_true_5 == 0).sum()),
            "attack": int((y_true_5 == 1).sum()),
            "total": int(len(y_true_5)),
            "attack_prevalence": round(float((y_true_5 == 1).mean()), 4),
        },
        "models": models_full,
        "models_5pct_prevalence": models_5pct,
        "relative_detection_delay": relative_delay_comparisons,
    }


def _evaluate_held_out_slice(
    *,
    train_win_sub: pd.DataFrame,
    val_win_sub: pd.DataFrame,
    test_win_sub: pd.DataFrame,
    scaler: TrainOnlyStandardScaler,
    crosswalk: AttackCrosswalk,
    excluded_attack: str,
    window_seconds: int,
    seq_len: int,
    horizon: int,
    seed: int,
) -> dict[str, Any]:
    """Train models excluding ``excluded_attack`` and evaluate on ``test_win_sub``."""
    x_tr = scaler.transform(train_win_sub)
    x_va = scaler.transform(val_win_sub)
    x_te = scaler.transform(test_win_sub)

    seq_tr = _filter_exclude_attack_class(
        build_sliding_sequences(train_win_sub, x_tr, seq_len=seq_len, horizon=horizon),
        excluded_attack,
    )
    seq_va = _filter_exclude_attack_class(
        build_sliding_sequences(val_win_sub, x_va, seq_len=seq_len, horizon=horizon),
        excluded_attack,
    )

    wm_benign, wm_sup, _ = train_world_model_pipeline(
        seq_tr,
        seq_va,
        seq_va,
        crosswalk,
        horizon=horizon,
        hidden_dim=32,
        pretrain_epochs=20,
        finetune_epochs=15,
        seed=seed,
    )
    plain_lstm, _ = train_plain_lstm_classifier(seq_tr, seq_va, hidden_dim=32, epochs=15, seed=seed)

    excl_lower = excluded_attack.strip().lower()
    tr_keep = train_win_sub["dominant_attack_label"].astype(str).str.lower() != excl_lower
    va_keep = val_win_sub["dominant_attack_label"].astype(str).str.lower() != excl_lower
    lr = LogisticRegressionBaseline(seed=seed).fit(
        x_tr[tr_keep.to_numpy()],
        train_win_sub.loc[tr_keep, "is_attack"].to_numpy(dtype=np.int64),
        x_va[va_keep.to_numpy()],
        val_win_sub.loc[va_keep, "is_attack"].to_numpy(dtype=np.int64),
    )

    tl_b = compute_causal_window_timeline(wm_benign, test_win_sub, x_te, seq_len=seq_len, benign_only_score=True)
    tl_s = compute_causal_window_timeline(wm_sup, test_win_sub, x_te, seq_len=seq_len, benign_only_score=False)
    valid = tl_b["valid_score"].to_numpy(dtype=bool)
    yt = tl_b.loc[valid, "is_attack"].to_numpy(dtype=np.int64)
    subsegs = tl_b.loc[valid, "subsegment_id"].astype(str).tolist()

    lr_probs = lr.predict_proba(x_te)[valid]
    lr_preds = (lr_probs >= lr.threshold).astype(np.int64)

    lstm_probs = score_plain_lstm_timeline(plain_lstm, test_win_sub, x_te, seq_len=seq_len)[valid]
    lstm_preds = (lstm_probs >= float(plain_lstm.decision_threshold.item())).astype(np.int64)

    pers_te = score_persistence_timeline(
        test_win_sub,
        x_te,
        feature_err_scale=wm_benign.feature_err_scale.detach().cpu().numpy(),
        benign_div_mean=float(wm_benign.benign_div_mean.item()),
        benign_div_std=float(wm_benign.benign_div_std.item()),
        div_threshold_z=float(wm_benign.div_threshold_z.item()),
        seq_len=seq_len,
    )
    pers_probs = pers_te["p_infil"][valid]
    pers_preds = (pers_probs >= 0.5).astype(np.int64)

    wb_probs = tl_b.loc[valid, "p_infil"].to_numpy()
    wb_preds = (wb_probs >= float(wm_benign.decision_threshold.item())).astype(np.int64)

    ws_probs = tl_s.loc[valid, "p_infil"].to_numpy()
    ws_preds = (ws_probs >= float(wm_sup.decision_threshold.item())).astype(np.int64)

    return {
        "n_train_sequences_after_exclusion": int(len(seq_tr.X_hist)),
        "windows_by_class": {
            "benign": int((yt == 0).sum()),
            "attack": int((yt == 1).sum()),
            "total": int(len(yt)),
            "attack_prevalence": round(float((yt == 1).mean()), 4),
        },
        "results": {
            "logistic_regression": compute_classification_metrics(yt, lr_preds, lr_probs, window_seconds=window_seconds).to_dict(),
            "plain_lstm": compute_classification_metrics(yt, lstm_preds, lstm_probs, window_seconds=window_seconds).to_dict(),
            "persistence": compute_classification_metrics(yt, pers_preds, pers_probs, window_seconds=window_seconds).to_dict(),
            "world_model_benign_only": compute_classification_metrics(yt, wb_preds, wb_probs, window_seconds=window_seconds).to_dict(),
            "world_model_supervised": compute_classification_metrics(yt, ws_preds, ws_probs, window_seconds=window_seconds).to_dict(),
        },
    }


def run_leave_one_attack_out_same_day(
    *,
    train_win_df: pd.DataFrame,
    val_win_df: pd.DataFrame,
    test_win_df: pd.DataFrame,
    scaler: TrainOnlyStandardScaler,
    crosswalk: AttackCrosswalk,
    shared_day_id: str = "Wednesday-14-02-2018",
    excluded_attack: str = "SSH-Bruteforce",
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    seq_len: int = DEFAULT_SEQ_LEN,
    horizon: int = 5,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """A6 primary test: leave-one-attack-out among attacks sharing a capture day."""
    tr_day = train_win_df[train_win_df["day_id"] == shared_day_id].reset_index(drop=True)
    va_day = val_win_df[val_win_df["day_id"] == shared_day_id].reset_index(drop=True)
    te_day = test_win_df[test_win_df["day_id"] == shared_day_id].reset_index(drop=True)

    if len(tr_day) == 0 or len(te_day) == 0:
        return {
            "status": "skipped",
            "reason": f"Shared multi-attack day '{shared_day_id}' not present in loaded splits.",
        }

    # Ensure val has benign calibration windows and test has both benign + unseen attack windows
    if len(va_day) == 0:
        va_day = tr_day.copy()
    if int((te_day["is_attack"] == 0).sum()) < seq_len and len(va_day) > 0:
        # Unseen SSH-Bruteforce and benign windows from seg2_mixed were not used for training
        te_day = pd.concat([va_day, te_day], ignore_index=True)
        va_day = tr_day[tr_day["is_attack"] == 0].reset_index(drop=True)
        if len(va_day) < seq_len:
            va_day = tr_day.copy()

    res = _evaluate_held_out_slice(
        train_win_sub=tr_day,
        val_win_sub=va_day,
        test_win_sub=te_day,
        scaler=scaler,
        crosswalk=crosswalk,
        excluded_attack=excluded_attack,
        window_seconds=window_seconds,
        seq_len=seq_len,
        horizon=horizon,
        seed=seed,
    )
    train_seen_attacks = sorted(
        {
            str(lbl)
            for lbl in tr_day["dominant_attack_label"].unique()
            if str(lbl).lower() not in {"benign", excluded_attack.lower()}
        }
    )
    return {
        "status": "completed",
        "shared_day_id": shared_day_id,
        "train_seen_attack_classes": train_seen_attacks,
        "excluded_unseen_attack_class": excluded_attack,
        **res,
    }


def run_held_out_attack_test(
    *,
    train_win_df: pd.DataFrame,
    val_win_df: pd.DataFrame,
    test_win_df: pd.DataFrame,
    scaler: TrainOnlyStandardScaler,
    crosswalk: AttackCrosswalk,
    excluded_attack: str = "Bot",
    target_day_id: str = "Friday-02-03-2018",
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    seq_len: int = DEFAULT_SEQ_LEN,
    horizon: int = 5,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """A6 secondary stress case: unseen capture day + unseen attack class (Bot)."""
    te_sub = test_win_df[test_win_df["day_id"] == target_day_id].reset_index(drop=True)
    if len(te_sub) == 0:
        te_sub = test_win_df.reset_index(drop=True)

    res = _evaluate_held_out_slice(
        train_win_sub=train_win_df,
        val_win_sub=val_win_df,
        test_win_sub=te_sub,
        scaler=scaler,
        crosswalk=crosswalk,
        excluded_attack=excluded_attack,
        window_seconds=window_seconds,
        seq_len=seq_len,
        horizon=horizon,
        seed=seed,
    )
    return {
        "label": "unseen_day_plus_attack_stress_case",
        "excluded_attack_class": excluded_attack,
        "test_day_id": target_day_id,
        **res,
    }


def run_threshold_transfer_analysis(
    *,
    wm_benign: LSTMWorldModel,
    val_win_df: pd.DataFrame,
    test_win_df: pd.DataFrame,
    scaler: TrainOnlyStandardScaler,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> dict[str, Any]:
    """A7: Pooled multi-day benign calibration + cross-day threshold transfer check."""
    pooled_df = pd.concat([val_win_df, test_win_df], ignore_index=True)
    x_pooled = scaler.transform(pooled_df)
    tl_all = compute_causal_window_timeline(
        wm_benign, pooled_df, x_pooled, seq_len=seq_len, benign_only_score=True
    )
    benign_valid = tl_all[(tl_all["valid_score"]) & (tl_all["is_attack"] == 0)].copy()

    days = sorted(benign_valid["day_id"].astype(str).unique().tolist())
    windows_per_hour = 3600.0 / max(float(window_seconds), 1.0)

    # Pooled 95th percentile across all days
    pooled_thr_z = float(np.quantile(benign_valid["z_divergence"].to_numpy(), 0.95)) if len(benign_valid) else 2.0
    pooled_per_day: dict[str, Any] = {}
    for d in days:
        sub = benign_valid[benign_valid["day_id"] == d]
        z_vals = sub["z_divergence"].to_numpy()
        fpr_d = float(np.mean(z_vals >= pooled_thr_z)) if len(z_vals) else 0.0
        pooled_per_day[d] = {
            "benign_windows": int(len(z_vals)),
            "benign_z_div_mean": round(float(np.mean(z_vals)), 4),
            "benign_z_div_p95": round(float(np.quantile(z_vals, 0.95)), 4),
            "fpr_at_pooled_threshold": round(fpr_d, 4),
            "false_alerts_per_hour": round(fpr_d * windows_per_hour, 2),
        }

    # Single-day threshold -> transfer to every other day
    transfer_matrix: list[dict[str, Any]] = []
    for src_day in days:
        src_z = benign_valid.loc[benign_valid["day_id"] == src_day, "z_divergence"].to_numpy()
        if len(src_z) == 0:
            continue
        src_thr_z = float(np.quantile(src_z, 0.95))
        for tgt_day in days:
            tgt_z = benign_valid.loc[benign_valid["day_id"] == tgt_day, "z_divergence"].to_numpy()
            if len(tgt_z) == 0:
                continue
            fpr_tgt = float(np.mean(tgt_z >= src_thr_z))
            transfer_matrix.append(
                {
                    "calibrated_on_day": src_day,
                    "source_p95_z_threshold": round(src_thr_z, 4),
                    "evaluated_on_day": tgt_day,
                    "target_benign_windows": int(len(tgt_z)),
                    "target_fpr": round(fpr_tgt, 4),
                    "target_false_alerts_per_hour": round(fpr_tgt * windows_per_hour, 2),
                }
            )

    fprs = [r["fpr_at_pooled_threshold"] for r in pooled_per_day.values()]
    drift_span = round(max(fprs) - min(fprs), 4) if fprs else 0.0
    return {
        "pooled_calibration": {
            "pooled_days": days,
            "total_benign_windows": int(len(benign_valid)),
            "pooled_p95_z_threshold": round(pooled_thr_z, 4),
            "per_day_at_pooled_threshold": pooled_per_day,
        },
        "cross_day_transfer": transfer_matrix,
        "fpr_drift_span_across_days": drift_span,
        "note": (
            f"Thresholds drift across capture days (benign FPR at pooled threshold ranges across days by {drift_span:.4f}); "
            "per-day traffic baselines shift significantly in CIC-IDS-2018."
            if drift_span > 0.02
            else "Pooled benign calibration remained relatively stable across days."
        ),
    }


def run_ctu13_cross_dataset_test(
    *,
    wm_model: LSTMWorldModel,
    scaler: TrainOnlyStandardScaler,
    ctu_dir: str | Path = RAW_CTU13_DIR,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> dict[str, Any]:
    """Run CIC-IDS-2018 -> CTU-13 cross-dataset test if CTU-13 files exist locally."""
    compat = get_ctu13_compatibility_report()
    files = discover_ctu13_files(ctu_dir)
    if not files:
        return {
            "status": "pending",
            "status_banner": "DATASET NOT PROVIDED — EVALUATION PENDING",
            "ctu_dir": Path(ctu_dir).as_posix(),
            "reason": "No local CTU-13 .binetflow/.csv files found; CTU-13 loader implemented and tested, cross-dataset evaluation marked pending.",
            "feature_compatibility": compat,
        }

    frames = [load_ctu13_binetflow(p) for p in files[:2]]
    ctu_flows = pd.concat(frames, ignore_index=True)
    ctu_win = build_time_windows(ctu_flows, window_seconds=window_seconds)
    x_ctu = scaler.transform(ctu_win)
    tl = compute_causal_window_timeline(wm_model, ctu_win, x_ctu, seq_len=seq_len, benign_only_score=True)
    valid = tl["valid_score"].to_numpy(dtype=bool)
    yt = tl.loc[valid, "is_attack"].to_numpy(dtype=np.int64)
    ys = tl.loc[valid, "p_infil"].to_numpy()
    yp = (ys >= float(wm_model.decision_threshold.item())).astype(np.int64)
    return {
        "status": "completed",
        "files": [f.name for f in files[:2]],
        "scaler_source": "CIC-IDS-2018 train scaler only (no CTU-13 fitting)",
        "feature_compatibility": compat,
        "metrics": compute_classification_metrics(yt, yp, ys, window_seconds=window_seconds).to_dict(),
    }
