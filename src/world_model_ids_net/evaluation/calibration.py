"""Validation-only probability calibration, benign-tail p-values, and threshold sensitivity curves."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from world_model_ids_net.evaluation.metrics import (
    compute_classification_metrics,
    extract_attack_episodes,
    resample_prevalence_indices,
)


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error and reliability diagram bin statistics."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    n = max(len(yt), 1)
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (yp >= lo) & (yp <= hi if b == n_bins - 1 else yp < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_pred = float(np.mean(yp[mask]))
            frac_pos = float(np.mean(yt[mask]))
            ece += (cnt / n) * abs(mean_pred - frac_pos)
            bins.append(
                {
                    "bin_low": round(lo, 2),
                    "bin_high": round(hi, 2),
                    "count": cnt,
                    "mean_predicted": round(mean_pred, 4),
                    "fraction_positive": round(frac_pos, 4),
                }
            )
    return round(float(ece), 4), bins


def compute_empirical_benign_tail_pvalue(
    val_benign_z: np.ndarray,
    query_z: np.ndarray,
) -> np.ndarray:
    """Compute empirical one-sided benign-tail p-value P(Z_benign >= z) from validation benign windows.

    NOTE: This is an empirical anomaly-surprise p-value against benign behaviour,
    NOT a calibrated probability of attack/infiltration.
    """
    ref = np.sort(np.asarray(val_benign_z, dtype=np.float64))
    q = np.asarray(query_z, dtype=np.float64)
    if len(ref) == 0:
        return np.full(len(q), 0.5, dtype=np.float64)
    # Number of reference points >= query_z
    idx = np.searchsorted(ref, q, side="left")
    exceed = len(ref) - idx
    return (exceed + 1.0) / (len(ref) + 1.0)


def fit_validation_calibrators(
    val_scores: np.ndarray,
    y_val: np.ndarray,
) -> dict[str, Any]:
    """Fit Platt (logistic) and Isotonic calibrators strictly on validation data."""
    vs = np.asarray(val_scores, dtype=np.float64).reshape(-1, 1)
    yv = np.asarray(y_val, dtype=np.int64)
    if len(np.unique(yv)) < 2:
        return {"platt": None, "isotonic": None}

    platt = LogisticRegression(C=1.0, max_iter=500)
    platt.fit(vs, yv)

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(vs.ravel(), yv.astype(np.float64))
    return {"platt": platt, "isotonic": iso}


def evaluate_calibration_experiment(
    *,
    model_name: str,
    val_scores: np.ndarray,
    y_val: np.ndarray,
    test_scores: np.ndarray,
    y_test: np.ndarray,
    test_labels: Sequence[str] | None = None,
    is_benign_only_anomaly: bool = False,
    val_benign_z: np.ndarray | None = None,
    test_z: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run held-out calibration (Platt + Isotonic fit strictly on validation) and report before/after."""
    vs = np.clip(np.asarray(val_scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yv = np.asarray(y_val, dtype=np.int64)
    ts = np.clip(np.asarray(test_scores, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yt = np.asarray(y_test, dtype=np.int64)

    base_brier = round(float(brier_score_loss(yt, ts)), 4)
    base_ece, base_bins = compute_ece(yt, ts)
    roc = round(float(roc_auc_score(yt, ts)), 4) if len(np.unique(yt)) >= 2 else 0.5

    result: dict[str, Any] = {
        "model": model_name,
        "score_kind": "benign_only_anomaly_score" if is_benign_only_anomaly else "supervised_classifier_score",
        "test_roc_auc": roc,
        "uncalibrated": {
            "brier_score": base_brier,
            "ece": base_ece,
            "reliability_bins": base_bins,
        },
        "validation_fit_count": int(len(yv)),
        "test_eval_count": int(len(yt)),
    }

    if is_benign_only_anomaly and val_benign_z is not None and test_z is not None:
        pvals = compute_empirical_benign_tail_pvalue(val_benign_z, test_z)
        surprise = 1.0 - pvals
        result["benign_tail_anomaly"] = {
            "note": "Empirical benign-tail p-value P(Z_benign >= z); measures anomaly surprise against benign validation, NOT infiltration probability.",
            "mean_benign_pvalue": round(float(np.mean(pvals[yt == 0])), 4) if np.any(yt == 0) else None,
            "mean_attack_pvalue": round(float(np.mean(pvals[yt == 1])), 4) if np.any(yt == 1) else None,
            "surprise_mean_benign": round(float(np.mean(surprise[yt == 0])), 4) if np.any(yt == 0) else None,
            "surprise_mean_attack": round(float(np.mean(surprise[yt == 1])), 4) if np.any(yt == 1) else None,
            "calibration_status": "empirical_anomaly_surprise_only",
        }

    cal = fit_validation_calibrators(vs, yv)
    if cal["platt"] is not None:
        platt_p = cal["platt"].predict_proba(ts.reshape(-1, 1))[:, 1]
        platt_brier = round(float(brier_score_loss(yt, platt_p)), 4)
        platt_ece, platt_bins = compute_ece(yt, platt_p)
        result["platt_calibrated"] = {
            "brier_score": platt_brier,
            "ece": platt_ece,
            "brier_delta": round(platt_brier - base_brier, 4),
            "ece_delta": round(platt_ece - base_ece, 4),
            "reliability_bins": platt_bins,
        }
    if cal["isotonic"] is not None:
        iso_p = np.asarray(cal["isotonic"].predict(ts), dtype=np.float64)
        iso_brier = round(float(brier_score_loss(yt, iso_p)), 4)
        iso_ece, iso_bins = compute_ece(yt, iso_p)
        result["isotonic_calibrated"] = {
            "brier_score": iso_brier,
            "ece": iso_ece,
            "brier_delta": round(iso_brier - base_brier, 4),
            "ece_delta": round(iso_ece - base_ece, 4),
            "reliability_bins": iso_bins,
        }

    # Check prevalence sensitivity across 1%, 5%, 10%, full
    prev_rows: list[dict[str, Any]] = []
    for target_p in (0.01, 0.05, 0.10):
        idx = resample_prevalence_indices(yt, target_prevalence=target_p, seed=seed)
        if len(idx) == 0 or len(np.unique(yt[idx])) < 2:
            continue
        p_raw = ts[idx]
        row: dict[str, Any] = {
            "target_prevalence": target_p,
            "actual_prevalence": round(float(yt[idx].mean()), 4),
            "n_samples": int(len(idx)),
            "uncalibrated_brier": round(float(brier_score_loss(yt[idx], p_raw)), 4),
        }
        if cal["platt"] is not None:
            p_cal = cal["platt"].predict_proba(p_raw.reshape(-1, 1))[:, 1]
            row["platt_brier"] = round(float(brier_score_loss(yt[idx], p_cal)), 4)
        prev_rows.append(row)
    result["prevalence_sensitivity"] = prev_rows

    if test_labels is not None:
        lbl_arr = np.asarray([str(x) for x in test_labels])
        per_cat: list[dict[str, Any]] = []
        for cat in sorted(set(lbl_arr)):
            mask = lbl_arr == cat
            if int(mask.sum()) < 3:
                continue
            per_cat.append(
                {
                    "category": cat,
                    "count": int(mask.sum()),
                    "mean_raw_score": round(float(np.mean(ts[mask])), 4),
                    "positive_rate": round(float(np.mean(yt[mask])), 4),
                }
            )
        result["by_category"] = per_cat

    # Defensibility judgement
    best_cal_brier = min(
        [
            result[k]["brier_score"]
            for k in ("platt_calibrated", "isotonic_calibrated")
            if k in result
        ],
        default=base_brier,
    )
    defensible = (not is_benign_only_anomaly) and roc >= 0.65 and best_cal_brier < base_brier
    result["probability_calibration_defensible"] = bool(defensible)
    if is_benign_only_anomaly:
        result["honest_recommendation"] = (
            "Display raw divergence, z-divergence, and empirical benign-tail anomaly p-value; never label as calibrated infiltration probability."
        )
    elif not defensible:
        result["honest_recommendation"] = (
            f"Probability calibration is unreliable on test shift (test ROC-AUC={roc:.3f}); treat score as uncalibrated risk signal only."
        )
    else:
        result["honest_recommendation"] = (
            "Validation-derived calibration improved test Brier/ECE with defensible class separation."
        )
    return result


def compute_threshold_sensitivity_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    group_ids: Sequence[str] | None = None,
    window_seconds: int = 5,
    thresholds: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Compute operational classification and episode-delay metrics across candidate thresholds."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    cand = list(np.round(np.linspace(0.05, 0.95, 19), 2)) if thresholds is None else list(thresholds)
    episodes = extract_attack_episodes(yt, group_ids=group_ids)

    rows: list[dict[str, Any]] = []
    for thr in cand:
        yp = (ys >= float(thr)).astype(np.int64)
        m = compute_classification_metrics(yt, yp, ys, window_seconds=window_seconds)
        detected = 0
        delays: list[int] = []
        for start, end in episodes:
            hits = np.flatnonzero(yp[start:end] == 1)
            if len(hits) > 0:
                detected += 1
                delays.append(int(hits[0]))
        missed = len(episodes) - detected
        med_delay = float(np.median(delays)) if delays else None
        rows.append(
            {
                "threshold": round(float(thr), 3),
                "precision": m.precision,
                "recall": m.recall,
                "macro_f1": m.macro_f1,
                "fpr": m.fpr,
                "false_alerts_per_hour": m.false_alerts_per_hour,
                "tp": m.tp,
                "fp": m.fp,
                "tn": m.tn,
                "fn": m.fn,
                "total_episodes": len(episodes),
                "detected_episodes": detected,
                "missed_episodes": missed,
                "median_delay_windows": med_delay,
            }
        )
    return rows


def select_validation_threshold_policies(
    val_scores: np.ndarray,
    y_val: np.ndarray,
    *,
    original_threshold: float,
    window_seconds: int = 5,
) -> dict[str, Any]:
    """Derive comparative threshold policies strictly from validation scores."""
    curve = compute_threshold_sensitivity_curve(y_val, val_scores, window_seconds=window_seconds)
    best_f1_row = max(curve, key=lambda r: (r["macro_f1"], -r["fpr"]))
    low_fpr_candidates = [r for r in curve if r["fpr"] <= 0.02]
    low_fpr_row = (
        max(low_fpr_candidates, key=lambda r: r["recall"])
        if low_fpr_candidates
        else min(curve, key=lambda r: r["fpr"])
    )
    return {
        "original_calibrated": {
            "threshold": round(float(original_threshold), 4),
            "source": "model_checkpoint_p95_benign_calibration",
        },
        "validation_macro_f1_optimal": {
            "threshold": best_f1_row["threshold"],
            "val_macro_f1": best_f1_row["macro_f1"],
            "val_fpr": best_f1_row["fpr"],
            "source": "validation_split_only",
        },
        "validation_low_fpr_2pct": {
            "threshold": low_fpr_row["threshold"],
            "val_recall": low_fpr_row["recall"],
            "val_fpr": low_fpr_row["fpr"],
            "source": "validation_split_only",
        },
    }
