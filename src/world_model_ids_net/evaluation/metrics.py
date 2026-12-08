"""Evaluation metrics, block-bootstrap CIs, prevalence resampling, and relative detection delay."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True)
class ClassificationMetrics:
    roc_auc: float
    pr_auc: float
    macro_f1: float
    precision: float
    recall: float
    fpr: float
    fpr_at_80_recall: float
    false_alerts_per_hour: float
    tp: int
    fp: int
    tn: int
    fn: int
    windows_by_class: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_fpr_at_recall(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    target_recall: float = 0.80,
) -> float:
    """Compute minimum FPR achieving TPR >= target_recall from the ROC curve."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(yt)) < 2:
        return 0.0
    fpr_arr, tpr_arr, _ = roc_curve(yt, ys)
    hits = np.flatnonzero(tpr_arr >= target_recall)
    if len(hits) == 0:
        return 1.0
    return round(float(fpr_arr[hits[0]]), 4)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    *,
    window_seconds: int = 5,
) -> ClassificationMetrics:
    """Compute ROC-AUC, PR-AUC, Macro-F1, Precision, Recall, FPR, FPR@80%R, and FA/hr."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have equal length.")
    if len(yt) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    ys = yp.astype(np.float64) if y_score is None else np.asarray(y_score, dtype=np.float64)

    tp = int(np.sum((yp == 1) & (yt == 1)))
    fp = int(np.sum((yp == 1) & (yt == 0)))
    tn = int(np.sum((yp == 0) & (yt == 0)))
    fn = int(np.sum((yp == 0) & (yt == 1)))
    n_benign = fp + tn
    n_attack = tp + fn
    fpr = float(fp / max(n_benign, 1))
    windows_per_hour = 3600.0 / max(float(window_seconds), 1.0)
    false_alerts_per_hr = float((fp / max(n_benign, 1)) * windows_per_hour)

    has_two = len(np.unique(yt)) >= 2
    roc_auc = round(float(roc_auc_score(yt, ys)), 4) if has_two else 0.5
    pr_auc = round(float(average_precision_score(yt, ys)), 4) if has_two else 0.0
    fpr_80 = compute_fpr_at_recall(yt, ys, target_recall=0.80)

    return ClassificationMetrics(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        macro_f1=round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        precision=round(float(precision_score(yt, yp, zero_division=0)), 4),
        recall=round(float(recall_score(yt, yp, zero_division=0)), 4),
        fpr=round(fpr, 4),
        fpr_at_80_recall=fpr_80,
        false_alerts_per_hour=round(false_alerts_per_hr, 2),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        windows_by_class={
            "benign": n_benign,
            "attack": n_attack,
            "total": int(len(yt)),
            "attack_prevalence": round(float(n_attack / len(yt)), 4),
        },
    )


def block_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    segment_ids: Sequence[str] | None = None,
    *,
    block_size: int = 12,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 95% block-bootstrap CIs for Macro-F1 and PR-AUC over contiguous blocks."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    n = len(yt)
    if n == 0:
        raise ValueError("Cannot bootstrap empty arrays.")

    # Partition into contiguous blocks inside each segment (never crossing segment boundaries)
    blocks: list[np.ndarray] = []
    if segment_ids is None:
        for start in range(0, n, block_size):
            blocks.append(np.arange(start, min(start + block_size, n)))
    else:
        seg_arr = np.asarray(segment_ids)
        seg_start = 0
        for i in range(1, n + 1):
            if i == n or seg_arr[i] != seg_arr[i - 1]:
                for b_start in range(seg_start, i, block_size):
                    blocks.append(np.arange(b_start, min(b_start + block_size, i)))
                seg_start = i

    rng = np.random.default_rng(seed)
    n_blocks = len(blocks)
    f1_samples: list[float] = []
    pr_samples: list[float] = []

    for _ in range(n_resamples):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([blocks[int(b)] for b in chosen])
        yb = yt[idx]
        pb = yp[idx]
        sb = ys[idx]
        if len(np.unique(yb)) < 2:
            continue
        f1_samples.append(float(f1_score(yb, pb, average="macro", zero_division=0)))
        pr_samples.append(float(average_precision_score(yb, sb)))

    if not f1_samples:
        base_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        base_pr = float(average_precision_score(yt, ys)) if len(np.unique(yt)) >= 2 else 0.0
        return {
            "n_resamples": int(n_resamples),
            "valid_resamples": 0,
            "n_blocks": n_blocks,
            "block_size": int(block_size),
            "macro_f1_ci": [round(base_f1, 4), round(base_f1, 4)],
            "pr_auc_ci": [round(base_pr, 4), round(base_pr, 4)],
        }

    f1_lo, f1_hi = np.percentile(f1_samples, [2.5, 97.5])
    pr_lo, pr_hi = np.percentile(pr_samples, [2.5, 97.5])
    return {
        "n_resamples": int(n_resamples),
        "valid_resamples": len(f1_samples),
        "n_blocks": n_blocks,
        "block_size": int(block_size),
        "macro_f1_ci": [round(float(f1_lo), 4), round(float(f1_hi), 4)],
        "pr_auc_ci": [round(float(pr_lo), 4), round(float(pr_hi), 4)],
    }


def resample_prevalence_indices(
    y_true: np.ndarray,
    *,
    target_prevalence: float = 0.05,
    seed: int = 42,
) -> np.ndarray:
    """Deterministically resample attack indices to achieve target attack prevalence."""
    yt = np.asarray(y_true, dtype=np.int64)
    benign_idx = np.flatnonzero(yt == 0)
    attack_idx = np.flatnonzero(yt == 1)
    if len(benign_idx) == 0 or len(attack_idx) == 0:
        return np.arange(len(yt))

    desired_atk = max(1, int(round(len(benign_idx) * target_prevalence / (1.0 - target_prevalence))))
    rng = np.random.default_rng(seed)
    if desired_atk <= len(attack_idx):
        chosen_atk = np.sort(rng.choice(attack_idx, size=desired_atk, replace=False))
        combined = np.sort(np.concatenate([benign_idx, chosen_atk]))
    else:
        chosen_atk = np.sort(rng.choice(attack_idx, size=desired_atk, replace=True))
        combined = np.concatenate([benign_idx, chosen_atk])
    return combined


def extract_attack_episodes(
    is_attack: np.ndarray,
    group_ids: Sequence[str] | None = None,
) -> list[tuple[int, int]]:
    """Extract contiguous attack episodes as half-open index intervals [start, end)."""
    y = np.asarray(is_attack, dtype=np.int64)
    episodes: list[tuple[int, int]] = []
    in_ep = False
    start = 0

    for i in range(len(y)):
        group_changed = group_ids is not None and i > 0 and group_ids[i] != group_ids[i - 1]
        if group_changed and in_ep:
            episodes.append((start, i))
            in_ep = False

        if y[i] == 1 and not in_ep:
            in_ep = True
            start = i
        elif y[i] == 0 and in_ep:
            episodes.append((start, i))
            in_ep = False

    if in_ep:
        episodes.append((start, len(y)))
    return episodes


@dataclass(frozen=True)
class EpisodeRelativeDelay:
    episode_index: int
    start_idx: int
    end_idx: int
    duration_windows: int
    wm_first_alert_idx: int | None
    baseline_first_alert_idx: int | None
    wm_delay_windows: int | None
    baseline_delay_windows: int | None
    relative_delay_windows: int | None
    relative_delay_seconds: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_relative_detection_delay(
    y_true: np.ndarray,
    wm_pred: np.ndarray,
    baseline_pred: np.ndarray,
    *,
    window_seconds: int = 5,
    group_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute Relative Detection Delay between the World Model and a baseline.

    Precise definition:
    For each attack episode [ep_start, ep_end) within the same contiguous segment:
      - wm_delay = first_alert_idx(wm_pred == 1) - ep_start
      - baseline_delay = first_alert_idx(baseline_pred == 1) - ep_start
      - relative_delay_windows = baseline_delay - wm_delay
      - relative_delay_seconds = relative_delay_windows * window_seconds
    Positive relative delay means the World Model fired earlier than the baseline;
    negative relative delay means the World Model was slower than the baseline.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    wm = np.asarray(wm_pred, dtype=np.int64)
    bl = np.asarray(baseline_pred, dtype=np.int64)
    episodes = extract_attack_episodes(yt, group_ids=group_ids)

    per_episode: list[EpisodeRelativeDelay] = []
    rel_wins: list[int] = []
    wm_delays: list[int] = []
    bl_delays: list[int] = []
    wm_detected = 0
    bl_detected = 0
    wm_only = 0
    bl_only = 0

    for ep_i, (s, e) in enumerate(episodes):
        wm_hits = np.flatnonzero(wm[s:e] == 1)
        bl_hits = np.flatnonzero(bl[s:e] == 1)

        t_wm = int(s + wm_hits[0]) if len(wm_hits) > 0 else None
        t_bl = int(s + bl_hits[0]) if len(bl_hits) > 0 else None
        d_wm = (t_wm - s) if t_wm is not None else None
        d_bl = (t_bl - s) if t_bl is not None else None

        if d_wm is not None:
            wm_detected += 1
            wm_delays.append(d_wm)
        if d_bl is not None:
            bl_detected += 1
            bl_delays.append(d_bl)

        if d_wm is not None and d_bl is not None:
            rel_w = int(d_bl - d_wm)
            rel_s = float(rel_w * window_seconds)
            rel_wins.append(rel_w)
        else:
            rel_w = None
            rel_s = None
            if d_wm is not None and d_bl is None:
                wm_only += 1
            elif d_bl is not None and d_wm is None:
                bl_only += 1

        per_episode.append(
            EpisodeRelativeDelay(
                episode_index=ep_i,
                start_idx=s,
                end_idx=e,
                duration_windows=e - s,
                wm_first_alert_idx=t_wm,
                baseline_first_alert_idx=t_bl,
                wm_delay_windows=d_wm,
                baseline_delay_windows=d_bl,
                relative_delay_windows=rel_w,
                relative_delay_seconds=rel_s,
            )
        )

    med_w = round(float(np.median(rel_wins)), 3) if rel_wins else None
    med_s = round(float(np.median(rel_wins) * window_seconds), 3) if rel_wins else None
    mean_w = round(float(np.mean(rel_wins)), 3) if rel_wins else None
    mean_s = round(float(np.mean(rel_wins) * window_seconds), 3) if rel_wins else None

    return {
        "definition": "delay = first_alert_window - episode_start_window; relative_delay = baseline_delay - world_model_delay (positive = World Model earlier; negative = World Model slower)",
        "window_seconds": int(window_seconds),
        "total_episodes": len(episodes),
        "wm_detected_episodes": wm_detected,
        "baseline_detected_episodes": bl_detected,
        "both_detected_episodes": len(rel_wins),
        "wm_only_detected_episodes": wm_only,
        "baseline_only_detected_episodes": bl_only,
        "n_positive_episodes": int(sum(1 for r in rel_wins if r > 0)),
        "n_zero_episodes": int(sum(1 for r in rel_wins if r == 0)),
        "n_negative_episodes": int(sum(1 for r in rel_wins if r < 0)),
        "median_relative_delay_windows": med_w,
        "median_relative_delay_seconds": med_s,
        "mean_relative_delay_windows": mean_w,
        "mean_relative_delay_seconds": mean_s,
        "median_wm_delay_windows": round(float(np.median(wm_delays)), 3) if wm_delays else None,
        "median_baseline_delay_windows": round(float(np.median(bl_delays)), 3) if bl_delays else None,
        "episodes": [ep.to_dict() for ep in per_episode],
    }


# Backwards-compatible alias for any callers using the earlier name
compute_detection_lead_time = compute_relative_detection_delay
