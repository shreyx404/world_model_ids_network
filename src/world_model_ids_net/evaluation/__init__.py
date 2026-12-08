"""Evaluation metrics, baselines comparison, held-out attack test, and CTU-13 check."""

from world_model_ids_net.evaluation.metrics import (
    ClassificationMetrics,
    EpisodeRelativeDelay,
    block_bootstrap_ci,
    compute_classification_metrics,
    compute_detection_lead_time,
    compute_fpr_at_recall,
    compute_relative_detection_delay,
    extract_attack_episodes,
    resample_prevalence_indices,
)

__all__ = [
    "ClassificationMetrics",
    "EpisodeRelativeDelay",
    "block_bootstrap_ci",
    "compute_classification_metrics",
    "compute_detection_lead_time",
    "compute_fpr_at_recall",
    "compute_relative_detection_delay",
    "extract_attack_episodes",
    "resample_prevalence_indices",
]
