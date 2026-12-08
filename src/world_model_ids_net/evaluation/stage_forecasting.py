"""Scoped experimental audit for auxiliary ATT&CK stage forecasting head."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from world_model_ids_net.models.crosswalk import AttackCrosswalk
from world_model_ids_net.models.world_model import LSTMWorldModel


def evaluate_stage_forecasting_scope(
    *,
    wm_benign_k3: LSTMWorldModel,
    wm_benign_k5: LSTMWorldModel,
    wm_supervised_k5: LSTMWorldModel,
    val_seq_X: np.ndarray,
    val_labels: Sequence[str],
    test_seq_X: np.ndarray,
    test_labels: Sequence[str],
    crosswalk: AttackCrosswalk,
    confidence_threshold: float = 0.55,
) -> dict[str, Any]:
    """Audit the secondary stage head honestly and record dataset campaign-chain limitations.

    CIC-IDS-2018 captures isolate individual attack scenarios across days, so sequential
    multi-stage attack campaign chains are not present in ground truth labels. This audit
    separates direct dataset labels vs. approximate MITRE ATT&CK crosswalk mappings and
    evaluates auxiliary stage-head accuracy, abstention, and temporal transition smoothness.
    """
    tactics = list(crosswalk.tactics)
    n_tactics = len(tactics)

    y_test_tactic = crosswalk.encode_tactics(test_labels)
    y_val_tactic = crosswalk.encode_tactics(val_labels)

    direct_benign = sum(1 for lbl in test_labels if str(lbl).strip().lower() == "benign")
    inferred_attack = len(test_labels) - direct_benign

    crosswalk_audit = [
        {
            "dataset_label": e.dataset_label,
            "tactic": e.tactic,
            "technique_id": e.technique_id,
            "approximate": e.approximate,
            "label_provenance": "Direct benign label" if e.dataset_label.lower() == "benign" else "Weakly supervised approximate ATT&CK crosswalk",
        }
        for e in crosswalk.entries
    ]

    def _eval_model(model: LSTMWorldModel, horizon_k: int, variant: str) -> dict[str, Any]:
        model.eval()
        with torch.no_grad():
            out = model.rollout(torch.from_numpy(np.asarray(test_seq_X, dtype=np.float32)))
            probs = torch.softmax(out["stage_logits"], dim=-1).cpu().numpy()
        pred_ids = np.argmax(probs, axis=-1)
        max_conf = np.max(probs, axis=-1)

        abstain_mask = max_conf < confidence_threshold
        active_mask = ~abstain_mask
        abstention_rate = round(float(np.mean(abstain_mask)), 4) if len(max_conf) else 1.0

        # Top-2 accuracy
        top2 = np.argsort(probs, axis=-1)[:, -min(2, n_tactics) :]
        top2_acc = float(np.mean([y_test_tactic[i] in top2[i] for i in range(len(y_test_tactic))])) if len(y_test_tactic) else 0.0
        top1_acc = float(np.mean(pred_ids == y_test_tactic)) if len(y_test_tactic) else 0.0

        macro_f1_all = float(f1_score(y_test_tactic, pred_ids, average="macro", zero_division=0)) if len(y_test_tactic) else 0.0
        macro_f1_confident = (
            float(f1_score(y_test_tactic[active_mask], pred_ids[active_mask], average="macro", zero_division=0))
            if int(np.sum(active_mask)) > 0
            else 0.0
        )

        # Temporal smoothness / abrupt-flip rate across consecutive sequences
        if len(pred_ids) > 1:
            transitions = int(np.sum(pred_ids[1:] != pred_ids[:-1]))
            stability_rate = round(1.0 - transitions / (len(pred_ids) - 1), 4)
        else:
            transitions = 0
            stability_rate = 1.0

        prec, rec, _, sup = precision_recall_fscore_support(
            y_test_tactic, pred_ids, labels=list(range(n_tactics)), zero_division=0
        )
        per_stage = [
            {
                "stage_id": idx,
                "tactic": tactics[idx],
                "support": int(sup[idx]),
                "precision": round(float(prec[idx]), 4),
                "recall": round(float(rec[idx]), 4),
            }
            for idx in range(n_tactics)
        ]

        cm = confusion_matrix(y_test_tactic, pred_ids, labels=list(range(n_tactics))).tolist()
        return {
            "variant": variant,
            "horizon_k": horizon_k,
            "lookahead_seconds": horizon_k * 5,
            "confidence_threshold": confidence_threshold,
            "abstention_rate": abstention_rate,
            "mean_confidence": round(float(np.mean(max_conf)), 4) if len(max_conf) else 0.0,
            "top1_accuracy": round(top1_acc, 4),
            "top2_accuracy": round(top2_acc, 4),
            "stage_macro_f1": round(macro_f1_all, 4),
            "stage_macro_f1_non_abstained": round(macro_f1_confident, 4),
            "temporal_stability_rate": stability_rate,
            "predicted_transitions": transitions,
            "per_stage": per_stage,
            "confusion_matrix": cm,
        }

    return {
        "label": "EXPERIMENTAL STAGE FORECASTING",
        "status": "experimental_secondary_only",
        "supports_multi_stage_progression_claim": False,
        "dataset_limitation": (
            "CIC-IDS-2018 capture days contain isolated attack categories rather than full multi-step kill-chain campaigns. "
            "Attack-stage labels come from the approximate MITRE ATT&CK crosswalk, not campaign ground-truth telemetry. "
            "Retained strictly as an experimental auxiliary indicator separate from the benign-only divergence detector."
        ),
        "label_provenance_summary": {
            "val_sequences": int(len(y_val_tactic)),
            "test_sequences": int(len(y_test_tactic)),
            "direct_benign_sequences": int(direct_benign),
            "weakly_supervised_crosswalk_sequences": int(inferred_attack),
            "crosswalk_audit": crosswalk_audit,
        },
        "tactics": tactics,
        "evaluations": [
            _eval_model(wm_benign_k3, 3, "World Model (benign-only, K=3 — untrained stage head)"),
            _eval_model(wm_benign_k5, 5, "World Model (benign-only, K=5 — untrained stage head)"),
            _eval_model(wm_supervised_k5, 5, "World Model + supervised head (K=5 — approximate crosswalk)"),
        ],
    }
