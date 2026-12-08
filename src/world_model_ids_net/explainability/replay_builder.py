"""Precompute offline replay sequences with World Model (benign-only) vs baselines & SHAP."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from world_model_ids_net.config import DEFAULT_SEED, DEFAULT_SEQ_LEN, DEFAULT_WINDOW_SECONDS
from world_model_ids_net.evaluation.metrics import compute_relative_detection_delay
from world_model_ids_net.explainability.shap_explainer import WorldModelShapExplainer
from world_model_ids_net.features.windowing import SlidingSequences, TrainOnlyStandardScaler
from world_model_ids_net.models.baselines import (
    LogisticRegressionBaseline,
    score_plain_lstm_timeline,
    train_plain_lstm_classifier,
)
from world_model_ids_net.models.crosswalk import AttackCrosswalk
from world_model_ids_net.models.world_model import LSTMWorldModel, compute_causal_window_timeline


def _forecast_flow_rate_series(
    model: LSTMWorldModel,
    grp_s: pd.DataFrame,
    x_scaled: np.ndarray,
    scaler: TrainOnlyStandardScaler,
    *,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute observed and 1-step-ahead forecast flow_count (flows/window) causally."""
    pos = grp_s.index.to_numpy()
    n = len(pos)
    obs_flows = grp_s["flow_count"].to_numpy(dtype=np.float64)
    pred_flows = obs_flows.copy()
    if n < seq_len:
        return obs_flows, pred_flows

    # Invert signed log1p + z-score on index 0 (flow_count)
    mean0 = float(scaler.mean_[0]) if scaler.mean_ is not None else 0.0
    std0 = float(scaler.std_[0]) if scaler.std_ is not None else 1.0

    hist_windows = np.stack(
        [x_scaled[pos[t - seq_len + 1 : t + 1]] for t in range(seq_len - 1, n)],
        axis=0,
    ).astype(np.float32)
    with torch.no_grad():
        forecasts = model.rollout(torch.from_numpy(hist_windows))["forecast"].cpu().numpy()

    for m_idx, t in enumerate(range(seq_len - 1, n)):
        next_t = t + 1
        if next_t < n:
            z_pred = float(forecasts[m_idx, 0, 0])
            comp = z_pred * std0 + mean0
            raw_val = np.sign(comp) * np.expm1(np.abs(comp)) if scaler.use_signed_log1p else comp
            pred_flows[next_t] = max(0.0, float(raw_val))

    return obs_flows, pred_flows


def build_precomputed_replays(
    *,
    train_win_df: pd.DataFrame,
    val_win_df: pd.DataFrame,
    test_win_df: pd.DataFrame,
    scaler: TrainOnlyStandardScaler,
    train_seq_k5: SlidingSequences,
    val_seq_k5: SlidingSequences,
    wm_models: dict[int, LSTMWorldModel],
    crosswalk: AttackCrosswalk,
    wm_supervised_models: dict[int, LSTMWorldModel] | None = None,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    seq_len: int = DEFAULT_SEQ_LEN,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Build precomputed replay timelines so the frontend requires zero live compute."""
    x_tr = scaler.transform(train_win_df)
    x_va = scaler.transform(val_win_df)
    x_te = scaler.transform(test_win_df)

    y_tr = train_win_df["is_attack"].to_numpy(dtype=np.int64)
    y_va = val_win_df["is_attack"].to_numpy(dtype=np.int64)

    lr = LogisticRegressionBaseline(seed=seed).fit(x_tr, y_tr, x_va, y_va)
    lr_probs_all = lr.predict_proba(x_te)
    lr_preds_all = (lr_probs_all >= lr.threshold).astype(np.int64)

    plain_lstm, _ = train_plain_lstm_classifier(
        train_seq_k5, val_seq_k5, hidden_dim=32, epochs=20, seed=seed
    )
    lstm_probs_all = score_plain_lstm_timeline(plain_lstm, test_win_df, x_te, seq_len=seq_len)
    lstm_thr = float(plain_lstm.decision_threshold.item())
    lstm_preds_all = (lstm_probs_all >= lstm_thr).astype(np.int64)

    benign_bg = train_seq_k5.X_hist[train_seq_k5.y_current == 0]
    if len(benign_bg) == 0:
        benign_bg = train_seq_k5.X_hist

    replays: list[dict[str, Any]] = []
    shap_summary: list[dict[str, Any]] = []

    for horizon, wm in sorted(wm_models.items()):
        tl = compute_causal_window_timeline(
            wm, test_win_df, x_te, seq_len=seq_len, benign_only_score=True
        )
        wm_thr = float(wm.decision_threshold.item())
        explainer = WorldModelShapExplainer(wm, benign_bg, benign_only=True, seed=seed)

        sup_tl = None
        sup_thr = 0.5
        if wm_supervised_models and horizon in wm_supervised_models:
            sup_m = wm_supervised_models[horizon]
            sup_tl = compute_causal_window_timeline(
                sup_m, test_win_df, x_te, seq_len=seq_len, benign_only_score=False
            )
            sup_thr = float(sup_m.decision_threshold.item())

        for seg_id, grp in tl.groupby("segment_id", sort=False):
            if "_mixed" not in str(seg_id) and grp["is_attack"].sum() == 0:
                continue

            grp_s = grp.sort_values(["subsegment_id", "window_idx"], kind="mergesort")
            idx = grp_s.index.to_numpy()
            valid = grp_s["valid_score"].to_numpy(dtype=bool)
            if not np.any(valid):
                continue

            obs_flow_all, pred_flow_all = _forecast_flow_rate_series(
                wm, grp_s, x_te, scaler, seq_len=seq_len
            )

            valid_pos = idx[valid]
            obs_flows = obs_flow_all[valid]
            pred_flows = pred_flow_all[valid]
            yt = grp_s.loc[valid, "is_attack"].to_numpy(dtype=np.int64)
            wm_p = grp_s.loc[valid, "p_infil"].to_numpy(dtype=np.float64)
            wm_z = grp_s.loc[valid, "z_divergence"].to_numpy(dtype=np.float64)
            wm_pred = (wm_p >= wm_thr).astype(np.int64)
            lr_p = lr_probs_all[valid_pos]
            lr_pred = lr_preds_all[valid_pos]
            lstm_p = lstm_probs_all[valid_pos]
            lstm_pred = lstm_preds_all[valid_pos]

            if sup_tl is not None:
                sup_grp = sup_tl.loc[grp_s.index]
                sup_p = sup_grp.loc[valid, "p_infil"].to_numpy(dtype=np.float64)
                sup_pred = (sup_p >= sup_thr).astype(np.int64)
                stage_ids = sup_grp.loc[valid, "pred_stage_id"].to_numpy(dtype=np.int64)
            else:
                sup_p = wm_p
                sup_pred = wm_pred
                stage_ids = grp_s.loc[valid, "pred_stage_id"].to_numpy(dtype=np.int64)

            rel_lr = compute_relative_detection_delay(
                yt, wm_pred, lr_pred, window_seconds=window_seconds
            )
            rel_lstm = compute_relative_detection_delay(
                yt, wm_pred, lstm_pred, window_seconds=window_seconds
            )

            explain_local_indices: set[int] = set()
            wm_alert_hits = np.flatnonzero(wm_pred == 1)
            atk_hits = np.flatnonzero(yt == 1)
            if len(wm_alert_hits) > 0:
                explain_local_indices.add(int(wm_alert_hits[0]))
                explain_local_indices.add(int(wm_alert_hits[int(np.argmax(wm_p[wm_alert_hits]))]))
            if len(atk_hits) > 0:
                explain_local_indices.add(int(atk_hits[0]))
                explain_local_indices.add(int(atk_hits[min(1, len(atk_hits) - 1)]))
            explain_local_indices.add(int(np.argmax(wm_p)))

            shap_by_step: dict[str, Any] = {}
            grp_all_pos = grp_s.index.to_numpy()
            pos_to_local = {int(p): j for j, p in enumerate(grp_all_pos)}
            for loc_v in sorted(explain_local_indices):
                orig_idx = int(valid_pos[loc_v])
                seg_loc = pos_to_local[orig_idx]
                if seg_loc - seq_len + 1 < 0:
                    continue
                hist_slice = x_te[grp_all_pos[seg_loc - seq_len + 1 : seg_loc + 1]]
                exp = explainer.explain_sample(hist_slice, top_k=5)
                shap_by_step[str(loc_v)] = exp
                shap_summary.append(
                    {
                        "horizon": horizon,
                        "segment_id": str(seg_id),
                        "step": loc_v,
                        "backend": exp["backend"],
                        "top_feature": exp["top_features"][0]["feature"],
                    }
                )

            frames: list[dict[str, Any]] = []
            lbl_arr = grp_s.loc[valid, "dominant_attack_label"].astype(str).tolist()
            ts_arr = grp_s.loc[valid, "window_start"].astype(str).tolist()

            for step_i in range(len(valid_pos)):
                pred_tactic = crosswalk.id_to_tactic.get(
                    int(stage_ids[step_i]), "Execution / Persistence"
                )
                gt_lbl = lbl_arr[step_i]
                cw_entry = crosswalk.map_label(
                    gt_lbl if gt_lbl.lower() != "benign" else pred_tactic
                )
                frames.append(
                    {
                        "step": step_i,
                        "timestamp": ts_arr[step_i],
                        "observed_flow_count": round(float(obs_flows[step_i]), 2),
                        "forecast_flow_count": round(float(pred_flows[step_i]), 2),
                        "ground_truth_attack": int(yt[step_i]),
                        "ground_truth_label": gt_lbl,
                        "world_model_p_div": round(float(wm_p[step_i]), 4),
                        "world_model_z_div": round(float(wm_z[step_i]), 4),
                        "world_model_alert": int(wm_pred[step_i]),
                        "supervised_head_p_infil": round(float(sup_p[step_i]), 4),
                        "supervised_head_alert": int(sup_pred[step_i]),
                        "lr_p_infil": round(float(lr_p[step_i]), 4),
                        "lr_alert": int(lr_pred[step_i]),
                        "plain_lstm_p_infil": round(float(lstm_p[step_i]), 4),
                        "plain_lstm_alert": int(lstm_pred[step_i]),
                        "predicted_attack_stage": pred_tactic,
                        "crosswalk_technique": f"{cw_entry.technique_id} ({cw_entry.technique_name})",
                        "crosswalk_approximate": cw_entry.approximate,
                        "crosswalk_rationale": cw_entry.rationale,
                    }
                )

            day_id = str(grp_s["day_id"].iloc[0])
            replays.append(
                {
                    "replay_id": f"{seg_id}_k{horizon}",
                    "day_id": day_id,
                    "segment_id": str(seg_id),
                    "horizon": int(horizon),
                    "lookahead_seconds": int(horizon * window_seconds),
                    "window_seconds": int(window_seconds),
                    "world_model_threshold": round(wm_thr, 4),
                    "supervised_head_threshold": round(sup_thr, 4),
                    "lr_threshold": round(lr.threshold, 4),
                    "plain_lstm_threshold": round(lstm_thr, 4),
                    "n_frames": len(frames),
                    "n_attack_frames": int(yt.sum()),
                    "relative_delay_vs_lr": {
                        k: v for k, v in rel_lr.items() if k != "episodes"
                    },
                    "relative_delay_vs_plain_lstm": {
                        k: v for k, v in rel_lstm.items() if k != "episodes"
                    },
                    "shap_explanations": shap_by_step,
                    "frames": frames,
                }
            )

    return {
        "seed": int(seed),
        "window_seconds": int(window_seconds),
        "seq_len": int(seq_len),
        "n_replays": len(replays),
        "shap_runs_summary": shap_summary,
        "replays": replays,
    }
