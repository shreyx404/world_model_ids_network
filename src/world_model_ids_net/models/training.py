"""Two-stage training pipeline: benign-only world model + optional supervised head."""

from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from world_model_ids_net.config import DEFAULT_SEED
from world_model_ids_net.features.windowing import SlidingSequences
from world_model_ids_net.models.crosswalk import AttackCrosswalk
from world_model_ids_net.models.world_model import LSTMWorldModel, WorldModelConfig


def set_all_seeds(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _filter_benign_sequences(seq: SlidingSequences) -> tuple[torch.Tensor, torch.Tensor]:
    mask = (seq.y_current == 0) & (seq.y_future_any == 0)
    if not np.any(mask):
        mask = seq.y_current == 0
    if not np.any(mask):
        mask = np.ones(len(seq.X_hist), dtype=bool)
    return (
        torch.from_numpy(seq.X_hist[mask].copy()),
        torch.from_numpy(seq.Y_future[mask].copy()),
    )


def pretrain_world_model(
    model: LSTMWorldModel,
    train_seq: SlidingSequences,
    val_seq: SlidingSequences,
    *,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-4,
    patience: int = 6,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
) -> dict[str, Any]:
    """Stage 1: self-supervised pretraining on benign-only traffic (L_forecast).

    Uses smaller LR and early stopping on autoregressive benign validation MSE.
    """
    set_all_seeds(seed)
    model.to(device)

    x_tr, y_tr = _filter_benign_sequences(train_seq)
    x_va, y_va = _filter_benign_sequences(val_seq)

    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    forecast_params = (
        list(model.encoder.parameters())
        + list(model.decoder_cell.parameters())
        + list(model.state_delta_head.parameters())
    )
    optimizer = torch.optim.AdamW(forecast_params, lr=lr, weight_decay=1e-2)
    criterion = nn.SmoothL1Loss(beta=1.0)

    train_losses: list[float] = []
    val_huber_losses: list[float] = []
    val_mse_autoregressive: list[float] = []

    best_val_mse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            out = model(xb, yb, teacher_forcing=True)
            loss = criterion(out["forecast"], yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(forecast_params, max_norm=1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1

        train_losses.append(round(ep_loss / max(n_batches, 1), 5))

        model.eval()
        with torch.no_grad():
            va_out = model.rollout(x_va.to(device))
            va_huber = float(criterion(va_out["forecast"], y_va.to(device)).item())
            va_mse = float(torch.mean((va_out["forecast"] - y_va.to(device)) ** 2).item())
        val_huber_losses.append(round(va_huber, 5))
        val_mse_autoregressive.append(round(va_mse, 5))

        if va_mse < best_val_mse - 1e-5:
            best_val_mse = va_mse
            best_epoch = ep + 1
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    cal_stats = model.calibrate_divergence(x_va.to(device), y_va.to(device))

    # Benign-only threshold: p_div >= 0.50 corresponds directly to z_divergence >= div_threshold_z (95th pct of benign val)
    div_thr = 0.5
    model.decision_threshold.fill_(div_thr)

    return {
        "lr": lr,
        "patience": patience,
        "epochs_ran": len(val_mse_autoregressive),
        "best_epoch": best_epoch,
        "n_benign_train_sequences": int(len(x_tr)),
        "n_benign_val_sequences": int(len(x_va)),
        "train_huber_curve": train_losses,
        "val_huber_curve": val_huber_losses,
        "val_mse_autoregressive_curve": val_mse_autoregressive,
        "initial_val_mse": val_mse_autoregressive[0] if val_mse_autoregressive else 0.0,
        "final_val_mse": round(best_val_mse, 5) if val_mse_autoregressive else 0.0,
        "calibrated_div_prob_threshold": div_thr,
        "calibration": cal_stats,
    }


def _calibrate_decision_threshold(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    max_fpr: float = 0.15,
) -> float:
    """Pick validation threshold maximizing Macro-F1 while respecting FPR preference."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    best_thr = 0.5
    best_score = -1.0
    for thr in np.linspace(0.20, 0.90, 29):
        preds = (probs >= thr).astype(np.int64)
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        tn = int(np.sum((preds == 0) & (y_true == 0)))
        fpr = fp / max(fp + tn, 1)
        f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
        score = f1 - (0.5 * max(0.0, fpr - max_fpr))
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return round(best_thr, 4)


def finetune_world_model(
    model: LSTMWorldModel,
    train_seq: SlidingSequences,
    val_seq: SlidingSequences,
    crosswalk: AttackCrosswalk,
    *,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 5e-4,
    lambda_forecast: float = 0.5,
    lambda_infil: float = 1.0,
    lambda_stage: float = 0.2,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
) -> dict[str, Any]:
    """Stage 2: fine-tune 'World Model + supervised head' (L_forecast + L_infil + secondary L_stage)."""
    set_all_seeds(seed)
    model.to(device)

    x_tr = torch.from_numpy(train_seq.X_hist.copy())
    y_fut_tr = torch.from_numpy(train_seq.Y_future.copy())
    y_infil_tr = torch.from_numpy(train_seq.y_current.astype(np.float32))
    y_stage_tr = torch.from_numpy(crosswalk.encode_tactics(train_seq.attack_label_current))

    x_va = torch.from_numpy(val_seq.X_hist.copy())
    y_fut_va = torch.from_numpy(val_seq.Y_future.copy())
    y_infil_va = val_seq.y_current.astype(np.int64)

    n_pos = max(int((train_seq.y_current == 1).sum()), 1)
    n_neg = max(int((train_seq.y_current == 0).sum()), 1)
    pos_weight = torch.tensor([np.sqrt(n_neg / n_pos)], dtype=torch.float32, device=device)

    forecast_criterion = nn.SmoothL1Loss(beta=1.0)
    infil_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    stage_criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(x_tr, y_fut_tr, y_infil_tr, y_stage_tr),
        batch_size=batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)

    history: list[dict[str, float]] = []
    best_val_ap = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(epochs):
        model.train()
        tot_loss = 0.0
        n_b = 0
        for xb, yfb, yib, ysb in loader:
            xb = xb.to(device)
            yfb = yfb.to(device)
            yib = yib.to(device)
            ysb = ysb.to(device)

            optimizer.zero_grad()
            out = model(xb, yfb, teacher_forcing=True)

            benign_mask = yib < 0.5
            if torch.any(benign_mask):
                l_forecast = forecast_criterion(out["forecast"][benign_mask], yfb[benign_mask])
            else:
                l_forecast = torch.tensor(0.0, device=device)

            l_infil = infil_criterion(out["infil_logit"], yib)

            atk_mask = yib > 0.5
            if torch.any(atk_mask):
                l_stage = stage_criterion(out["stage_logits"][atk_mask], ysb[atk_mask])
            else:
                l_stage = torch.tensor(0.0, device=device)

            loss = (
                lambda_forecast * l_forecast
                + lambda_infil * l_infil
                + lambda_stage * l_stage
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tot_loss += float(loss.item())
            n_b += 1

        model.eval()
        with torch.no_grad():
            va_out = model.rollout(x_va.to(device))
            va_probs = torch.sigmoid(va_out["infil_logit"]).cpu().numpy()
            va_preds = (va_probs >= 0.5).astype(np.int64)
            va_f1 = float(f1_score(y_infil_va, va_preds, average="macro", zero_division=0))
            if len(np.unique(y_infil_va)) >= 2:
                va_auc = float(roc_auc_score(y_infil_va, va_probs))
                va_ap = float(average_precision_score(y_infil_va, va_probs))
            else:
                va_auc = va_f1
                va_ap = va_f1

        if (ep >= 4 or epochs < 5) and va_ap > best_val_ap:
            best_val_ap = va_ap
            best_state = copy.deepcopy(model.state_dict())

        history.append(
            {
                "epoch": ep + 1,
                "train_loss": round(tot_loss / max(n_b, 1), 5),
                "val_head_macro_f1": round(va_f1, 4),
                "val_head_roc_auc": round(va_auc, 4),
                "val_head_pr_auc": round(va_ap, 4),
            }
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    x_va_benign, y_va_benign = _filter_benign_sequences(val_seq)
    cal_stats = model.calibrate_divergence(x_va_benign.to(device), y_va_benign.to(device))

    model.eval()
    with torch.no_grad():
        va_out = model.rollout(x_va.to(device))
        va_div = model.compute_normalized_divergence(va_out["forecast"], y_fut_va.to(device))
        va_p_head = torch.sigmoid(va_out["infil_logit"]).cpu().numpy()
        va_p_div = va_div["p_div"].cpu().numpy()
        va_p_comb = (1.0 - model.cfg.div_weight) * va_p_head + model.cfg.div_weight * va_p_div

    thr = _calibrate_decision_threshold(va_p_comb, y_infil_va)
    model.decision_threshold.fill_(thr)

    return {
        "epochs": epochs,
        "lr": lr,
        "lambda_forecast": lambda_forecast,
        "lambda_infil": lambda_infil,
        "lambda_stage_secondary": lambda_stage,
        "pos_weight": round(float(pos_weight.item()), 4),
        "best_val_pr_auc": round(best_val_ap, 4),
        "calibrated_threshold": thr,
        "history": history,
        "calibration": cal_stats,
    }


def evaluate_sequence_divergence(
    model: LSTMWorldModel,
    seq: SlidingSequences,
    *,
    benign_only_mode: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate rollout MSE, normalised divergence separation, and classification metrics."""
    model.eval()
    model.to(device)
    with torch.no_grad():
        x_t = torch.from_numpy(seq.X_hist).to(device)
        y_t = torch.from_numpy(seq.Y_future).to(device)
        out = model.rollout(x_t)
        div = model.compute_normalized_divergence(out["forecast"], y_t)

        mse_all = float(torch.mean((out["forecast"] - y_t) ** 2).item())
        z_div = div["z_divergence"].cpu().numpy()
        raw_div = div["raw_divergence"].cpu().numpy()
        p_head = torch.sigmoid(out["infil_logit"]).cpu().numpy()
        p_div = div["p_div"].cpu().numpy()
        scores = p_div if benign_only_mode else (1.0 - model.cfg.div_weight) * p_head + model.cfg.div_weight * p_div

    y_true = seq.y_current.astype(np.int64)
    benign_mask = y_true == 0
    attack_mask = y_true == 1

    thr = float(model.decision_threshold.item())
    preds = (scores >= thr).astype(np.int64)
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))

    roc_val = round(float(roc_auc_score(y_true, scores)), 4) if len(np.unique(y_true)) >= 2 else 0.5
    pr_val = round(float(average_precision_score(y_true, scores)), 4) if len(np.unique(y_true)) >= 2 else 0.0

    return {
        "n_sequences": int(len(y_true)),
        "threshold": round(thr, 4),
        "rollout_mse": round(mse_all, 4),
        "benign_raw_div_mean": round(float(np.mean(raw_div[benign_mask])) if np.any(benign_mask) else 0.0, 4),
        "attack_raw_div_mean": round(float(np.mean(raw_div[attack_mask])) if np.any(attack_mask) else 0.0, 4),
        "benign_z_div_mean": round(float(np.mean(z_div[benign_mask])) if np.any(benign_mask) else 0.0, 4),
        "attack_z_div_mean": round(float(np.mean(z_div[attack_mask])) if np.any(attack_mask) else 0.0, 4),
        "roc_auc": roc_val,
        "pr_auc": pr_val,
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "fpr": round(float(fp / max(fp + tn, 1)), 4),
    }


def train_world_model_pipeline(
    train_seq: SlidingSequences,
    val_seq: SlidingSequences,
    test_seq: SlidingSequences,
    crosswalk: AttackCrosswalk,
    *,
    horizon: int = 5,
    hidden_dim: int = 32,
    pretrain_epochs: int = 30,
    finetune_epochs: int = 20,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
) -> tuple[LSTMWorldModel, LSTMWorldModel, dict[str, Any]]:
    """Train both: (1) benign-only World Model, and (2) World Model + supervised head."""
    cfg = WorldModelConfig(
        input_dim=int(train_seq.X_hist.shape[-1]),
        hidden_dim=hidden_dim,
        num_layers=1,
        horizon=horizon,
        num_stages=len(crosswalk.tactics),
    )
    benign_model = LSTMWorldModel(cfg)
    pre_report = pretrain_world_model(
        benign_model,
        train_seq,
        val_seq,
        epochs=pretrain_epochs,
        seed=seed,
        device=device,
    )
    benign_val_eval = evaluate_sequence_divergence(
        benign_model, val_seq, benign_only_mode=True, device=device
    )
    benign_test_eval = evaluate_sequence_divergence(
        benign_model, test_seq, benign_only_mode=True, device=device
    )

    sup_model = copy.deepcopy(benign_model)
    ft_report = finetune_world_model(
        sup_model,
        train_seq,
        val_seq,
        crosswalk,
        epochs=finetune_epochs,
        seed=seed,
        device=device,
    )
    sup_val_eval = evaluate_sequence_divergence(
        sup_model, val_seq, benign_only_mode=False, device=device
    )
    sup_test_eval = evaluate_sequence_divergence(
        sup_model, test_seq, benign_only_mode=False, device=device
    )

    return benign_model, sup_model, {
        "horizon": horizon,
        "lookahead_seconds_at_5s": horizon * 5,
        "config": cfg.to_dict(),
        "pretrain": pre_report,
        "benign_world_model_val": benign_val_eval,
        "benign_world_model_test": benign_test_eval,
        "finetune": ft_report,
        "supervised_world_model_val": sup_val_eval,
        "supervised_world_model_test": sup_test_eval,
    }
