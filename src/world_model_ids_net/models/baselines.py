"""Baseline models for Phase 3 comparison: Logistic Regression and Plain LSTM Classifier."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from world_model_ids_net.config import DEFAULT_SEED, STATE_FEATURE_COLUMNS
from world_model_ids_net.features.windowing import SlidingSequences
from world_model_ids_net.models.training import _calibrate_decision_threshold, set_all_seeds


class PersistenceForecaster:
    """Naive persistence forecaster: predicts next K windows = last observed window."""

    def __init__(self, horizon: int = 5) -> None:
        self.horizon = int(horizon)

    def forecast(self, x_hist: np.ndarray) -> np.ndarray:
        last = x_hist[:, -1:, :]
        return np.repeat(last, self.horizon, axis=1).astype(np.float32)

    def mse(self, x_hist: np.ndarray, y_future: np.ndarray) -> float:
        preds = self.forecast(x_hist)
        return float(np.mean((preds - y_future) ** 2))


def score_persistence_timeline(
    windows_df: pd.DataFrame,
    scaled_features: np.ndarray,
    *,
    feature_err_scale: np.ndarray,
    benign_div_mean: float,
    benign_div_std: float,
    div_threshold_z: float,
    seq_len: int = 12,
) -> dict[str, np.ndarray]:
    """Score contiguous windows causally using persistence (S_{t-1} as forecast for S_t)."""
    n_total = len(windows_df)
    z_div = np.zeros(n_total, dtype=np.float64)
    p_div = np.zeros(n_total, dtype=np.float64)
    scale = np.maximum(np.asarray(feature_err_scale, dtype=np.float64), 1e-3)
    std_s = max(float(benign_div_std), 1e-3)

    work = windows_df.reset_index(drop=True)
    for _, grp in work.groupby(["day_id", "segment_id", "subsegment_id"], sort=False):
        grp_sorted = grp.sort_values("window_idx", kind="mergesort")
        pos = grp_sorted.index.to_numpy()
        if len(pos) < seq_len:
            continue
        for t in range(seq_len - 1, len(pos)):
            cur = scaled_features[int(pos[t])]
            prev = scaled_features[int(pos[t - 1])]
            raw_d = float(np.mean(np.abs(prev - cur) / scale))
            z_d = (raw_d - float(benign_div_mean)) / std_s
            z_div[int(pos[t])] = z_d
            p_div[int(pos[t])] = float(1.0 / (1.0 + np.exp(-(z_d - float(div_threshold_z)))))

    return {"z_divergence": z_div, "p_infil": p_div}


class LogisticRegressionBaseline:
    """Baseline 1: single-window Logistic Regression on flow-state features."""

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self.seed = seed
        self.model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        self.threshold: float = 0.5

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "LogisticRegressionBaseline":
        self.model.fit(x_train, y_train.astype(np.int64))
        if x_val is not None and y_val is not None and len(np.unique(y_val)) >= 2:
            val_probs = self.predict_proba(x_val)
            self.threshold = _calibrate_decision_threshold(val_probs, y_val.astype(np.int64))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)[:, 1].astype(np.float64)

    def predict(self, x: np.ndarray, threshold: float | None = None) -> np.ndarray:
        thr = self.threshold if threshold is None else threshold
        return (self.predict_proba(x) >= thr).astype(np.int64)


class PlainLSTMClassifier(nn.Module):
    """Baseline 2: plain LSTM classifier with direct classification (no rollout)."""

    def __init__(
        self,
        input_dim: int = len(STATE_FEATURE_COLUMNS),
        hidden_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.register_buffer("decision_threshold", torch.tensor(0.5))

    def forward(self, x_hist: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x_hist)
        return self.head(h_n[-1]).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x_hist: np.ndarray, device: str = "cpu") -> np.ndarray:
        self.eval()
        self.to(device)
        logits = self.forward(torch.from_numpy(x_hist.astype(np.float32)).to(device))
        return torch.sigmoid(logits).cpu().numpy().astype(np.float64)

    def predict(self, x_hist: np.ndarray, threshold: float | None = None, device: str = "cpu") -> np.ndarray:
        thr = float(self.decision_threshold.item()) if threshold is None else threshold
        return (self.predict_proba(x_hist, device=device) >= thr).astype(np.int64)


def train_plain_lstm_classifier(
    train_seq: SlidingSequences,
    val_seq: SlidingSequences,
    *,
    hidden_dim: int = 32,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
) -> tuple[PlainLSTMClassifier, dict[str, Any]]:
    """Train PlainLSTMClassifier directly on (X_hist, y_current) without rollout."""
    set_all_seeds(seed)
    model = PlainLSTMClassifier(
        input_dim=int(train_seq.X_hist.shape[-1]),
        hidden_dim=hidden_dim,
    ).to(device)

    x_tr = torch.from_numpy(train_seq.X_hist.copy())
    y_tr = torch.from_numpy(train_seq.y_current.astype(np.float32))
    x_va = torch.from_numpy(val_seq.X_hist.copy()).to(device)
    y_va = val_seq.y_current.astype(np.int64)

    n_pos = max(int((train_seq.y_current == 1).sum()), 1)
    n_neg = max(int((train_seq.y_current == 0).sum()), 1)
    pos_weight = torch.tensor([np.sqrt(n_neg / n_pos)], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)

    best_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(x_va)).cpu().numpy()
            va_auc = float(roc_auc_score(y_va, va_probs)) if len(np.unique(y_va)) >= 2 else 0.5
        if (ep >= 4 or epochs < 5) and va_auc > best_auc:
            best_auc = va_auc
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)

    va_probs_final = model.predict_proba(val_seq.X_hist, device=device)
    thr = _calibrate_decision_threshold(va_probs_final, y_va)
    model.decision_threshold.fill_(thr)

    return model, {
        "best_val_roc_auc": round(best_auc, 4),
        "calibrated_threshold": thr,
    }


def score_plain_lstm_timeline(
    model: PlainLSTMClassifier,
    windows_df: pd.DataFrame,
    scaled_features: np.ndarray,
    *,
    seq_len: int = 12,
    device: str = "cpu",
) -> np.ndarray:
    """Return causal probability array aligned to windows_df (0.0 before seq_len)."""
    n_total = len(windows_df)
    probs = np.zeros(n_total, dtype=np.float64)
    work = windows_df.reset_index(drop=True)

    for _, grp in work.groupby(["day_id", "segment_id", "subsegment_id"], sort=False):
        grp_sorted = grp.sort_values("window_idx", kind="mergesort")
        pos = grp_sorted.index.to_numpy()
        if len(pos) < seq_len:
            continue
        hist_windows = np.stack(
            [scaled_features[pos[t - seq_len + 1 : t + 1]] for t in range(seq_len - 1, len(pos))],
            axis=0,
        ).astype(np.float32)
        p_sub = model.predict_proba(hist_windows, device=device)
        for m_idx, t in enumerate(range(seq_len - 1, len(pos))):
            probs[int(pos[t])] = float(p_sub[m_idx])
    return probs
