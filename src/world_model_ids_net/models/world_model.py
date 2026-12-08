"""PyTorch LSTM encoder-decoder sequence-forecasting model inspired by world models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from world_model_ids_net.config import STATE_FEATURE_COLUMNS


@dataclass
class WorldModelConfig:
    """Architecture and rollout configuration for LSTMWorldModel."""

    input_dim: int = len(STATE_FEATURE_COLUMNS)
    hidden_dim: int = 32
    num_layers: int = 1
    horizon: int = 5
    num_stages: int = 7
    dropout: float = 0.25
    div_weight: float = 0.5  # blend weight between normalized divergence and infiltration head

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LSTMWorldModel(nn.Module):
    """LSTM encoder-decoder forecasting K future network states.

    - During training: teacher forcing feeds ground-truth S_{t+j-1} to the decoder.
    - At inference: autoregressive rollout feeds the model's own prediction S_hat_{t+j-1}.
    - Anomaly score: normalised divergence between forecasted and observed states,
      optionally blended with the fine-tuned binary infiltration head.
    - Secondary head: approximate MITRE ATT&CK stage classifier.
    """

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.encoder = nn.LSTM(
            input_size=cfg.input_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.decoder_cell = nn.LSTMCell(cfg.input_dim, cfg.hidden_dim)
        self.state_delta_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.input_dim),
        )

        # Rollout summary dimension: [h_enc_last, h_dec_last, mean_rollout_shift, rollout_std]
        summary_dim = (2 * cfg.hidden_dim) + (2 * cfg.input_dim)
        self.infil_head = nn.Sequential(
            nn.Linear(summary_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )
        # Secondary head only (auxiliary ATT&CK stage categorization)
        self.stage_head = nn.Sequential(
            nn.Linear(summary_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.num_stages),
        )

        # Normalisation statistics calibrated on benign validation sequences
        self.register_buffer("feature_err_scale", torch.ones(cfg.input_dim))
        self.register_buffer("benign_div_mean", torch.tensor(1.0))
        self.register_buffer("benign_div_std", torch.tensor(0.5))
        self.register_buffer("div_threshold_z", torch.tensor(2.0))
        self.register_buffer("decision_threshold", torch.tensor(0.5))

    def forward(
        self,
        x_hist: torch.Tensor,
        y_future: torch.Tensor | None = None,
        *,
        teacher_forcing: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Encode history window and roll forward K steps.

        Parameters
        ----------
        x_hist:
            Tensor of shape (B, W, D).
        y_future:
            Optional ground-truth future tensor of shape (B, K, D). Used only
            when ``teacher_forcing=True``.
        teacher_forcing:
            If True (and ``y_future`` is provided), feeds ground-truth previous
            future states into the decoder. Otherwise runs autoregressive rollout.
        """
        _, (h_n, c_n) = self.encoder(x_hist)
        h_enc_last = h_n[-1]
        h_dec = h_enc_last
        c_dec = c_n[-1]

        last_obs = x_hist[:, -1, :]
        prev_input = last_obs
        preds: list[torch.Tensor] = []

        for step in range(self.cfg.horizon):
            if step > 0:
                if teacher_forcing and y_future is not None:
                    prev_input = y_future[:, step - 1, :]
                else:
                    prev_input = preds[-1]

            h_dec, c_dec = self.decoder_cell(prev_input, (h_dec, c_dec))
            delta = self.state_delta_head(h_dec)
            next_state = prev_input + delta
            preds.append(next_state)

        forecast = torch.stack(preds, dim=1)  # (B, K, D)

        # Causal summary built strictly from history + predicted rollout (no future targets)
        mean_shift = forecast.mean(dim=1) - last_obs
        rollout_std = forecast.std(dim=1, unbiased=False)
        summary = torch.cat([h_enc_last, h_dec, mean_shift, rollout_std], dim=-1)

        infil_logit = self.infil_head(summary).squeeze(-1)
        stage_logits = self.stage_head(summary)

        return {
            "forecast": forecast,
            "infil_logit": infil_logit,
            "stage_logits": stage_logits,
        }

    @torch.no_grad()
    def rollout(self, x_hist: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run inference-mode autoregressive rollout (strictly ignores any future targets)."""
        self.eval()
        return self.forward(x_hist, y_future=None, teacher_forcing=False)

    def compute_normalized_divergence(
        self,
        forecast: torch.Tensor,
        observed: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute normalised divergence between forecasted and observed states.

        Returns per-feature normalised error, raw mean normalised divergence,
        and z-normalised divergence relative to the benign baseline.
        """
        scale = torch.clamp(self.feature_err_scale, min=1e-3)
        per_feat_err = torch.abs(forecast - observed) / scale
        raw_div = per_feat_err.mean(dim=(-2, -1)) if per_feat_err.ndim == 3 else per_feat_err.mean(dim=-1)
        z_div = (raw_div - self.benign_div_mean) / torch.clamp(self.benign_div_std, min=1e-3)
        p_div = torch.sigmoid(z_div - self.div_threshold_z)
        return {
            "per_feature_error": per_feat_err,
            "raw_divergence": raw_div,
            "z_divergence": z_div,
            "p_div": p_div,
        }

    @torch.no_grad()
    def calibrate_divergence(
        self,
        x_hist_benign: torch.Tensor,
        y_future_benign: torch.Tensor,
        *,
        quantile: float = 0.95,
    ) -> dict[str, float]:
        """Calibrate per-feature and scalar divergence stats on benign sequences."""
        self.eval()
        out = self.rollout(x_hist_benign)
        abs_err = torch.abs(out["forecast"] - y_future_benign)  # (N, K, D)
        per_feat_scale = abs_err.mean(dim=(0, 1)).clamp(min=1e-2)
        self.feature_err_scale.copy_(per_feat_scale)

        norm_err = abs_err / per_feat_scale
        raw_div = norm_err.mean(dim=(1, 2))
        div_mean = raw_div.mean()
        div_std = raw_div.std(unbiased=False).clamp(min=1e-2)
        z_vals = (raw_div - div_mean) / div_std
        thr_z = torch.quantile(z_vals, quantile).clamp(min=1.0, max=4.0)

        self.benign_div_mean.copy_(div_mean)
        self.benign_div_std.copy_(div_std)
        self.div_threshold_z.copy_(thr_z)

        return {
            "benign_div_mean": float(div_mean.item()),
            "benign_div_std": float(div_std.item()),
            "div_threshold_z": float(thr_z.item()),
        }

    def predict_infiltration_proba(self, x_hist: torch.Tensor) -> torch.Tensor:
        """Causal infiltration probability using only x_hist (for SHAP / online use)."""
        out = self.forward(x_hist, y_future=None, teacher_forcing=False)
        return torch.sigmoid(out["infil_logit"])

    def save_checkpoint(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.cfg.to_dict(),
                "state_dict": self.state_dict(),
            },
            dest,
        )
        return dest

    @classmethod
    def load_checkpoint(cls, path: str | Path, map_location: str = "cpu") -> "LSTMWorldModel":
        payload = torch.load(Path(path), map_location=map_location, weights_only=True)
        cfg = WorldModelConfig(**payload["config"])
        model = cls(cfg)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model


@torch.no_grad()
def compute_causal_window_timeline(
    model: LSTMWorldModel,
    windows_df: pd.DataFrame,
    scaled_features: np.ndarray,
    *,
    seq_len: int = 12,
    benign_only_score: bool = False,
    device: str = "cpu",
) -> pd.DataFrame:
    """Score every contiguous window causally using prior forecasts and rollout head.

    At step t (once at least seq_len windows exist), the model:
    1) Rolls out K future forecasts S_hat_{t+1..t+K} from S_{t-seq_len+1..t}.
    2) Evaluates the causal infiltration head p_head(t) and secondary stage head.
    3) Computes causal divergence z_div(t) by comparing observed S_t against
       the forecasts for step t that were made at t-1..t-K (strictly causal).
    """
    model.eval()
    model.to(device)
    horizon = model.cfg.horizon
    work = windows_df.reset_index(drop=True).copy()

    n_total = len(work)
    p_head_arr = np.zeros(n_total, dtype=np.float64)
    z_div_arr = np.zeros(n_total, dtype=np.float64)
    p_div_arr = np.zeros(n_total, dtype=np.float64)
    p_combined_arr = np.zeros(n_total, dtype=np.float64)
    stage_id_arr = np.zeros(n_total, dtype=np.int64)
    valid_mask = np.zeros(n_total, dtype=bool)

    scale = model.feature_err_scale.detach().cpu().numpy()
    scale = np.maximum(scale, 1e-3)
    div_mean = float(model.benign_div_mean.item())
    div_std = max(float(model.benign_div_std.item()), 1e-3)
    thr_z = float(model.div_threshold_z.item())
    w_div = float(model.cfg.div_weight)

    for _, grp in work.groupby(["day_id", "segment_id", "subsegment_id"], sort=False):
        grp_sorted = grp.sort_values("window_idx", kind="mergesort")
        pos = grp_sorted.index.to_numpy()
        n = len(pos)
        if n < seq_len:
            continue

        # Store forecasts targeted at local index j: list of predicted vectors (D,)
        forecast_buffer: dict[int, list[np.ndarray]] = {}

        # Batch all rollout windows in this contiguous subsegment for fast CPU execution
        hist_windows = np.stack(
            [scaled_features[pos[t - seq_len + 1 : t + 1]] for t in range(seq_len - 1, n)],
            axis=0,
        ).astype(np.float32)
        out = model.rollout(torch.from_numpy(hist_windows).to(device))
        forecasts = out["forecast"].detach().cpu().numpy()  # (M, K, D)
        p_heads = torch.sigmoid(out["infil_logit"]).detach().cpu().numpy()
        stage_ids = torch.argmax(out["stage_logits"], dim=-1).detach().cpu().numpy()

        for m_idx, t in enumerate(range(seq_len - 1, n)):
            row_idx = int(pos[t])
            valid_mask[row_idx] = True
            p_h = float(p_heads[m_idx])
            p_head_arr[row_idx] = p_h
            stage_id_arr[row_idx] = int(stage_ids[m_idx])

            # Register this rollout's predictions for future steps t+1..t+K
            for step_k in range(horizon):
                target_t = t + 1 + step_k
                if target_t < n:
                    forecast_buffer.setdefault(target_t, []).append(forecasts[m_idx, step_k])

            # Evaluate strictly causal divergence for observed S_t from prior forecasts
            prior_preds = forecast_buffer.get(t)
            if prior_preds:
                obs_t = scaled_features[row_idx]
                errs = [np.mean(np.abs(pred - obs_t) / scale) for pred in prior_preds]
                raw_d = float(np.mean(errs))
                z_d = (raw_d - div_mean) / div_std
            else:
                z_d = 0.0

            p_d = float(1.0 / (1.0 + np.exp(-(z_d - thr_z))))
            z_div_arr[row_idx] = z_d
            p_div_arr[row_idx] = p_d
            p_combined_arr[row_idx] = p_d if benign_only_score else (1.0 - w_div) * p_h + w_div * p_d

    work["valid_score"] = valid_mask
    work["p_infil_head"] = p_head_arr
    work["z_divergence"] = z_div_arr
    work["p_divergence"] = p_div_arr
    work["p_infil"] = p_combined_arr
    work["pred_stage_id"] = stage_id_arr
    return work
