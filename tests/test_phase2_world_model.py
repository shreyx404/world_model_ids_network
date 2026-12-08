"""Phase 2 tests: LSTM encoder-decoder world model, rollout, pretraining, and fine-tuning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from world_model_ids_net.config import STATE_FEATURE_COLUMNS
from world_model_ids_net.features.windowing import SlidingSequences
from world_model_ids_net.models.crosswalk import load_attack_crosswalk
from world_model_ids_net.models.training import (
    evaluate_sequence_divergence,
    finetune_world_model,
    pretrain_world_model,
)
from world_model_ids_net.models.world_model import (
    LSTMWorldModel,
    WorldModelConfig,
    compute_causal_window_timeline,
)


def _make_synthetic_sequences(
    *,
    n_benign: int = 40,
    n_attack: int = 20,
    seq_len: int = 12,
    horizon: int = 5,
    dim: int = len(STATE_FEATURE_COLUMNS),
    seed: int = 42,
) -> SlidingSequences:
    rng = np.random.default_rng(seed)
    t_grid = np.linspace(0.0, 4.0 * np.pi, seq_len + horizon)

    x_list = []
    y_list = []
    y_curr = []
    y_fut_any = []
    y_fut_steps = []
    lbl_curr = []
    lbl_hor = []

    for i in range(n_benign + n_attack):
        is_atk = i >= n_benign
        phase = rng.uniform(0.0, 2.0 * np.pi)
        base = np.sin(t_grid[:, None] + phase + np.arange(dim)[None, :] * 0.1) * 0.4
        noise = rng.normal(0.0, 0.05, size=(seq_len + horizon, dim))
        traj = base + noise
        if is_atk:
            # Shift last history steps + future steps significantly on attack trajectories
            traj[seq_len - 2 :] += 2.5

        x_list.append(traj[:seq_len])
        y_list.append(traj[seq_len:])
        y_curr.append(1 if is_atk else 0)
        y_fut_any.append(1 if is_atk else 0)
        y_fut_steps.append(np.full((horizon,), 1 if is_atk else 0, dtype=np.int64))
        lbl = "Bot" if (is_atk and i % 2 == 0) else ("Infilteration" if is_atk else "Benign")
        lbl_curr.append(lbl)
        lbl_hor.append(lbl)

    meta = pd.DataFrame(
        {
            "day_id": ["day1"] * (n_benign + n_attack),
            "segment_id": ["seg0"] * (n_benign + n_attack),
            "subsegment_id": ["sub0"] * (n_benign + n_attack),
            "window_start": pd.date_range("2018-03-01 09:00:00", periods=n_benign + n_attack, freq="5s"),
            "window_idx": np.arange(n_benign + n_attack),
        }
    )
    return SlidingSequences(
        X_hist=np.stack(x_list).astype(np.float32),
        Y_future=np.stack(y_list).astype(np.float32),
        y_current=np.array(y_curr, dtype=np.int64),
        y_future_any=np.array(y_fut_any, dtype=np.int64),
        y_future_steps=np.stack(y_fut_steps).astype(np.int64),
        attack_label_current=np.array(lbl_curr, dtype=object),
        attack_label_horizon=np.array(lbl_hor, dtype=object),
        meta=meta,
    )


@pytest.mark.parametrize("horizon", [3, 5])
def test_teacher_forcing_vs_autoregressive_rollout(horizon: int) -> None:
    torch.manual_seed(42)
    cfg = WorldModelConfig(input_dim=len(STATE_FEATURE_COLUMNS), hidden_dim=32, horizon=horizon)
    model = LSTMWorldModel(cfg)
    model.eval()

    x = torch.randn(4, 12, len(STATE_FEATURE_COLUMNS))
    y1 = torch.randn(4, horizon, len(STATE_FEATURE_COLUMNS))
    y2 = y1 + 10.0

    with torch.no_grad():
        tf1 = model(x, y1, teacher_forcing=True)["forecast"]
        tf2 = model(x, y2, teacher_forcing=True)["forecast"]
        ar1 = model(x, y1, teacher_forcing=False)["forecast"]
        ar2 = model.rollout(x)["forecast"]

    assert tf1.shape == (4, horizon, len(STATE_FEATURE_COLUMNS))
    assert ar1.shape == (4, horizon, len(STATE_FEATURE_COLUMNS))
    # Teacher forcing must depend on y_future; autoregressive rollout must ignore y_future
    assert not torch.allclose(tf1, tf2)
    assert torch.allclose(ar1, ar2)


def test_pretrain_finetune_divergence_and_checkpoint(tmp_path: Path) -> None:
    crosswalk = load_attack_crosswalk()
    train_seq = _make_synthetic_sequences(n_benign=40, n_attack=20, horizon=5, seed=1)
    val_seq = _make_synthetic_sequences(n_benign=20, n_attack=10, horizon=5, seed=2)

    cfg = WorldModelConfig(
        input_dim=len(STATE_FEATURE_COLUMNS),
        hidden_dim=32,
        horizon=5,
        num_stages=len(crosswalk.tactics),
    )
    model = LSTMWorldModel(cfg)

    pre_rep = pretrain_world_model(model, train_seq, val_seq, epochs=12, batch_size=16, seed=42)
    assert pre_rep["final_val_mse"] < pre_rep["initial_val_mse"]

    ft_rep = finetune_world_model(
        model,
        train_seq,
        val_seq,
        crosswalk,
        epochs=12,
        batch_size=16,
        seed=42,
    )
    assert ft_rep["epochs"] == 12

    eval_rep = evaluate_sequence_divergence(model, val_seq)
    assert eval_rep["attack_z_div_mean"] > eval_rep["benign_z_div_mean"]
    assert eval_rep["macro_f1"] > 0.75

    ckpt = model.save_checkpoint(tmp_path / "wm.pt")
    reloaded = LSTMWorldModel.load_checkpoint(ckpt)
    with torch.no_grad():
        x_sample = torch.from_numpy(val_seq.X_hist[:4])
        assert torch.allclose(
            model.rollout(x_sample)["forecast"],
            reloaded.rollout(x_sample)["forecast"],
        )


def test_causal_window_timeline_scoring() -> None:
    cfg = WorldModelConfig(input_dim=len(STATE_FEATURE_COLUMNS), hidden_dim=24, horizon=3)
    model = LSTMWorldModel(cfg)
    n = 25
    win_df = pd.DataFrame(
        {
            "day_id": ["d1"] * n,
            "segment_id": ["seg1"] * n,
            "subsegment_id": ["sub0"] * n,
            "window_start": pd.date_range("2018-03-01 10:00:00", periods=n, freq="5s"),
            "window_idx": np.arange(n),
            "is_attack": [0] * 18 + [1] * 7,
        }
    )
    rng = np.random.default_rng(7)
    feats = rng.normal(0.0, 0.2, size=(n, len(STATE_FEATURE_COLUMNS))).astype(np.float32)
    feats[18:] += 3.0

    scored = compute_causal_window_timeline(model, win_df, feats, seq_len=8)
    assert len(scored) == n
    assert scored["valid_score"].sum() == n - 8 + 1
    assert scored["p_infil"].between(0.0, 1.0).all()
