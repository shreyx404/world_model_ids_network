"""Phase 3 tests: metrics, episode extraction, lead-time definition, baselines, and CTU-13 loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from world_model_ids_net.data.ctu13_loader import load_ctu13_binetflow
from world_model_ids_net.evaluation.experiments import (
    _filter_exclude_attack_class,
    run_ctu13_cross_dataset_test,
)
from world_model_ids_net.evaluation.metrics import (
    block_bootstrap_ci,
    compute_classification_metrics,
    compute_relative_detection_delay,
    extract_attack_episodes,
    resample_prevalence_indices,
)
from world_model_ids_net.features.windowing import TrainOnlyStandardScaler, build_time_windows
from world_model_ids_net.models.baselines import (
    LogisticRegressionBaseline,
    PersistenceForecaster,
    train_plain_lstm_classifier,
)
from world_model_ids_net.models.world_model import LSTMWorldModel, WorldModelConfig
from tests.test_phase2_world_model import _make_synthetic_sequences


def test_classification_metrics_and_episode_extraction() -> None:
    y_true = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 0, 0, 1, 0])
    y_score = np.array([0.1, 0.7, 0.8, 0.9, 0.4, 0.2, 0.3, 0.45, 0.85, 0.1])
    m = compute_classification_metrics(y_true, y_pred, y_score, window_seconds=5)
    # TP=3 (idx 2,3,8), FP=1 (idx 1), TN=4 (idx 0,5,6,9), FN=2 (idx 4,7)
    assert m.tp == 3
    assert m.fp == 1
    assert m.tn == 4
    assert m.fn == 2
    assert m.fpr == pytest.approx(1 / 5, abs=1e-4)
    assert m.false_alerts_per_hour == pytest.approx((1 / 5) * 720.0, abs=1e-2)
    assert m.windows_by_class["benign"] == 5
    assert m.windows_by_class["attack"] == 5
    assert 0.0 <= m.roc_auc <= 1.0 and 0.0 <= m.pr_auc <= 1.0
    assert 0.0 <= m.fpr_at_80_recall <= 1.0
    assert m.precision == pytest.approx(3 / 4, abs=1e-4)
    assert m.recall == pytest.approx(3 / 5, abs=1e-4)

    groups = ["g0"] * 5 + ["g1"] * 5
    eps = extract_attack_episodes(np.array([0, 1, 1, 1, 1, 1, 1, 0, 0, 0]), group_ids=groups)
    assert eps == [(1, 5), (5, 7)]

    ci = block_bootstrap_ci(y_true, y_pred, y_score, segment_ids=groups, block_size=2, n_resamples=50, seed=42)
    assert len(ci["macro_f1_ci"]) == 2 and ci["macro_f1_ci"][0] <= ci["macro_f1_ci"][1]
    assert len(ci["pr_auc_ci"]) == 2 and ci["pr_auc_ci"][0] <= ci["pr_auc_ci"][1]

    # Resample to ~5% attack prevalence
    y_big = np.array([0] * 100 + [1] * 100)
    idx_5 = resample_prevalence_indices(y_big, target_prevalence=0.05, seed=42)
    assert y_big[idx_5].mean() == pytest.approx(0.05, abs=0.01)


def test_relative_detection_delay_exact_definition() -> None:
    # Episode 1 [2, 7): WM delay=0, BL delay=3 -> relative=+3 windows (+15s)
    # Episode 2 [9, 14): WM delay=2, BL delay=1 -> relative=-1 window (-5s, WM slower)
    # Episode 3 [16, 21): WM delay=1, BL delay=3 -> relative=+2 windows (+10s)
    # Sorted relative delays: [-1, 2, 3] -> median = 2.0 windows (10.0s)
    y_true = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0])
    wm_pred = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0])
    bl_pred = np.array([0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0])

    rd = compute_relative_detection_delay(y_true, wm_pred, bl_pred, window_seconds=5)
    assert rd["total_episodes"] == 3
    assert rd["both_detected_episodes"] == 3
    assert rd["n_negative_episodes"] == 1
    assert rd["median_relative_delay_windows"] == pytest.approx(2.0)
    assert rd["median_relative_delay_seconds"] == pytest.approx(10.0)
    assert rd["episodes"][1]["relative_delay_windows"] == -1


def test_persistence_forecaster() -> None:
    x = np.arange(2 * 6 * 4, dtype=np.float32).reshape(2, 6, 4)
    pers = PersistenceForecaster(horizon=3)
    f = pers.forecast(x)
    assert f.shape == (2, 3, 4)
    assert np.allclose(f[:, 0, :], x[:, -1, :])
    assert np.allclose(f[:, 2, :], x[:, -1, :])
    assert pers.mse(x, f) == pytest.approx(0.0)


def test_baselines_and_held_out_exclusion() -> None:
    tr = _make_synthetic_sequences(n_benign=24, n_attack=12, horizon=5, seed=10)
    va = _make_synthetic_sequences(n_benign=12, n_attack=6, horizon=5, seed=11)

    lr = LogisticRegressionBaseline(seed=42).fit(
        tr.X_hist[:, -1, :], tr.y_current, va.X_hist[:, -1, :], va.y_current
    )
    preds_lr = lr.predict(va.X_hist[:, -1, :])
    assert preds_lr.shape == (len(va.y_current),)

    lstm, _ = train_plain_lstm_classifier(tr, va, hidden_dim=16, epochs=6, seed=42)
    preds_lstm = lstm.predict(va.X_hist)
    assert preds_lstm.shape == (len(va.y_current),)

    filtered = _filter_exclude_attack_class(tr, "Bot")
    assert all(str(lbl).lower() != "bot" for lbl in filtered.attack_label_current)


def test_ctu13_loader_and_pending_status(tmp_path: Path) -> None:
    ctu_file = tmp_path / "capture1.binetflow"
    ctu_df = pd.DataFrame(
        {
            "StartTime": [
                "2011/08/10 09:46:59.607825",
                "2011/08/10 09:47:01.000000",
                "2011/08/10 09:47:06.000000",
                "2011/08/10 09:47:08.000000",
            ],
            "Dur": [1.0, 2.5, 0.5, 1.2],
            "Proto": ["tcp", "udp", "tcp", "tcp"],
            "Dport": [80, 53, 6667, 6667],
            "State": ["FSPA_FSPA", "CON", "SPA_SA", "FA_RA"],
            "TotPkts": [10, 2, 12, 8],
            "TotBytes": [1200, 180, 900, 640],
            "SrcBytes": [500, 90, 600, 320],
            "Label": [
                "flow=Background-TCP-Established",
                "flow=Normal-UDP",
                "flow=From-Botnet-V42-TCP-Established",
                "flow=From-Botnet-V42-TCP-CC",
            ],
        }
    )
    ctu_df.to_csv(ctu_file, index=False)

    loaded = load_ctu13_binetflow(ctu_file)
    assert len(loaded) == 4
    assert loaded["is_attack"].tolist() == [0, 0, 1, 1]
    win = build_time_windows(loaded, window_seconds=5)
    assert len(win) >= 2
    assert (win["is_attack"] == 1).any()

    # Empty dir reports pending status cleanly
    model = LSTMWorldModel(WorldModelConfig())
    scaler = TrainOnlyStandardScaler().fit(win)
    pending_res = run_ctu13_cross_dataset_test(
        wm_model=model,
        scaler=scaler,
        ctu_dir=tmp_path / "nonexistent_ctu",
    )
    assert pending_res["status"] == "pending"
