"""Phase 1 tests: CIC-IDS-2018 loader, windowing, train-only scaling, and sequences."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from world_model_ids_net.config import (
    CICIDS_REQUIRED_COLUMNS,
    CONTINUOUS_STATE_FEATURES,
    PROTOCOL_ONEHOT_FEATURES,
    RAW_CICIDS2018_DIR,
    STATE_FEATURE_COLUMNS,
)
from world_model_ids_net.data.cicids2018_loader import (
    load_cicids2018_csv,
    load_cicids2018_dataset,
    resolve_day_files,
)
from world_model_ids_net.features.ablation import run_window_size_ablation
from world_model_ids_net.features.windowing import (
    TrainOnlyStandardScaler,
    build_sliding_sequences,
    build_time_windows,
    split_windows_chronological,
)


def _make_synthetic_cicids_csv(
    path: Path,
    *,
    start_ts: str = "01/03/2018 09:58:00",
    n_rows: int = 120,
    step_seconds: int = 1,
    include_afternoon_rollover: bool = False,
    include_dirty_rows: bool = True,
) -> Path:
    rng = np.random.default_rng(42)
    base_ts = pd.date_range(
        pd.to_datetime(start_ts, format="%d/%m/%Y %H:%M:%S"),
        periods=n_rows,
        freq=f"{step_seconds}s",
    )
    ts_strs = [t.strftime("%d/%m/%Y %H:%M:%S") for t in base_ts]
    if include_afternoon_rollover and n_rows >= 20:
        # Simulate CICFlowMeter 12h clock: last 20 rows are 02:00:xx PM without AM/PM
        pm_ts = pd.date_range("2018-03-01 02:00:00", periods=20, freq="1s")
        ts_strs[-20:] = [t.strftime("%d/%m/%Y %H:%M:%S") for t in pm_ts]

    rows: list[dict[str, object]] = []
    for i in range(n_rows):
        is_atk = i >= int(n_rows * 0.65)
        rows.append(
            {
                "Dst Port": 80 if not is_atk else 445,
                "Protocol": 6 if i % 4 != 0 else 17,
                "Timestamp": ts_strs[i],
                "Flow Duration": float(1000 + rng.uniform(0, 500) + (5000 if is_atk else 0)),
                "Tot Fwd Pkts": int(4 + (20 if is_atk else 0)),
                "Tot Bwd Pkts": int(3 + (10 if is_atk else 0)),
                "TotLen Fwd Pkts": float(320.0 + (2400.0 if is_atk else 0.0)),
                "TotLen Bwd Pkts": float(210.0),
                "Flow Byts/s": "Infinity" if (include_dirty_rows and i == 2) else float(1200.0 + (9000.0 if is_atk else 0.0)),
                "Flow Pkts/s": float(12.0 + (60.0 if is_atk else 0.0)),
                "Flow IAT Mean": float(250.0),
                "Flow IAT Std": float(45.0),
                "Flow IAT Max": float(600.0),
                "Flow IAT Min": float(10.0),
                "Fwd IAT Mean": float(210.0),
                "Fwd IAT Std": float(30.0),
                "Bwd IAT Mean": float(180.0),
                "Bwd IAT Std": float(25.0),
                "Pkt Len Mean": float(95.0),
                "Pkt Len Std": float(22.0),
                "FIN Flag Cnt": int(1 if i % 5 == 0 else 0),
                "SYN Flag Cnt": int(1 if not is_atk else 6),
                "RST Flag Cnt": 0,
                "PSH Flag Cnt": 1,
                "ACK Flag Cnt": int(2),
                "URG Flag Cnt": 0,
                "Down/Up Ratio": 1.0,
                "Active Mean": 50.0,
                "Idle Mean": 100.0,
                "Label": "Infilteration" if is_atk else "Benign",
            }
        )

    df = pd.DataFrame(rows, columns=list(CICIDS_REQUIRED_COLUMNS))
    if include_dirty_rows:
        # Embed a repeated header row mid-file
        hdr = pd.DataFrame([{c: c for c in CICIDS_REQUIRED_COLUMNS}])
        df = pd.concat([df.iloc[:10], hdr, df.iloc[10:]], ignore_index=True)

    df.to_csv(path, index=False)
    return path


def test_loader_cleans_headers_inf_and_12h_timestamps(tmp_path: Path) -> None:
    csv_path = _make_synthetic_cicids_csv(
        tmp_path / "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
        start_ts="01/03/2018 09:58:00",
        n_rows=60,
        include_afternoon_rollover=True,
        include_dirty_rows=True,
    )
    df = load_cicids2018_csv(csv_path, small_sample_rows=None)
    assert len(df) == 60
    assert not np.isinf(df["Flow Byts/s"].dropna()).any()
    assert df["Flow Byts/s"].isna().sum() == 1
    assert df["Timestamp"].is_monotonic_increasing
    # Afternoon 02:00:xx must be shifted to 14:00:xx (after 09:58:xx)
    assert df["Timestamp"].iloc[-1].hour == 14
    assert df["day_id"].nunique() == 1


def test_loader_small_sample_preserves_benign_and_attack(tmp_path: Path) -> None:
    csv_path = _make_synthetic_cicids_csv(
        tmp_path / "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
        n_rows=300,
        include_dirty_rows=False,
    )
    sampled = load_cicids2018_csv(csv_path, small_sample_rows=100)
    assert len(sampled) <= 100
    assert (sampled["is_attack"] == 0).any()
    assert (sampled["is_attack"] == 1).any()
    assert sampled["segment_id"].nunique() >= 2


def test_windowing_features_and_train_only_scaling(tmp_path: Path) -> None:
    csv_path = _make_synthetic_cicids_csv(
        tmp_path / "day1.csv",
        start_ts="01/03/2018 09:55:00",
        n_rows=180,
        step_seconds=1,
        include_dirty_rows=True,
    )
    df = load_cicids2018_csv(csv_path, small_sample_rows=None)
    win_5s = build_time_windows(df, window_seconds=5)
    win_1s = build_time_windows(df, window_seconds=1)
    win_10s = build_time_windows(df, window_seconds=10)

    assert len(win_1s) > len(win_5s) > len(win_10s)
    for col in STATE_FEATURE_COLUMNS:
        assert col in win_5s.columns

    # Non-empty windows must have valid protocol one-hot summing to 1.0
    non_empty = win_5s[win_5s["flow_count"] > 0]
    proto_sum = non_empty[list(PROTOCOL_ONEHOT_FEATURES)].sum(axis=1)
    assert np.allclose(proto_sum.to_numpy(), 1.0)

    splits = split_windows_chronological(win_5s)
    assert len(splits["train"]) > 0 and len(splits["val"]) > 0 and len(splits["test"]) > 0

    # Train-only z-score scaling invariance check against extreme test values
    scaler = TrainOnlyStandardScaler().fit(splits["train"])
    train_scaled = scaler.transform(splits["train"])
    perturbed_test = splits["test"].copy()
    perturbed_test[list(CONTINUOUS_STATE_FEATURES)] = 1e9
    scaler2 = TrainOnlyStandardScaler().fit(splits["train"])
    _ = scaler2.transform(perturbed_test)
    assert np.allclose(scaler.mean_, scaler2.mean_)
    assert np.allclose(scaler.std_, scaler2.std_)
    assert np.allclose(train_scaled, scaler2.transform(splits["train"]))

    # Protocol one-hot columns remain unscaled (0/1)
    proto_idx = len(CONTINUOUS_STATE_FEATURES)
    proto_vals = train_scaled[:, proto_idx:]
    assert set(np.unique(proto_vals)).issubset({0.0, 1.0})


def test_sliding_sequences_respect_day_and_gap_boundaries(tmp_path: Path) -> None:
    c1 = _make_synthetic_cicids_csv(
        tmp_path / "day1.csv",
        start_ts="01/03/2018 09:50:00",
        n_rows=150,
        step_seconds=1,
        include_dirty_rows=False,
    )
    c2 = _make_synthetic_cicids_csv(
        tmp_path / "day2.csv",
        start_ts="02/03/2018 09:50:00",
        n_rows=150,
        step_seconds=1,
        include_dirty_rows=False,
    )
    df = load_cicids2018_dataset([c1, c2], small_sample_rows_per_file=None)
    win = build_time_windows(df, window_seconds=5)
    scaler = TrainOnlyStandardScaler().fit(win)
    x = scaler.transform(win)

    for k in (3, 5):
        seq = build_sliding_sequences(win, x, seq_len=6, horizon=k)
        assert seq.X_hist.shape[1:] == (6, len(STATE_FEATURE_COLUMNS))
        assert seq.Y_future.shape[1:] == (k, len(STATE_FEATURE_COLUMNS))
        assert seq.y_future_steps.shape == (len(seq.X_hist), k)
        # Expected sequence count per subsegment of length L is L - (seq_len + horizon) + 1
        expected_n = sum(
            max(0, len(g) - (6 + k) + 1)
            for _, g in win.groupby(["day_id", "segment_id", "subsegment_id"])
        )
        assert len(seq.X_hist) == expected_n


def test_window_ablation_generates_report(tmp_path: Path) -> None:
    c1 = _make_synthetic_cicids_csv(
        tmp_path / "day1.csv",
        start_ts="01/03/2018 09:50:00",
        n_rows=240,
        step_seconds=1,
        include_dirty_rows=False,
    )
    df = load_cicids2018_csv(c1, small_sample_rows=None)
    report = run_window_size_ablation(
        df,
        window_sizes=(1, 5, 10),
        seq_len=4,
        horizons=(3, 5),
        output_dir=tmp_path / "reports",
    )
    assert (tmp_path / "reports" / "phase1_window_ablation.json").exists()
    assert [r["window_seconds"] for r in report["ablation"]] == [1, 5, 10]


def test_real_cicids2018_small_sample_if_present() -> None:
    if not (RAW_CICIDS2018_DIR / "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv").exists():
        pytest.skip("Real CIC-IDS-2018 CSVs not downloaded")
    paths = resolve_day_files(["thursday", "friday"], data_dir=RAW_CICIDS2018_DIR)
    assert len(paths) == 2
    df = load_cicids2018_dataset(days=["thursday", "friday"], small_sample_rows_per_file=5000)
    assert len(df) <= 10_000
    assert df["day_id"].nunique() == 2
    win = build_time_windows(df, window_seconds=5)
    assert len(win) > 50
    assert (win["is_attack"] == 1).any() and (win["is_attack"] == 0).any()


def test_winsorise_clip_z_bounds_outliers(tmp_path: Path) -> None:
    csv_path = _make_synthetic_cicids_csv(
        tmp_path / "day_clip.csv",
        start_ts="01/03/2018 09:50:00",
        n_rows=120,
        step_seconds=1,
        include_dirty_rows=False,
    )
    df = load_cicids2018_csv(csv_path, small_sample_rows=None)
    win = build_time_windows(df, window_seconds=5)
    splits = split_windows_chronological(win)
    scaler = TrainOnlyStandardScaler(clip_z=5.0).fit(splits["train"])
    extreme = splits["test"].copy()
    extreme[list(CONTINUOUS_STATE_FEATURES)] = 1e12
    x_ext = scaler.transform(extreme)
    n_cont = len(CONTINUOUS_STATE_FEATURES)
    assert float(x_ext[:, :n_cont].max()) <= 5.0
    assert float(x_ext[:, :n_cont].min()) >= -5.0
