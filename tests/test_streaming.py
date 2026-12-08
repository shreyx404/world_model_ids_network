"""Unit tests for causal real-time LiveStreamEngine (no socketpair/TestClient dependency)."""

from __future__ import annotations

from pathlib import Path

import pytest

from world_model_ids_net.config import PROCESSED_DIR, STATE_FEATURE_COLUMNS
from world_model_ids_net.streaming_service import AVAILABLE_MODELS, MAX_ROLLING_WINDOWS, LiveStreamEngine


def _artifacts_ready() -> bool:
    return (
        (PROCESSED_DIR / "scaler_5s.npz").exists()
        and (PROCESSED_DIR / "windows_5s_test.csv").exists()
        and (Path("artifacts/checkpoints") / "world_model_benign_k5.pt").exists()
    )


def test_stream_catalog_and_horizon_validation() -> None:
    engine = LiveStreamEngine()
    cat = engine.catalog()
    assert len(cat["features"]) == len(STATE_FEATURE_COLUMNS)
    assert len(cat["models"]) == len(AVAILABLE_MODELS)
    assert {s["key"] for s in cat["sources"]} == {"dataset_replay", "demo_synthetic", "external_ingest"}

    with pytest.raises(ValueError, match="Unknown model key"):
        engine.create_session(model_key="nonexistent_model")

    with pytest.raises(ValueError, match="supports horizon K=5 only"):
        engine.create_session(model_key="world_model_benign_k5", horizon=3)


def test_stream_replay_causal_rollout_dedup_and_triage() -> None:
    if not _artifacts_ready():
        pytest.skip("Saved checkpoints or processed data not found.")

    engine = LiveStreamEngine()
    sess = engine.create_session(
        source_mode="dataset_replay",
        model_key="world_model_benign_k5",
        cooldown_windows=3,
    )
    assert sess.status == "stopped"
    assert sess.source_windows_df is not None and len(sess.source_windows_df) >= 20

    # Warm up first 12 windows strictly causally -> frame 11 completes 12/12 context
    frames = []
    for _ in range(18):
        ev = engine.step_next(sess.session_id)
        assert ev is not None
        frames.append(ev["frame"])

    assert all(not f["context_ready"] for f in frames[:11])
    assert frames[11]["context_ready"] is True
    assert frames[11]["context_progress"] == "12/12"
    assert len(frames[11]["future_forecast_horizon"]) == 5
    assert len(frames[11]["observed_raw"]) == 35
    assert len(frames[11]["predicted_raw"]) == 35

    # Verify demo_synthetic clearly labels source_mode & supports K=3 switching
    engine.switch_model_and_config(sess.session_id, source_mode="demo_synthetic", model_key="world_model_benign_k3")
    snap = engine.snapshot(sess.session_id)
    assert snap["source_mode"] == "demo_synthetic"
    assert snap["horizon"] == 3
    assert len(snap["frames"]) == 0  # cleared cleanly on source switch

    # Force low threshold so multiple windows exceed threshold & verify cooldown deduplication
    engine.switch_model_and_config(sess.session_id, threshold=0.05, cooldown_windows=3)
    for _ in range(18):
        engine.step_next(sess.session_id)

    alerts = engine.snapshot(sess.session_id)["alerts"]
    assert len(alerts) >= 1
    assert all(a["severity"] in ("Statistical Anomaly", "Suspected Malicious Activity") for a in alerts)
    # No alert spam within 3 windows unless severity escalated
    for idx in range(1, len(alerts)):
        prev_a = alerts[idx - 1]  # newer (appendleft)
        curr_a = alerts[idx]
        if prev_a["step"] - curr_a["step"] <= 3:
            assert curr_a["severity"] == "Statistical Anomaly" and prev_a["severity"] == "Suspected Malicious Activity"

    # Alert status transition & SHAP/fallback explanation
    target_alert = alerts[0]
    updated = engine.update_alert_status(sess.session_id, target_alert["alert_id"], "acknowledged")
    assert updated["status"] == "acknowledged"
    with pytest.raises(ValueError):
        engine.update_alert_status(sess.session_id, target_alert["alert_id"], "invalid_state")

    exp = engine.explain_alert(sess.session_id, target_alert["alert_id"])
    assert len(exp["top_features"]) == 5

    # Reset clears runtime buffers
    engine.reset_session(sess.session_id)
    assert engine.snapshot(sess.session_id)["step_counter"] == 0
    assert len(engine.snapshot(sess.session_id)["frames"]) == 0


def test_external_ingest_validation_and_bounded_buffer() -> None:
    if not _artifacts_ready():
        pytest.skip("Saved checkpoints or processed data not found.")

    engine = LiveStreamEngine()
    sess = engine.create_session(source_mode="external_ingest", model_key="world_model_benign_k5")

    with pytest.raises(ValueError, match="missing state feature columns"):
        engine.ingest_external_payload(sess.session_id, {"window": {"flow_count": 10}})

    valid_win = {col: (120.0 if col == "flow_count" else 0.0) for col in STATE_FEATURE_COLUMNS}
    # Push 14 windows with subsegment change halfway -> subsegment reset wipes context
    for i in range(14):
        w = dict(valid_win, subsegment_id="seg_A" if i < 7 else "seg_B")
        out = engine.ingest_external_payload(sess.session_id, {"window": w})
        assert len(out) == 1
        assert out[0]["frame"]["context_ready"] is False  # only 7 contiguous per segment (< 12)

    assert len(engine.snapshot(sess.session_id)["frames"]) <= MAX_ROLLING_WINDOWS
