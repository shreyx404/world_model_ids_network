"""Real-time streaming session manager, causal rollout engine, and deduplicated alerting."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from world_model_ids_net.config import (
    CICIDS_NUMERIC_COLUMNS,
    DEFAULT_SEED,
    DEFAULT_SEQ_LEN,
    DEFAULT_WINDOW_SECONDS,
    FLOW_STAT_FEATURES,
    IAT_STAT_FEATURES,
    PROCESSED_DIR,
    PROTOCOL_ONEHOT_FEATURES,
    STATE_FEATURE_COLUMNS,
    TCP_FLAG_FEATURES,
)
from world_model_ids_net.data.cicids2018_loader import _parse_cicids_timestamps
from world_model_ids_net.evaluation.calibration import compute_empirical_benign_tail_pvalue
from world_model_ids_net.explainability.shap_explainer import FEATURE_GROUP_BY_NAME, WorldModelShapExplainer
from world_model_ids_net.features.windowing import TrainOnlyStandardScaler, build_time_windows
from world_model_ids_net.inference_service import _load_benign_val_z_reference
from world_model_ids_net.models.world_model import LSTMWorldModel

AVAILABLE_MODELS: dict[str, dict[str, Any]] = {
    "world_model_benign_k5": {
        "label": "World Model (benign-only, K=5 / 25s)",
        "filename": "world_model_benign_k5.pt",
        "horizon": 5,
        "benign_only": True,
    },
    "world_model_benign_k3": {
        "label": "World Model (benign-only, K=3 / 15s)",
        "filename": "world_model_benign_k3.pt",
        "horizon": 3,
        "benign_only": True,
    },
    "world_model_supervised_k5": {
        "label": "World Model + supervised head (K=5, secondary)",
        "filename": "world_model_supervised_k5.pt",
        "horizon": 5,
        "benign_only": False,
    },
}

MAX_ROLLING_WINDOWS = 160
MAX_LOG_EVENTS = 250
MAX_ALERTS = 150


def _inverse_scale_vector(z_vec: np.ndarray, scaler: TrainOnlyStandardScaler) -> np.ndarray:
    """Invert z-score + signed log1p back into raw physical units for interpretable plots."""
    out = np.zeros(len(STATE_FEATURE_COLUMNS), dtype=np.float64)
    n_cont = len(scaler.continuous_cols)
    mean = scaler.mean_ if scaler.mean_ is not None else np.zeros(n_cont)
    std = scaler.std_ if scaler.std_ is not None else np.ones(n_cont)
    comp = np.asarray(z_vec[:n_cont], dtype=np.float64) * std + mean
    if scaler.use_signed_log1p:
        # Clamp exponential inversion cleanly so huge clipped forecasts stay finite
        safe_comp = np.clip(comp, -20.0, 20.0)
        raw_cont = np.sign(safe_comp) * np.expm1(np.abs(safe_comp))
    else:
        raw_cont = comp
    out[:n_cont] = raw_cont
    out[n_cont:] = np.clip(np.asarray(z_vec[n_cont:], dtype=np.float64), 0.0, 1.0)
    return out


def _classify_alert_severity(score: float, threshold: float, z_div: float) -> str | None:
    """Transparent severity policy; never labels statistical anomalies as confirmed attacks."""
    if score < threshold:
        return None
    if z_div >= 3.0 or score >= max(threshold + 0.25, 0.78):
        return "Suspected Malicious Activity"
    return "Statistical Anomaly"


@dataclass
class StreamSession:
    """Holds bounded causal rolling buffers, loaded model/scaler, alerts, and event queue."""

    session_id: str
    source_mode: str  # "dataset_replay" | "demo_synthetic" | "external_ingest"
    model_key: str
    horizon: int
    replay_day: str
    threshold: float
    speed_ms: int
    cooldown_windows: int
    ckpt_dir: Path
    processed_dir: Path
    samples_dir: Path

    status: str = "stopped"  # "stopped" | "running" | "paused" | "model_unavailable" | "source_unavailable"
    status_reason: str = ""
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    # Authoritative artifacts
    scaler: TrainOnlyStandardScaler | None = None
    model: LSTMWorldModel | None = None
    val_ref_z: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    # Replay source state
    source_windows_df: pd.DataFrame | None = None
    source_cursor: int = 0
    step_counter: int = 0

    # Causal rolling buffers (bounded deque prevents unbounded memory growth)
    history_scaled: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=MAX_ROLLING_WINDOWS))
    history_raw: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=MAX_ROLLING_WINDOWS))
    forecast_buffer: dict[int, list[np.ndarray]] = field(default_factory=dict)
    subseg_contiguous_count: int = 0
    last_subsegment_id: str | None = None

    # Outputs retained for snapshots / reconnect catch-up / triage
    frames: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=MAX_ROLLING_WINDOWS))
    alerts: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=MAX_ALERTS))
    event_log: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=MAX_LOG_EVENTS))
    alert_raw_store: dict[str, dict[str, Any]] = field(default_factory=dict)

    last_alert_step: int = -999
    last_alert_severity: str | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    subscribers: list[asyncio.Queue[dict[str, Any]]] = field(default_factory=list)

    def broadcast(self, event_type: str, data: dict[str, Any]) -> None:
        envelope = {"type": event_type, "data": data}
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in self.subscribers:
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(envelope)
            except Exception:
                dead.append(q)
        for q in dead:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def append_log(
        self,
        *,
        category: str,
        timestamp: str,
        message: str,
        score: float | None = None,
        alert_id: str | None = None,
        step_idx: int | None = None,
    ) -> dict[str, Any]:
        entry = {
            "id": f"log_{uuid.uuid4().hex[:8]}",
            "category": category,  # SYSTEM | MODEL_PREDICTION | ANOMALY | GROUND_TRUTH
            "source": self.source_mode,
            "timestamp": timestamp,
            "score": round(score, 4) if score is not None else None,
            "alert_id": alert_id,
            "step": step_idx,
            "message": message,
        }
        self.event_log.append(entry)
        return entry


class LiveStreamEngine:
    """Manages real-time streaming analysis sessions over existing checkpoints and scaler."""

    def __init__(
        self,
        *,
        ckpt_dir: Path = Path("artifacts/checkpoints"),
        processed_dir: Path = PROCESSED_DIR,
        samples_dir: Path = Path("data/samples"),
        max_sessions: int = 12,
    ) -> None:
        self.ckpt_dir = ckpt_dir
        self.processed_dir = processed_dir
        self.samples_dir = samples_dir
        self._sessions: dict[str, StreamSession] = {}
        self._order: list[str] = []
        self._max_sessions = max_sessions
        self._lock = threading.RLock()

    def catalog(self) -> dict[str, Any]:
        """Report exact checkpoint & data source availability (never fabricated)."""
        scaler_path = self.processed_dir / "scaler_5s.npz"
        models = []
        for key, spec in AVAILABLE_MODELS.items():
            ckpt = self.ckpt_dir / spec["filename"]
            avail = ckpt.exists() and scaler_path.exists()
            thr = 0.5
            if ckpt.exists():
                m = LSTMWorldModel.load_checkpoint(ckpt, map_location="cpu")
                thr = round(float(m.decision_threshold.item()), 4)
            models.append(
                {
                    "key": key,
                    "label": spec["label"],
                    "horizon": spec["horizon"],
                    "benign_only": spec["benign_only"],
                    "available": avail,
                    "default_threshold": thr,
                }
            )

        test_csv = self.processed_dir / "windows_5s_test.csv"
        demo_csv = self.samples_dir / "synthetic_cicids_sample.csv"
        sources = [
            {
                "key": "dataset_replay",
                "label": "Mode B · CIC-IDS-2018 Dataset Replay",
                "available": test_csv.exists(),
                "detail": "Streams causal windows from processed CIC-IDS-2018 test split."
                if test_csv.exists()
                else "Processed windows_5s_test.csv not found.",
            },
            {
                "key": "demo_synthetic",
                "label": "Mode C · Demonstration Stream (Synthetic)",
                "available": demo_csv.exists(),
                "detail": "Clearly labeled synthetic SSH-Bruteforce burst stream for interactive demonstration.",
            },
            {
                "key": "external_ingest",
                "label": "Mode A · Authorized Telemetry Ingest Buffer",
                "available": True,
                "detail": "Waits for authenticated JSON window or flow observations via POST /api/v1/stream/sessions/{id}/ingest.",
            },
        ]
        return {
            "scaler_ready": scaler_path.exists(),
            "models": models,
            "sources": sources,
            "features": list(STATE_FEATURE_COLUMNS),
        }

    def create_session(
        self,
        *,
        source_mode: str = "dataset_replay",
        model_key: str = "world_model_benign_k5",
        horizon: int | None = None,
        replay_day: str = "all",
        threshold: float | None = None,
        speed_ms: int = 400,
        cooldown_windows: int = 3,
    ) -> StreamSession:
        spec = AVAILABLE_MODELS.get(model_key)
        if spec is None:
            raise ValueError(f"Unknown model key '{model_key}'.")

        resolved_horizon = int(spec["horizon"])
        if horizon is not None and int(horizon) != resolved_horizon:
            raise ValueError(
                f"Checkpoint '{model_key}' supports horizon K={resolved_horizon} only; select the K={horizon} model checkpoint instead."
            )

        sid = f"stream_{uuid.uuid4().hex[:10]}"
        sess = StreamSession(
            session_id=sid,
            source_mode=source_mode,
            model_key=model_key,
            horizon=resolved_horizon,
            replay_day=replay_day,
            threshold=0.5 if threshold is None else float(threshold),
            speed_ms=max(100, min(int(speed_ms), 3000)),
            cooldown_windows=max(0, min(int(cooldown_windows), 20)),
            ckpt_dir=self.ckpt_dir,
            processed_dir=self.processed_dir,
            samples_dir=self.samples_dir,
        )
        self._load_session_artifacts(sess, keep_custom_threshold=(threshold is not None))

        with self._lock:
            if len(self._order) >= self._max_sessions:
                oldest = self._order.pop(0)
                self._sessions.pop(oldest, None)
            self._order.append(sid)
            self._sessions[sid] = sess
        return sess

    def _load_session_artifacts(self, sess: StreamSession, *, keep_custom_threshold: bool = False) -> None:
        scaler_path = sess.processed_dir / f"scaler_{DEFAULT_WINDOW_SECONDS}s.npz"
        ckpt_path = sess.ckpt_dir / AVAILABLE_MODELS[sess.model_key]["filename"]
        if not scaler_path.exists() or not ckpt_path.exists():
            sess.status = "model_unavailable"
            sess.status_reason = f"Missing checkpoint ({ckpt_path.name}) or training scaler ({scaler_path.name})."
            sess.append_log(
                category="SYSTEM",
                timestamp=datetime.now(timezone.utc).isoformat(),
                message=sess.status_reason,
            )
            return

        sess.scaler = TrainOnlyStandardScaler.load_npz(scaler_path)
        sess.model = LSTMWorldModel.load_checkpoint(ckpt_path, map_location="cpu")
        if not keep_custom_threshold:
            sess.threshold = round(float(sess.model.decision_threshold.item()), 4)
        sess.val_ref_z = _load_benign_val_z_reference(sess.scaler, sess.model, sess.processed_dir, DEFAULT_SEQ_LEN)

        if sess.source_mode == "dataset_replay":
            test_csv = sess.processed_dir / f"windows_{DEFAULT_WINDOW_SECONDS}s_test.csv"
            if not test_csv.exists():
                sess.status = "source_unavailable"
                sess.status_reason = "Processed test windows CSV unavailable."
                return
            df = pd.read_csv(test_csv)
            if sess.replay_day != "all":
                sub = df[df["day_id"].astype(str) == sess.replay_day].reset_index(drop=True)
                if len(sub) > 0:
                    df = sub
            # Keep contiguous subsegments long enough to form a full 12-window history context
            subseg_counts = df["subsegment_id"].value_counts() if "subsegment_id" in df.columns else None
            if subseg_counts is not None:
                valid_subs = set(subseg_counts[subseg_counts >= DEFAULT_SEQ_LEN].index.tolist())
                filtered = df[df["subsegment_id"].isin(valid_subs)].reset_index(drop=True)
                if len(filtered) > 0:
                    df = filtered
            # Prefer a subsegment containing mixed/attack windows early if all days selected so users observe transitions cleanly
            if sess.replay_day == "all" and "segment_id" in df.columns:
                mixed_first = df["segment_id"].astype(str).str.contains("_mixed")
                if mixed_first.any():
                    df = pd.concat([df[mixed_first], df[~mixed_first]], ignore_index=True)
            sess.source_windows_df = df.reset_index(drop=True)
            sess.source_cursor = 0
        elif sess.source_mode == "demo_synthetic":
            demo_csv = sess.samples_dir / "synthetic_cicids_sample.csv"
            if not demo_csv.exists():
                sess.status = "source_unavailable"
                sess.status_reason = "Synthetic sample CSV unavailable."
                return
            raw = pd.read_csv(demo_csv, low_memory=False)
            raw.columns = [str(c).strip() for c in raw.columns]
            ts = _parse_cicids_timestamps(raw["Timestamp"])
            raw = raw[ts.notna()].copy()
            raw["Timestamp"] = ts[ts.notna()].to_numpy()
            for col in CICIDS_NUMERIC_COLUMNS:
                raw[col] = pd.to_numeric(raw[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
            lbl = raw["Label"].astype(str).str.strip()
            raw["attack_label"] = lbl
            raw["is_attack"] = (lbl.str.lower() != "benign").astype(np.int64)
            raw["day_id"] = "Synthetic-Demo"
            raw["segment_id"] = "synthetic_demo_seg"
            sess.source_windows_df = build_time_windows(raw, window_seconds=DEFAULT_WINDOW_SECONDS).reset_index(drop=True)
            sess.source_cursor = 0
        else:
            sess.source_windows_df = None
            sess.source_cursor = 0

        sess.append_log(
            category="SYSTEM",
            timestamp=datetime.now(timezone.utc).isoformat(),
            message=f"Initialized {sess.source_mode} session using {sess.model_key} (K={sess.horizon}, τ={sess.threshold:.2f}).",
        )

    def get_session(self, session_id: str) -> StreamSession | None:
        return self._sessions.get(session_id)

    def reset_session(self, session_id: str) -> StreamSession:
        sess = self._sessions[session_id]
        with sess.lock:
            sess.status = "stopped"
            sess.source_cursor = 0
            sess.step_counter = 0
            sess.history_scaled.clear()
            sess.history_raw.clear()
            sess.forecast_buffer.clear()
            sess.subseg_contiguous_count = 0
            sess.last_subsegment_id = None
            sess.frames.clear()
            sess.alerts.clear()
            sess.alert_raw_store.clear()
            sess.last_alert_step = -999
            sess.last_alert_severity = None
            sess.append_log(
                category="SYSTEM",
                timestamp=datetime.now(timezone.utc).isoformat(),
                message="Session reset cleanly (rolling buffers cleared).",
            )
            sess.broadcast("session_state", self.snapshot(session_id))
        return sess

    def seek_replay(self, session_id: str, cursor_index: int) -> StreamSession:
        sess = self._sessions[session_id]
        with sess.lock:
            total = len(sess.source_windows_df) if sess.source_windows_df is not None else 0
            clamped = max(0, min(int(cursor_index), max(total - 1, 0)))
            sess.source_cursor = clamped
            sess.history_scaled.clear()
            sess.history_raw.clear()
            sess.forecast_buffer.clear()
            sess.subseg_contiguous_count = 0
            sess.last_subsegment_id = None
            sess.append_log(
                category="SYSTEM",
                timestamp=datetime.now(timezone.utc).isoformat(),
                message=f"Seeked replay cursor to source window index {clamped}.",
            )
            sess.broadcast("session_state", self.snapshot(session_id))
        return sess

    def switch_model_and_config(
        self,
        session_id: str,
        *,
        model_key: str | None = None,
        source_mode: str | None = None,
        replay_day: str | None = None,
        threshold: float | None = None,
        speed_ms: int | None = None,
        cooldown_windows: int | None = None,
    ) -> StreamSession:
        sess = self._sessions[session_id]
        with sess.lock:
            needs_reload = False
            if model_key and model_key != sess.model_key:
                if model_key not in AVAILABLE_MODELS:
                    raise ValueError(f"Unsupported model key: {model_key}")
                sess.model_key = model_key
                sess.horizon = AVAILABLE_MODELS[model_key]["horizon"]
                needs_reload = True
            if source_mode and source_mode != sess.source_mode:
                sess.source_mode = source_mode
                needs_reload = True
            if replay_day and replay_day != sess.replay_day:
                sess.replay_day = replay_day
                needs_reload = True

            if speed_ms is not None:
                sess.speed_ms = max(100, min(int(speed_ms), 3000))
            if cooldown_windows is not None:
                sess.cooldown_windows = max(0, min(int(cooldown_windows), 20))

            if needs_reload:
                prev_status = sess.status
                sess.history_scaled.clear()
                sess.history_raw.clear()
                sess.forecast_buffer.clear()
                sess.subseg_contiguous_count = 0
                sess.last_subsegment_id = None
                sess.step_counter = 0
                sess.frames.clear()
                sess.alerts.clear()
                sess.alert_raw_store.clear()
                self._load_session_artifacts(sess, keep_custom_threshold=(threshold is not None))
                if threshold is not None:
                    sess.threshold = float(threshold)
                if sess.status not in ("model_unavailable", "source_unavailable"):
                    sess.status = prev_status
            elif threshold is not None:
                sess.threshold = float(threshold)

            sess.append_log(
                category="SYSTEM",
                timestamp=datetime.now(timezone.utc).isoformat(),
                message=f"Updated config: model={sess.model_key} (K={sess.horizon}), τ={sess.threshold:.2f}, speed={sess.speed_ms}ms.",
            )
            sess.broadcast("session_state", self.snapshot(session_id))
        return sess

    def step_next(self, session_id: str) -> dict[str, Any] | None:
        """Advance dataset_replay or demo_synthetic by one real 5s window and run causal rollout."""
        sess = self._sessions.get(session_id)
        if sess is None:
            return None

        with sess.lock:
            if sess.model is None or sess.scaler is None:
                sess.status = "model_unavailable"
                return None
            if sess.source_mode == "external_ingest":
                return None
            if sess.source_windows_df is None or len(sess.source_windows_df) == 0:
                sess.status = "source_unavailable"
                return None

            if sess.source_cursor >= len(sess.source_windows_df):
                # Loop cleanly at end of finite replay dataset with explicit subsegment/reset event
                sess.source_cursor = 0
                sess.forecast_buffer.clear()
                sess.subseg_contiguous_count = 0
                sess.last_subsegment_id = None
                sess.append_log(
                    category="SYSTEM",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    message="Reached end of capture; looping replay from window 0.",
                )

            row_df = sess.source_windows_df.iloc[[sess.source_cursor]].copy()
            sess.source_cursor += 1
            return self._process_window_row(sess, row_df)

    def ingest_external_payload(self, session_id: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Validate & process external window state dict or flow batch through the exact pipeline."""
        sess = self._sessions[session_id]
        with sess.lock:
            if sess.model is None or sess.scaler is None:
                raise RuntimeError("Model or scaler unavailable.")

            if "flows" in payload and isinstance(payload["flows"], list):
                raw = pd.DataFrame(payload["flows"])
                raw.columns = [str(c).strip() for c in raw.columns]
                required = set(CICIDS_NUMERIC_COLUMNS) | {"Timestamp"}
                missing = sorted(required - set(raw.columns))
                if missing:
                    raise ValueError(f"Ingested flow batch missing required columns: {missing}")
                ts = _parse_cicids_timestamps(raw["Timestamp"])
                if ts.isna().any():
                    raise ValueError("Invalid timestamps detected in flow batch.")
                raw["Timestamp"] = ts.to_numpy()
                for col in CICIDS_NUMERIC_COLUMNS:
                    raw[col] = pd.to_numeric(raw[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
                if "Label" in raw.columns:
                    lbl = raw["Label"].astype(str).str.strip()
                    raw["attack_label"] = lbl
                    raw["is_attack"] = (lbl.str.lower() != "benign").astype(np.int64)
                else:
                    raw["attack_label"] = "External-Telemetry"
                    raw["is_attack"] = 0
                raw["day_id"] = "External-Ingest"
                raw["segment_id"] = "external_stream"
                win_df = build_time_windows(raw, window_seconds=DEFAULT_WINDOW_SECONDS)
            elif "window" in payload and isinstance(payload["window"], dict):
                w = payload["window"]
                missing = [c for c in STATE_FEATURE_COLUMNS if c not in w]
                if missing:
                    raise ValueError(f"Ingested window missing state feature columns: {missing}")
                win_df = pd.DataFrame(
                    [
                        {
                            **{c: float(w[c]) for c in STATE_FEATURE_COLUMNS},
                            "window_start": str(w.get("timestamp", datetime.now(timezone.utc).isoformat())),
                            "day_id": "External-Ingest",
                            "segment_id": "external_stream",
                            "subsegment_id": str(w.get("subsegment_id", "external_live")),
                            "is_attack": 0,
                            "dominant_attack_label": "External-Telemetry",
                        }
                    ]
                )
            else:
                raise ValueError("Payload must include 'flows' (list) or 'window' (35-feature dict).")

            events: list[dict[str, Any]] = []
            for i in range(len(win_df)):
                ev = self._process_window_row(sess, win_df.iloc[[i]].copy())
                events.append(ev)
            return events

    def _process_window_row(self, sess: StreamSession, row_df: pd.DataFrame) -> dict[str, Any]:
        assert sess.model is not None and sess.scaler is not None
        subseg = str(row_df["subsegment_id"].iloc[0]) if "subsegment_id" in row_df.columns else "default_seg"
        if sess.last_subsegment_id is not None and subseg != sess.last_subsegment_id:
            # Never construct historical sequences across disjoint capture/day boundaries
            sess.history_scaled.clear()
            sess.history_raw.clear()
            sess.forecast_buffer.clear()
            sess.subseg_contiguous_count = 0
            sess.append_log(
                category="SYSTEM",
                timestamp=str(row_df["window_start"].iloc[0]),
                message=f"Capture gap boundary ({sess.last_subsegment_id} -> {subseg}); reset 12-window context cleanly.",
            )
        sess.last_subsegment_id = subseg

        step_idx = sess.step_counter
        sess.step_counter += 1
        sess.subseg_contiguous_count += 1

        raw_vec = row_df[list(STATE_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)[0]
        scaled_vec = sess.scaler.transform(row_df)[0]
        sess.history_raw.append(raw_vec)
        sess.history_scaled.append(scaled_vec)

        timestamp = str(row_df["window_start"].iloc[0])
        gt_label = str(row_df.get("dominant_attack_label", pd.Series(["Unlabeled"])).iloc[0])
        gt_attack = int(row_df.get("is_attack", pd.Series([0])).iloc[0])

        model = sess.model
        scale = np.maximum(model.feature_err_scale.detach().cpu().numpy(), 1e-3)
        div_mean = float(model.benign_div_mean.item())
        div_std = max(float(model.benign_div_std.item()), 1e-3)
        thr_z = float(model.div_threshold_z.item())
        is_benign_only = AVAILABLE_MODELS[sess.model_key]["benign_only"]

        # Compare S_t causally against prior rollouts targeted at step_idx
        prior_preds = sess.forecast_buffer.pop(step_idx, None)
        one_step_pred_scaled = prior_preds[-1] if prior_preds else scaled_vec
        if prior_preds:
            errs = [np.mean(np.abs(pred - scaled_vec) / scale) for pred in prior_preds]
            raw_div = float(np.mean(errs))
            z_div = (raw_div - div_mean) / div_std
        else:
            raw_div = 0.0
            z_div = 0.0

        p_div = float(1.0 / (1.0 + np.exp(-(z_div - thr_z))))
        p_val = float(compute_empirical_benign_tail_pvalue(sess.val_ref_z, np.array([z_div]))[0]) if len(sess.val_ref_z) > 0 else None

        # Multi-step rollout S_hat_{t+1..t+K} when >= 12 contiguous windows exist
        context_ready = sess.subseg_contiguous_count >= DEFAULT_SEQ_LEN
        future_horizon_raw: list[dict[str, Any]] = []
        future_horizon_scaled: list[list[float]] = []
        sup_prob = p_div

        if context_ready:
            hist_arr = np.stack(list(sess.history_scaled)[-DEFAULT_SEQ_LEN:], axis=0).astype(np.float32)
            with torch.no_grad():
                out = model.rollout(torch.from_numpy(hist_arr).unsqueeze(0))
                fc = out["forecast"].squeeze(0).cpu().numpy()  # (K, 35)
                sup_h = float(torch.sigmoid(out["infil_logit"]).item())
                w_div = float(model.cfg.div_weight)
                sup_prob = (1.0 - w_div) * sup_h + w_div * p_div if not is_benign_only else p_div

            for k_i in range(sess.horizon):
                target_step = step_idx + 1 + k_i
                pred_s = fc[k_i]
                sess.forecast_buffer.setdefault(target_step, []).append(pred_s)
                pred_r = _inverse_scale_vector(pred_s, sess.scaler)
                future_horizon_scaled.append([round(float(v), 4) for v in pred_s])
                future_horizon_raw.append(
                    {
                        "horizon_step": k_i + 1,
                        "step": target_step,
                        "seconds_ahead": (k_i + 1) * DEFAULT_WINDOW_SECONDS,
                        "forecast_flow_count": round(max(0.0, float(pred_r[0])), 2),
                        "forecast_packet_rate": round(max(0.0, float(pred_r[11])), 2),
                        "forecast_byte_rate": round(max(0.0, float(pred_r[9])), 2),
                    }
                )
        else:
            hist_arr = None

        pred_raw_1step = _inverse_scale_vector(one_step_pred_scaled, sess.scaler)
        residual_z = scaled_vec - one_step_pred_scaled
        scaled_abs_res = np.abs(residual_z) / scale
        top_idx = np.argsort(scaled_abs_res)[::-1][:5]
        top_residuals = [
            {
                "feature": STATE_FEATURE_COLUMNS[int(idx)],
                "feature_group": FEATURE_GROUP_BY_NAME.get(STATE_FEATURE_COLUMNS[int(idx)], "Other"),
                "observed_z": round(float(scaled_vec[int(idx)]), 3),
                "predicted_z": round(float(one_step_pred_scaled[int(idx)]), 3),
                "residual_z": round(float(residual_z[int(idx)]), 3),
                "observed_raw": round(float(raw_vec[int(idx)]), 2),
                "predicted_raw": round(float(pred_raw_1step[int(idx)]), 2),
                "err_scale": round(float(scale[int(idx)]), 3),
                "scaled_err": round(float(scaled_abs_res[int(idx)]), 3),
            }
            for idx in top_idx
        ]

        active_score = p_div if is_benign_only else sup_prob
        severity = _classify_alert_severity(active_score, sess.threshold, z_div) if context_ready else None

        # Deduplicated alerting with cooldown windows & severity escalation
        triggered_alert = None
        if severity is not None:
            cooldown_ok = (step_idx - sess.last_alert_step) > sess.cooldown_windows
            escalated = (
                sess.last_alert_severity == "Statistical Anomaly"
                and severity == "Suspected Malicious Activity"
                and (step_idx - sess.last_alert_step) > 0
            )
            if cooldown_ok or escalated:
                top1 = top_residuals[0]
                alert_id = f"ALT-{sess.session_id[-4:].upper()}-W{step_idx:04d}"
                triggered_alert = {
                    "alert_id": alert_id,
                    "step": step_idx,
                    "timestamp": timestamp,
                    "score": round(active_score, 4),
                    "z_divergence": round(z_div, 4),
                    "threshold": round(sess.threshold, 4),
                    "severity": severity,
                    "top_feature": top1["feature"],
                    "feature_group": top1["feature_group"],
                    "observed_value": top1["observed_raw"],
                    "predicted_value": top1["predicted_raw"],
                    "residual": top1["residual_z"],
                    "model_key": sess.model_key,
                    "source_mode": sess.source_mode,
                    "status": "open",  # open | acknowledged | investigating | resolved | confirmed_attack
                    "ground_truth_label": gt_label if sess.source_mode != "external_ingest" else None,
                    "explanation": (
                        f"Forecast divergence p_div={active_score:.3f} (z={z_div:+.2f}) exceeded τ={sess.threshold:.2f}. "
                        f"Primary residual driver: {top1['feature']} [{top1['feature_group']}] "
                        f"(obs={top1['observed_raw']:.1f} vs pred={top1['predicted_raw']:.1f})."
                    ),
                    "top_residuals": top_residuals,
                    "shap_explanation": None,
                }
                sess.alerts.appendleft(triggered_alert)
                sess.last_alert_step = step_idx
                sess.last_alert_severity = severity
                if hist_arr is not None:
                    sess.alert_raw_store[alert_id] = {
                        "hist_seq": hist_arr.copy(),
                        "target_obs": scaled_vec.copy(),
                        "raw_vec": raw_vec.copy(),
                    }

        # Prune stale forecast buffer entries
        stale_keys = [k for k in sess.forecast_buffer if k < step_idx]
        for k in stale_keys:
            sess.forecast_buffer.pop(k, None)

        frame_payload = {
            "step": step_idx,
            "timestamp": timestamp,
            "subsegment_id": subseg,
            "context_ready": context_ready,
            "context_progress": f"{min(sess.subseg_contiguous_count, DEFAULT_SEQ_LEN)}/{DEFAULT_SEQ_LEN}",
            "source_mode": sess.source_mode,
            "model_key": sess.model_key,
            "horizon": sess.horizon,
            "observed_flow_count": round(float(raw_vec[0]), 2),
            "forecast_flow_count": round(max(0.0, float(pred_raw_1step[0])), 2),
            "packet_rate": round(float(raw_vec[11]), 2),
            "byte_rate": round(float(raw_vec[9]), 2),
            "fwd_packets": round(float(raw_vec[5]), 2),
            "bwd_packets": round(float(raw_vec[6]), 2),
            "raw_divergence": round(raw_div, 4),
            "world_model_z_div": round(z_div, 4),
            "world_model_p_div": round(p_div, 4),
            "benign_tail_pvalue": round(p_val, 4) if p_val is not None else None,
            "supervised_head_p_infil": round(sup_prob, 4),
            "active_score": round(active_score, 4),
            "threshold": round(sess.threshold, 4),
            "alert_triggered": triggered_alert is not None,
            "severity": severity,
            "ground_truth_attack": gt_attack,
            "ground_truth_label": gt_label,
            "observed_scaled": [round(float(v), 4) for v in scaled_vec],
            "predicted_scaled": [round(float(v), 4) for v in one_step_pred_scaled],
            "observed_raw": [round(float(v), 3) for v in raw_vec],
            "predicted_raw": [round(float(v), 3) for v in pred_raw_1step],
            "err_scale": [round(float(v), 4) for v in scale],
            "top_residuals": top_residuals,
            "future_forecast_horizon": future_horizon_raw,
        }
        sess.frames.append(frame_payload)

        if triggered_alert is not None:
            sess.append_log(
                category="ANOMALY",
                timestamp=timestamp,
                score=active_score,
                alert_id=triggered_alert["alert_id"],
                step_idx=step_idx,
                message=f"[{severity}] {triggered_alert['top_feature']} diverged (p={active_score:.3f}, z={z_div:+.2f})",
            )
        else:
            sess.append_log(
                category="MODEL_PREDICTION",
                timestamp=timestamp,
                score=active_score,
                step_idx=step_idx,
                message=(
                    f"w{step_idx}: obs={raw_vec[0]:.0f} flows/5s, pred={max(0.0, pred_raw_1step[0]):.0f}, score={active_score:.3f}"
                    if context_ready
                    else f"w{step_idx}: Warming 12-window context ({min(sess.subseg_contiguous_count, DEFAULT_SEQ_LEN)}/{DEFAULT_SEQ_LEN})"
                ),
            )

        if sess.source_mode != "external_ingest" and gt_attack == 1:
            sess.append_log(
                category="GROUND_TRUTH",
                timestamp=timestamp,
                step_idx=step_idx,
                message=f"Ground-truth dataset label on replay window w{step_idx}: {gt_label}",
            )

        event_bundle = {
            "session_id": sess.session_id,
            "status": sess.status,
            "frame": frame_payload,
            "alert": triggered_alert,
            "recent_logs": list(sess.event_log)[-5:],
        }
        sess.broadcast("analysis_event", event_bundle)
        return event_bundle

    def update_alert_status(self, session_id: str, alert_id: str, new_status: str) -> dict[str, Any]:
        allowed_statuses = {"open", "acknowledged", "investigating", "resolved", "confirmed_attack"}
        if new_status not in allowed_statuses:
            raise ValueError(f"Unsupported alert status '{new_status}'. Allowed: {sorted(allowed_statuses)}")
        sess = self._sessions[session_id]
        with sess.lock:
            for a in sess.alerts:
                if a["alert_id"] == alert_id:
                    a["status"] = new_status
                    sess.append_log(
                        category="SYSTEM",
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        alert_id=alert_id,
                        step_idx=a["step"],
                        message=f"Analyst marked alert {alert_id} as '{new_status}'.",
                    )
                    return a
        raise KeyError(f"Alert '{alert_id}' not found in session '{session_id}'.")

    def explain_alert(self, session_id: str, alert_id: str) -> dict[str, Any]:
        """Compute genuine on-demand SHAP attribution (or fallback cleanly to residual breakdown)."""
        sess = self._sessions[session_id]
        with sess.lock:
            alert_obj = next((a for a in sess.alerts if a["alert_id"] == alert_id), None)
            if alert_obj is None:
                raise KeyError(f"Alert '{alert_id}' not found.")
            if alert_obj.get("shap_explanation") is not None:
                return alert_obj["shap_explanation"]

            stored = sess.alert_raw_store.get(alert_id)
            if sess.model is None or stored is None or len(sess.history_scaled) < DEFAULT_SEQ_LEN:
                return {
                    "backend": "ResidualAttributionFallback",
                    "score_explained": "world_model_p_div",
                    "attribution_disclaimer": "Model-attribution evidence from forecast residuals (not causal proof).",
                    "top_features": alert_obj["top_residuals"],
                }

            hist_arr = stored["hist_seq"]
            target_obs = stored["target_obs"]
            raw_vec = stored["raw_vec"]
            bg_list = list(sess.history_scaled)
            if len(bg_list) >= DEFAULT_SEQ_LEN + 2:
                bg_seqs = np.stack(
                    [np.stack(bg_list[i : i + DEFAULT_SEQ_LEN], axis=0) for i in range(0, len(bg_list) - DEFAULT_SEQ_LEN, 2)],
                    axis=0,
                ).astype(np.float32)
            else:
                bg_seqs = np.repeat(hist_arr[np.newaxis, :, :], 4, axis=0)

            benign_only = AVAILABLE_MODELS[sess.model_key]["benign_only"]
            exp = WorldModelShapExplainer(sess.model, bg_seqs, benign_only=benign_only, seed=DEFAULT_SEED)
            shap_res = exp.explain_sample(
                hist_arr,
                top_k=5,
                kernel_nsamples=48,
                target_obs=target_obs if benign_only else None,
                raw_feature_values=raw_vec,
            )
            alert_obj["shap_explanation"] = shap_res
            return shap_res

    def snapshot(self, session_id: str) -> dict[str, Any]:
        sess = self._sessions[session_id]
        with sess.lock:
            return {
                "session_id": sess.session_id,
                "source_mode": sess.source_mode,
                "model_key": sess.model_key,
                "horizon": sess.horizon,
                "replay_day": sess.replay_day,
                "threshold": sess.threshold,
                "speed_ms": sess.speed_ms,
                "cooldown_windows": sess.cooldown_windows,
                "status": sess.status,
                "status_reason": sess.status_reason,
                "step_counter": sess.step_counter,
                "total_source_windows": int(len(sess.source_windows_df)) if sess.source_windows_df is not None else None,
                "source_cursor": sess.source_cursor,
                "frames": list(sess.frames),
                "alerts": list(sess.alerts),
                "event_log": list(sess.event_log),
            }
