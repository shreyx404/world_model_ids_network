"""FastAPI backend for World Model IDS (auth, v1 CSV-to-inference, SHAP, workbench, provenance)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from pydantic import BaseModel, Field

from world_model_ids_net.config import CROSSWALK_PATH, DEFAULT_SEQ_LEN, DEFAULT_WINDOW_SECONDS, PROCESSED_DIR, REPORTS_DIR
from world_model_ids_net.data.ctu13_loader import discover_ctu13_files, get_ctu13_compatibility_report
from world_model_ids_net.data.pcap_extension import inspect_pcap_support
from world_model_ids_net.inference_service import (
    InferenceRunStore,
    _sample_schema_template_csv,
    compute_run_threshold_whatif,
    compute_run_window_shap,
    run_csv_inference_pipeline,
    run_workbench_experiment,
)
from world_model_ids_net.models.world_model import LSTMWorldModel
from world_model_ids_net.reproducibility import (
    FEATURE_SCHEMA_VERSION,
    build_experiment_manifest,
    compute_schema_sha256,
    compute_sha256,
    verify_experiment_manifest,
)
from world_model_ids_net.streaming_service import LiveStreamEngine

ARTIFACTS_DIR = Path("artifacts")
AUTH_DB_PATH = ARTIFACTS_DIR / "users.db"
SECRET_KEY_PATH = ARTIFACTS_DIR / ".api_secret"
SCALER_PATH = PROCESSED_DIR / "scaler_5s.npz"
CKPT_DIR = ARTIFACTS_DIR / "checkpoints"
MODEL_K5_PATH = CKPT_DIR / "world_model_benign_k5.pt"
MODEL_K3_PATH = CKPT_DIR / "world_model_benign_k3.pt"
MODEL_SUP_K5_PATH = CKPT_DIR / "world_model_supervised_k5.pt"

TOKEN_MAX_AGE_SECONDS = 60 * 60 * 24  # 24 hours


def _load_or_create_secret(secret_path: Path = SECRET_KEY_PATH) -> str:
    env_secret = os.environ.get("WM_IDS_SECRET")
    if env_secret:
        return env_secret
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    if secret_path.exists():
        return secret_path.read_text(encoding="utf-8").strip()
    token = secrets.token_hex(32)
    secret_path.write_text(token, encoding="utf-8")
    return token


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return salt.hex(), digest.hex()


def _verify_password(password: str, salt_hex: str, expected_hex: str) -> bool:
    _, computed_hex = _hash_password(password, salt_hex)
    return hmac.compare_digest(computed_hex, expected_hex)


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                identifier TEXT NOT NULL UNIQUE,
                salt_hex TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


class AuthPayload(BaseModel):
    identifier: str = Field(..., min_length=3, max_length=128)
    password: str = Field(..., min_length=6, max_length=256)


class ForgotPayload(BaseModel):
    identifier: str = Field(..., min_length=1, max_length=128)


class ThresholdAnalysisRequest(BaseModel):
    threshold: float = Field(..., ge=0.0, le=1.0)
    score_key: Literal["world_model_p_div", "supervised_head_p_infil", "persistence_p_div"] = "world_model_p_div"


class ExperimentRunRequest(BaseModel):
    horizon: Literal[3, 5] = 5
    detector: Literal[
        "world_model_benign",
        "world_model_supervised",
        "persistence",
        "logistic_regression",
        "plain_lstm",
    ] = "world_model_benign"
    threshold_policy: Literal[
        "original_calibrated",
        "validation_macro_f1_optimal",
        "validation_low_fpr_2pct",
        "custom",
    ] = "original_calibrated"
    custom_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    prevalence: float = Field(default=1.0, ge=0.01, le=1.0)
    calibration: Literal["none", "platt", "isotonic"] = "none"
    feature_group: Literal[
        "all",
        "Flow Statistics",
        "TCP Flags",
        "Timing / IAT Statistics",
        "Protocol Indicators",
    ] = "all"
    day_filter: str = Field(default="all", max_length=64)


class StreamSessionCreateRequest(BaseModel):
    source_mode: Literal["dataset_replay", "demo_synthetic", "external_ingest"] = "dataset_replay"
    model_key: Literal["world_model_benign_k5", "world_model_benign_k3", "world_model_supervised_k5"] = "world_model_benign_k5"
    horizon: Literal[3, 5] | None = None
    replay_day: str = Field(default="all", max_length=64)
    threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    speed_ms: int = Field(default=400, ge=100, le=3000)
    cooldown_windows: int = Field(default=3, ge=0, le=20)


class StreamControlRequest(BaseModel):
    action: Literal["start", "pause", "resume", "stop", "reset", "step", "seek", "update_config"]
    model_key: Literal["world_model_benign_k5", "world_model_benign_k3", "world_model_supervised_k5"] | None = None
    source_mode: Literal["dataset_replay", "demo_synthetic", "external_ingest"] | None = None
    replay_day: str | None = Field(default=None, max_length=64)
    threshold: float | None = Field(default=None, ge=0.05, le=0.95)
    speed_ms: int | None = Field(default=None, ge=100, le=3000)
    cooldown_windows: int | None = Field(default=None, ge=0, le=20)
    seek_index: int | None = Field(default=None, ge=0)


class StreamAlertUpdateRequest(BaseModel):
    status: Literal["open", "acknowledged", "investigating", "resolved", "confirmed_attack"]


def create_app(
    *,
    db_path: Path = AUTH_DB_PATH,
    secret_path: Path = SECRET_KEY_PATH,
    scaler_path: Path = SCALER_PATH,
    model_k5_path: Path = MODEL_K5_PATH,
    model_k3_path: Path = MODEL_K3_PATH,
    ckpt_dir: Path = CKPT_DIR,
    processed_dir: Path = PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
    samples_dir: Path = Path("data/samples"),
) -> FastAPI:
    app = FastAPI(title="World Model IDS Research & Inference API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:4173",
            "http://localhost:4173",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _init_db(db_path)
    serializer = URLSafeTimedSerializer(_load_or_create_secret(secret_path), salt="wm-ids-auth")
    run_store = InferenceRunStore(max_runs=20)
    stream_engine = LiveStreamEngine(
        ckpt_dir=ckpt_dir,
        processed_dir=processed_dir,
        samples_dir=samples_dir,
    )
    stream_tasks: dict[str, asyncio.Task[None]] = {}
    last_error_msg: dict[str, str | None] = {"value": None}

    async def _pump_stream_session(session_id: str) -> None:
        while True:
            sess = stream_engine.get_session(session_id)
            if sess is None or sess.status != "running":
                return
            if sess.source_mode == "external_ingest":
                await asyncio.sleep(0.5)
                continue
            await asyncio.to_thread(stream_engine.step_next, session_id)
            sess_after = stream_engine.get_session(session_id)
            if sess_after is None or sess_after.status != "running":
                return
            await asyncio.sleep(sess_after.speed_ms / 1000.0)

    def _health_payload() -> dict[str, Any]:
        with sqlite3.connect(db_path) as conn:
            user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        return {
            "status": "ok",
            "backend_api_connected": True,
            "scaler_ready": scaler_path.exists(),
            "models_ready": {
                "k3": model_k3_path.exists(),
                "k5": model_k5_path.exists(),
                "supervised_k5": (ckpt_dir / "world_model_supervised_k5.pt").exists(),
            },
            "registered_users": int(user_count),
            "cached_runs": len(run_store.list_runs()),
            "last_error": last_error_msg["value"],
        }

    @app.get("/health")
    def health_root() -> dict[str, Any]:
        return _health_payload()

    @app.get("/api/health")
    def health_api() -> dict[str, Any]:
        return _health_payload()

    @app.post("/api/auth/register")
    def register(body: AuthPayload) -> dict[str, Any]:
        ident = body.identifier.strip().lower()
        salt_hex, pw_hash = _hash_password(body.password)
        try:
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "INSERT INTO users (identifier, salt_hex, password_hash) VALUES (?, ?, ?)",
                    (ident, salt_hex, pw_hash),
                )
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="Account already exists for this identifier.") from exc

        token = serializer.dumps({"sub": ident})
        return {"identifier": ident, "token": token, "auth_type": "sqlite_pbkdf2"}

    @app.post("/api/auth/login")
    def login(body: AuthPayload) -> dict[str, Any]:
        ident = body.identifier.strip().lower()
        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT salt_hex, password_hash FROM users WHERE identifier = ?",
                (ident,),
            ).fetchone()
        if row is None or not _verify_password(body.password, row[0], row[1]):
            raise HTTPException(status_code=401, detail="Invalid operator credentials or unregistered account.")

        token = serializer.dumps({"sub": ident})
        return {"identifier": ident, "token": token, "auth_type": "sqlite_pbkdf2"}

    @app.get("/api/auth/me")
    def me(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Missing bearer token.")
        raw_token = authorization.split(" ", 1)[1].strip()
        try:
            data = serializer.loads(raw_token, max_age=TOKEN_MAX_AGE_SECONDS)
        except (BadSignature, SignatureExpired) as exc:
            raise HTTPException(status_code=401, detail="Invalid or expired session token.") from exc
        return {"identifier": data["sub"], "authenticated": True}

    @app.post("/api/auth/forgot")
    def forgot_password(body: ForgotPayload) -> dict[str, Any]:
        ident = body.identifier.strip().lower()
        with sqlite3.connect(db_path) as conn:
            row = conn.execute("SELECT 1 FROM users WHERE identifier = ?", (ident,)).fetchone()
        return {
            "accepted": True,
            "registered": row is not None,
            "message": (
                f"Account verified for '{ident}'. Contact local node admin or re-register a new operator handle if keys were rotated."
                if row is not None
                else f"No local account registered under '{ident}'. Use Create Account to register an operator."
            ),
        }

    # --- V1 Model Info, Datasets & Schema Template ---

    @app.get("/api/v1/model-info")
    def model_info() -> dict[str, Any]:
        models: dict[str, Any] = {}
        for key, path in (
            ("world_model_benign_k3", model_k3_path),
            ("world_model_benign_k5", model_k5_path),
            ("world_model_supervised_k5", ckpt_dir / "world_model_supervised_k5.pt"),
        ):
            if path.exists():
                m = LSTMWorldModel.load_checkpoint(path, map_location="cpu")
                models[key] = {
                    "available": True,
                    "path": path.as_posix(),
                    "sha256": compute_sha256(path),
                    "config": m.cfg.to_dict(),
                    "threshold": round(float(m.decision_threshold.item()), 4),
                    "benign_div_mean": round(float(m.benign_div_mean.item()), 4),
                    "benign_div_std": round(float(m.benign_div_std.item()), 4),
                }
            else:
                models[key] = {"available": False, "path": path.as_posix()}

        return {
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_schema_sha256": compute_schema_sha256(),
            "scaler": {
                "available": scaler_path.exists(),
                "path": scaler_path.as_posix(),
                "sha256": compute_sha256(scaler_path) if scaler_path.exists() else None,
            },
            "window_seconds": DEFAULT_WINDOW_SECONDS,
            "seq_len": DEFAULT_SEQ_LEN,
            "models": models,
        }

    @app.get("/api/v1/datasets")
    def datasets_info() -> dict[str, Any]:
        ctu_files = discover_ctu13_files()
        return {
            "primary_dataset": "CSE-CIC-IDS2018",
            "processed_splits": {
                name: (processed_dir / f"windows_{DEFAULT_WINDOW_SECONDS}s_{name}.csv").exists()
                for name in ("train", "val", "test")
            },
            "ctu13": {
                "status": "ready" if ctu_files else "pending",
                "status_banner": "READY" if ctu_files else "DATASET NOT PROVIDED — EVALUATION PENDING",
                "files": [f.name for f in ctu_files],
                "compatibility": get_ctu13_compatibility_report(),
            },
            "pcap_extension": inspect_pcap_support(),
            "uploaded_runs": run_store.list_runs(),
        }

    @app.get("/api/v1/schema-template.csv")
    def schema_template() -> Response:
        csv_text = _sample_schema_template_csv()
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="cicids2018_schema_template.csv"'},
        )

    # --- V1 CSV-to-Inference & Legacy Analyze Endpoint ---

    @app.post("/api/v1/inference/csv")
    async def inference_csv(
        file: UploadFile = File(...),
        horizon: int = Form(default=5),
    ) -> dict[str, Any]:
        content = await file.read()
        try:
            payload, meta = run_csv_inference_pipeline(
                content,
                file.filename or "upload.csv",
                horizon=int(horizon),
                scaler_path=scaler_path,
                ckpt_dir=ckpt_dir,
                processed_dir=processed_dir,
                crosswalk_path=CROSSWALK_PATH,
            )
        except ValueError as exc:
            last_error_msg["value"] = str(exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if payload is None:
            detail_msg = meta.get("detail") or "; ".join(meta.get("validation", {}).get("errors", [])) or "Validation failed."
            last_error_msg["value"] = detail_msg
            raise HTTPException(
                status_code=int(meta.get("status_code", 422)),
                detail={"message": detail_msg, "validation": meta.get("validation")},
            )

        run_store.put(payload["run_id"], payload)
        last_error_msg["value"] = None
        return {k: v for k, v in payload.items() if k != "_internal"}

    @app.post("/api/analyze-csv")
    async def analyze_csv_legacy(file: UploadFile = File(...)) -> dict[str, Any]:
        """Backwards-compatible CSV analyzer returning compact summary + scored windows."""
        content = await file.read()
        payload, meta = run_csv_inference_pipeline(
            content,
            file.filename or "upload.csv",
            horizon=5,
            scaler_path=scaler_path,
            ckpt_dir=ckpt_dir,
            processed_dir=processed_dir,
            crosswalk_path=CROSSWALK_PATH,
        )
        if payload is None:
            detail_msg = meta.get("detail") or "; ".join(meta.get("validation", {}).get("errors", [])) or "Invalid CSV."
            raise HTTPException(status_code=int(meta.get("status_code", 422)), detail=detail_msg)
        run_store.put(payload["run_id"], payload)
        summary = payload["summary"]
        return {
            "run_id": payload["run_id"],
            "filename": payload["validation"]["filename"],
            "flows_loaded": summary["flows_loaded"],
            "windows_built": summary["windows_built"],
            "scored_windows": summary["scored_windows"],
            "alert_count": summary["alert_count"],
            "threshold": summary["threshold"],
            "feature_dim": summary["feature_dim"],
            "windows": [
                {
                    "window_idx": f["window_idx"],
                    "timestamp": f["timestamp"],
                    "flow_count": f["observed_flow_count"],
                    "p_divergence": f["world_model_p_div"],
                    "z_divergence": f["world_model_z_div"],
                    "alert": bool(f["world_model_alert"]),
                    "label": f["ground_truth_label"],
                }
                for f in payload["frames"][:200]
            ],
        }

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        payload = run_store.get(run_id)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Inference run '{run_id}' not found.")
        return {k: v for k, v in payload.items() if k not in {"_internal", "frames"}}

    @app.get("/api/v1/runs/{run_id}/frames")
    def get_run_frames(run_id: str) -> dict[str, Any]:
        payload = run_store.get(run_id)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Inference run '{run_id}' not found.")
        return {
            "run_id": run_id,
            "horizon": payload["horizon"],
            "n_frames": len(payload["frames"]),
            "frames": payload["frames"],
        }

    @app.get("/api/v1/runs/{run_id}/metrics")
    def get_run_metrics(run_id: str) -> dict[str, Any]:
        payload = run_store.get(run_id)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Inference run '{run_id}' not found.")
        return {
            "run_id": run_id,
            "ground_truth_available": payload["validation"]["ground_truth_available"],
            "summary": payload["summary"],
            "metrics": payload["metrics"],
        }

    @app.get("/api/v1/runs/{run_id}/explanations/{window_id}")
    def get_run_window_explanation(
        run_id: str,
        window_id: int,
        detector: Literal["world_model_benign", "world_model_supervised"] = "world_model_benign",
    ) -> dict[str, Any]:
        payload = run_store.get(run_id)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Inference run '{run_id}' not found.")
        try:
            return compute_run_window_shap(payload, window_id, detector=detector)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/runs/{run_id}/threshold-analysis")
    def run_threshold_analysis(run_id: str, body: ThresholdAnalysisRequest) -> dict[str, Any]:
        payload = run_store.get(run_id)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Inference run '{run_id}' not found.")
        return compute_run_threshold_whatif(
            payload["frames"],
            threshold=body.threshold,
            score_key=body.score_key,
            window_seconds=payload["window_seconds"],
        )

    # --- V1 Experiment Workbench & Artifact Provenance ---

    @app.post("/api/v1/experiments/run")
    def api_run_experiment(body: ExperimentRunRequest) -> dict[str, Any]:
        try:
            return run_workbench_experiment(
                horizon=body.horizon,
                detector=body.detector,
                threshold_policy=body.threshold_policy,
                custom_threshold=body.custom_threshold,
                prevalence=body.prevalence,
                calibration=body.calibration,
                feature_group=body.feature_group,
                day_filter=body.day_filter,
                processed_dir=processed_dir,
                ckpt_dir=ckpt_dir,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/provenance/verify")
    def api_verify_provenance() -> dict[str, Any]:
        manifest_path = reports_dir / "experiment_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = build_experiment_manifest()
        return {
            "manifest_source": manifest_path.as_posix() if manifest_path.exists() else "generated_on_demand",
            "experiment_id": manifest.get("experiment_id"),
            "verification": verify_experiment_manifest(manifest),
        }

    # --- V1 Real-Time Streaming Monitoring & Forecasting (SSE + Ingest) ---

    @app.get("/api/v1/stream/catalog")
    def api_stream_catalog() -> dict[str, Any]:
        return stream_engine.catalog()

    @app.post("/api/v1/stream/sessions")
    def api_create_stream_session(body: StreamSessionCreateRequest) -> dict[str, Any]:
        try:
            sess = stream_engine.create_session(
                source_mode=body.source_mode,
                model_key=body.model_key,
                horizon=body.horizon,
                replay_day=body.replay_day,
                threshold=body.threshold,
                speed_ms=body.speed_ms,
                cooldown_windows=body.cooldown_windows,
            )
            return stream_engine.snapshot(sess.session_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/stream/sessions/{session_id}/snapshot")
    def api_stream_snapshot(session_id: str) -> dict[str, Any]:
        sess = stream_engine.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Stream session '{session_id}' not found.")
        return stream_engine.snapshot(session_id)

    @app.post("/api/v1/stream/sessions/{session_id}/control")
    async def api_stream_control(session_id: str, body: StreamControlRequest) -> dict[str, Any]:
        sess = stream_engine.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Stream session '{session_id}' not found.")

        try:
            if body.action in ("start", "resume"):
                if sess.status in ("model_unavailable", "source_unavailable"):
                    raise HTTPException(status_code=503, detail=sess.status_reason or "Model or source unavailable.")
                sess.status = "running"
                existing = stream_tasks.get(session_id)
                if existing is None or existing.done():
                    stream_tasks[session_id] = asyncio.create_task(_pump_stream_session(session_id))
                sess.broadcast("session_state", stream_engine.snapshot(session_id))
            elif body.action == "pause":
                sess.status = "paused"
                sess.broadcast("session_state", stream_engine.snapshot(session_id))
            elif body.action == "stop":
                sess.status = "stopped"
                task = stream_tasks.pop(session_id, None)
                if task and not task.done():
                    task.cancel()
                sess.broadcast("session_state", stream_engine.snapshot(session_id))
            elif body.action == "reset":
                task = stream_tasks.pop(session_id, None)
                if task and not task.done():
                    task.cancel()
                stream_engine.reset_session(session_id)
            elif body.action == "step":
                if sess.status in ("model_unavailable", "source_unavailable"):
                    raise HTTPException(status_code=503, detail=sess.status_reason or "Unavailable.")
                await asyncio.to_thread(stream_engine.step_next, session_id)
            elif body.action == "seek":
                if body.seek_index is None:
                    raise HTTPException(status_code=422, detail="seek_index required for seek action.")
                stream_engine.seek_replay(session_id, body.seek_index)
            elif body.action == "update_config":
                stream_engine.switch_model_and_config(
                    session_id,
                    model_key=body.model_key,
                    source_mode=body.source_mode,
                    replay_day=body.replay_day,
                    threshold=body.threshold,
                    speed_ms=body.speed_ms,
                    cooldown_windows=body.cooldown_windows,
                )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return stream_engine.snapshot(session_id)

    @app.post("/api/v1/stream/sessions/{session_id}/ingest")
    async def api_stream_ingest(session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sess = stream_engine.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Stream session '{session_id}' not found.")
        try:
            events = await asyncio.to_thread(stream_engine.ingest_external_payload, session_id, payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"ingested": len(events), "events": events}

    @app.get("/api/v1/stream/sessions/{session_id}/events")
    async def api_stream_events(session_id: str) -> StreamingResponse:
        sess = stream_engine.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Stream session '{session_id}' not found.")

        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        sess.subscribers.append(q)

        async def _event_gen():
            try:
                init_snap = json.dumps(stream_engine.snapshot(session_id))
                yield f"event: session_state\ndata: {init_snap}\n\n"
                while True:
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=10.0)
                        ev_type = msg.get("type", "analysis_event")
                        ev_data = json.dumps(msg.get("data", {}))
                        yield f"event: {ev_type}\ndata: {ev_data}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                if q in sess.subscribers:
                    sess.subscribers.remove(q)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/v1/stream/sessions/{session_id}/alerts/{alert_id}")
    def api_update_stream_alert(session_id: str, alert_id: str, body: StreamAlertUpdateRequest) -> dict[str, Any]:
        sess = stream_engine.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Stream session '{session_id}' not found.")
        try:
            return stream_engine.update_alert_status(session_id, alert_id, body.status)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/stream/sessions/{session_id}/alerts/{alert_id}/explain")
    async def api_explain_stream_alert(session_id: str, alert_id: str) -> dict[str, Any]:
        sess = stream_engine.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail=f"Stream session '{session_id}' not found.")
        try:
            return await asyncio.to_thread(stream_engine.explain_alert, session_id, alert_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()

