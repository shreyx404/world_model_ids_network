"""API integration tests for FastAPI authentication, v1 CSV inference, SHAP, workbench, and provenance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from world_model_ids_net.api import create_app


def _make_sample_csv(path: Path, n_rows: int = 90) -> None:
    ts_list = pd.date_range("2018-03-01 10:00:00", periods=n_rows, freq="1s")
    df = pd.DataFrame(
        {
            "Dst Port": [22 if i >= 55 else (80 if i % 2 == 0 else 443) for i in range(n_rows)],
            "Protocol": [6] * n_rows,
            "Timestamp": ts_list.strftime("%d/%m/%Y %H:%M:%S"),
            "Flow Duration": [12000 + i * 50 for i in range(n_rows)],
            "Tot Fwd Pkts": [20 if i >= 55 else 4 for i in range(n_rows)],
            "Tot Bwd Pkts": [3] * n_rows,
            "TotLen Fwd Pkts": [1800 if i >= 55 else 420 for i in range(n_rows)],
            "TotLen Bwd Pkts": [310] * n_rows,
            "Flow Byts/s": [25000.0 if i >= 55 else 1500.0 for i in range(n_rows)],
            "Flow Pkts/s": [200.0 if i >= 55 else 12.0 for i in range(n_rows)],
            "Flow IAT Mean": [200.0] * n_rows,
            "Flow IAT Std": [45.0] * n_rows,
            "Flow IAT Max": [500.0] * n_rows,
            "Flow IAT Min": [10.0] * n_rows,
            "Fwd IAT Mean": [180.0] * n_rows,
            "Fwd IAT Std": [30.0] * n_rows,
            "Bwd IAT Mean": [190.0] * n_rows,
            "Bwd IAT Std": [32.0] * n_rows,
            "Pkt Len Mean": [90.0] * n_rows,
            "Pkt Len Std": [22.0] * n_rows,
            "FIN Flag Cnt": [1] * n_rows,
            "SYN Flag Cnt": [4 if i >= 55 else 1 for i in range(n_rows)],
            "RST Flag Cnt": [0] * n_rows,
            "PSH Flag Cnt": [1] * n_rows,
            "ACK Flag Cnt": [2] * n_rows,
            "URG Flag Cnt": [0] * n_rows,
            "Down/Up Ratio": [1.0] * n_rows,
            "Active Mean": [100.0] * n_rows,
            "Idle Mean": [250.0] * n_rows,
            "Label": ["SSH-Bruteforce" if i >= 55 else "Benign" for i in range(n_rows)],
        }
    )
    df.to_csv(path, index=False)


def test_api_auth_flow_and_health(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "users.db",
        secret_path=tmp_path / ".secret",
    )
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    assert res_health.json()["backend_api_connected"] is True

    # Unregistered login rejected
    res_bad = client.post("/api/auth/login", json={"identifier": "alice@obs.org", "password": "secret123"})
    assert res_bad.status_code == 401

    # Register + duplicate rejection + valid login + /me + forgot
    res_reg = client.post("/api/auth/register", json={"identifier": "alice@obs.org", "password": "secret123"})
    assert res_reg.status_code == 200
    token = res_reg.json()["token"]

    res_dup = client.post("/api/auth/register", json={"identifier": "alice@obs.org", "password": "secret123"})
    assert res_dup.status_code == 409

    res_login = client.post("/api/auth/login", json={"identifier": "alice@obs.org", "password": "secret123"})
    assert res_login.status_code == 200

    res_me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert res_me.status_code == 200
    assert res_me.json()["identifier"] == "alice@obs.org"

    res_forgot = client.post("/api/auth/forgot", json={"identifier": "alice@obs.org"})
    assert res_forgot.status_code == 200
    assert res_forgot.json()["registered"] is True


def test_api_v1_inference_shap_workbench_and_provenance(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "users.db",
        secret_path=tmp_path / ".secret",
    )
    client = TestClient(app)

    assert client.get("/api/v1/model-info").status_code == 200
    assert client.get("/api/v1/datasets").status_code == 200
    tmpl = client.get("/api/v1/schema-template.csv")
    assert tmpl.status_code == 200
    assert "Dst Port" in tmpl.text

    # Reject incompatible CSV
    bad = client.post(
        "/api/v1/inference/csv",
        files={"file": ("bad.csv", b"Dst Port,Protocol\n80,6\n", "text/csv")},
        data={"horizon": "5"},
    )
    assert bad.status_code == 422

    if not Path("data/processed/scaler_5s.npz").exists() or not Path("artifacts/checkpoints/world_model_benign_k5.pt").exists():
        return

    csv_path = tmp_path / "sample_flows.csv"
    _make_sample_csv(csv_path, n_rows=90)
    with csv_path.open("rb") as f:
        res_v1 = client.post("/api/v1/inference/csv", files={"file": ("sample_flows.csv", f, "text/csv")}, data={"horizon": "3"})
    assert res_v1.status_code == 200
    run_obj = res_v1.json()
    run_id = run_obj["run_id"]
    assert run_obj["horizon"] == 3
    assert run_obj["summary"]["scored_windows"] > 0

    assert client.get(f"/api/v1/runs/{run_id}").status_code == 200
    assert client.get(f"/api/v1/runs/{run_id}/frames").status_code == 200
    assert client.get(f"/api/v1/runs/{run_id}/metrics").status_code == 200

    res_exp = client.get(f"/api/v1/runs/{run_id}/explanations/0?detector=world_model_benign")
    assert res_exp.status_code == 200
    assert len(res_exp.json()["top_features"]) == 5

    res_thr = client.post(f"/api/v1/runs/{run_id}/threshold-analysis", json={"threshold": 0.4})
    assert res_thr.status_code == 200
    assert res_thr.json()["label"] == "WHAT-IF DETECTOR SIMULATION"

    # Workbench & Provenance
    res_wb = client.post(
        "/api/v1/experiments/run",
        json={"horizon": 5, "detector": "world_model_benign", "threshold_policy": "original_calibrated", "prevalence": 1.0},
    )
    assert res_wb.status_code == 200
    assert res_wb.json()["metrics"]["roc_auc"] > 0.5

    res_prov = client.post("/api/v1/provenance/verify")
    assert res_prov.status_code == 200
    assert res_prov.json()["verification"]["status"] == "INTEGRITY VERIFIED"


def test_api_v1_streaming_endpoints(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "users.db",
        secret_path=tmp_path / ".secret",
    )
    client = TestClient(app)

    res_cat = client.get("/api/v1/stream/catalog")
    assert res_cat.status_code == 200
    cat = res_cat.json()
    assert "models" in cat and "sources" in cat and len(cat["features"]) == 35

    if not Path("data/processed/scaler_5s.npz").exists() or not Path("artifacts/checkpoints/world_model_benign_k5.pt").exists():
        return

    res_sess = client.post(
        "/api/v1/stream/sessions",
        json={"source_mode": "dataset_replay", "model_key": "world_model_benign_k5", "cooldown_windows": 3},
    )
    assert res_sess.status_code == 200
    sid = res_sess.json()["session_id"]

    # Control: update threshold low & step forward 14 windows
    res_cfg = client.post(
        f"/api/v1/stream/sessions/{sid}/control",
        json={"action": "update_config", "threshold": 0.05},
    )
    assert res_cfg.status_code == 200

    for _ in range(14):
        res_step = client.post(f"/api/v1/stream/sessions/{sid}/control", json={"action": "step"})
        assert res_step.status_code == 200

    snap = client.get(f"/api/v1/stream/sessions/{sid}/snapshot").json()
    assert snap["step_counter"] == 14
    assert snap["frames"][-1]["context_ready"] is True

    # Alert triage + SHAP explanation if alert triggered
    if snap["alerts"]:
        aid = snap["alerts"][0]["alert_id"]
        res_exp = client.get(f"/api/v1/stream/sessions/{sid}/alerts/{aid}/explain")
        assert res_exp.status_code == 200
        assert len(res_exp.json()["top_features"]) == 5

        res_ack = client.post(f"/api/v1/stream/sessions/{sid}/alerts/{aid}", json={"status": "acknowledged"})
        assert res_ack.status_code == 200
        assert res_ack.json()["status"] == "acknowledged"

    # External ingest validation (422 invalid + 200 valid 35-dim window)
    res_bad = client.post(
        f"/api/v1/stream/sessions/{sid}/ingest",
        json={"window": {"flow_count": 10}},
    )
    assert res_bad.status_code == 422

    full_win = {feat: (42.0 if feat == "flow_count" else 0.0) for feat in cat["features"]}
    res_ok = client.post(f"/api/v1/stream/sessions/{sid}/ingest", json={"window": full_win})
    assert res_ok.status_code == 200
    assert res_ok.json()["ingested"] == 1

    # Pause & reset lifecycle
    assert client.post(f"/api/v1/stream/sessions/{sid}/control", json={"action": "pause"}).json()["status"] == "paused"
    assert client.post(f"/api/v1/stream/sessions/{sid}/control", json={"action": "reset"}).json()["step_counter"] == 0
