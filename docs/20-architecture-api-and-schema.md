# Architecture, Feature Schema, FastAPI Inference & Provenance

## 1. 35-Dimensional 5-Second State Vector (`STATE_FEATURE_COLUMNS`)
1. **Flow Statistics (17)**: `flow_count`, `dst_port_nunique`, `well_known_port_frac`, `flow_duration_mean`, `flow_duration_max`, `tot_fwd_pkts_sum`, `tot_bwd_pkts_sum`, `totlen_fwd_bytes_sum`, `totlen_bwd_bytes_sum`, `flow_bytes_per_s_mean`, `flow_bytes_per_s_max`, `flow_pkts_per_s_mean`, `pkt_len_mean_avg`, `pkt_len_std_avg`, `down_up_ratio_mean`, `active_mean_avg`, `idle_mean_avg`.
2. **TCP Flags (7)**: `fin_flag_cnt_sum`, `syn_flag_cnt_sum`, `rst_flag_cnt_sum`, `psh_flag_cnt_sum`, `ack_flag_cnt_sum`, `urg_flag_cnt_sum`, `syn_ack_ratio`.
3. **Timing / IAT Statistics (8)**: `flow_iat_mean_avg`, `flow_iat_std_avg`, `flow_iat_max_max`, `flow_iat_min_min`, `fwd_iat_mean_avg`, `fwd_iat_std_avg`, `bwd_iat_mean_avg`, `bwd_iat_std_avg`.
4. **Protocol Indicators (3)**: `proto_tcp`, `proto_udp`, `proto_other` (binary one-hot passthrough).

Continuous features undergo train-median imputation -> `sign(x) * log1p(|x|)` -> train-only `(x - mean) / std` clipped to `[-5.0, 5.0]`.

## 2. Inference & Research REST API (`scripts/run_api.py`, Port 8000)
- `GET /health` & `GET /api/health` — Backend readiness, checkpoints (`k3`, `k5`, `supervised_k5`), scaler status, cached runs.
- `GET /api/v1/model-info` — Checkpoint configurations, SHA-256 hashes, calibrated thresholds.
- `GET /api/v1/datasets` — Processed split availability, CTU-13 status/compatibility report, P2 PCAP compatibility summary.
- `GET /api/v1/schema-template.csv` — Downloadable CIC-IDS-2018-compatible CSV template.
- `POST /api/v1/inference/csv` — Validated CSV upload (`<=25 MB`), schema/null/inf/duplicate/chronological check, fixed training scaler transform, K=3/K=5 World Model + Persistence rollout, distinct score types (`raw_divergence`, `world_model_z_div`, `world_model_p_div`, `benign_tail_pvalue`, `supervised_head_p_infil`).
- `GET /api/v1/runs/{run_id}` / `/frames` / `/metrics` — Typed run summaries, frames, state vectors, and labeled metrics.
- `GET /api/v1/runs/{run_id}/explanations/{window_id}` — Event-specific SHAP explanation (`DeepExplainer` with `KernelExplainer` fallback) directly on the requested window and detector score.
- `POST /api/v1/runs/{run_id}/threshold-analysis` — What-if threshold sensitivity metrics and curve.
- `POST /api/v1/experiments/run` — Reproducible Experiment Workbench execution across detectors, horizons, policies, prevalence, calibration, and feature-group masking.
- `POST /api/v1/provenance/verify` — Recomputes SHA-256 digests against `artifacts/reports/experiment_manifest.json` (`INTEGRITY VERIFIED` / `INTEGRITY CHECK FAILED`).

## 3. Reproducing Add-On Research Reports
```powershell
.\.venv\Scripts\python.exe scripts/run_research_addons.py
.\.venv\Scripts\python.exe scripts/export_ui_data.py
```

## 4. Security, Privacy & PCAP Scope
- **No arbitrary paths**: File-reading APIs operate strictly on in-memory validated uploads (`run_id`) or configured artifact directories.
- **Passwords & Tokens**: Web portal passwords are salted `PBKDF2-SHA256` (`120_000` rounds) in `artifacts/users.db` (excluded from Git/archives); signed tokens use `itsdangerous.URLSafeTimedSerializer`.
- **Optional P2 PCAP Extension**: Inspected via `world_model_ids_net.data.pcap_extension.inspect_pcap_support()`. Raw packets cannot feed the 35-dim model directly without verified bidirectional CICFlowMeter flow assembly.
