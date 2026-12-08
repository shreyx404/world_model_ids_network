# Model Card — World Model IDS (Network)

## Model Overview
- **Model Name**: Benign-Only LSTM World Model (`K=3` / `15s` and `K=5` / `25s` horizons)
- **Architecture**: 1-layer LSTM encoder-decoder (`hidden_dim=32`, `input_dim=35`, `seq_len=12` 5-second windows = 60s history)
- **Headline Variant**: Benign-only anomaly detector trained strictly on benign traffic (`L_forecast`, weighted Huber forecast loss) and scored via standardized trajectory divergence (`z_div`, `p_divergence`, plus empirical benign-tail anomaly p-value).
- **Secondary Variant**: `World Model + supervised head` (separate checkpoint `world_model_supervised_k5.pt`) retained for comparison only; exhibits poor generalization under multi-day shift and is never presented as the primary detector.

## Intended Use & Honest Framing
- **Intended Use**: Early, explainable anomaly detection in aggregated flow telemetry (CIC-IDS-2018 schema) and security research replay analysis.
- **Not Intended For**: Autonomous blocking/quarantine without analyst verification, pre-attack prophecy before malicious flows exist, or drop-in deployment across unseen networks without recalibrating thresholds.

## Training Data & Leakage Controls
- **Dataset**: CSE-CIC-IDS2018 sampled splits (119,994 flows across Wednesday-14-02-2018, Thursday-01-03-2018, Friday-02-03-2018; 1,228 five-second windows).
- **Preprocessing**: Median imputation + `signed_log1p` + train-only z-score normalization (`scaler_5s.npz`) with `±5.0` clipping. Validation and uploaded CSV traffic NEVER refit the scaler.
- **Ground-Truth Label Isolation**: The `Label` column is used strictly for post-hoc evaluation metrics and never enters the 35-dim input vector `X`.

## Benchmark Metrics (`phase3_evaluation_report.json`)
- Full test split (`272` windows: `82` benign, `190` attack):
  - `World Model (benign-only, K=5)`: ROC-AUC `0.7072`, PR-AUC `0.8410`, Macro-F1 `0.3228`, Precision `0.9444`, Recall `0.0895`, FPR `0.0122` (`8.78 FA/hr`).
  - `Persistence`: ROC-AUC `0.6536`, PR-AUC `0.8142`, Macro-F1 `0.4226`, Precision `0.9091`, Recall `0.2105`, FPR `0.0488` (`35.12 FA/hr`).
  - `Logistic Regression`: ROC-AUC `0.3227`, PR-AUC `0.6395`, Macro-F1 `0.3062`.

## Known Limitations
1. **Cross-day threshold drift**: Pooled threshold FPR shifts across capture days (`fpr_drift_span_across_days` documented in `phase3_evaluation_report.json`).
2. **Low-prevalence sensitivity**: At 5% prevalence (`4` attack windows), recall drops sharply under strict pooled thresholds.
3. **CTU-13 transfer pending**: Argus binetflow lacks intra-flow IAT dispersion (`flow_iat_std_avg`, `bwd_iat_*`, `idle_mean_avg`). Cross-dataset evaluation remains pending unless CTU-13 files are locally supplied.
4. **Approximate ATT&CK stages**: CIC-IDS-2018 contains isolated per-day attacks; stage heads do not model validated multi-stage intrusion campaigns.
