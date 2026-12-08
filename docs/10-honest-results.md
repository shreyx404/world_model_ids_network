# Honest Results Summary

All numbers below come strictly from `artifacts/reports/phase1_window_ablation.json`, `artifacts/reports/phase2_world_model_report.json`, and `artifacts/reports/phase3_evaluation_report.json` (`seed=42`, `5s` windows across `Wednesday-14-02-2018`, `Thursday-01-03-2018`, and `Friday-02-03-2018`, `40,000` contiguous flows per day).

---

## 1. Where the World Model (Benign-Only) Wins

- **Beating Persistence on Benign Forecasting (`phase2_world_model_report.json`)**:
  - After winsorising z-scores at `+/-5`, lowering the learning rate to `3e-4`, and using early stopping on benign validation MSE:
    - `K=3` (`15s`): benign validation MSE `0.67775` vs Persistence `0.84754`; benign test MSE `0.46366` vs Persistence `0.50974`.
    - `K=5` (`25s`): benign validation MSE `0.67697` vs Persistence `0.85405` (down from `0.76402` unclipped at `lr=1e-3`); benign test MSE `0.46537` vs Persistence `0.53279`.
- **Ranking & False-Alert Control on the Full Test Split (`272` windows: `82` benign, `190` attack)**:
  - `World Model (benign-only, K=5)` achieves the highest **PR-AUC (`0.8410`, 95% CI `[0.6914, 0.9502]`)** and **ROC-AUC (`0.7072`)** across all tested models, ahead of Persistence (`0.8142` / `0.6536`), Logistic Regression (`0.6395` / `0.3227`), World Model + supervised head (`0.5862` / `0.2625`), and Plain LSTM (`0.5798` / `0.3079`).
  - It produces the lowest benign false-alert rate: **`8.78` false alerts/hour (`1.22%` FPR)** vs `35.12/hr` (Persistence), `79.02/hr` (Logistic Regression), `166.83/hr` (World Model + supervised head), and `298.54/hr` (Plain LSTM).
  - On the **5% attack-prevalence resampled test (`82` benign, `4` attack)**, `World Model (benign-only, K=5)` retains the highest PR-AUC (`0.1205`) and lowest false-alert rate (`8.78/hr`), though recall drops to `0.0` at the strict threshold.

---

## 2. Where Baselines Beat the World Model

- **Macro-F1 & Episode Recall**: On the full test split, `Persistence` reaches higher **Macro-F1 (`0.4226`)** and **Recall (`0.2105`)** than `World Model (benign-only, K=5)` (`0.3228` / `0.0895`), because the benign-only 95th-percentile threshold (`z >= 1.9165`) is conservative across shifted days.
- **Same-Day Leave-One-Attack-Out (`Wednesday-14-02-2018`, train on `FTP-BruteForce`, test on `SSH-Bruteforce`, `24` benign / `48` attack windows)**:
  - `Logistic Regression` achieves **`ROC-AUC = 0.9740`, `PR-AUC = 0.9855`, `FPR = 0.0000`** because FTP and SSH brute-force share nearly identical single-window flow signatures.
  - `World Model (benign-only)` scores `ROC-AUC = 0.3941`, `PR-AUC = 0.6031`, `FPR = 0.7083` (`510.0` FA/hr), hurt by the tiny `Wednesday` benign training pool (`37` sequences after exclusion).
- **Relative Detection Delay (Median across episodes both caught)**:
  - `World Model (benign-only, K=5)` caught only **`1 / 4`** test episodes (`+49.0` windows / `+245.0s` vs LR and `+94.0` windows / `+470.0s` vs Plain LSTM on that episode), missing the other 3 episodes at the strict threshold.
  - `World Model + supervised head (K=5)` was **slower** on its `1 / 4` shared episode: median relative delay **`-3.0` windows (`-15.0s`)** vs both Logistic Regression and Plain LSTM.
- **Unseen Day + Attack Stress Case (`Bot` on `Friday-02-03-2018`, `32` benign / `16` attack windows)**:
  - `Plain LSTM` (`ROC-AUC = 0.9766`, `PR-AUC = 0.9617`) and `World Model + supervised head` (`ROC-AUC = 0.8770`, `PR-AUC = 0.7811`) rank Bot higher than `World Model (benign-only)` (`ROC-AUC = 0.5625`, `PR-AUC = 0.4364`), though all models got `recall = 0.0` at their `Thursday`-dominated thresholds.

---

## 3. Domain-Shift Limitation & Pending Work

- **Cross-day threshold drift (`threshold_transfer`)**: Even when calibrating on benign windows pooled across all 3 days (`281` benign windows, p95 `z = 1.9165`), per-day benign FPR ranges from `0.0000` (`Friday`, `38` windows) to `0.0417` (`Wednesday`, `24` windows) and `0.0639` (`Thursday`, `219` windows) — a drift span of `0.0639`. Transferring a threshold calibrated on `Friday` (`z = 0.0`) onto `Thursday` pushes benign FPR to `0.4429` (`318.9` FA/hr).
- **Why supervised fine-tuning degraded full-test PR-AUC**: On multi-day splits, fine-tuning the supervised head (`World Model + supervised head`) overfit day-specific traffic statistics (`ROC-AUC` dropped from `0.7072` benign-only to `0.2625` supervised). Keeping the benign-only divergence model as the headline detector avoids this supervised overfitting.
- **Isolated per-day attacks**: CIC-IDS-2018 does not contain multi-day APT kill chains; our ATT&CK crosswalk (`data/attack_crosswalk.json`) is marked `approximate` for tactic categorization only.
- **Pending**: Cross-dataset evaluation on **CTU-13** is marked `pending` (the binetflow loader in `src/world_model_ids_net/data/ctu13_loader.py` is implemented and unit-tested, awaiting local CTU-13 captures in `data/raw/ctu13`).
