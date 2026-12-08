# Explaining World Model IDS Simply

## 30-Second Pitch

Most intrusion detection tools inspect one network flow at a time and ask, *"Does this single connection look bad?"* Because real intrusions unfold over multiple steps, per-flow tools often miss subtle shifts or flood analysts with false alerts. **World Model IDS** learns the rhythm of normal network traffic in 5-second windows, forecasts the next 3 to 5 windows (15–25 seconds ahead), and raises an alert when observed traffic keeps diverging from that normal forecast—producing **early, explainable detection** backed by plain-language SHAP feature attributions.

---

## One Analogy

Think of an experienced air-traffic controller watching radar. They do not wait for a plane to crash before reacting; they know the normal flight path a plane follows over the next 20 seconds, and the moment the plane drifts off that expected path, they notice the deviation and can point to which instrument reading (altitude, speed, heading) broke the pattern. Here, the network traffic window is the radar snapshot, the LSTM forecaster is the expected path, and SHAP points to the exact traffic feature that drifted.

---

## The 5-Box Pipeline (Plain Text)

1. **Windows**: Group raw CIC-IDS-2018 flow records into fixed 5-second buckets (flow counts, packet/byte rates, TCP flag sums, inter-arrival timing, protocol one-hot).
2. **Normalise**: Compress heavy-tailed counts with signed `log1p`, z-score using statistics from the training split only, and winsorise extreme values at `+/-5` standard deviations.
3. **Forecast**: Feed the last 12 windows (60 seconds) into an LSTM encoder-decoder trained solely on benign traffic to roll out the next `K=3` or `K=5` windows (`15–25s`).
4. **Compare**: Measure the normalised gap (divergence) between what the forecaster expected and what actually arrived; flag an alert when divergence exceeds the benign-calibrated threshold.
5. **Explain**: Run SHAP on the window sequence to surface the top 5 traffic features driving the alert in plain English, plus an approximate MITRE ATT&CK tactic label.

---

## One-Sentence Glossary

- **Flow**: A summary record of one network conversation (source/destination port, protocol, duration, byte/packet counts, TCP flags, and timing) rather than raw packet payloads.
- **5-second window**: One 35-number summary vector aggregating all flows that started in a 5-second interval.
- **Z-score**: How many training-set standard deviations a feature sits above or below its normal average.
- **Winsorising**: Clamping extreme z-scores at `+/-5` so single bursty flows do not blow up squared forecast errors.
- **Autoregressive rollout**: Forecasting step `t+1`, feeding that prediction back in to forecast `t+2`, and repeating for `K` steps ahead (`15–25s` at 5s windows).
- **Normalised divergence**: The average gap between forecasted and observed states, scaled by each feature's typical benign forecast error.
- **Persistence baseline**: A simple rule that predicts the next window will look identical to the current window.
- **PR-AUC**: Area under the Precision-Recall curve, measuring how well alerts rank true attacks above false alarms even when attacks are rare.
- **False alerts per hour**: How many benign 5-second windows per hour cross the alert threshold (there are 720 five-second windows in an hour).
- **Relative detection delay**: Baseline first-alert delay minus World Model first-alert delay within the same attack episode (positive means the World Model alerted earlier; negative means slower).
- **SHAP**: A game-theoretic attribution method that splits an alert score across the input features so an analyst sees which measurements caused the flag.

---

## 8 Questions Judges Ask (Honest 2–3 Sentence Answers)

1. **Isn't this just an LSTM?**  
   No—a plain LSTM classifier only learns to separate known attack labels seen during training. Our headline World Model is trained strictly on benign traffic to forecast future network state trajectories, so its alert signal comes from divergence away from normal dynamics rather than memorising specific attack signatures.

2. **Why not just Logistic Regression?**  
   Logistic Regression is fast and competitive on aggregate window statistics—in fact, on our full test split it achieves higher Macro-F1 than the benign-only World Model. However, it evaluates each window in isolation without modelling temporal transitions, and suffers higher false-alert rates per hour than the `K=5` World Model when calibrated for low false positives.

3. **Does it predict attacks before they happen?**  
   No, and we explicitly do not claim pre-attack prediction. A `K=3` to `K=5` rollout covers only `15–25` seconds of trajectory lookahead, enabling **early, explainable detection** once abnormal dynamics begin unfolding.

4. **What about false positives?**  
   We report both raw FPR and **false alerts per hour** on benign-only windows, plus a 5%-attack-prevalence resampled test so precision is realistic. Our cross-day threshold transfer test also shows honestly that benign baselines drift between capture days, requiring per-environment calibration.

5. **Why call it a "World Model" if there are no actions?**  
   Because a passive IDS observes traffic without steering the network, there is no RL action input. Technically this is a sequence-forecasting model inspired by world models—borrowing the idea of learning environment transition dynamics and flagging divergence from imagined normal rollouts.

6. **Does it work on another network (generalisation)?**  
   We test two kinds of generalisation separately: leave-one-attack-out within the same capture day (`Wednesday-14-02-2018`: train on `FTP-BruteForce`, test on `SSH-Bruteforce`), and an unseen day+attack stress case (`Friday` `Bot`). Cross-dataset evaluation from CIC-IDS-2018 to CTU-13 has a working loader implemented and tested, and the benchmark run is marked `pending` until CTU-13 captures are supplied.

7. **Can an analyst actually understand the alerts?**  
   Yes—every alert runs through SHAP (`DeepExplainer` with `KernelExplainer` fallback) to highlight the top 5 contributing features in plain language (such as elevated SYN counts or port spread) alongside an approximate MITRE ATT&CK tactic crosswalk.

8. **Why do you only test on isolated days instead of multi-day APT chains?**  
   CIC-IDS-2018 stages different attack types on separate capture days, so multi-stage kill chains across tactics do not exist in the underlying CSVs. We state that boundary explicitly rather than stitching unrelated days into synthetic campaigns.
