"""Offline Streamlit demo dashboard for World Model IDS (network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPLAYS_PATH = Path("artifacts/precomputed_replays.json")
PHASE1_ABLATION_PATH = Path("artifacts/reports/phase1_window_ablation.json")
PHASE2_REPORT_PATH = Path("artifacts/reports/phase2_world_model_report.json")
PHASE3_REPORT_PATH = Path("artifacts/reports/phase3_evaluation_report.json")
RESEARCH_ADDONS_PATH = Path("artifacts/reports/research_addons_report.json")
MANIFEST_PATH = Path("artifacts/reports/experiment_manifest.json")
CROSSWALK_PATH = Path("data/attack_crosswalk.json")


def _wm_score(frame: dict[str, Any]) -> float:
    """Read benign-only divergence score using schema adapter (p_div or legacy p_infil)."""
    if "world_model_p_div" in frame:
        return float(frame["world_model_p_div"])
    return float(frame.get("world_model_p_infil", 0.0))


def _frame_rel_delay(replay: dict[str, Any], key_new: str, key_legacy: str) -> dict[str, Any]:
    return replay.get(key_new) or replay.get(key_legacy) or {}


def _format_delay_metric(lt: dict[str, Any]) -> str:
    win = lt.get("median_relative_delay_windows", lt.get("mean_lead_time_windows"))
    sec = lt.get("median_relative_delay_seconds", lt.get("mean_lead_time_seconds"))
    if win is None or sec is None:
        return "N/A (single/missed)"
    both = lt.get("both_detected_episodes")
    total = lt.get("total_episodes")
    suffix = f" ({both}/{total})" if both is not None and total is not None else ""
    return f"{win:+.1f} win ({sec:+.1f}s){suffix}"


@st.cache_data
def load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _nearest_shap_explanation(shap_map: dict[str, Any], step: int) -> tuple[int | None, dict[str, Any] | None]:
    if not shap_map:
        return None, None
    keys = sorted(int(k) for k in shap_map.keys())
    best = min(keys, key=lambda k: abs(k - step))
    return best, shap_map[str(best)]


def main() -> None:
    st.set_page_config(
        page_title="World Model IDS (Network) — Early, Explainable Detection",
        layout="wide",
    )

    st.title("World Model IDS (Network)")
    st.caption(
        "Sequence-forecasting network IDS inspired by world models · "
        "Early, explainable detection with K=3–5 window lookahead (15–25s at 5s windows) · "
        "Offline precomputed replay (no live GPU/compute required)."
    )

    with st.expander("Scope & Methodology Notes (Honest Framing)", expanded=False):
        st.markdown(
            "- **Passive sequence-forecasting model**: With no control actions in the network, this system is a sequence-forecasting model inspired by world models (`K=3` or `K=5` windows ahead, i.e., `15–25s` at 5s windows).\n"
            "- **Early, explainable detection**: We do not claim to predict attacks before they happen; lead time measures how many windows/seconds earlier the World Model alerts compared to reactive baselines within the same attack episode.\n"
            "- **Dataset note**: CIC-IDS-2018 attacks are isolated per capture day, so multi-stage campaign chains across tactics are not directly supported by CIC-IDS-2018 alone. ATT&CK stage labels use an approximate secondary head + hand-curated crosswalk."
        )

    if not REPLAYS_PATH.exists():
        st.error("Precomputed replays not found. Run `python scripts/run_phase4.py` first.")
        return

    replays_data = load_json(str(REPLAYS_PATH))
    replays = replays_data["replays"]
    replay_by_id = {r["replay_id"]: r for r in replays}

    tab_replay, tab_eval, tab_crosswalk = st.tabs(
        ["Replay & Alert Console", "Benchmarks, Lead Time & Ablation", "MITRE ATT&CK Crosswalk"]
    )

    with tab_replay:
        col_sel1, col_sel2 = st.columns([2, 1])
        with col_sel1:
            selected_id = st.selectbox(
                "Select Precomputed Attack Episode Replay",
                options=list(replay_by_id.keys()),
                index=0,
            )
        replay = replay_by_id[selected_id]
        frames = replay["frames"]
        df_frames = pd.DataFrame(frames)

        with col_sel2:
            comparison_mode = st.radio(
                "Comparison Toggle",
                options=[
                    "LR vs World Model (Side-by-Side)",
                    "World Model Only",
                    "Logistic Regression Only",
                ],
                horizontal=False,
            )

        # Quick jump buttons + scrubber
        first_wm_alert = next((f["step"] for f in frames if f["world_model_alert"] == 1), None)
        first_atk = next((f["step"] for f in frames if f["ground_truth_attack"] == 1), 0)
        default_step = first_wm_alert if first_wm_alert is not None else first_atk

        b1, b2, b3 = st.columns([1, 1, 3])
        if b1.button("Jump to First WM Alert") and first_wm_alert is not None:
            st.session_state[f"step_{selected_id}"] = first_wm_alert
        if b2.button("Jump to Attack Onset"):
            st.session_state[f"step_{selected_id}"] = first_atk

        step = st.slider(
            "Replay Window Step (5s per window)",
            min_value=0,
            max_value=len(frames) - 1,
            value=st.session_state.get(f"step_{selected_id}", default_step),
            key=f"slider_{selected_id}",
        )
        cur = frames[step]

        st.markdown("---")
        st.subheader(f"Window #{step} · {cur['timestamp']} · Ground Truth: `{cur['ground_truth_label']}`")

        # "Logistic Regression says X vs World Model says Y" Comparison Toggle
        lr_verdict = (
            f"ALERT ({cur['lr_p_infil']:.1%})"
            if cur["lr_alert"] == 1
            else f"NORMAL ({cur['lr_p_infil']:.1%})"
        )
        wm_score = _wm_score(cur)
        wm_verdict = (
            f"ALERT ({wm_score:.1%}, z_div={cur['world_model_z_div']:+.2f})"
            if cur["world_model_alert"] == 1
            else f"NORMAL ({wm_score:.1%}, z_div={cur['world_model_z_div']:+.2f})"
        )

        if comparison_mode == "LR vs World Model (Side-by-Side)":
            c1, c2 = st.columns(2)
            with c1:
                st.info(
                    f"**Logistic Regression Baseline says:** `{lr_verdict}`  \n"
                    f"Threshold: `{replay['lr_threshold']}` · Single-window flow stats only"
                )
            with c2:
                fn = st.error if cur["world_model_alert"] == 1 else st.success
                fn(
                    f"**World Model (K={replay['horizon']}, {replay['lookahead_seconds']}s lookahead) says:** `{wm_verdict}`  \n"
                    f"Threshold: `{replay['world_model_threshold']}` · Secondary ATT&CK Stage: `{cur['predicted_attack_stage']}`"
                )
        elif comparison_mode == "World Model Only":
            fn = st.error if cur["world_model_alert"] == 1 else st.success
            fn(f"**World Model says:** `{wm_verdict}` · Secondary ATT&CK Stage: `{cur['predicted_attack_stage']}`")
        else:
            st.info(f"**Logistic Regression Baseline says:** `{lr_verdict}`")

        # Timeline Chart up to current step (or full episode context)
        df_plot = df_frames.copy()
        if "world_model_p_div" not in df_plot.columns and "world_model_p_infil" in df_plot.columns:
            df_plot["world_model_p_div"] = df_plot["world_model_p_infil"]
        chart_cols = [c for c in ["step", "world_model_p_div", "lr_p_infil", "plain_lstm_p_infil", "ground_truth_attack"] if c in df_plot.columns]
        chart_df = df_plot[chart_cols].set_index("step")
        st.line_chart(chart_df, height=280)

        # Alert Card + Lead Time + SHAP Top-5
        st.subheader("Alert Diagnostics & Plain-Language SHAP Explanation")
        m1, m2, m3, m4 = st.columns(4)
        lt_lr = _frame_rel_delay(replay, "relative_delay_vs_lr", "lead_time_vs_lr")
        lt_lstm = _frame_rel_delay(replay, "relative_delay_vs_plain_lstm", "lead_time_vs_plain_lstm")
        m1.metric("Flow Count (5s bin)", cur.get("observed_flow_count", cur.get("flow_count", 0)))
        m2.metric("Normalized Divergence (z)", f"{cur['world_model_z_div']:+.2f}")
        m3.metric("Rel. Delay vs LR", _format_delay_metric(lt_lr))
        m4.metric("Rel. Delay vs Plain LSTM", _format_delay_metric(lt_lstm))

        st.markdown(
            f"**Secondary ATT&CK Stage (Approximate):** `{cur['predicted_attack_stage']}` · "
            f"`{cur['crosswalk_technique']}`  \n"
            f"*Crosswalk rationale:* {cur['crosswalk_rationale']}"
        )

        shap_step, shap_info = _nearest_shap_explanation(replay["shap_explanations"], step)
        if shap_info is not None:
            st.markdown(
                f"**Top-5 SHAP Contributing Features** *(computed for alert/anchor window #{shap_step} via `{shap_info['backend']}`)*:"
            )
            top_df = pd.DataFrame(shap_info["top_features"])
            st.bar_chart(top_df.set_index("feature")["abs_shap"], height=220)
            for item in shap_info["top_features"]:
                st.markdown(f"- **{item['feature']}**: {item['plain_language']}")

    with tab_eval:
        if PHASE3_REPORT_PATH.exists():
            p3 = load_json(str(PHASE3_REPORT_PATH))
            st.subheader("Model Comparison on Causal Test Timeline (CIC-IDS-2018, 5s Windows)")
            models_tbl = pd.DataFrame(p3["baseline_comparison"]["models"]).T
            display_cols = [
                c
                for c in [
                    "roc_auc",
                    "pr_auc",
                    "macro_f1",
                    "precision",
                    "recall",
                    "fpr",
                    "fpr_at_80_recall",
                    "false_alerts_per_hour",
                    "tp",
                    "fp",
                    "tn",
                    "fn",
                ]
                if c in models_tbl.columns
            ]
            st.dataframe(models_tbl[display_cols])

            st.subheader("Relative Detection Delay Summary (Positive = World Model Earlier)")
            delay_map = p3["baseline_comparison"].get(
                "relative_detection_delay",
                p3["baseline_comparison"].get("lead_time_comparisons", {}),
            )
            lt_rows = []
            for name, lt in delay_map.items():
                lt_rows.append(
                    {
                        "comparison": name,
                        "total_episodes": lt.get("total_episodes"),
                        "wm_detected_episodes": lt.get("wm_detected_episodes"),
                        "baseline_detected_episodes": lt.get("baseline_detected_episodes"),
                        "both_detected_episodes": lt.get("both_detected_episodes"),
                        "median_relative_delay_windows": lt.get(
                            "median_relative_delay_windows", lt.get("mean_lead_time_windows")
                        ),
                        "median_relative_delay_seconds": lt.get(
                            "median_relative_delay_seconds", lt.get("mean_lead_time_seconds")
                        ),
                    }
                )
            st.dataframe(pd.DataFrame(lt_rows))

            loao_same = p3.get("leave_one_attack_out_same_day")
            if loao_same and "results" in loao_same:
                st.subheader(
                    f"Leave-One-Attack-Out Same Day ({loao_same.get('shared_day_id')} · Excluded: {loao_same.get('excluded_unseen_attack_class')})"
                )
                st.dataframe(pd.DataFrame(loao_same["results"]).T)

            ho = p3.get("unseen_day_plus_attack_stress_case") or p3.get("held_out_attack_test")
            if ho and "results" in ho:
                st.subheader(
                    f"Held-Out Unseen-Day + Unseen-Attack Stress Case (Excluded: {ho.get('excluded_attack_class', 'Unknown')})"
                )
                n_unseen = ho.get(
                    "n_test_unseen_attack_windows",
                    ho.get("windows_by_class", {}).get("attack", 0),
                )
                n_tot = ho.get(
                    "n_test_windows",
                    ho.get("windows_by_class", {}).get("total", 0),
                )
                st.caption(
                    f"Train sequences after exclusion: {ho.get('n_train_sequences_after_exclusion')} · "
                    f"Test day: `{ho.get('test_day_id')}` ({n_unseen} attack / {n_tot} total windows)"
                )
                st.dataframe(pd.DataFrame(ho["results"]).T)

            st.subheader("Cross-Dataset Generalization (CIC-IDS-2018 -> CTU-13)")
            st.json(p3.get("cross_dataset_ctu13", {}))

        if RESEARCH_ADDONS_PATH.exists():
            addons = load_json(str(RESEARCH_ADDONS_PATH))
            if "calibration" in addons:
                st.subheader("Validation-Only Calibration & Benign-Tail Surprise")
                st.dataframe(pd.DataFrame(addons["calibration"].get("summary_rows", [])))
            if "drift_monitoring" in addons:
                st.subheader("Domain Shift & Cross-Day Drift Matrix (PSI / KS / JSD)")
                st.dataframe(pd.DataFrame(addons["drift_monitoring"].get("pairwise_day_drift", [])))

        if MANIFEST_PATH.exists():
            st.subheader("Artifact Provenance & SHA-256 Manifest")
            st.json(load_json(str(MANIFEST_PATH)))

        if PHASE1_ABLATION_PATH.exists():
            p1 = load_json(str(PHASE1_ABLATION_PATH))
            st.subheader("Phase 1 Window-Size Ablation (1s vs 5s vs 10s)")
            ab_rows = [
                {
                    "window_seconds": r["window_seconds"],
                    "total_windows": r["total_windows"],
                    "empty_window_rate": r["empty_window_rate"],
                    "median_flows_per_window": r["median_flows_per_nonempty_window"],
                    "lr_test_macro_f1": r["lr_probe_test"]["macro_f1"],
                    "lr_test_fpr": r["lr_probe_test"]["fpr"],
                }
                for r in p1["ablation"]
            ]
            st.dataframe(pd.DataFrame(ab_rows))

    with tab_crosswalk:
        if CROSSWALK_PATH.exists():
            cw = load_json(str(CROSSWALK_PATH))
            st.warning(cw["note"])
            st.dataframe(pd.DataFrame(cw["mappings"]))


if __name__ == "__main__":
    main()
