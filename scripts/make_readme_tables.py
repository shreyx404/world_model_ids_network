"""Regenerate README.md results tables strictly from generated JSON reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BEGIN_MARKER = "<!-- BEGIN:AUTO_TABLES -->"
END_MARKER = "<!-- END:AUTO_TABLES -->"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_ci(val: float, ci: list[float]) -> str:
    return f"{val:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"


def build_readme_tables_markdown(reports_dir: Path = Path("artifacts/reports")) -> str:
    p1 = _load(reports_dir / "phase1_summary.json")
    p1_ab = _load(reports_dir / "phase1_window_ablation.json")
    p2 = _load(reports_dir / "phase2_world_model_report.json")
    p3 = _load(reports_dir / "phase3_evaluation_report.json")

    lines: list[str] = []
    lines.append("### Phase 1: Window-Size Ablation (`artifacts/reports/phase1_window_ablation.json`)")
    lines.append("")
    lines.append(
        f"Flows loaded (`seed={p1['seed']}`): **{p1['total_flows_loaded']:,}** across days "
        + ", ".join(f"`{k}` ({v:,})" for k, v in p1["flows_per_day"].items())
        + "."
    )
    lines.append("")
    lines.append("| Window | Total Windows | Empty Rate | Median Flows/Win | K=5 Seq (Train/Val/Test) | LR Probe Macro-F1 | LR Probe FPR |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in p1_ab["ablation"]:
        k5 = r["sequence_counts"]["k5"]
        lines.append(
            f"| `{r['window_seconds']}s` | {r['total_windows']:,} | {r['empty_window_rate']:.4f} | "
            f"{r['median_flows_per_nonempty_window']:.1f} | {k5['train']}/{k5['val']}/{k5['test']} | "
            f"{r['lr_probe_test']['macro_f1']:.4f} | {r['lr_probe_test']['fpr']:.4f} |"
        )

    lines.append("")
    lines.append("### Phase 2: Forecast MSE vs. Persistence (`artifacts/reports/phase2_world_model_report.json`)")
    lines.append("")
    lines.append("| Horizon | Lookahead (5s bin) | Val Benign Seq | Val LSTM MSE | Val Persistence MSE | Test Benign Seq | Test LSTM MSE | Test Persistence MSE |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for hk in ("k3", "k5"):
        h = p2["horizons"][hk]
        fm = h["forecast_mse_vs_persistence"]
        lines.append(
            f"| `{hk.upper()}` | {h['lookahead_seconds_at_5s']}s | {fm['val_benign_sequences']} | "
            f"{fm['val_lstm_mse']:.5f} | {fm['val_persistence_mse']:.5f} | "
            f"{fm['test_benign_sequences']} | {fm['test_lstm_mse']:.5f} | {fm['test_persistence_mse']:.5f} |"
        )

    diag = p2["mse_diagnostics_k5"]
    unclip = diag["unclipped_lr_1e-3_no_early_stop"]
    fixed = diag["winsorized_z5_lr_3e-4_early_stop"]
    lines.append("")
    lines.append(
        f"MSE fix (`K=5`): unclipped z-scores + `lr=1e-3` gave val MSE `{unclip['val_benign_mse']:.5f}` "
        f"(test `{unclip['test_benign_mse']:.5f}`); winsorising z-scores at `+/-5`, lowering `lr=3e-4`, "
        f"and early stopping reduced val MSE to `{fixed['val_lstm_mse']:.5f}` (test `{fixed['test_lstm_mse']:.5f}`)."
    )

    comp = p3["baseline_comparison"]
    wbc = comp["windows_by_class"]
    lines.append("")
    lines.append("### Phase 3: Model Comparison (`artifacts/reports/phase3_evaluation_report.json`)")
    lines.append("")
    lines.append(
        f"**Windows by class (full test split)**: benign={wbc['benign']}, attack={wbc['attack']}, "
        f"total={wbc['total']} (attack prevalence={wbc['attack_prevalence']:.1%})."
    )
    lines.append("")
    lines.append("| Model | ROC-AUC | PR-AUC [95% CI] | Macro-F1 [95% CI] | Precision | Recall | FPR | FPR@80%R | FA/hr |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    model_order = [
        ("logistic_regression", "Logistic Regression"),
        ("plain_lstm", "Plain LSTM (no rollout)"),
        ("persistence", "Persistence"),
        ("world_model_benign_k3", "World Model (benign-only, K=3)"),
        ("world_model_benign_k5", "World Model (benign-only, K=5)"),
        ("world_model_supervised_k5", "World Model + supervised head (K=5)"),
    ]
    for key, title in model_order:
        m = comp["models"][key]
        ci = m["ci_95"]
        lines.append(
            f"| {title} | {m['roc_auc']:.4f} | {_fmt_ci(m['pr_auc'], ci['pr_auc_ci'])} | "
            f"{_fmt_ci(m['macro_f1'], ci['macro_f1_ci'])} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['fpr']:.4f} | {m['fpr_at_80_recall']:.4f} | {m['false_alerts_per_hour']:.2f} |"
        )

    wbc5 = comp["windows_by_class_5pct"]
    lines.append("")
    lines.append(
        f"**Resampled benign-heavy test (5% attack prevalence)**: benign={wbc5['benign']}, "
        f"attack={wbc5['attack']}, total={wbc5['total']} ({wbc5['attack_prevalence']:.1%})."
    )
    lines.append("")
    lines.append("| Model (5% Prevalence) | ROC-AUC | PR-AUC | Macro-F1 | Precision | Recall | FPR | FA/hr |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for key, title in model_order:
        m = comp["models_5pct_prevalence"][key]
        lines.append(
            f"| {title} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['macro_f1']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['fpr']:.4f} | {m['false_alerts_per_hour']:.2f} |"
        )

    lines.append("")
    lines.append("#### Relative Detection Delay (Median across episodes both caught)")
    lines.append("")
    lines.append("| Comparison | Shared Episodes (`both/total`) | Median Relative Delay (win) | Median Relative Delay (s) | Slower Episodes (`<0`) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for cname, d in comp["relative_detection_delay"].items():
        mw = "N/A" if d["median_relative_delay_windows"] is None else f"{d['median_relative_delay_windows']:+.1f}"
        ms = "N/A" if d["median_relative_delay_seconds"] is None else f"{d['median_relative_delay_seconds']:+.1f}s"
        lines.append(
            f"| `{cname}` | {d['both_detected_episodes']}/{d['total_episodes']} | {mw} | {ms} | {d['n_negative_episodes']} |"
        )

    loao = p3["leave_one_attack_out_same_day"]
    if loao.get("status") == "completed":
        lw = loao["windows_by_class"]
        lines.append("")
        lines.append(
            f"#### Leave-One-Attack-Out (Same Capture Day: `{loao['shared_day_id']}`, "
            f"trained on {loao['train_seen_attack_classes']}, tested on unseen `{loao['excluded_unseen_attack_class']}`; "
            f"windows: benign={lw['benign']}, attack={lw['attack']}, total={lw['total']})"
        )
        lines.append("")
        lines.append("| Model | ROC-AUC | PR-AUC | Macro-F1 | Precision | Recall | FPR | FA/hr |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k, m in loao["results"].items():
            lines.append(
                f"| `{k}` | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['macro_f1']:.4f} | "
                f"{m['precision']:.4f} | {m['recall']:.4f} | {m['fpr']:.4f} | {m['false_alerts_per_hour']:.2f} |"
            )

    bot_sc = p3["unseen_day_plus_attack_stress_case"]
    bw = bot_sc["windows_by_class"]
    lines.append("")
    lines.append(
        f"#### Unseen Day + Attack Stress Case (`{bot_sc['excluded_attack_class']}` on `{bot_sc['test_day_id']}`; "
        f"windows: benign={bw['benign']}, attack={bw['attack']}, total={bw['total']})"
    )
    lines.append("")
    lines.append("| Model | ROC-AUC | PR-AUC | Macro-F1 | Precision | Recall | FPR |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for k, m in bot_sc["results"].items():
        lines.append(
            f"| `{k}` | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['macro_f1']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['fpr']:.4f} |"
        )

    tt = p3["threshold_transfer"]
    lines.append("")
    lines.append(f"#### Threshold Transfer Across Days")
    lines.append("")
    lines.append(f"{tt['note']} (Pooled p95 z-threshold: `{tt['pooled_calibration']['pooled_p95_z_threshold']:.4f}` across `{tt['pooled_calibration']['total_benign_windows']}` benign windows.)")
    lines.append("")
    lines.append(f"**CTU-13 cross-dataset status**: `{p3['cross_dataset_ctu13']['status']}` — {p3['cross_dataset_ctu13']['reason']}")

    return "\n".join(lines)


def update_readme(readme_path: Path, reports_dir: Path) -> None:
    content = readme_path.read_text(encoding="utf-8")
    tables_md = build_readme_tables_markdown(reports_dir)
    block = f"{BEGIN_MARKER}\n{tables_md}\n{END_MARKER}"
    if BEGIN_MARKER in content and END_MARKER in content:
        pre = content.split(BEGIN_MARKER)[0]
        post = content.split(END_MARKER)[1]
        updated = pre + block + post
    else:
        updated = content.rstrip() + "\n\n" + block + "\n"
    readme_path.write_text(updated, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate README.md tables from JSON reports.")
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--reports-dir", type=Path, default=Path("artifacts/reports"))
    args = parser.parse_args()
    update_readme(args.readme, args.reports_dir)
    print(f"Updated {args.readme.as_posix()} from {args.reports_dir.as_posix()}")


if __name__ == "__main__":
    main()
