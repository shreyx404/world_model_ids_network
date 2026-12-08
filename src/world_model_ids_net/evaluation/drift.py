"""Domain shift and feature/divergence drift monitoring across capture days and datasets."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from world_model_ids_net.config import STATE_FEATURE_COLUMNS


def compute_psi(ref: np.ndarray, cur: np.ndarray, *, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) on finite numeric samples."""
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) < 5 or len(c) < 5:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(r, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    r_hist, _ = np.histogram(r, bins=edges)
    c_hist, _ = np.histogram(c, bins=edges)
    r_pct = np.clip(r_hist / max(len(r), 1), 1e-4, 1.0)
    c_pct = np.clip(c_hist / max(len(c), 1), 1e-4, 1.0)
    return round(float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct))), 4)


def compute_jsd(ref: np.ndarray, cur: np.ndarray, *, n_bins: int = 10) -> float:
    """Compute bounded Jensen-Shannon divergence (0..1) between two numeric samples."""
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) < 5 or len(c) < 5:
        return 0.0
    lo = float(min(np.min(r), np.min(c)))
    hi = float(max(np.max(r), np.max(c)))
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, n_bins + 1)
    r_hist, _ = np.histogram(r, bins=edges)
    c_hist, _ = np.histogram(c, bins=edges)
    r_p = r_hist / max(np.sum(r_hist), 1)
    c_p = c_hist / max(np.sum(c_hist), 1)
    val = float(jensenshannon(r_p + 1e-8, c_p + 1e-8, base=2.0))
    return round(val if np.isfinite(val) else 0.0, 4)


def compare_window_distributions(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    *,
    ref_scaled: np.ndarray | None = None,
    cur_scaled: np.ndarray | None = None,
    features: Sequence[str] = STATE_FEATURE_COLUMNS,
    ref_label: str = "reference",
    cur_label: str = "target",
) -> dict[str, Any]:
    """Compare raw feature and z-scaled out-of-range distributions between two captures/days."""
    feature_drift: list[dict[str, Any]] = []
    for i, col in enumerate(features):
        if col not in ref_df.columns or col not in cur_df.columns:
            continue
        r_vals = pd.to_numeric(ref_df[col], errors="coerce").to_numpy(dtype=np.float64)
        c_vals = pd.to_numeric(cur_df[col], errors="coerce").to_numpy(dtype=np.float64)
        psi = compute_psi(r_vals, c_vals)
        jsd = compute_jsd(r_vals, c_vals)
        r_fin = r_vals[np.isfinite(r_vals)]
        c_fin = c_vals[np.isfinite(c_vals)]
        if len(r_fin) >= 2 and len(c_fin) >= 2:
            ks_res = ks_2samp(r_fin, c_fin)
            ks_stat = round(float(ks_res.statistic), 4)
            ks_p = round(float(ks_res.pvalue), 6)
        else:
            ks_stat = 0.0
            ks_p = 1.0

        oor_rate = 0.0
        if cur_scaled is not None and i < cur_scaled.shape[1]:
            oor_rate = round(float(np.mean(np.abs(cur_scaled[:, i]) >= 4.99)), 4)

        severity = "high" if psi >= 0.25 else ("moderate" if psi >= 0.10 else "low")
        feature_drift.append(
            {
                "feature": col,
                "psi": psi,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_p,
                "jsd": jsd,
                "out_of_range_clip_rate": oor_rate,
                "ref_mean": round(float(np.mean(r_fin)), 4) if len(r_fin) else 0.0,
                "cur_mean": round(float(np.mean(c_fin)), 4) if len(c_fin) else 0.0,
                "drift_severity": severity,
            }
        )

    feature_drift.sort(key=lambda r: r["psi"], reverse=True)
    mean_psi = round(float(np.mean([r["psi"] for r in feature_drift])) if feature_drift else 0.0, 4)
    high_drift_count = sum(1 for r in feature_drift if r["psi"] >= 0.25)

    return {
        "ref_label": ref_label,
        "cur_label": cur_label,
        "n_ref_windows": int(len(ref_df)),
        "n_cur_windows": int(len(cur_df)),
        "mean_psi": mean_psi,
        "high_drift_features_count": int(high_drift_count),
        "top_drifting_features": feature_drift[:10],
        "all_features": feature_drift,
        "interpretation_note": (
            "High feature PSI/KS between benign captures reflects DATA DRIFT (shift in host/service baselines across days), "
            "which is tracked separately from MODEL PERFORMANCE DRIFT and ANOMALOUS NETWORK BEHAVIOUR."
        ),
    }


def analyze_cross_day_drift(
    windows_df: pd.DataFrame,
    scaled_features: np.ndarray,
    *,
    benign_only: bool = True,
) -> dict[str, Any]:
    """Compute pairwise capture-day distribution drift across loaded CIC-IDS-2018 days."""
    df = windows_df.reset_index(drop=True)
    days = sorted(df["day_id"].astype(str).unique().tolist())
    pairwise: list[dict[str, Any]] = []
    detailed_pairs: dict[str, Any] = {}

    for i, d_ref in enumerate(days):
        m_ref = (df["day_id"].astype(str) == d_ref).to_numpy()
        if benign_only:
            m_ref = m_ref & (df["is_attack"].to_numpy() == 0)
        for d_cur in days[i + 1 :]:
            m_cur = (df["day_id"].astype(str) == d_cur).to_numpy()
            if benign_only:
                m_cur = m_cur & (df["is_attack"].to_numpy() == 0)
            if not np.any(m_ref) or not np.any(m_cur):
                continue
            comp = compare_window_distributions(
                df.loc[m_ref],
                df.loc[m_cur],
                ref_scaled=scaled_features[m_ref],
                cur_scaled=scaled_features[m_cur],
                ref_label=d_ref,
                cur_label=d_cur,
            )
            pair_key = f"{d_ref}__vs__{d_cur}"
            detailed_pairs[pair_key] = {
                "ref_label": comp["ref_label"],
                "cur_label": comp["cur_label"],
                "mean_psi": comp["mean_psi"],
                "high_drift_features_count": comp["high_drift_features_count"],
                "top_drifting_features": comp["top_drifting_features"],
            }
            top1 = comp["top_drifting_features"][0] if comp["top_drifting_features"] else {}
            pairwise.append(
                {
                    "pair": pair_key,
                    "ref_day": d_ref,
                    "cur_day": d_cur,
                    "n_ref_windows": comp["n_ref_windows"],
                    "n_cur_windows": comp["n_cur_windows"],
                    "mean_psi": comp["mean_psi"],
                    "high_drift_features": comp["high_drift_features_count"],
                    "top_feature": top1.get("feature", ""),
                    "top_feature_psi": top1.get("psi", 0.0),
                    "top_feature_ks": top1.get("ks_stat", 0.0),
                    "top_feature_jsd": top1.get("jsd", 0.0),
                }
            )

    return {
        "benign_only_comparison": benign_only,
        "days": days,
        "pairwise_day_drift": pairwise,
        "detailed_pairs": detailed_pairs,
        "separation_pillars": {
            "data_drift": "Measured via feature PSI / KS / JSD across benign baseline days.",
            "model_performance_drift": "Measured via cross-day benign FPR drift at a pooled threshold (see phase3 threshold_transfer).",
            "anomalous_network_behaviour": "Measured causally within a capture day as normalised rollout divergence z_div >= threshold.",
        },
    }
