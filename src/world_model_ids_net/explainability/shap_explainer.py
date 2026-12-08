"""SHAP explainer (DeepExplainer with KernelExplainer fallback) and plain-language summaries."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import shap
import torch
import torch.nn as nn

from world_model_ids_net.config import (
    DEFAULT_SEED,
    FLOW_STAT_FEATURES,
    IAT_STAT_FEATURES,
    PROTOCOL_ONEHOT_FEATURES,
    STATE_FEATURE_COLUMNS,
    TCP_FLAG_FEATURES,
)
from world_model_ids_net.models.world_model import LSTMWorldModel

FEATURE_GROUP_BY_NAME: dict[str, str] = {
    **{c: "Flow Statistics" for c in FLOW_STAT_FEATURES},
    **{c: "TCP Flags" for c in TCP_FLAG_FEATURES},
    **{c: "Timing / IAT Statistics" for c in IAT_STAT_FEATURES},
    **{c: "Protocol Indicators" for c in PROTOCOL_ONEHOT_FEATURES},
}

FEATURE_PLAIN_LABELS: dict[str, tuple[str, str]] = {
    "flow_count": ("elevated flow burst rate", "unusually quiet flow rate"),
    "dst_port_nunique": ("unusually high destination port spread (probing/scanning)", "narrow destination port concentration"),
    "well_known_port_frac": ("elevated well-known service port traffic", "shift toward ephemeral/high destination ports"),
    "flow_duration_mean": ("prolonged average flow duration", "unusually short-lived flows"),
    "flow_duration_max": ("abnormally long maximum flow session", "compressed maximum flow duration"),
    "tot_fwd_pkts_sum": ("high outbound forward packet volume", "low outbound packet volume"),
    "tot_bwd_pkts_sum": ("high inbound response packet volume", "suppressed inbound response packets"),
    "totlen_fwd_bytes_sum": ("elevated outbound byte volume", "low outbound byte volume"),
    "totlen_bwd_bytes_sum": ("elevated inbound byte volume", "low inbound byte volume"),
    "flow_bytes_per_s_mean": ("elevated average byte throughput", "depressed average byte throughput"),
    "flow_bytes_per_s_max": ("sharp peak byte-rate spike", "muted peak byte rate"),
    "flow_pkts_per_s_mean": ("elevated packet-per-second rate", "low packet-per-second rate"),
    "pkt_len_mean_avg": ("larger-than-normal average packet size", "smaller-than-normal packet size"),
    "pkt_len_std_avg": ("high packet-size variance", "uniform packet sizes"),
    "down_up_ratio_mean": ("skewed download-to-upload byte ratio", "inverted download/upload ratio"),
    "active_mean_avg": ("extended active burst periods", "brief active flow periods"),
    "idle_mean_avg": ("unusually long idle gaps (beaconing/stalls)", "continuous traffic without idle gaps"),
    "fin_flag_cnt_sum": ("elevated TCP FIN teardown count", "suppressed TCP FIN teardowns"),
    "syn_flag_cnt_sum": ("unusually high TCP SYN count (connection sweeps)", "suppressed TCP SYN activity"),
    "rst_flag_cnt_sum": ("elevated TCP RST resets (refused/probed ports)", "low TCP RST activity"),
    "psh_flag_cnt_sum": ("elevated TCP PSH interactive/payload pushes", "low TCP PSH flag rate"),
    "ack_flag_cnt_sum": ("elevated TCP ACK count", "suppressed TCP ACK responses"),
    "urg_flag_cnt_sum": ("unusual TCP URG flag presence", "no TCP URG flags"),
    "syn_ack_ratio": ("abnormal SYN/ACK handshake ratio", "low SYN/ACK handshake ratio"),
    "flow_iat_mean_avg": ("unusual mean inter-arrival interval", "tightly packed inter-arrival intervals"),
    "flow_iat_std_avg": ("irregular flow inter-arrival jitter", "mechanically regular flow timing"),
    "flow_iat_max_max": ("prolonged gap between packets", "short maximum inter-packet gap"),
    "flow_iat_min_min": ("elevated minimum inter-arrival gap", "near-zero minimum inter-packet gap"),
    "fwd_iat_mean_avg": ("unusual outbound packet spacing", "rapid outbound packet bursts"),
    "fwd_iat_std_avg": ("irregular outbound timing jitter", "periodic outbound timing (beaconing)"),
    "bwd_iat_mean_avg": ("unusual response packet spacing", "rapid response packet bursts"),
    "bwd_iat_std_avg": ("irregular response timing jitter", "uniform response timing"),
    "proto_tcp": ("predominantly TCP window traffic", "shift away from TCP"),
    "proto_udp": ("predominantly UDP window traffic", "shift away from UDP"),
    "proto_other": ("unusual non-TCP/UDP protocol dominance", "standard TCP/UDP mix"),
}


class _InfilHeadWrapper(nn.Module):
    """Wraps LSTMWorldModel to expose exact scalar detector score for SHAP attribution."""

    def __init__(
        self,
        model: LSTMWorldModel,
        *,
        benign_only: bool = False,
        target_obs: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.benign_only = benign_only
        self.register_buffer("target_obs", target_obs)

    def forward(self, x_hist: torch.Tensor) -> torch.Tensor:
        out = self.model.forward(x_hist, y_future=None, teacher_forcing=False)
        if self.benign_only:
            scale = torch.clamp(self.model.feature_err_scale, min=1e-3)
            div_mean = self.model.benign_div_mean
            div_std = torch.clamp(self.model.benign_div_std, min=1e-3)
            thr_z = self.model.div_threshold_z
            if self.target_obs is not None:
                obs = self.target_obs.expand(x_hist.shape[0], -1)
                raw_div = (torch.abs(out["forecast"][:, 0, :] - obs) / scale).mean(dim=-1)
            else:
                raw_div = (torch.abs(out["forecast"] - x_hist[:, -1:, :]) / scale).mean(dim=(1, 2))
            z_div = (raw_div - div_mean) / div_std
            return torch.sigmoid(z_div - thr_z).unsqueeze(-1)
        return torch.sigmoid(out["infil_logit"]).unsqueeze(-1)


class WorldModelShapExplainer:
    """Computes SHAP feature attributions via DeepExplainer with KernelExplainer fallback."""

    def __init__(
        self,
        model: LSTMWorldModel,
        background_x: np.ndarray,
        *,
        benign_only: bool = True,
        feature_names: Sequence[str] = STATE_FEATURE_COLUMNS,
        max_background: int = 32,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.model = model.eval()
        self.benign_only = benign_only
        self.feature_names = list(feature_names)
        self.seed = seed

        rng = np.random.default_rng(seed)
        if len(background_x) > max_background:
            idx = rng.choice(len(background_x), size=max_background, replace=False)
            bg = background_x[idx].astype(np.float32)
        else:
            bg = background_x.astype(np.float32)

        self.background = bg
        self.seq_len = int(bg.shape[1])
        self.n_features = int(bg.shape[2])
        self.wrapper = _InfilHeadWrapper(self.model, benign_only=benign_only).eval()

        self.backend_used = "DeepExplainer"
        self._deep_explainer = None
        self._kernel_explainer = None

        try:
            self._deep_explainer = shap.DeepExplainer(
                self.wrapper,
                torch.from_numpy(self.background),
            )
        except Exception:
            self._init_kernel_fallback()

    def _init_kernel_fallback(self) -> None:
        self.backend_used = "KernelExplainer"
        bg_flat = self.background.reshape(len(self.background), -1)

        def _predict_flat(x_flat: np.ndarray) -> np.ndarray:
            arr = np.asarray(x_flat, dtype=np.float32).reshape(-1, self.seq_len, self.n_features)
            with torch.no_grad():
                vals = self.wrapper(torch.from_numpy(arr)).squeeze(-1).cpu().numpy()
            return vals

        self._kernel_explainer = shap.KernelExplainer(_predict_flat, bg_flat[: min(16, len(bg_flat))])

    def explain_sample(
        self,
        x_seq: np.ndarray,
        *,
        top_k: int = 5,
        kernel_nsamples: int = 60,
        target_obs: np.ndarray | None = None,
        raw_feature_values: np.ndarray | None = None,
        transformed_feature_values: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute SHAP attributions for one (seq_len, n_features) sequence."""
        x_batch = np.asarray(x_seq, dtype=np.float32).reshape(1, self.seq_len, self.n_features)
        active_wrapper = self.wrapper
        active_deep = self._deep_explainer
        active_kernel = self._kernel_explainer

        if target_obs is not None and self.benign_only:
            obs_t = torch.as_tensor(np.asarray(target_obs, dtype=np.float32).reshape(1, self.n_features))
            active_wrapper = _InfilHeadWrapper(self.model, benign_only=True, target_obs=obs_t).eval()
            try:
                active_deep = shap.DeepExplainer(active_wrapper, torch.from_numpy(self.background))
            except Exception:
                active_deep = None
                bg_flat = self.background.reshape(len(self.background), -1)

                def _pred_target_flat(x_flat: np.ndarray) -> np.ndarray:
                    arr_in = np.asarray(x_flat, dtype=np.float32).reshape(-1, self.seq_len, self.n_features)
                    with torch.no_grad():
                        return active_wrapper(torch.from_numpy(arr_in)).squeeze(-1).cpu().numpy()

                active_kernel = shap.KernelExplainer(_pred_target_flat, bg_flat[: min(16, len(bg_flat))])

        if active_deep is not None:
            try:
                shap_vals = active_deep.shap_values(
                    torch.from_numpy(x_batch),
                    check_additivity=False,
                )
                arr = np.asarray(shap_vals[0] if isinstance(shap_vals, list) else shap_vals, dtype=np.float64)
                arr = arr.reshape(self.seq_len, self.n_features)
                backend = "DeepExplainer"
            except Exception:
                if active_kernel is None:
                    self._init_kernel_fallback()
                    active_kernel = self._kernel_explainer
                arr = self._run_kernel_with(active_kernel, x_batch, kernel_nsamples=kernel_nsamples)
                backend = "KernelExplainer"
        else:
            if active_kernel is None:
                self._init_kernel_fallback()
                active_kernel = self._kernel_explainer
            arr = self._run_kernel_with(active_kernel, x_batch, kernel_nsamples=kernel_nsamples)
            backend = "KernelExplainer"

        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        # Aggregate SHAP contributions over the history window per feature
        per_feature_shap = arr.sum(axis=0)
        last_step_vals = x_batch[0, -1, :]
        top_items = explain_top_features(
            per_feature_shap,
            last_step_vals,
            feature_names=self.feature_names,
            top_k=top_k,
            raw_values=raw_feature_values,
            transformed_values=transformed_feature_values,
        )
        with torch.no_grad():
            bg_pred = float(active_wrapper(torch.from_numpy(self.background)).mean().item())
            sample_pred = float(active_wrapper(torch.from_numpy(x_batch)).item())
        additivity_residual = float(abs((bg_pred + float(np.sum(per_feature_shap))) - sample_pred))

        return {
            "backend": backend,
            "score_explained": "world_model_p_div" if self.benign_only else "supervised_infiltration_head",
            "attribution_disclaimer": "Model-attribution evidence (not causal proof).",
            "background_samples": int(len(self.background)),
            "background_baseline_score": round(bg_pred, 5),
            "explained_score_value": round(sample_pred, 5),
            "additivity_residual": round(additivity_residual, 5),
            "top_features": top_items,
            "all_feature_shap": [round(float(v), 5) for v in per_feature_shap],
        }

    def _run_kernel(self, x_batch: np.ndarray, *, kernel_nsamples: int) -> np.ndarray:
        assert self._kernel_explainer is not None
        return self._run_kernel_with(self._kernel_explainer, x_batch, kernel_nsamples=kernel_nsamples)

    def _run_kernel_with(
        self,
        explainer: Any,
        x_batch: np.ndarray,
        *,
        kernel_nsamples: int,
    ) -> np.ndarray:
        vals = explainer.shap_values(
            x_batch.reshape(1, -1),
            nsamples=kernel_nsamples,
            silent=True,
        )
        arr = np.asarray(vals[0] if isinstance(vals, list) else vals, dtype=np.float64)
        return arr.reshape(self.seq_len, self.n_features)


def verify_shap_attributions(
    explainer: WorldModelShapExplainer,
    x_seq: np.ndarray,
) -> dict[str, Any]:
    """Verify numerical stability, feature order, deterministic repeatability, and additivity check."""
    r1 = explainer.explain_sample(x_seq, top_k=5)
    r2 = explainer.explain_sample(x_seq, top_k=5)
    v1 = np.asarray(r1["all_feature_shap"], dtype=np.float64)
    v2 = np.asarray(r2["all_feature_shap"], dtype=np.float64)
    max_diff = float(np.max(np.abs(v1 - v2))) if len(v1) else 0.0
    all_finite = bool(np.all(np.isfinite(v1)))
    order_ok = list(explainer.feature_names) == list(STATE_FEATURE_COLUMNS)
    return {
        "backend": r1["backend"],
        "score_explained": r1["score_explained"],
        "all_finite": all_finite,
        "feature_order_verified": order_ok,
        "repeatable": max_diff < 1e-6,
        "repeatability_max_diff": round(max_diff, 8),
        "additivity_residual": r1["additivity_residual"],
        "background_samples": r1["background_samples"],
        "attribution_note": r1["attribution_disclaimer"],
    }


def explain_top_features(
    shap_per_feature: np.ndarray,
    feature_values: np.ndarray,
    *,
    feature_names: Sequence[str] = STATE_FEATURE_COLUMNS,
    top_k: int = 5,
    raw_values: np.ndarray | None = None,
    transformed_values: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Rank top-k SHAP contributors and translate them into plain SOC-analyst language."""
    total_abs = float(np.sum(np.abs(shap_per_feature)))
    total_abs = max(total_abs, 1e-9)
    abs_order = np.argsort(np.abs(shap_per_feature))[::-1][:top_k]
    results: list[dict[str, Any]] = []
    for idx in abs_order:
        i = int(idx)
        fname = str(feature_names[i])
        shap_val = float(shap_per_feature[i])
        feat_val = float(feature_values[i])
        high_desc, low_desc = FEATURE_PLAIN_LABELS.get(
            fname, (f"elevated {fname}", f"suppressed {fname}")
        )
        plain = high_desc if feat_val >= 0.0 else low_desc
        direction = "increases_risk" if shap_val >= 0.0 else "reduces_risk"
        share_pct = round(100.0 * abs(shap_val) / total_abs, 1)
        item: dict[str, Any] = {
            "feature": fname,
            "feature_group": FEATURE_GROUP_BY_NAME.get(fname, "Other"),
            "shap_value": round(shap_val, 4),
            "abs_shap": round(abs(shap_val), 4),
            "share_pct": share_pct,
            "z_value": round(feat_val, 3),
            "direction": direction,
            "plain_language": f"{plain} (z={feat_val:+.2f}, {share_pct:.1f}% share, SHAP {shap_val:+.4f})",
        }
        if raw_values is not None and i < len(raw_values):
            item["raw_value"] = round(float(raw_values[i]), 4)
        if transformed_values is not None and i < len(transformed_values):
            item["transformed_value"] = round(float(transformed_values[i]), 4)
        results.append(item)
    return results
