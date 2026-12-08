"""Fixed-duration time-window state vectors, train-only z-score scaling, and sliding sequences."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from world_model_ids_net.config import (
    CONTINUOUS_STATE_FEATURES,
    DEFAULT_CLIP_Z,
    DEFAULT_HORIZONS,
    DEFAULT_SEQ_LEN,
    DEFAULT_WINDOW_SECONDS,
    PROTOCOL_ONEHOT_FEATURES,
    STATE_FEATURE_COLUMNS,
)


@dataclass
class SlidingSequences:
    """Container for sliding history/future window sequences."""

    X_hist: np.ndarray  # (N, seq_len, d)
    Y_future: np.ndarray  # (N, horizon, d)
    y_current: np.ndarray  # (N,) int64
    y_future_any: np.ndarray  # (N,) int64
    y_future_steps: np.ndarray  # (N, horizon) int64
    attack_label_current: np.ndarray  # (N,) object
    attack_label_horizon: np.ndarray  # (N,) object
    meta: pd.DataFrame  # day_id, segment_id, subsegment_id, window_start, window_idx


class TrainOnlyStandardScaler:
    """Train-only median imputer + signed log1p + z-score scaler with winsorisation.

    Binary protocol one-hot columns are preserved without z-scoring.
    """

    def __init__(
        self,
        continuous_cols: tuple[str, ...] = CONTINUOUS_STATE_FEATURES,
        passthrough_cols: tuple[str, ...] = PROTOCOL_ONEHOT_FEATURES,
        use_signed_log1p: bool = True,
        clip_z: float | None = DEFAULT_CLIP_Z,
    ) -> None:
        self.continuous_cols = continuous_cols
        self.passthrough_cols = passthrough_cols
        self.feature_cols = continuous_cols + passthrough_cols
        self.use_signed_log1p = use_signed_log1p
        self.clip_z = clip_z
        self.medians_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def _compress(self, x: np.ndarray) -> np.ndarray:
        if not self.use_signed_log1p:
            return x
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, train_df: pd.DataFrame) -> "TrainOnlyStandardScaler":
        if len(train_df) == 0:
            raise ValueError("Cannot fit TrainOnlyStandardScaler on an empty DataFrame.")
        x_cont = train_df[list(self.continuous_cols)].to_numpy(dtype=np.float64)
        medians = np.nanmedian(x_cont, axis=0)
        medians = np.where(np.isnan(medians), 0.0, medians)
        x_imputed = np.where(np.isnan(x_cont), medians, x_cont)
        x_comp = self._compress(x_imputed)
        mean = np.mean(x_comp, axis=0)
        std = np.std(x_comp, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self.medians_ = medians
        self.mean_ = mean
        self.std_ = std
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.mean_ is None or self.std_ is None or self.medians_ is None:
            raise RuntimeError("TrainOnlyStandardScaler must be fitted before transform().")
        x_cont = df[list(self.continuous_cols)].to_numpy(dtype=np.float64)
        x_imputed = np.where(np.isnan(x_cont), self.medians_, x_cont)
        x_comp = self._compress(x_imputed)
        x_scaled = (x_comp - self.mean_) / self.std_
        if self.clip_z is not None:
            x_scaled = np.clip(x_scaled, -self.clip_z, self.clip_z)
        x_pass = df[list(self.passthrough_cols)].to_numpy(dtype=np.float64)
        x_pass = np.nan_to_num(x_pass, nan=0.0)
        return np.concatenate([x_scaled, x_pass], axis=1).astype(np.float32)

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)

    def save_npz(self, path: str | Path) -> None:
        if self.mean_ is None or self.std_ is None or self.medians_ is None:
            raise RuntimeError("Scaler must be fitted before save_npz().")
        np.savez(
            path,
            medians=self.medians_,
            mean=self.mean_,
            std=self.std_,
            use_signed_log1p=np.array([int(self.use_signed_log1p)], dtype=np.int64),
            clip_z=np.array([-1.0 if self.clip_z is None else float(self.clip_z)], dtype=np.float64),
            continuous_cols=np.array(self.continuous_cols),
            passthrough_cols=np.array(self.passthrough_cols),
            feature_cols=np.array(self.feature_cols),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "TrainOnlyStandardScaler":
        arr = np.load(path, allow_pickle=False)
        cont = tuple(str(c) for c in arr["continuous_cols"].tolist())
        pas = tuple(str(c) for c in arr["passthrough_cols"].tolist())
        use_log = bool(int(arr["use_signed_log1p"][0])) if "use_signed_log1p" in arr else True
        clip_raw = float(arr["clip_z"][0]) if "clip_z" in arr else DEFAULT_CLIP_Z
        clip_z = None if clip_raw < 0 else clip_raw
        scaler = cls(
            continuous_cols=cont,
            passthrough_cols=pas,
            use_signed_log1p=use_log,
            clip_z=clip_z,
        )
        scaler.medians_ = arr["medians"]
        scaler.mean_ = arr["mean"]
        scaler.std_ = arr["std"]
        return scaler


def _modal_attack_label(labels: pd.Series) -> str:
    non_benign = labels[labels.astype(str).str.lower() != "benign"]
    if len(non_benign) == 0:
        return "Benign"
    return str(non_benign.value_counts().index[0])


def _dominant_protocol_code(protos: pd.Series) -> int:
    clean = protos.dropna()
    if len(clean) == 0:
        return -1
    return int(clean.value_counts().index[0])


def _aggregate_segment_windows(
    seg_df: pd.DataFrame,
    day_id: str,
    segment_id: str,
    window_seconds: int,
    max_empty_gap_windows: int,
) -> pd.DataFrame:
    """Aggregate one contiguous flow segment into fixed W-second window vectors."""
    work = seg_df.copy()
    work["window_start"] = work["Timestamp"].dt.floor(f"{window_seconds}s")
    work["_is_well_known_port"] = (work["Dst Port"].fillna(-1) <= 1024).astype(np.float64)

    grouped = work.groupby("window_start", sort=True)
    agg = pd.DataFrame(
        {
            "flow_count": grouped["Flow Duration"].size().astype(np.float64),
            "dst_port_nunique": grouped["Dst Port"].nunique().astype(np.float64),
            "well_known_port_frac": grouped["_is_well_known_port"].mean(),
            "flow_duration_mean": grouped["Flow Duration"].mean(),
            "flow_duration_max": grouped["Flow Duration"].max(),
            "tot_fwd_pkts_sum": grouped["Tot Fwd Pkts"].sum(min_count=1),
            "tot_bwd_pkts_sum": grouped["Tot Bwd Pkts"].sum(min_count=1),
            "totlen_fwd_bytes_sum": grouped["TotLen Fwd Pkts"].sum(min_count=1),
            "totlen_bwd_bytes_sum": grouped["TotLen Bwd Pkts"].sum(min_count=1),
            "flow_bytes_per_s_mean": grouped["Flow Byts/s"].mean(),
            "flow_bytes_per_s_max": grouped["Flow Byts/s"].max(),
            "flow_pkts_per_s_mean": grouped["Flow Pkts/s"].mean(),
            "pkt_len_mean_avg": grouped["Pkt Len Mean"].mean(),
            "pkt_len_std_avg": grouped["Pkt Len Std"].mean(),
            "down_up_ratio_mean": grouped["Down/Up Ratio"].mean(),
            "active_mean_avg": grouped["Active Mean"].mean(),
            "idle_mean_avg": grouped["Idle Mean"].mean(),
            "fin_flag_cnt_sum": grouped["FIN Flag Cnt"].sum(min_count=1),
            "syn_flag_cnt_sum": grouped["SYN Flag Cnt"].sum(min_count=1),
            "rst_flag_cnt_sum": grouped["RST Flag Cnt"].sum(min_count=1),
            "psh_flag_cnt_sum": grouped["PSH Flag Cnt"].sum(min_count=1),
            "ack_flag_cnt_sum": grouped["ACK Flag Cnt"].sum(min_count=1),
            "urg_flag_cnt_sum": grouped["URG Flag Cnt"].sum(min_count=1),
            "flow_iat_mean_avg": grouped["Flow IAT Mean"].mean(),
            "flow_iat_std_avg": grouped["Flow IAT Std"].mean(),
            "flow_iat_max_max": grouped["Flow IAT Max"].max(),
            "flow_iat_min_min": grouped["Flow IAT Min"].min(),
            "fwd_iat_mean_avg": grouped["Fwd IAT Mean"].mean(),
            "fwd_iat_std_avg": grouped["Fwd IAT Std"].mean(),
            "bwd_iat_mean_avg": grouped["Bwd IAT Mean"].mean(),
            "bwd_iat_std_avg": grouped["Bwd IAT Std"].mean(),
            "attack_flow_count": grouped["is_attack"].sum().astype(np.int64),
        }
    )

    # Smooth SYN/ACK ratio
    syn = agg["syn_flag_cnt_sum"].fillna(0.0)
    ack = agg["ack_flag_cnt_sum"].fillna(0.0)
    agg["syn_ack_ratio"] = (syn + 1e-6) / (ack + 1.0)

    # Dominant protocol one-hot per window (6=TCP, 17=UDP, other)
    dom_proto = grouped["Protocol"].apply(_dominant_protocol_code)
    agg["proto_tcp"] = (dom_proto == 6).astype(np.float64)
    agg["proto_udp"] = (dom_proto == 17).astype(np.float64)
    agg["proto_other"] = ((dom_proto != 6) & (dom_proto != 17) & (dom_proto >= 0)).astype(
        np.float64
    )

    agg["attack_fraction"] = agg["attack_flow_count"] / np.maximum(agg["flow_count"], 1.0)
    agg["is_attack"] = (agg["attack_flow_count"] > 0).astype(np.int64)
    agg["dominant_attack_label"] = grouped["attack_label"].apply(_modal_attack_label)
    agg = agg.reset_index()

    # Split into contiguous subsegments if empty gaps exceed max_empty_gap_windows;
    # fill brief gaps (<= max_empty_gap_windows) with zero-flow rows.
    step_td = pd.Timedelta(seconds=window_seconds)
    filled_parts: list[pd.DataFrame] = []

    ts_values = agg["window_start"].to_list()
    breaks = [0]
    for i in range(1, len(ts_values)):
        gap_steps = int(round((ts_values[i] - ts_values[i - 1]) / step_td))
        if gap_steps > max_empty_gap_windows + 1:
            breaks.append(i)
    breaks.append(len(agg))

    for sub_i in range(len(breaks) - 1):
        sub = agg.iloc[breaks[sub_i] : breaks[sub_i + 1]].copy()
        full_index = pd.date_range(
            sub["window_start"].iloc[0],
            sub["window_start"].iloc[-1],
            freq=f"{window_seconds}s",
        )
        sub = sub.set_index("window_start").reindex(full_index)
        sub.index.name = "window_start"
        sub = sub.reset_index()

        empty_mask = sub["flow_count"].isna()
        if empty_mask.any():
            for col in STATE_FEATURE_COLUMNS:
                sub.loc[empty_mask, col] = 0.0
            sub.loc[empty_mask, "attack_flow_count"] = 0
            sub.loc[empty_mask, "attack_fraction"] = 0.0
            sub.loc[empty_mask, "is_attack"] = 0
            sub.loc[empty_mask, "dominant_attack_label"] = "Benign"

        sub["day_id"] = day_id
        sub["segment_id"] = segment_id
        sub["subsegment_id"] = f"{segment_id}_sub{sub_i}"
        sub["window_idx"] = np.arange(len(sub), dtype=np.int64)
        sub["attack_flow_count"] = sub["attack_flow_count"].astype(np.int64)
        sub["is_attack"] = sub["is_attack"].astype(np.int64)
        filled_parts.append(sub)

    out = pd.concat(filled_parts, axis=0, ignore_index=True)
    meta_cols = [
        "day_id",
        "segment_id",
        "subsegment_id",
        "window_start",
        "window_idx",
        "attack_flow_count",
        "attack_fraction",
        "is_attack",
        "dominant_attack_label",
    ]
    return out[meta_cols + list(STATE_FEATURE_COLUMNS)]


def build_time_windows(
    flows_df: pd.DataFrame,
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    max_empty_gap_windows: int = 6,
) -> pd.DataFrame:
    """Build fixed-duration state vectors S_t from sanitized CIC-IDS-2018 flows."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive.")
    if len(flows_df) == 0:
        raise ValueError("Cannot build time windows from an empty flow DataFrame.")

    parts: list[pd.DataFrame] = []
    for (day_id, segment_id), seg_df in flows_df.groupby(["day_id", "segment_id"], sort=False):
        parts.append(
            _aggregate_segment_windows(
                seg_df=seg_df,
                day_id=str(day_id),
                segment_id=str(segment_id),
                window_seconds=window_seconds,
                max_empty_gap_windows=max_empty_gap_windows,
            )
        )

    windows_df = pd.concat(parts, axis=0, ignore_index=True)
    return windows_df


def split_windows_chronological(
    windows_df: pd.DataFrame,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Chronologically split windows per day/segment into train / val / test without leakage.

    Pure-benign segments are split chronologically (train_frac / val_frac / test).
    When a day provides >= 3 distinct mixed segments (e.g., seg1/seg2/seg3 from
    small-sample mode), earlier mixed segments go to train, middle to val, and
    the latest segment to test so each split preserves full onset transitions.
    Otherwise, each segment is split chronologically by train_frac / val_frac.
    """
    if not (0.0 < train_frac < 1.0) or not (0.0 <= val_frac < 1.0) or (train_frac + val_frac >= 1.0):
        raise ValueError("Invalid split fractions; require train_frac + val_frac < 1.0.")

    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, day_df in windows_df.groupby("day_id", sort=False):
        seg_names = list(dict.fromkeys(day_df["segment_id"].tolist()))
        mixed_segs = [s for s in seg_names if "_mixed" in str(s)]
        benign_segs = [s for s in seg_names if s not in mixed_segs]

        if len(mixed_segs) >= 3:
            # Split pure-benign segments chronologically across train/val/test
            for seg in benign_segs:
                seg_sorted = day_df[day_df["segment_id"] == seg].sort_values(
                    ["subsegment_id", "window_idx"], kind="mergesort"
                )
                n = len(seg_sorted)
                if n < 3:
                    train_parts.append(seg_sorted)
                    continue
                i_train = max(1, int(round(n * train_frac)))
                i_val = max(i_train + 1, int(round(n * (train_frac + val_frac))))
                i_val = min(i_val, n - 1)
                train_parts.append(seg_sorted.iloc[:i_train])
                val_parts.append(seg_sorted.iloc[i_train:i_val])
                test_parts.append(seg_sorted.iloc[i_val:])

            # Assign whole mixed segments chronologically: train -> val -> test
            n_m = len(mixed_segs)
            n_tr = max(1, n_m - 2)
            for idx_m, seg in enumerate(mixed_segs):
                seg_sorted = day_df[day_df["segment_id"] == seg].sort_values(
                    ["subsegment_id", "window_idx"], kind="mergesort"
                )
                if idx_m < n_tr:
                    train_parts.append(seg_sorted)
                elif idx_m == n_tr:
                    val_parts.append(seg_sorted)
                else:
                    test_parts.append(seg_sorted)
        else:
            for seg in seg_names:
                seg_sorted = day_df[day_df["segment_id"] == seg].sort_values(
                    ["subsegment_id", "window_idx"], kind="mergesort"
                )
                n = len(seg_sorted)
                if n < 3:
                    train_parts.append(seg_sorted)
                    continue
                i_train = max(1, int(round(n * train_frac)))
                i_val = max(i_train + 1, int(round(n * (train_frac + val_frac))))
                i_val = min(i_val, n - 1)
                train_parts.append(seg_sorted.iloc[:i_train])
                val_parts.append(seg_sorted.iloc[i_train:i_val])
                test_parts.append(seg_sorted.iloc[i_val:])

    return {
        "train": pd.concat(train_parts, ignore_index=True) if train_parts else windows_df.iloc[:0],
        "val": pd.concat(val_parts, ignore_index=True) if val_parts else windows_df.iloc[:0],
        "test": pd.concat(test_parts, ignore_index=True) if test_parts else windows_df.iloc[:0],
    }


def build_sliding_sequences(
    windows_df: pd.DataFrame,
    scaled_features: np.ndarray,
    *,
    seq_len: int = DEFAULT_SEQ_LEN,
    horizon: int = DEFAULT_HORIZONS[1],
) -> SlidingSequences:
    """Build sliding (X_hist, Y_future) sequences strictly within contiguous subsegments."""
    if len(windows_df) != len(scaled_features):
        raise ValueError("windows_df and scaled_features must have matching lengths.")
    if seq_len < 1 or horizon < 1:
        raise ValueError("seq_len and horizon must be >= 1.")

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    y_curr_list: list[int] = []
    y_fut_any_list: list[int] = []
    y_fut_steps_list: list[np.ndarray] = []
    lbl_curr_list: list[str] = []
    lbl_hor_list: list[str] = []
    meta_rows: list[int] = []

    work = windows_df.reset_index(drop=True)
    for _, grp in work.groupby(["day_id", "segment_id", "subsegment_id"], sort=False):
        grp_sorted = grp.sort_values("window_idx", kind="mergesort")
        pos = grp_sorted.index.to_numpy()
        w_idx = grp_sorted["window_idx"].to_numpy()
        atk = grp_sorted["is_attack"].to_numpy(dtype=np.int64)
        lbls = grp_sorted["dominant_attack_label"].astype(str).to_numpy()

        n = len(pos)
        if n < seq_len + horizon:
            continue

        for t in range(seq_len - 1, n - horizon):
            span_idx = w_idx[t - seq_len + 1 : t + horizon + 1]
            if int(span_idx[-1] - span_idx[0]) != (seq_len + horizon - 1):
                continue

            hist_slice = scaled_features[pos[t - seq_len + 1 : t + 1]]
            fut_slice = scaled_features[pos[t + 1 : t + 1 + horizon]]
            fut_atk = atk[t + 1 : t + 1 + horizon]

            x_list.append(hist_slice)
            y_list.append(fut_slice)
            y_curr_list.append(int(atk[t]))
            y_fut_any_list.append(int(np.any(fut_atk == 1)))
            y_fut_steps_list.append(fut_atk)
            lbl_curr_list.append(lbls[t])

            hor_lbls = [l for l in lbls[t : t + 1 + horizon] if l.lower() != "benign"]
            lbl_hor_list.append(hor_lbls[0] if hor_lbls else "Benign")
            meta_rows.append(int(pos[t]))

    d = scaled_features.shape[1]
    if not x_list:
        empty_meta = work.iloc[:0][["day_id", "segment_id", "subsegment_id", "window_start", "window_idx"]]
        return SlidingSequences(
            X_hist=np.zeros((0, seq_len, d), dtype=np.float32),
            Y_future=np.zeros((0, horizon, d), dtype=np.float32),
            y_current=np.zeros((0,), dtype=np.int64),
            y_future_any=np.zeros((0,), dtype=np.int64),
            y_future_steps=np.zeros((0, horizon), dtype=np.int64),
            attack_label_current=np.array([], dtype=object),
            attack_label_horizon=np.array([], dtype=object),
            meta=empty_meta,
        )

    meta_df = work.iloc[meta_rows][
        ["day_id", "segment_id", "subsegment_id", "window_start", "window_idx"]
    ].reset_index(drop=True)
    return SlidingSequences(
        X_hist=np.stack(x_list, axis=0).astype(np.float32),
        Y_future=np.stack(y_list, axis=0).astype(np.float32),
        y_current=np.array(y_curr_list, dtype=np.int64),
        y_future_any=np.array(y_fut_any_list, dtype=np.int64),
        y_future_steps=np.stack(y_fut_steps_list, axis=0).astype(np.int64),
        attack_label_current=np.array(lbl_curr_list, dtype=object),
        attack_label_horizon=np.array(lbl_hor_list, dtype=object),
        meta=meta_df,
    )
