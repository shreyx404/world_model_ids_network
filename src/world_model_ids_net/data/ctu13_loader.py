"""CTU-13 binetflow CSV loader mapping flows into the CIC-IDS-2018-compatible window schema."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from world_model_ids_net.config import CICIDS_REQUIRED_COLUMNS

RAW_CTU13_DIR = Path("data/raw/ctu13")


def _proto_str_to_code(proto: pd.Series) -> pd.Series:
    p = proto.astype(str).str.strip().str.lower()
    out = np.zeros(len(p), dtype=np.float64)
    out[p == "tcp"] = 6.0
    out[p == "udp"] = 17.0
    return pd.Series(out, index=proto.index)


def _state_flag_counts(state: pd.Series) -> dict[str, np.ndarray]:
    s = state.astype(str).str.upper()
    return {
        "FIN Flag Cnt": s.str.contains("F", regex=False).astype(np.float64).to_numpy(),
        "SYN Flag Cnt": s.str.contains("S", regex=False).astype(np.float64).to_numpy(),
        "RST Flag Cnt": s.str.contains("R", regex=False).astype(np.float64).to_numpy(),
        "PSH Flag Cnt": s.str.contains("P", regex=False).astype(np.float64).to_numpy(),
        "ACK Flag Cnt": s.str.contains("A", regex=False).astype(np.float64).to_numpy(),
        "URG Flag Cnt": s.str.contains("U", regex=False).astype(np.float64).to_numpy(),
    }


def load_ctu13_binetflow(
    csv_path: str | Path,
    *,
    day_id: str | None = None,
    max_rows: int | None = 50_000,
) -> pd.DataFrame:
    """Load a CTU-13 .binetflow/.csv capture and normalize it into the windowing schema.

    CTU-13 binetflow files provide flow start time, duration, protocol, ports,
    TCP flags (State), packet/byte counts, and Botnet/Normal labels, but lack
    per-direction IAT columns; missing IAT/active/idle fields default cleanly
    to 0.0 (or duration/pkts proxy) before window aggregation.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CTU-13 file not found: {path}")

    raw = pd.read_csv(path, nrows=max_rows, low_memory=False)
    raw.columns = [c.strip() for c in raw.columns]

    required = {"StartTime", "Dur", "Proto", "Dport", "TotPkts", "TotBytes", "SrcBytes", "Label"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"CTU-13 file {path.name} missing required columns: {missing}")

    ts = pd.to_datetime(raw["StartTime"], errors="coerce")
    valid = ts.notna()
    raw = raw[valid].copy()
    ts = ts[valid]

    dur_sec = pd.to_numeric(raw["Dur"], errors="coerce").fillna(0.0).clip(lower=0.0)
    dur_us = dur_sec * 1e6
    tot_pkts = pd.to_numeric(raw["TotPkts"], errors="coerce").fillna(1.0).clip(lower=1.0)
    tot_bytes = pd.to_numeric(raw["TotBytes"], errors="coerce").fillna(0.0).clip(lower=0.0)
    src_bytes = pd.to_numeric(raw["SrcBytes"], errors="coerce").fillna(0.0).clip(lower=0.0)
    dst_bytes = (tot_bytes - src_bytes).clip(lower=0.0)

    safe_dur = np.maximum(dur_sec.to_numpy(dtype=np.float64), 1e-3)
    fwd_pkts = np.maximum(1.0, np.round(tot_pkts * (src_bytes / np.maximum(tot_bytes, 1.0))))
    bwd_pkts = np.maximum(0.0, tot_pkts - fwd_pkts)
    mean_iat_us = dur_us / np.maximum(tot_pkts - 1.0, 1.0)
    flags = _state_flag_counts(raw["State"] if "State" in raw.columns else pd.Series([""] * len(raw)))

    lbl = raw["Label"].astype(str).str.strip()
    is_atk = lbl.str.lower().str.contains("botnet", regex=False).astype(np.int64)
    atk_lbl = np.where(is_atk == 1, "Botnet", "Benign")
    resolved_day = day_id or path.stem

    out = pd.DataFrame(
        {
            "Dst Port": pd.to_numeric(raw["Dport"], errors="coerce").fillna(0.0),
            "Protocol": _proto_str_to_code(raw["Proto"]),
            "Timestamp": ts.to_numpy(),
            "Flow Duration": dur_us.to_numpy(dtype=np.float64),
            "Tot Fwd Pkts": fwd_pkts.to_numpy(dtype=np.float64),
            "Tot Bwd Pkts": bwd_pkts.to_numpy(dtype=np.float64),
            "TotLen Fwd Pkts": src_bytes.to_numpy(dtype=np.float64),
            "TotLen Bwd Pkts": dst_bytes.to_numpy(dtype=np.float64),
            "Flow Byts/s": tot_bytes.to_numpy(dtype=np.float64) / safe_dur,
            "Flow Pkts/s": tot_pkts.to_numpy(dtype=np.float64) / safe_dur,
            "Flow IAT Mean": mean_iat_us.to_numpy(dtype=np.float64),
            "Flow IAT Std": np.zeros(len(raw), dtype=np.float64),
            "Flow IAT Max": mean_iat_us.to_numpy(dtype=np.float64),
            "Flow IAT Min": np.zeros(len(raw), dtype=np.float64),
            "Fwd IAT Mean": mean_iat_us.to_numpy(dtype=np.float64),
            "Fwd IAT Std": np.zeros(len(raw), dtype=np.float64),
            "Bwd IAT Mean": np.zeros(len(raw), dtype=np.float64),
            "Bwd IAT Std": np.zeros(len(raw), dtype=np.float64),
            "Pkt Len Mean": (tot_bytes / tot_pkts).to_numpy(dtype=np.float64),
            "Pkt Len Std": np.zeros(len(raw), dtype=np.float64),
            "FIN Flag Cnt": flags["FIN Flag Cnt"],
            "SYN Flag Cnt": flags["SYN Flag Cnt"],
            "RST Flag Cnt": flags["RST Flag Cnt"],
            "PSH Flag Cnt": flags["PSH Flag Cnt"],
            "ACK Flag Cnt": flags["ACK Flag Cnt"],
            "URG Flag Cnt": flags["URG Flag Cnt"],
            "Down/Up Ratio": (dst_bytes / np.maximum(src_bytes, 1.0)).to_numpy(dtype=np.float64),
            "Active Mean": dur_us.to_numpy(dtype=np.float64),
            "Idle Mean": np.zeros(len(raw), dtype=np.float64),
            "Label": atk_lbl,
            "attack_label": atk_lbl,
            "is_attack": is_atk.to_numpy(dtype=np.int64),
            "day_id": resolved_day,
            "segment_id": f"{resolved_day}_ctu13",
        }
    )
    out = out.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)
    return out


def discover_ctu13_files(ctu_dir: str | Path = RAW_CTU13_DIR) -> list[Path]:
    d = Path(ctu_dir)
    if not d.exists():
        return []
    files = sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in {".binetflow", ".csv"}
    )
    return files


def get_ctu13_compatibility_report() -> dict[str, Any]:
    """Document semantic feature compatibility between CTU-13 binetflow and CIC-IDS-2018 35-dim windows."""
    mappings = [
        {"source_field": "StartTime", "target_feature": "Timestamp -> 5s Window Bin", "transformation": "Timestamp truncation to 5s bins", "mapping_confidence": "high", "supported": True, "notes": "Direct temporal alignment."},
        {"source_field": "Dport", "target_feature": "dst_port_nunique, well_known_port_frac", "transformation": "Per-window unique count & <=1023 fraction", "mapping_confidence": "high", "supported": True, "notes": "Hex/decimal ports coerced safely."},
        {"source_field": "Proto", "target_feature": "proto_tcp, proto_udp, proto_other", "transformation": "TCP->6, UDP->17, else->other one-hot", "mapping_confidence": "high", "supported": True, "notes": "Semantic match."},
        {"source_field": "Dur", "target_feature": "flow_duration_mean, flow_duration_max, active_mean_avg", "transformation": "Seconds x 1e6 microseconds", "mapping_confidence": "medium", "supported": True, "notes": "Active Mean approximated by total Dur."},
        {"source_field": "TotPkts, SrcBytes, TotBytes", "target_feature": "tot_fwd_pkts_sum, tot_bwd_pkts_sum, totlen_*_bytes_sum, down_up_ratio_mean, pkt_len_mean_avg", "transformation": "Forward/backward byte split approximation", "mapping_confidence": "medium", "supported": True, "notes": "Backward packets estimated via byte share ratio."},
        {"source_field": "State", "target_feature": "fin/syn/rst/psh/ack/urg_flag_cnt_sum, syn_ack_ratio", "transformation": "Character scan (F/S/R/P/A/U) in Argus State", "mapping_confidence": "medium", "supported": True, "notes": "Presence indicators rather than exact per-flow packet flag counts."},
        {"source_field": "Unavailable (birectional packet timing)", "target_feature": "flow_iat_std_avg, bwd_iat_mean_avg, bwd_iat_std_avg, pkt_len_std_avg, idle_mean_avg", "transformation": "Defaults to 0.0 (unobservable in standard Argus binetflow)", "mapping_confidence": "unsupported", "supported": False, "notes": "Cannot reconstruct intra-flow IAT dispersion or Idle Mean from summary binetflow records."},
    ]
    supported_count = sum(1 for m in mappings if m["supported"])
    return {
        "source_dataset": "CTU-13 (.binetflow / .csv)",
        "target_schema": "CIC-IDS-2018 35-dim 5-second state vector",
        "total_mapped_groups": len(mappings),
        "supported_groups": supported_count,
        "unsupported_dimensions": [
            "flow_iat_std_avg",
            "bwd_iat_mean_avg",
            "bwd_iat_std_avg",
            "pkt_len_std_avg",
            "idle_mean_avg",
        ],
        "zero_shot_note": "Any CTU-13 evaluation MUST NOT fit a new scaler on CTU-13 test flows and must report missing IAT/idle dimensions transparently.",
        "mappings": mappings,
    }
