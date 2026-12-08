"""Configuration, schemas, and feature definitions for World Model IDS (network)."""

from __future__ import annotations

from pathlib import Path

DEFAULT_SEED = 42

RAW_CICIDS2018_DIR = Path("data/raw/cicids2018")
PROCESSED_DIR = Path("data/processed")
REPORTS_DIR = Path("artifacts/reports")
CROSSWALK_PATH = Path("data/attack_crosswalk.json")

DEFAULT_CICIDS_FILES = (
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
)

DAY_FILE_ALIASES = {
    "wednesday": "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
    "wed": "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
    "14-02": "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
    "thursday": "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
    "thu": "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
    "01-03": "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
    "friday": "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
    "fri": "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
    "02-03": "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
}

DEFAULT_CLIP_Z = 5.0

# Columns required from CIC-IDS-2018 flow CSVs (Phase 1: flow-level CSVs only, no PCAP/Scapy).
CICIDS_REQUIRED_COLUMNS = (
    "Dst Port",
    "Protocol",
    "Timestamp",
    "Flow Duration",
    "Tot Fwd Pkts",
    "Tot Bwd Pkts",
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Pkt Len Mean",
    "Pkt Len Std",
    "FIN Flag Cnt",
    "SYN Flag Cnt",
    "RST Flag Cnt",
    "PSH Flag Cnt",
    "ACK Flag Cnt",
    "URG Flag Cnt",
    "Down/Up Ratio",
    "Active Mean",
    "Idle Mean",
    "Label",
)

CICIDS_NUMERIC_COLUMNS = tuple(
    c for c in CICIDS_REQUIRED_COLUMNS if c not in ("Timestamp", "Label")
)

# Window-level state vector S_t columns (35 dimensions).
FLOW_STAT_FEATURES = (
    "flow_count",
    "dst_port_nunique",
    "well_known_port_frac",
    "flow_duration_mean",
    "flow_duration_max",
    "tot_fwd_pkts_sum",
    "tot_bwd_pkts_sum",
    "totlen_fwd_bytes_sum",
    "totlen_bwd_bytes_sum",
    "flow_bytes_per_s_mean",
    "flow_bytes_per_s_max",
    "flow_pkts_per_s_mean",
    "pkt_len_mean_avg",
    "pkt_len_std_avg",
    "down_up_ratio_mean",
    "active_mean_avg",
    "idle_mean_avg",
)

TCP_FLAG_FEATURES = (
    "fin_flag_cnt_sum",
    "syn_flag_cnt_sum",
    "rst_flag_cnt_sum",
    "psh_flag_cnt_sum",
    "ack_flag_cnt_sum",
    "urg_flag_cnt_sum",
    "syn_ack_ratio",
)

IAT_STAT_FEATURES = (
    "flow_iat_mean_avg",
    "flow_iat_std_avg",
    "flow_iat_max_max",
    "flow_iat_min_min",
    "fwd_iat_mean_avg",
    "fwd_iat_std_avg",
    "bwd_iat_mean_avg",
    "bwd_iat_std_avg",
)

PROTOCOL_ONEHOT_FEATURES = (
    "proto_tcp",
    "proto_udp",
    "proto_other",
)

CONTINUOUS_STATE_FEATURES = FLOW_STAT_FEATURES + TCP_FLAG_FEATURES + IAT_STAT_FEATURES
STATE_FEATURE_COLUMNS = CONTINUOUS_STATE_FEATURES + PROTOCOL_ONEHOT_FEATURES

DEFAULT_WINDOW_SECONDS = 5
ABLATION_WINDOW_SECONDS = (1, 5, 10)
DEFAULT_SEQ_LEN = 12
DEFAULT_HORIZONS = (3, 5)
