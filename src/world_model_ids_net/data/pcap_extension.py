"""Optional P2 raw PCAP compatibility inspector (explicitly scoped extension)."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any


def inspect_pcap_support(pcap_path: str | Path | None = None) -> dict[str, Any]:
    """Check whether packet-capture tooling exists and document CIC-IDS-2018 schema constraints.

    World Model IDS is trained on 35 flow-level summary statistics (e.g. bidirectional IAT,
    active/idle timers, forward/backward packet counts) aggregated in 5-second windows.
    Raw packet parsing alone cannot match the training distribution unless bidirectional TCP/UDP
    flow assembly matches CICFlowMeter semantics.
    """
    scapy_ok = find_spec("scapy") is not None
    pyshark_ok = find_spec("pyshark") is not None
    file_info = None
    if pcap_path is not None:
        p = Path(pcap_path)
        file_info = {
            "filename": p.name,
            "exists": p.exists(),
            "size_bytes": int(p.stat().st_size) if p.exists() else 0,
        }

    return {
        "status": "experimental_optional_extension",
        "libraries_installed": {"scapy": scapy_ok, "pyshark": pyshark_ok},
        "file_info": file_info,
        "compatible_for_direct_world_model_inference": False,
        "reason": (
            "Raw packet streams require CICFlowMeter-compatible bidirectional flow reconstruction "
            "(Active Mean, Idle Mean, Flow/Fwd/Bwd IAT Std/Max/Min, Subflow stats) to populate the "
            "35-dimensional state vector faithfully. Until verified flow assembly matches CIC-IDS-2018 "
            "feature semantics, use the CSV flow ingestion pipeline."
        ),
        "pipeline_stages": [
            "PCAP -> Packet parse",
            "Bidirectional 5-tuple flow assembly (future/external CICFlowMeter)",
            "35-dim feature validation",
            "Signed log1p + train z-score",
            "5s windowing -> World Model K=3 / K=5",
        ],
    }
