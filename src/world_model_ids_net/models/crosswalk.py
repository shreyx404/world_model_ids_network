"""Loader for the approximate hand-built MITRE ATT&CK crosswalk."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from world_model_ids_net.config import CROSSWALK_PATH


@dataclass(frozen=True)
class CrosswalkEntry:
    dataset_label: str
    dataset: str
    tactic: str
    technique_id: str
    technique_name: str
    approximate: bool
    rationale: str


class AttackCrosswalk:
    """Maps raw dataset attack labels to approximate MITRE ATT&CK tactics."""

    def __init__(self, tactics: Sequence[str], entries: Sequence[CrosswalkEntry]) -> None:
        self.tactics = list(tactics)
        self.tactic_to_id = {t: i for i, t in enumerate(self.tactics)}
        self.id_to_tactic = {i: t for i, t in enumerate(self.tactics)}
        self.entries = list(entries)
        self._label_lookup = {e.dataset_label.lower(): e for e in self.entries}

    def map_label(self, dataset_label: str) -> CrosswalkEntry:
        key = str(dataset_label).strip().lower()
        if key in self._label_lookup:
            return self._label_lookup[key]
        # Fallback fuzzy matching for minor naming variations
        for k, entry in self._label_lookup.items():
            if k in key or key in k:
                return entry
        return CrosswalkEntry(
            dataset_label=str(dataset_label),
            dataset="unknown",
            tactic="Execution / Persistence",
            technique_id="T1105",
            technique_name="Unmapped Activity (Approximate)",
            approximate=True,
            rationale="Fallback approximate mapping for an uncatalogued attack label.",
        )

    def encode_tactics(self, labels: Sequence[str]) -> np.ndarray:
        ids = [self.tactic_to_id[self.map_label(lbl).tactic] for lbl in labels]
        return np.asarray(ids, dtype=np.int64)


def load_attack_crosswalk(path: str | Path = CROSSWALK_PATH) -> AttackCrosswalk:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = [
        CrosswalkEntry(
            dataset_label=row["dataset_label"],
            dataset=row["dataset"],
            tactic=row["tactic"],
            technique_id=row["technique_id"],
            technique_name=row["technique_name"],
            approximate=bool(row.get("approximate", True)),
            rationale=row["rationale"],
        )
        for row in raw["mappings"]
    ]
    return AttackCrosswalk(tactics=raw["tactics"], entries=entries)
