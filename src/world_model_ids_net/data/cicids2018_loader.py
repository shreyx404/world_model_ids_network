"""CIC-IDS-2018 flow CSV loader with small-sample contiguous slicing."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from world_model_ids_net.config import (
    CICIDS_NUMERIC_COLUMNS,
    CICIDS_REQUIRED_COLUMNS,
    DAY_FILE_ALIASES,
    DEFAULT_CICIDS_FILES,
    DEFAULT_SEED,
    RAW_CICIDS2018_DIR,
)


def _parse_cicids_timestamps(
    raw_ts: pd.Series,
    fix_12h_workday: bool = True,
) -> pd.Series:
    """Parse CICFlowMeter timestamps and fix 12-hour afternoon rollovers.

    CIC-IDS-2018 CSVs store timestamps in DD/MM/YYYY HH:MM:SS without AM/PM,
    spanning roughly 08:00 AM through 05:59 PM (hours 8..12, then 1..5).
    When afternoon hours 1..7 co-occur with morning hours 8..12 (and no hour 0),
    shifting hours 1..7 by +12h restores true chronological order.
    """
    ts_str = raw_ts.astype(str).str.strip()
    ts = pd.to_datetime(ts_str, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    missing = ts.isna()
    if missing.any():
        ts_fallback = pd.to_datetime(ts_str[missing], dayfirst=True, errors="coerce")
        ts = ts.copy()
        ts.loc[missing] = ts_fallback

    if fix_12h_workday and ts.notna().any():
        hours = ts.dt.hour.dropna()
        has_morning = ((hours >= 8) & (hours <= 12)).any()
        has_midnight = (hours == 0).any()
        if has_morning and not has_midnight:
            pm_mask = ts.dt.hour.between(1, 7)
            if pm_mask.any():
                ts = ts + pd.to_timedelta(pm_mask.astype(np.int64) * 12, unit="h")
    return ts


def _select_contiguous_small_sample(
    df: pd.DataFrame,
    day_id: str,
    max_rows: int,
    pre_attack_buffer_rows: int = 2000,
) -> pd.DataFrame:
    """Select contiguous chronological blocks preserving real flow density.

    Allocates ~35% of max_rows to an early pure-benign block (if available)
    and ~65% to up to 3 contiguous mixed segments capturing attack onset and
    transition periods. Each block gets a distinct segment_id so downstream
    windowing never bridges across disjoint slices.
    """
    if len(df) <= max_rows:
        out = df.copy()
        out["segment_id"] = f"{day_id}_full"
        return out

    attack_indices = np.flatnonzero(df["is_attack"].to_numpy() == 1)
    if len(attack_indices) == 0:
        out = df.iloc[:max_rows].copy()
        out["segment_id"] = f"{day_id}_seg0_benign"
        return out

    first_atk = int(attack_indices[0])
    benign_budget = max(1, int(max_rows * 0.35))

    slices: list[pd.DataFrame] = []

    # Segment 0: pure-benign baseline block before first attack
    if first_atk > 0:
        benign_end = min(first_atk, benign_budget)
        benign_slice = df.iloc[:benign_end].copy()
        benign_slice["segment_id"] = f"{day_id}_seg0_benign"
        slices.append(benign_slice)
        remaining_budget = max_rows - len(benign_slice)
    else:
        remaining_budget = max_rows

    # Identify distinct attack episode transitions by time gaps >= 20 seconds or label transitions
    atk_ts = df["Timestamp"].iloc[attack_indices]
    atk_lbls = df["attack_label"].iloc[attack_indices].astype(str).to_numpy()
    time_gaps = atk_ts.diff().dt.total_seconds().fillna(0.0).to_numpy()
    ep_starts = [first_atk]
    for pos in range(1, len(attack_indices)):
        if time_gaps[pos] >= 20.0 or atk_lbls[pos] != atk_lbls[pos - 1]:
            ep_starts.append(int(attack_indices[pos]))

    # Ensure distinct attack labels on the same day are represented in anchors
    distinct_label_anchors: list[int] = []
    seen_lbls: set[str] = set()
    for ep_pos in ep_starts:
        lbl_val = str(df["attack_label"].iloc[ep_pos])
        if lbl_val not in seen_lbls:
            distinct_label_anchors.append(ep_pos)
            seen_lbls.add(lbl_val)

    # Build up to 3 target anchor rows so train, val, and test all get mixed traffic
    anchors: list[int] = []
    if len(distinct_label_anchors) >= 2 and len(ep_starts) >= 3:
        # Include at least one anchor per distinct label plus latest onset/tail
        tail_anchor = max(ep_starts[-1] - max(1000, (max_rows - benign_budget) // 6), ep_starts[1] + 1)
        anchors = [distinct_label_anchors[0], distinct_label_anchors[1], tail_anchor]
    elif len(ep_starts) >= 3:
        ep_last_pos = int(attack_indices[np.flatnonzero(attack_indices >= ep_starts[-1])[0]])
        tail_anchor = max(ep_starts[1] + 1, ep_last_pos - max(1000, (max_rows - benign_budget) // 6))
        anchors = [ep_starts[0], ep_starts[1], tail_anchor]
    elif len(ep_starts) == 2:
        # Anchor 1: first episode onset; Anchor 2: end of first episode; Anchor 3: second episode onset
        ep1_end = int(attack_indices[np.flatnonzero(attack_indices < ep_starts[1])[-1]])
        anchors = [ep_starts[0], max(ep_starts[0] + 1, ep1_end - 1000), ep_starts[1]]
    else:
        last_atk = int(attack_indices[-1])
        mid_atk = int(attack_indices[len(attack_indices) // 2])
        anchors = [first_atk, mid_atk, max(mid_atk + 1, last_atk - 1000)]

    per_seg_budget = max(1, remaining_budget // len(anchors))
    prev_end = len(slices[0]) if slices else 0

    for seg_i, anchor in enumerate(anchors):
        buf = min(pre_attack_buffer_rows, per_seg_budget // 3)
        start = max(prev_end, anchor - buf)
        end = min(len(df), start + per_seg_budget)
        if end <= start:
            continue
        seg = df.iloc[start:end].copy()
        seg["segment_id"] = f"{day_id}_seg{seg_i + 1}_mixed"
        slices.append(seg)
        prev_end = end

    combined = pd.concat(slices, axis=0, ignore_index=True)
    combined = combined.sort_values(["Timestamp", "segment_id"], kind="mergesort").reset_index(
        drop=True
    )
    return combined


def load_cicids2018_csv(
    csv_path: str | Path,
    *,
    day_id: str | None = None,
    small_sample_rows: int | None = 40_000,
    fix_12h_workday: bool = True,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Load and sanitize one CIC-IDS-2018 flow CSV.

    Parameters
    ----------
    csv_path:
        Path to a CICFlowMeter CSV file.
    day_id:
        Identifier for day-level isolation (defaults to file stem).
    small_sample_rows:
        Maximum contiguous rows to keep for CPU-friendly execution.
        Pass ``None`` to load the full CSV.
    fix_12h_workday:
        Adjust CICFlowMeter 12-hour afternoon timestamps (hours 1..7 -> +12h).
    seed:
        Kept for deterministic interface parity.
    """
    _ = seed  # Deterministic chronological slicing; no random row sampling.
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CIC-IDS-2018 CSV not found: {path}")

    resolved_day = day_id or path.stem.split("_TrafficForML")[0]

    # Read header first to normalize whitespace and select only needed columns.
    header_cols = pd.read_csv(path, nrows=0).columns.tolist()
    col_map = {col.strip(): col for col in header_cols}
    missing = [c for c in CICIDS_REQUIRED_COLUMNS if c not in col_map]
    if missing:
        raise ValueError(f"CSV {path.name} missing required columns: {missing}")

    usecols = [col_map[c] for c in CICIDS_REQUIRED_COLUMNS]
    raw = pd.read_csv(path, usecols=usecols, low_memory=False)
    raw.columns = [c.strip() for c in raw.columns]

    # Remove repeated header rows embedded inside CIC-IDS-2018 CSVs.
    raw = raw[
        (raw["Label"].astype(str).str.strip() != "Label")
        & (raw["Timestamp"].astype(str).str.strip() != "Timestamp")
    ].copy()

    raw["Timestamp"] = _parse_cicids_timestamps(raw["Timestamp"], fix_12h_workday=fix_12h_workday)
    raw = raw[raw["Timestamp"].notna()].copy()

    for col in CICIDS_NUMERIC_COLUMNS:
        vals = pd.to_numeric(raw[col], errors="coerce").astype(np.float64)
        vals = vals.replace([np.inf, -np.inf], np.nan)
        raw[col] = vals

    raw["attack_label"] = raw["Label"].astype(str).str.strip()
    raw["is_attack"] = (raw["attack_label"].str.lower() != "benign").astype(np.int64)
    raw["day_id"] = resolved_day

    raw = raw.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)

    if small_sample_rows is not None:
        return _select_contiguous_small_sample(raw, day_id=resolved_day, max_rows=small_sample_rows)

    raw["segment_id"] = f"{resolved_day}_full"
    return raw


def resolve_day_files(
    days: Sequence[str] | None,
    data_dir: str | Path = RAW_CICIDS2018_DIR,
) -> list[Path]:
    """Resolve --days selectors (aliases, day stems, or filenames) into CSV paths."""
    base_dir = Path(data_dir)
    if not days:
        return [base_dir / name for name in DEFAULT_CICIDS_FILES]

    available = sorted(base_dir.glob("*.csv")) if base_dir.exists() else []
    resolved: list[Path] = []
    for raw_item in days:
        token = str(raw_item).strip()
        low = token.lower()
        if low in DAY_FILE_ALIASES:
            p = base_dir / DAY_FILE_ALIASES[low]
        elif (base_dir / token).exists():
            p = base_dir / token
        else:
            matches = [a for a in available if low in a.name.lower()]
            if not matches:
                raise FileNotFoundError(
                    f"No CIC-IDS-2018 CSV matching day selector '{token}' in {base_dir.as_posix()}"
                )
            p = matches[0]
        if p not in resolved:
            resolved.append(p)
    return resolved


def load_cicids2018_dataset(
    csv_paths: Sequence[str | Path] | None = None,
    *,
    days: Sequence[str] | None = None,
    data_dir: str | Path = RAW_CICIDS2018_DIR,
    small_sample_rows_per_file: int | None = 40_000,
    fix_12h_workday: bool = True,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Load one or more CIC-IDS-2018 day CSVs while preserving per-day isolation."""
    if csv_paths is None:
        paths = resolve_day_files(days=days, data_dir=data_dir)
    else:
        paths = [Path(p) for p in csv_paths]

    frames: list[pd.DataFrame] = []
    for p in paths:
        frames.append(
            load_cicids2018_csv(
                p,
                small_sample_rows=small_sample_rows_per_file,
                fix_12h_workday=fix_12h_workday,
                seed=seed,
            )
        )

    combined = pd.concat(frames, axis=0, ignore_index=True)
    return combined
