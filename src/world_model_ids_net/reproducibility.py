"""Cryptographic SHA-256 artifact provenance, manifest generation, and verification."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path
from typing import Any, Sequence

from world_model_ids_net.config import DEFAULT_CLIP_Z, DEFAULT_SEED, STATE_FEATURE_COLUMNS

FEATURE_SCHEMA_VERSION = "cicids2018_35dim_v1"


def compute_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_schema_sha256(columns: Sequence[str] = STATE_FEATURE_COLUMNS) -> str:
    """Compute deterministic SHA-256 fingerprint of the ordered feature schema."""
    payload = json.dumps(list(columns), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _safe_git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return None


def _dependency_versions() -> dict[str, str]:
    pkgs = ["numpy", "pandas", "scikit-learn", "scipy", "torch", "shap", "fastapi", "streamlit"]
    out: dict[str, str] = {}
    for name in pkgs:
        try:
            out[name] = pkg_version(name)
        except PackageNotFoundError:
            out[name] = "not-installed"
    return out


def fingerprint_files(paths: Sequence[Path], *, root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Return SHA-256 and byte sizes for existing files in ``paths``."""
    base = root.resolve() if root is not None else Path(".").resolve()
    entries: dict[str, dict[str, Any]] = {}
    for p in sorted(paths):
        if not p.exists() or not p.is_file():
            continue
        try:
            key = p.resolve().relative_to(base).as_posix()
        except ValueError:
            key = p.as_posix()
        entries[key] = {
            "sha256": compute_sha256(p),
            "size_bytes": int(p.stat().st_size),
        }
    return entries


def build_experiment_manifest(
    *,
    experiment_id: str = "wm_ids_benchmark_v1",
    experiment_name: str = "World Model IDS (CIC-IDS-2018 5s Forecast Divergence & Add-Ons)",
    root_dir: Path = Path("."),
    seed: int = DEFAULT_SEED,
    horizon_list: Sequence[int] = (3, 5),
    evaluation_split: str = "chronological_wed_thu_fri_5s",
    extra_artifact_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    """Build an auditable SHA-256 artifact-provenance and tamper-evidence manifest."""
    raw_dir = root_dir / "data/raw/cicids2018"
    proc_dir = root_dir / "data/processed"
    ckpt_dir = root_dir / "artifacts/checkpoints"
    reports_dir = root_dir / "artifacts/reports"

    raw_files = sorted(raw_dir.glob("*.csv")) if raw_dir.exists() else []
    proc_files = sorted(proc_dir.glob("*")) if proc_dir.exists() else []
    ckpt_files = sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []
    report_files = sorted(reports_dir.glob("*.json")) if reports_dir.exists() else []
    replay_file = root_dir / "artifacts/precomputed_replays.json"
    crosswalk_file = root_dir / "data/attack_crosswalk.json"

    all_paths = [*raw_files, *proc_files, *ckpt_files, *report_files, *extra_artifact_paths]
    if replay_file.exists():
        all_paths.append(replay_file)
    if crosswalk_file.exists():
        all_paths.append(crosswalk_file)

    artifacts = fingerprint_files(all_paths, root=root_dir)
    manifest_body = {
        "manifest_version": "1.0",
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_identity": "CSE-CIC-IDS2018 (3-day sample + optional full)",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_sha256": compute_schema_sha256(STATE_FEATURE_COLUMNS),
        "preprocessing": {
            "signed_log1p": True,
            "train_only_zscore": True,
            "clip_z": float(DEFAULT_CLIP_Z),
            "window_seconds": 5,
            "seq_len": 12,
            "horizons": list(horizon_list),
        },
        "model_architecture": "LSTMWorldModel (1-layer LSTM encoder-decoder, hidden_dim=32)",
        "evaluation_split": evaluation_split,
        "seed": int(seed),
        "python_version": platform.python_version(),
        "sys_platform": sys.platform,
        "git_commit": _safe_git_commit(),
        "dependencies": _dependency_versions(),
        "provenance_note": "SHA-256 cryptographic hashes provide artifact provenance and tamper evidence (not blockchain consensus).",
        "artifacts": artifacts,
    }
    return manifest_body


def verify_experiment_manifest(
    manifest: dict[str, Any],
    *,
    root_dir: Path = Path("."),
) -> dict[str, Any]:
    """Recompute SHA-256 hashes for every entry in ``manifest`` and report verification state."""
    expected: dict[str, dict[str, Any]] = manifest.get("artifacts", {})
    mismatches: list[dict[str, Any]] = []
    missing: list[str] = []
    verified_count = 0

    for rel_path, meta in expected.items():
        target = root_dir / rel_path
        if not target.exists():
            missing.append(rel_path)
            continue
        actual_hash = compute_sha256(target)
        actual_size = int(target.stat().st_size)
        if actual_hash != meta.get("sha256") or actual_size != meta.get("size_bytes"):
            mismatches.append(
                {
                    "path": rel_path,
                    "expected_sha256": meta.get("sha256"),
                    "actual_sha256": actual_hash,
                    "expected_size": meta.get("size_bytes"),
                    "actual_size": actual_size,
                }
            )
        else:
            verified_count += 1

    schema_match = compute_schema_sha256(STATE_FEATURE_COLUMNS) == manifest.get("feature_schema_sha256")
    ok = len(mismatches) == 0 and len(missing) == 0 and bool(schema_match) and len(expected) > 0
    return {
        "status": "INTEGRITY VERIFIED" if ok else "INTEGRITY CHECK FAILED",
        "verified": ok,
        "checked_count": len(expected),
        "verified_count": verified_count,
        "schema_match": bool(schema_match),
        "missing_artifacts": missing,
        "mismatched_artifacts": mismatches,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
    }


def save_experiment_manifest(
    manifest: dict[str, Any],
    out_path: Path = Path("artifacts/reports/experiment_manifest.json"),
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path
