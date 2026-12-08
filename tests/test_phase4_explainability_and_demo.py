"""Phase 4 tests: SHAP explainer, ATT&CK crosswalk, precomputed replays, and Streamlit app."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd

from world_model_ids_net.config import CROSSWALK_PATH, STATE_FEATURE_COLUMNS
from world_model_ids_net.explainability.replay_builder import build_precomputed_replays
from world_model_ids_net.explainability.shap_explainer import (
    WorldModelShapExplainer,
    explain_top_features,
)
from world_model_ids_net.features.windowing import TrainOnlyStandardScaler, build_sliding_sequences
from world_model_ids_net.models.crosswalk import load_attack_crosswalk
from world_model_ids_net.models.world_model import LSTMWorldModel, WorldModelConfig


def test_crosswalk_has_approximate_and_rationales() -> None:
    raw = json.loads(CROSSWALK_PATH.read_text(encoding="utf-8"))
    assert raw["approximate"] is True
    assert len(raw["mappings"]) >= 6
    for row in raw["mappings"]:
        assert "rationale" in row and len(row["rationale"]) > 10
        assert "approximate" in row

    cw = load_attack_crosswalk(CROSSWALK_PATH)
    assert cw.map_label("Bot").tactic == "Command and Control"
    assert cw.map_label("Infilteration").tactic == "Execution / Persistence"


def test_shap_explainer_returns_top5_plain_language() -> None:
    rng = np.random.default_rng(42)
    bg = rng.normal(0.0, 0.5, size=(12, 6, len(STATE_FEATURE_COLUMNS))).astype(np.float32)
    sample = rng.normal(1.0, 0.5, size=(6, len(STATE_FEATURE_COLUMNS))).astype(np.float32)

    model = LSTMWorldModel(WorldModelConfig(hidden_dim=16, horizon=3))
    explainer = WorldModelShapExplainer(model, bg, max_background=8, seed=42)
    res = explainer.explain_sample(sample, top_k=5, kernel_nsamples=25)

    assert res["backend"] in {"DeepExplainer", "KernelExplainer"}
    assert len(res["top_features"]) == 5
    for item in res["top_features"]:
        assert item["feature"] in STATE_FEATURE_COLUMNS
        assert isinstance(item["plain_language"], str) and "SHAP" in item["plain_language"]


def test_explain_top_features_ranking() -> None:
    shap_vec = np.zeros(len(STATE_FEATURE_COLUMNS))
    shap_vec[1] = 0.42  # dst_port_nunique
    shap_vec[18] = -0.35
    feat_vals = np.ones(len(STATE_FEATURE_COLUMNS))
    top5 = explain_top_features(shap_vec, feat_vals, top_k=5)
    assert len(top5) == 5
    assert top5[0]["feature"] == STATE_FEATURE_COLUMNS[1]


def test_build_precomputed_replays_and_app_syntax(tmp_path: Path) -> None:
    # Build minimal window DataFrames (train, val, test) for offline replay check
    n = 28
    rng = np.random.default_rng(7)

    def _mk_win(seg: str, atk_start: int) -> pd.DataFrame:
        data: dict[str, object] = {
            "day_id": ["day1"] * n,
            "segment_id": [seg] * n,
            "subsegment_id": [f"{seg}_sub0"] * n,
            "window_start": pd.date_range("2018-03-01 10:00:00", periods=n, freq="5s").astype(str),
            "window_idx": np.arange(n),
            "is_attack": [0] * atk_start + [1] * (n - atk_start),
            "dominant_attack_label": ["Benign"] * atk_start + ["Bot"] * (n - atk_start),
        }
        for c in STATE_FEATURE_COLUMNS:
            vals = rng.normal(1.0, 0.2, size=n)
            if c not in ("proto_tcp", "proto_udp", "proto_other"):
                vals[atk_start:] += 2.0
            else:
                vals = np.ones(n) if c == "proto_tcp" else np.zeros(n)
            data[c] = vals
        return pd.DataFrame(data)

    tr_df = _mk_win("day1_seg1_mixed", 16)
    va_df = _mk_win("day1_seg2_mixed", 16)
    te_df = _mk_win("day1_seg3_mixed", 18)

    scaler = TrainOnlyStandardScaler().fit(tr_df)
    tr_seq = build_sliding_sequences(tr_df, scaler.transform(tr_df), seq_len=8, horizon=3)
    va_seq = build_sliding_sequences(va_df, scaler.transform(va_df), seq_len=8, horizon=3)

    wm3 = LSTMWorldModel(WorldModelConfig(hidden_dim=16, horizon=3))
    cw = load_attack_crosswalk(CROSSWALK_PATH)
    payload = build_precomputed_replays(
        train_win_df=tr_df,
        val_win_df=va_df,
        test_win_df=te_df,
        scaler=scaler,
        train_seq_k5=tr_seq,
        val_seq_k5=va_seq,
        wm_models={3: wm3},
        crosswalk=cw,
        seq_len=8,
        seed=42,
    )
    assert payload["n_replays"] == 1
    rep = payload["replays"][0]
    assert len(rep["frames"]) > 0
    assert len(rep["shap_explanations"]) >= 1

    # Verify Streamlit app compiles cleanly
    py_compile.compile("app.py", doraise=True)


def test_export_ui_data_and_make_readme_tables(tmp_path: Path) -> None:
    if not Path("artifacts/reports/phase3_evaluation_report.json").exists():
        return
    from scripts.export_ui_data import export_all
    from scripts.make_readme_tables import build_readme_tables_markdown

    written = export_all(out_dir=tmp_path / "ui_data")
    for fname in ("summary.json", "replays.json", "eval.json", "crosswalk.json"):
        assert Path(written[fname]).exists()
    eval_obj = json.loads((tmp_path / "ui_data" / "eval.json").read_text(encoding="utf-8"))
    assert len(eval_obj["rows_full"]) == 5
    assert len(eval_obj["rows_5pct"]) == 5
    md = build_readme_tables_markdown(Path("artifacts/reports"))
    assert "World Model (benign-only" in md
    assert "\\" not in md
