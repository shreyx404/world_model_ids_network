"""SHAP-based plain-language explainability for World Model IDS alerts."""

from world_model_ids_net.explainability.shap_explainer import (
    FEATURE_PLAIN_LABELS,
    WorldModelShapExplainer,
    explain_top_features,
)

__all__ = [
    "FEATURE_PLAIN_LABELS",
    "WorldModelShapExplainer",
    "explain_top_features",
]
