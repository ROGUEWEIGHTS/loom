# Depends on: __future__, loom.scry_moe.{geometry,graph,communities,discovery}.
# Provides: Pure-CPU public API for zero-data and manifold 3D MoE cartography (scry_moe).
"""Zero-data and manifold 3D weight-geometry MoE cartography (`loom.scry_moe`)."""

from __future__ import annotations

from loom.scry_moe.communities import auto_label_communities_from_wu, discover_blind_communities
from loom.scry_moe.discovery import (
    compute_manifold_expert_alignment,
    diffuse_manifold_on_scry_graph,
    expert_map_overlap,
    make_layer_matched_random_control,
    propagate_scry_circuit_scores,
    score_domain_vocab_anchors,
    score_unstructured_router_only_baseline,
    select_budgeted_experts,
)
from loom.scry_moe.geometry import (
    expert_3d_sketch,
    orthogonal_peel_layer,
    orthonormal_basis,
    spectral_erank,
    weighted_subspace_cosine,
)
from loom.scry_moe.graph import (
    build_dc_cleaned_circuit_graph,
    bus_compatibility_matrix,
    compute_content_feed_matrix,
    compute_router_wake_matrix,
    eval_binary_ranking,
    global_zscore,
    graph_hub_features,
    layerwise_zscore,
    predict_static_base_glue,
    remove_layer_dc_directions,
    remove_layer_router_dc,
    roc_auc_pure,
)

__all__ = [
    "auto_label_communities_from_wu",
    "build_dc_cleaned_circuit_graph",
    "bus_compatibility_matrix",
    "compute_content_feed_matrix",
    "compute_manifold_expert_alignment",
    "compute_router_wake_matrix",
    "diffuse_manifold_on_scry_graph",
    "discover_blind_communities",
    "eval_binary_ranking",
    "expert_3d_sketch",
    "expert_map_overlap",
    "global_zscore",
    "graph_hub_features",
    "layerwise_zscore",
    "make_layer_matched_random_control",
    "orthogonal_peel_layer",
    "orthonormal_basis",
    "predict_static_base_glue",
    "propagate_scry_circuit_scores",
    "remove_layer_dc_directions",
    "remove_layer_router_dc",
    "roc_auc_pure",
    "score_domain_vocab_anchors",
    "score_unstructured_router_only_baseline",
    "select_budgeted_experts",
    "spectral_erank",
    "weighted_subspace_cosine",
]
