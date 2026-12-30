# Depends on: __future__, loom.scry_moe.{geometry,graph,communities,discovery,sparse_graph,stack_polynomial,hn_filtration}.
# Provides: Pure-CPU public API for zero-data, sparse large-scale, and manifold 3D MoE cartography (scry_moe).
"""Zero-data and manifold 3D weight-geometry MoE cartography (`loom.scry_moe`)."""

from __future__ import annotations

from loom.scry_moe.cartridge_algebra import (
    cartridge_interference_matrix,
    combine_weighted_expert_maps,
    gram_operator_pair_metrics,
    project_orthogonal_complement_wdown,
)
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

from loom.scry_moe.sparse_graph import (
    build_sparse_scry_graph,
    diffuse_manifold_sparse,
    exact_or_subspace_topk_svd_np,
    propagate_sparse_scry,
    remove_layer_dc_fast,
    score_dc_static_glue,
)
from loom.scry_moe.wavefront_math import (
    quiver_conduit_bonus,
    recommend_extraction_tier,
    resolve_mount_routing_policy,
    select_adaptive_mass_experts,
    select_layer_kept_mass_floor,
    shard_wide_pool_by_subcones,
    shrinkage_renorm_scale,
)
from loom.scry_moe.regulator import (
    cartridge_regulator_matrix,
    detect_isogeny_bridges,
    regulator_stackability_score,
)
from loom.scry_moe.sheaf_cohomology import (
    hodge_h1_hole_fill,
    sheaf_hodge_obstruction,
    subspace_tamagawa_scale,
)
from loom.scry_moe.stack_polynomial import (
    chebyshev_nodes,
    extract_ordered_stack_spectrum,
    lagrange_poly_coeffs,
)
from loom.scry_moe.hn_filtration import (
    cayley_expander_generators,
    compute_hn_maximizer_chain,
    subspace_redundancy_degree,
)

__all__ = [
    "auto_label_communities_from_wu",
    "build_dc_cleaned_circuit_graph",
    "build_sparse_scry_graph",
    "bus_compatibility_matrix",
    "cartridge_interference_matrix",
    "cartridge_regulator_matrix",
    "cayley_expander_generators",
    "chebyshev_nodes",
    "combine_weighted_expert_maps",
    "compute_content_feed_matrix",
    "compute_hn_maximizer_chain",
    "compute_manifold_expert_alignment",
    "compute_router_wake_matrix",
    "detect_isogeny_bridges",
    "diffuse_manifold_on_scry_graph",
    "diffuse_manifold_sparse",
    "discover_blind_communities",
    "eval_binary_ranking",
    "exact_or_subspace_topk_svd_np",
    "expert_3d_sketch",
    "expert_map_overlap",
    "extract_ordered_stack_spectrum",
    "global_zscore",
    "gram_operator_pair_metrics",
    "graph_hub_features",
    "hodge_h1_hole_fill",
    "lagrange_poly_coeffs",
    "layerwise_zscore",
    "make_layer_matched_random_control",
    "orthogonal_peel_layer",
    "orthonormal_basis",
    "predict_static_base_glue",
    "project_orthogonal_complement_wdown",
    "propagate_scry_circuit_scores",
    "propagate_sparse_scry",
    "quiver_conduit_bonus",
    "recommend_extraction_tier",
    "resolve_mount_routing_policy",
    "regulator_stackability_score",
    "remove_layer_dc_directions",
    "remove_layer_dc_fast",
    "score_dc_static_glue",
    "remove_layer_router_dc",
    "roc_auc_pure",
    "score_domain_vocab_anchors",
    "score_unstructured_router_only_baseline",
    "select_adaptive_mass_experts",
    "sheaf_hodge_obstruction",
    "subspace_redundancy_degree",
    "subspace_tamagawa_scale",
    "select_budgeted_experts",
    "select_layer_kept_mass_floor",
    "shard_wide_pool_by_subcones",
    "shrinkage_renorm_scale",
    "spectral_erank",
    "weighted_subspace_cosine",
]
