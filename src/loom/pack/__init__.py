# Depends on: __future__, loom.pack.{schema,bridge,delta,fast_pack,remote_http,remote_stream}.
# Provides: Pure-CPU public API for Loom package schema validation, Plato's Key fitting & SVD compression, lossless delta packing, zero-shard-load `os.pread` packing, and HTTPS byte-range remote streaming.
"""Loom package schema, Plato's Key bridge fitting, delta packing, and shard-streaming I/O."""

from __future__ import annotations

from loom.pack.bridge import (
    align_cross_tokenizer_passages,
    align_prompt_tokens_by_char,
    build_and_save_loomkey,
    compress_key_svd,
    compress_loomkey_svd,
    fit_per_bus_platos_key,
    fit_ridge_bridge,
    project_plato_key_np,
    token_char_end_map,
)
from loom.pack.delta import (
    analyze_cartridge_overlap,
    compute_base_and_deltas,
    pack_base_and_delta_cartridges,
    resolve_delta_dependencies,
)
from loom.pack.isogeny_delta import (
    pack_isogeny_bridge_deltas,
    plan_isogeny_bridge_deltas,
    stackability_report_for_domains,
)
from loom.pack.fast_pack import pack_cartridge_pread
from loom.pack.key_groupoid import (
    ProcrustesKey,
    align_to_canonical_hub,
    audit_cocycle_consistency,
    compose_groupoid_keys,
    fit_procrustes_key,
    polar_factor_key,
)
from loom.pack.remote_http import RemoteRangeClient
from loom.pack.remote_stream import RemoteShardStreamReader, default_structural_keep_fn
from loom.pack.schema import (
    FORBIDDEN_LEGACY_MECHANISMS,
    SCHEMA_VERSION,
    VALID_DISCOVERY_MECHANISMS,
    VALID_MODES,
    VALID_ROUTING_POLICIES,
    convert_loomkey_fp16,
    expert_map_to_pairs,
    load_loomkey,
    merge_expert_maps,
    normalize_expert_map,
    save_loomkey,
    sha256_bytes,
    sha256_file,
    validate_discovery_mechanism,
    validate_loomcore,
    validate_package,
)

__all__ = [
    "FORBIDDEN_LEGACY_MECHANISMS",
    "SCHEMA_VERSION",
    "VALID_DISCOVERY_MECHANISMS",
    "VALID_MODES",
    "VALID_ROUTING_POLICIES",
    "ProcrustesKey",
    "align_cross_tokenizer_passages",
    "align_prompt_tokens_by_char",
    "align_to_canonical_hub",
    "analyze_cartridge_overlap",
    "audit_cocycle_consistency",
    "build_and_save_loomkey",
    "compose_groupoid_keys",
    "compress_key_svd",
    "compress_loomkey_svd",
    "compute_base_and_deltas",
    "convert_loomkey_fp16",
    "expert_map_to_pairs",
    "fit_per_bus_platos_key",
    "fit_procrustes_key",
    "fit_ridge_bridge",
    "load_loomkey",
    "merge_expert_maps",
    "normalize_expert_map",
    "pack_base_and_delta_cartridges",
    "pack_isogeny_bridge_deltas",
    "plan_isogeny_bridge_deltas",
    "polar_factor_key",
    "stackability_report_for_domains",
    "RemoteRangeClient",
    "RemoteShardStreamReader",
    "default_structural_keep_fn",
    "pack_base_and_delta_cartridges",
    "pack_cartridge_pread",
    "project_plato_key_np",
    "resolve_delta_dependencies",
    "save_loomkey",
    "sha256_bytes",
    "sha256_file",
    "token_char_end_map",
    "validate_discovery_mechanism",
    "validate_loomcore",
    "validate_package",
]
