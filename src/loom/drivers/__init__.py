# Depends on: __future__, loom.drivers.{mtp_math,ops,orthogonal_merge}.
# Provides: Public pure-CPU exports for Triple-Gauge orthogonal driver merging, MTP transplant alignment, and LoopRes R>=2 driver configuration/inspection helpers.
"""Triple-Gauge orthogonal drivers, LoopRes R>=2, and zero-replay speculative decoding."""

from __future__ import annotations

from loom.drivers.mtp_math import (
    QWEN38_MTP_KEYS,
    QWEN38_MTP_SPEC,
    dequantize_affine_numpy,
    pack_uint32_affine_numpy,
    quantize_affine_numpy,
    transform_mtp_weights_f64,
    unpack_uint32_affine_numpy,
    verify_mtp_transplant_parity_f64,
)
from loom.drivers.ops import (
    DEFAULT_DRIVER_SYSTEM,
    DEFAULT_SPEC_DRAFT,
    DRIVER_ALIASES,
    THINK_HANDOFF_TEXT,
    build_think_handoff,
    format_openai_chat_response,
    inspect_driver_dir,
    resolve_driver_spec,
    resolve_spec_config,
    split_thinking,
)
from loom.drivers.orthogonal_merge import (
    apply_mlp2_f64,
    apply_vo_diag_f64,
    block_hadamard_vec,
    left_mul_block_rt,
    merge_orthogonal_delta,
    right_mul_block_r,
    sylvester_hadamard,
    verify_triple_gauge_parity_f64,
)

__all__ = [
    "DEFAULT_DRIVER_SYSTEM",
    "DEFAULT_SPEC_DRAFT",
    "DRIVER_ALIASES",
    "QWEN38_MTP_KEYS",
    "QWEN38_MTP_SPEC",
    "THINK_HANDOFF_TEXT",
    "apply_mlp2_f64",
    "apply_vo_diag_f64",
    "block_hadamard_vec",
    "build_think_handoff",
    "dequantize_affine_numpy",
    "format_openai_chat_response",
    "inspect_driver_dir",
    "left_mul_block_rt",
    "merge_orthogonal_delta",
    "pack_uint32_affine_numpy",
    "quantize_affine_numpy",
    "resolve_driver_spec",
    "resolve_spec_config",
    "right_mul_block_r",
    "split_thinking",
    "sylvester_hadamard",
    "transform_mtp_weights_f64",
    "unpack_uint32_affine_numpy",
    "verify_mtp_transplant_parity_f64",
    "verify_triple_gauge_parity_f64",
]
