# Depends on: __future__, loom.ergo.catalog, loom.ergo.silicon_alu.
# Provides: Public package exports for `loom.ergo` (LoomCore-Ergo-1.1T standalone runtime, Hermit Crab v4, heterogeneous multi-cartridge stack, and Router-Triggered Silicon ALU co-processor).
"""Standalone LoomCore-Ergo-1.1T runtime, Hermit Crab v4, and multi-cartridge package."""

from __future__ import annotations

from loom.ergo.catalog import (
    DEFAULT_ERGO_HF_REPO,
    default_ergo_dir,
    discover_ergo_cartridges,
    resolve_ergo_cartridge_path,
)
from loom.ergo.silicon_alu import (
    ALU_ROUTER_CONE,
    get_digit_continuation_ids,
    score_alu_router_cone,
    try_eval_math_trigger,
)

__all__ = [
    "ALU_ROUTER_CONE",
    "DEFAULT_ERGO_HF_REPO",
    "default_ergo_dir",
    "discover_ergo_cartridges",
    "get_digit_continuation_ids",
    "resolve_ergo_cartridge_path",
    "score_alu_router_cone",
    "try_eval_math_trigger",
]
