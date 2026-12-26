# Depends on: __future__, loom.runtime.catalog.
# Provides: Pure-CPU runtime catalog and audit exports (MLX runtime modules are imported lazily).
"""Pure-MLX standalone LoomCore runtime, streaming decoder, catalog, and interactive deck."""

from __future__ import annotations

from loom.runtime.catalog import (
    CHIMERA_KEYS,
    HOST_SPECS,
    SHOWCASE_PROMPTS,
    SLOT_SPECS,
    CartridgeSlot,
    HostSpec,
    ShowcasePrompt,
    default_loom_dir,
    discover_loom_assets,
    recommend_prompt,
    score_zeroshot_item,
    summarize_dissociation,
)

__all__ = [
    "CHIMERA_KEYS",
    "HOST_SPECS",
    "SHOWCASE_PROMPTS",
    "SLOT_SPECS",
    "CartridgeSlot",
    "HostSpec",
    "ShowcasePrompt",
    "default_loom_dir",
    "discover_loom_assets",
    "recommend_prompt",
    "score_zeroshot_item",
    "summarize_dissociation",
]
