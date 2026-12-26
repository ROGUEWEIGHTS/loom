# Depends on: __future__, loom.runtime.{auto_pager,catalog,nvme_store,pager,server_protocol}.
# Provides: Pure-CPU runtime catalog, Automatic Cartridge Pager, zero-shard-load NVMe store, and OpenAI serve protocol exports (MLX runtime modules are imported lazily).
"""Pure-MLX standalone LoomCore runtime, Auto-Pager, NVMe expert store, HTTP server, and deck."""

from __future__ import annotations

from loom.runtime.auto_pager import AutoPagingController, PageEvent, topk_to_flat_mass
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
from loom.runtime.nvme_store import PromptCompiledExpertPager, RawSafetensorsExpertStore
from loom.runtime.pager import (
    CartridgeEntry,
    CartridgeLibraryIndex,
    CartridgePager,
    PageCandidate,
    PageDecision,
    apply_scry_lookahead,
    select_prompt_compiled_experts,
)
from loom.runtime.server_protocol import ChatRequest, MockLoomBackend, parse_chat_request

__all__ = [
    "AutoPagingController",
    "CHIMERA_KEYS",
    "CartridgeEntry",
    "CartridgeLibraryIndex",
    "CartridgePager",
    "CartridgeSlot",
    "ChatRequest",
    "HOST_SPECS",
    "HostSpec",
    "MockLoomBackend",
    "PageCandidate",
    "PageDecision",
    "PageEvent",
    "PromptCompiledExpertPager",
    "RawSafetensorsExpertStore",
    "SHOWCASE_PROMPTS",
    "SLOT_SPECS",
    "ShowcasePrompt",
    "apply_scry_lookahead",
    "default_loom_dir",
    "discover_loom_assets",
    "parse_chat_request",
    "recommend_prompt",
    "score_zeroshot_item",
    "select_prompt_compiled_experts",
    "summarize_dissociation",
    "topk_to_flat_mass",
]
