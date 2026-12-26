# Depends on: __future__, loom.runtime.{arch,auto_pager,catalog,nvme_store,pager,qwen35_engine,qwen35_streamer,server_protocol}.
# Provides: Pure-CPU runtime catalog, architecture detection, Automatic Cartridge Pager, zero-shard-load NVMe store, Qwen3.5-397B runtime/streamers, and OpenAI serve protocol exports (MLX runtime modules are imported lazily).
"""Pure-MLX standalone LoomCore runtime, Auto-Pager, NVMe expert store, HTTP server, and deck."""

from __future__ import annotations

from loom.runtime.arch import CoreArchSpec, detect_core_arch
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
from loom.runtime.qwen35_engine import (
    Qwen35LoomRuntime,
    collect_cartridge_provenance,
    resolve_cartridge_chain,
)
from loom.runtime.qwen35_streamer import CrossFamily397BStreamer, Native397BStreamer
from loom.runtime.server_protocol import ChatRequest, MockLoomBackend, parse_chat_request

__all__ = [
    "AutoPagingController",
    "CHIMERA_KEYS",
    "CartridgeEntry",
    "CartridgeLibraryIndex",
    "CartridgePager",
    "CartridgeSlot",
    "ChatRequest",
    "CoreArchSpec",
    "CrossFamily397BStreamer",
    "HOST_SPECS",
    "HostSpec",
    "MockLoomBackend",
    "Native397BStreamer",
    "PageCandidate",
    "PageDecision",
    "PageEvent",
    "PromptCompiledExpertPager",
    "Qwen35LoomRuntime",
    "RawSafetensorsExpertStore",
    "SHOWCASE_PROMPTS",
    "SLOT_SPECS",
    "ShowcasePrompt",
    "apply_scry_lookahead",
    "collect_cartridge_provenance",
    "default_loom_dir",
    "detect_core_arch",
    "discover_loom_assets",
    "parse_chat_request",
    "recommend_prompt",
    "resolve_cartridge_chain",
    "score_zeroshot_item",
    "select_prompt_compiled_experts",
    "summarize_dissociation",
    "topk_to_flat_mass",
]
