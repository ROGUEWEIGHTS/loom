# Depends on: __future__, loom.runtime.{arch,auto_pager,catalog,hub,nvme_store,pager,qwen35_engine,qwen35_streamer,server_protocol}.
# Provides: Pure-CPU runtime catalog, Hugging Face Hub pull helpers, architecture detection, Automatic Cartridge Pager, zero-shard-load NVMe store, Qwen3.5-397B runtime/streamers, and OpenAI serve protocol exports (MLX runtime modules are imported lazily).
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
from loom.runtime.hub import (
    BUNDLES,
    DEFAULT_HF_ORG,
    CartridgePullSpec,
    ensure_ready,
    pull_cartridges,
    pull_core,
    pull_key,
    resolve_cartridge_specs,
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
from loom.runtime.equivariant_bsd_gate import (
    PositiveLaplaceGate,
    build_isotypical_router,
    neural_sha_defect,
    quotient_gate_with_sha_mx,
    score_isotypical_router_mass,
    strong_bsd_alpha,
    subspace_period_gain,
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
    "BUNDLES",
    "CHIMERA_KEYS",
    "CartridgeEntry",
    "CartridgeLibraryIndex",
    "CartridgePager",
    "CartridgePullSpec",
    "CartridgeSlot",
    "ChatRequest",
    "CoreArchSpec",
    "CrossFamily397BStreamer",
    "DEFAULT_HF_ORG",
    "HOST_SPECS",
    "HostSpec",
    "MockLoomBackend",
    "Native397BStreamer",
    "PageCandidate",
    "PageDecision",
    "PageEvent",
    "PositiveLaplaceGate",
    "PromptCompiledExpertPager",
    "Qwen35LoomRuntime",
    "RawSafetensorsExpertStore",
    "SHOWCASE_PROMPTS",
    "SLOT_SPECS",
    "ShowcasePrompt",
    "apply_scry_lookahead",
    "build_isotypical_router",
    "collect_cartridge_provenance",
    "default_loom_dir",
    "detect_core_arch",
    "discover_loom_assets",
    "ensure_ready",
    "neural_sha_defect",
    "parse_chat_request",
    "pull_cartridges",
    "pull_core",
    "pull_key",
    "quotient_gate_with_sha_mx",
    "recommend_prompt",
    "resolve_cartridge_chain",
    "resolve_cartridge_specs",
    "score_isotypical_router_mass",
    "score_zeroshot_item",
    "select_prompt_compiled_experts",
    "strong_bsd_alpha",
    "subspace_period_gain",
    "summarize_dissociation",
    "topk_to_flat_mass",
]
