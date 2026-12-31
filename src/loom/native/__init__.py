# Depends on: __future__, loom.native.{adaptive_halt,bundle,memory_b,registry_schema,registry_store,rkey,router,sensory,stream}.
# Provides: Public pure-CPU exports for RogueWeights custom looped Core OS (`LoomVResLoop` v1.1–v1.5) bundles, Memory B fact banks, Vision Sensory Cartridge & 1-row `<eos>` dial, Weber-Fechner cartridge routing, streaming result schema, and adaptive early halting.
"""Custom looped Core OS (`LoomVResLoop` v1.1–v1.5) bundles, Memory B, sensory cartridges, routing, and halting."""

from __future__ import annotations

from loom.native.adaptive_halt import (
    AdaptiveHaltConfig,
    AdaptiveHaltTrace,
    check_confidence_halt_step,
    check_single_token_halt,
    vectorized_halt_step,
)
from loom.native.bundle import (
    DEFAULT_HF_NATIVE_REPO,
    NATIVE_MODEL_ALIASES,
    NATIVE_SCHEMA_VERSION,
    default_native_model_dir,
    discover_native_cartridges,
    pull_native_model,
    resolve_native_bundle,
    resolve_native_model_spec,
    validate_native_bundle,
    write_native_bundle_manifest,
)
from loom.native.memory_b import (
    FactBankMLX,
    MemoryBConfig,
    estimate_fact_bank_bytes,
    load_fact_bank,
    save_fact_bank,
)
from loom.native.router import (
    CartridgeEnergyBaseline,
    DEFAULT_NEUTRAL_PROBES,
    NativeCartridgeRouter,
    NativeRouteDecision,
    fit_energy_baseline,
    score_energy_surge,
    select_active_cartridges,
)
from loom.native.sensory import (
    VisionSensoryCartridge,
    extract_quadrant_visual_descriptor,
    fit_vision_sensory_cartridge,
    load_eos_dial,
    load_vision_cartridge,
    project_visual_prefix,
    save_eos_dial,
    save_vision_cartridge,
    solve_chat_eos_dial,
)
from loom.native.registry_schema import (
    CORE_ABI_SPECS, DEFAULT_CORE_ABI, MEMORY_A_SPECIES, ORGAN_KINDS,
    build_cartridge_card, build_pack_recipe, build_registry_index, default_registry_repo,
    format_lineage_tree, pack_v2_to_legacy_entry, read_cartridge_card, resolve_core_abi,
    search_registry, validate_cartridge_card, validate_pack_recipe, validate_registry_index,
)
from loom.native.registry_store import (
    default_registry_dir, discover_installed_registry, load_local_registry_index,
    merge_bundle_and_registry_assets, pull_registry_index, pull_registry_item, pull_registry_pack,
    resolve_rkeys_for_paths,
)
from loom.native.rkey import (
    RKeyRecord, check_native_stack_compatibility, extract_cartridge_sketch_np,
    format_compat_report, load_rkey, save_rkey,
)
from loom.native.stream import StreamResult

__all__ = [
    "AdaptiveHaltConfig",
    "AdaptiveHaltTrace",
    "CartridgeEnergyBaseline",
    "DEFAULT_HF_NATIVE_REPO",
    "DEFAULT_NEUTRAL_PROBES",
    "FactBankMLX",
    "MemoryBConfig",
    "NATIVE_MODEL_ALIASES",
    "NATIVE_SCHEMA_VERSION",
    "NativeCartridgeRouter",
    "NativeRouteDecision",
    "StreamResult",
    "VisionSensoryCartridge",
    "check_confidence_halt_step",
    "check_single_token_halt",
    "default_native_model_dir",
    "discover_native_cartridges",
    "estimate_fact_bank_bytes",
    "extract_quadrant_visual_descriptor",
    "fit_energy_baseline",
    "fit_vision_sensory_cartridge",
    "load_eos_dial",
    "load_fact_bank",
    "load_vision_cartridge",
    "project_visual_prefix",
    "pull_native_model",
    "resolve_native_bundle",
    "resolve_native_model_spec",
    "save_eos_dial",
    "save_fact_bank",
    "save_vision_cartridge",
    "score_energy_surge",
    "select_active_cartridges",
    "solve_chat_eos_dial",
    "validate_native_bundle",
    "vectorized_halt_step",
    "write_native_bundle_manifest",
]
