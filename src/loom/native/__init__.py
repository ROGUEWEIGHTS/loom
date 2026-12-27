# Depends on: __future__, loom.native.{adaptive_halt,bundle,router}.
# Provides: Public pure-CPU exports for RogueWeights custom looped Core OS (`LoomVResLoopPlus` / `Loom-Core-150M`) bundles, Weber-Fechner 3D SwiGLU cartridge routing, and canonical-loop-height adaptive early halting.
"""Custom looped Core OS (`LoomVResLoopPlus`) runtime, cartridge routing, and adaptive halting."""

from __future__ import annotations

from loom.native.adaptive_halt import AdaptiveHaltConfig, AdaptiveHaltTrace, check_single_token_halt, vectorized_halt_step
from loom.native.bundle import (
    DEFAULT_HF_NATIVE_REPO,
    NATIVE_SCHEMA_VERSION,
    discover_native_cartridges,
    resolve_native_bundle,
    validate_native_bundle,
    write_native_bundle_manifest,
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

__all__ = [
    "AdaptiveHaltConfig",
    "AdaptiveHaltTrace",
    "CartridgeEnergyBaseline",
    "DEFAULT_HF_NATIVE_REPO",
    "DEFAULT_NEUTRAL_PROBES",
    "NATIVE_SCHEMA_VERSION",
    "NativeCartridgeRouter",
    "NativeRouteDecision",
    "check_single_token_halt",
    "discover_native_cartridges",
    "fit_energy_baseline",
    "resolve_native_bundle",
    "score_energy_surge",
    "select_active_cartridges",
    "validate_native_bundle",
    "vectorized_halt_step",
    "write_native_bundle_manifest",
]
