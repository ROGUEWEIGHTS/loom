# Depends on: __future__, loom.compiler.ir.
# Provides: Pure-CPU public exports for the Universal Behavioral Knowledge Compiler (`BindingPair`, `compute_intervention_effect`, `compute_2x2_binding`, `compute_centered_binding_matrix`, `verify_prefix_cut_stability`, `ir_sha256`, `save_knowledge_ir`, `load_knowledge_ir`, `summarize_knowledge_ir`).
"""Universal Behavioral Knowledge Compiler: tokenizer-agnostic IR, donor harvesting, and native cartridge codegen."""

from __future__ import annotations

from loom.compiler.ir import (
    IR_SCHEMA_VERSION,
    BindingPair,
    compute_2x2_binding,
    compute_centered_binding_matrix,
    compute_intervention_effect,
    ir_sha256,
    load_knowledge_ir,
    save_knowledge_ir,
    summarize_knowledge_ir,
    verify_prefix_cut_stability,
)

__all__ = [
    "IR_SCHEMA_VERSION",
    "BindingPair",
    "compute_2x2_binding",
    "compute_centered_binding_matrix",
    "compute_intervention_effect",
    "ir_sha256",
    "load_knowledge_ir",
    "save_knowledge_ir",
    "summarize_knowledge_ir",
    "verify_prefix_cut_stability",
]
