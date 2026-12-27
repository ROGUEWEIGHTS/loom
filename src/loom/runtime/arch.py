# Depends on: __future__, dataclasses, json, pathlib.
# Provides: Pure-CPU `CoreArchSpec` and `detect_core_arch(core_dir)` auto-detecting Qwen4-35B 4-bus vs Qwen3.5-397B (and generic MoE) LoomCore packages from `config.json`.
"""Pure-CPU LoomCore architecture auto-detection from `config.json`."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class CoreArchSpec:
    """Detected structural OS geometry for a standalone `LoomCore` package."""

    arch: str                # "qwen4" | "qwen35"
    num_hidden_layers: int
    layer_start: int
    num_moe_layers: int
    num_experts: int
    top_k: int
    hidden_size: int
    hc_count: int
    routing_policy: str = "zero_masked"


def detect_core_arch(core_dir: Path) -> CoreArchSpec:
    """Inspect `core_dir/config.json` (and optional `manifest.json`) to classify donor architecture."""
    cdir = Path(core_dir).expanduser()
    cfg = json.loads((cdir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    man_p = cdir / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else {}

    mtype = str(tc.get("model_type") or cfg.get("model_type") or "").lower()
    hc_count = int(tc.get("hc_count", tc.get("hc_mult", man.get("hc_count", 1))))
    n_layers = int(tc.get("num_hidden_layers", man.get("n_layers", 40)))
    n_experts = int(tc.get("num_experts", tc.get("n_routed_experts", 256)))
    top_k = int(tc.get("num_experts_per_tok", 8 if n_experts <= 256 else 10))
    hidden = int(tc.get("hidden_size", man.get("hidden_size", 2048)))
    policy = str(man.get("routing_policy", "zero_masked"))

    if "deepseek_v41" in mtype:
        arch = "deepseek_v41"
        l_start = 0
    elif "qwen3_moe" in mtype:
        arch = "qwen3_moe"
        l_start = 0
        if "routing_policy" not in man:
            policy = "renorm_if_hit"
    elif hc_count > 1 or "qwen4" in mtype:
        arch = "qwen4"
        l_start = 4 if n_layers > 8 else 0
    elif "qwen3_5" in mtype or "qwen3.5" in mtype or n_experts >= 512 or n_layers >= 56:
        arch = "qwen35"
        l_start = 4 if n_layers > 8 else 0
    else:
        arch = "qwen4"
        l_start = 4 if n_layers > 8 else 0

    return CoreArchSpec(
        arch=arch,
        num_hidden_layers=n_layers,
        layer_start=l_start,
        num_moe_layers=max(1, n_layers - l_start),
        num_experts=n_experts,
        top_k=top_k,
        hidden_size=hidden,
        hc_count=hc_count,
        routing_policy=policy,
    )
