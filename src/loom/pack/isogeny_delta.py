# Depends on: __future__, json, math, pathlib, typing, numpy, loom.pack.{delta,schema}, loom.scry_moe.regulator.
# Provides: Pure-CPU mid-tier Isogeny Bridge lossless delta packing (`plan_isogeny_bridge_deltas`, `pack_isogeny_bridge_deltas`) factoring multi-domain sibling clusters discovered by the Cartridge Regulator into shared bridge `.loomcart/` packages + bit-exact member deltas.
"""Mid-tier Isogeny Bridge lossless delta packing built on Cartridge Regulator eigenmodes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from loom.pack.delta import (
    _normalize_expert_map,
    pack_base_and_delta_cartridges,
    resolve_delta_dependencies,
)
from loom.scry_moe.regulator import (
    cartridge_regulator_matrix,
    detect_isogeny_bridges,
    regulator_stackability_score,
)


def _load_manifest_expert_map(cart_dir: Path) -> tuple[str, dict[int, list[int]]]:
    man = json.loads((Path(cart_dir) / "manifest.json").read_text(encoding="utf-8"))
    dom = str(man.get("domain_id") or Path(cart_dir).stem)
    full: dict[int, set[int]] = {}
    for field in ("expert_map", "base_expert_map"):
        for k, v in (man.get(field) or {}).items():
            full.setdefault(int(k), set()).update(int(e) for e in v)
    return dom, {k: sorted(v) for k, v in sorted(full.items()) if v}


def plan_isogeny_bridge_deltas(
    cart_dirs: Sequence[Path],
    atlas_u_out: Mapping[int, np.ndarray],
    atlas_s_out: Mapping[int, np.ndarray],
    *,
    base_glue_cart: Path | None = None,
    rank_per_expert: int = 4,
    max_rank: int = 32,
    loading_threshold: float = 0.22,
    min_domains: int = 3,
    min_domain_frac: float = 0.60,
) -> dict[str, Any]:
    """Zero-data Regulator audit + mid-tier Isogeny Bridge compression plan over packed `.loomcart/` dirs."""
    cart_maps: dict[str, dict[int, list[int]]] = {}
    dir_by_dom: dict[str, Path] = {}
    for cd in sorted(Path(p) for p in cart_dirs):
        dom, emap = _load_manifest_expert_map(cd)
        if emap and dom not in cart_maps:
            cart_maps[dom] = emap
            dir_by_dom[dom] = cd

    base_map = _load_manifest_expert_map(base_glue_cart)[1] if base_glue_cart is not None else None
    reg = cartridge_regulator_matrix(
        cart_maps, atlas_u_out, atlas_s_out, base_expert_map=base_map,
        rank_per_expert=rank_per_expert, max_rank=max_rank,
    )
    bridges = detect_isogeny_bridges(
        reg, cart_maps, base_expert_map=base_map,
        loading_threshold=loading_threshold, min_domains=min_domains, min_domain_frac=min_domain_frac,
    )
    return {
        "n_carts": len(cart_maps),
        "global_stackability_index": reg["stackability_index"],
        "global_regulator_logdet": reg["regulator_logdet"],
        "dir_by_domain": {k: str(v) for k, v in dir_by_dom.items()},
        "bridges": bridges,
        "regulator": reg,
    }


def pack_isogeny_bridge_deltas(
    cluster_cart_dirs: Sequence[Path],
    out_dir: Path,
    *,
    bridge_name: str = "isogeny_bridge.loomcart",
    min_cluster_freq: int | None = None,
    bridge_mechanism: str | None = None,
) -> dict[str, Any]:
    """Factor a sibling cluster of `.loomcart/` packages into one shared Isogeny Bridge + lossless deltas.

    Uses raw-byte safetensors slicing via `pack_base_and_delta_cartridges`, producing standard
    `delta_of` packages directly loadable by `resolve_delta_dependencies` and `LoomCoreRuntime.mount`.
    """
    dirs = [Path(p) for p in cluster_cart_dirs]
    if len(dirs) < 2:
        raise ValueError("pack_isogeny_bridge_deltas requires at least 2 sibling cartridge directories")
    freq = int(min_cluster_freq) if min_cluster_freq is not None else max(2, int(math.ceil(0.60 * len(dirs))))
    rep = pack_base_and_delta_cartridges(
        dirs,
        Path(out_dir),
        min_freq=freq,
        base_name=bridge_name,
        base_mechanism=bridge_mechanism,
    )
    # Verify exact dependency resolution round-trip on every produced delta & compute exact byte savings
    delta_dirs = [Path(out_dir) / d.name for d in dirs]
    entries, _ = resolve_delta_dependencies(delta_dirs)
    raw_bytes = sum((d / "experts.safetensors").stat().st_size for d in dirs)
    bridge_bytes = (Path(out_dir) / bridge_name / "experts.safetensors").stat().st_size
    delta_bytes = sum((d / "experts.safetensors").stat().st_size for d in delta_dirs)
    factored_bytes = bridge_bytes + delta_bytes
    savings_pct = round(100.0 * (1.0 - factored_bytes / max(float(raw_bytes), 1.0)), 2) if raw_bytes > 0 else 0.0
    return {
        **rep,
        "bridge_name": bridge_name,
        "min_cluster_freq": freq,
        "resolved_load_entries": len(entries),
        "raw_cluster_mb": round(raw_bytes / 1e6, 2),
        "factored_cluster_mb": round(factored_bytes / 1e6, 2),
        "byte_savings_pct": savings_pct,
    }


def stackability_report_for_domains(
    regulator_result: Mapping[str, Any],
    domains: Sequence[str],
) -> dict[str, Any]:
    """Return human-readable stackability tier ('clean', 'moderate', 'colliding') for a cartridge stack."""
    sc = regulator_stackability_score(regulator_result, domains)
    idx = float(sc["stackability_index"])
    tier = "clean" if idx >= 0.80 else ("moderate" if idx >= 0.60 else "colliding")
    return {**sc, "domains": list(domains), "stackability_tier": tier}
