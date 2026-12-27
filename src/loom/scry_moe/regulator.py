# Depends on: __future__, math, typing, numpy, loom.scry_moe.cartridge_algebra.
# Provides: Pure-CPU FP64 m-way Cartridge Regulator algebra (`cartridge_regulator_matrix`, `regulator_stackability_score`, `detect_isogeny_bridges`) for zero-data multi-cartridge stackability prediction (log det G_S) and hidden multi-domain mid-tier bridge peeling.
"""Zero-data Cartridge Regulator Gram determinants and multi-domain isogeny bridge discovery."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from loom.scry_moe.cartridge_algebra import _cart_layer_factor, gram_operator_pair_metrics


def cartridge_regulator_matrix(
    cart_expert_maps: Mapping[str, Mapping[int, Sequence[int]]],
    atlas_u_out: Mapping[int, np.ndarray],
    atlas_s_out: Mapping[int, np.ndarray],
    *,
    base_expert_map: Mapping[int, Sequence[int]] | None = None,
    rank_per_expert: int = 4,
    max_rank: int = 48,
    ridge: float = 1e-6,
) -> dict[str, Any]:
    """Compute the m x m zero-data Cartridge Regulator Gram matrix G_ij = mean_l Tr(G_i G_j).

    - `regulator_logdet = log det(G + ridge I)` measures m-way global independence (`0.0` = fully
      orthogonal stack; strongly negative = higher-order multi-cartridge redundancy/collision).
    - `stackability_index = exp(logdet / m)` in `(0, 1]` is a scale-free per-cartridge independence score.
    """
    names = sorted(cart_expert_maps.keys())
    m = len(names)
    layers = sorted(int(l) for l in atlas_u_out.keys())
    base_sets = {int(l): {int(e) for e in base_expert_map.get(l, ())} for l in layers} if base_expert_map else {}

    factors: dict[tuple[str, int], np.ndarray] = {}
    for name in names:
        emap = cart_expert_maps[name]
        for l in layers:
            eids = sorted({int(e) for e in emap.get(l, ())} - base_sets.get(l, set()))
            factors[(name, l)] = _cart_layer_factor(
                atlas_u_out[l], atlas_s_out[l], eids, rank_per_expert=rank_per_expert, max_rank=max_rank
            )

    gram = np.eye(m, dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            ovs = []
            for l in layers:
                fi, fj = factors[(names[i], l)], factors[(names[j], l)]
                if fi.shape[1] > 0 and fj.shape[1] > 0:
                    ovs.append(gram_operator_pair_metrics(fi, fj, max_rank=max_rank)["overlap_cos"])
            val = float(np.mean(ovs)) if ovs else 0.0
            gram[i, j] = gram[j, i] = val

    gram = 0.5 * (gram + gram.T)
    eigs, evecs = np.linalg.eigh(gram)
    eigs_pos = np.maximum(eigs, float(ridge))
    logdet = float(np.sum(np.log(eigs_pos)))
    stack_idx = math.exp(logdet / max(float(m), 1.0)) if m > 0 else 1.0

    return {
        "names": names,
        "gram_matrix": gram,
        "eigenvalues": eigs,
        "eigenvectors": evecs,
        "regulator_logdet": round(logdet, 6),
        "stackability_index": round(stack_idx, 6),
        "min_eigenvalue": round(float(eigs[0]), 6) if m > 0 else 1.0,
        "max_eigenvalue": round(float(eigs[-1]), 6) if m > 0 else 1.0,
    }


def regulator_stackability_score(
    regulator_result: Mapping[str, Any],
    subset_names: Sequence[str],
    *,
    ridge: float = 1e-6,
) -> dict[str, float]:
    """Evaluate zero-data Stackability Score log det(G_S) for any subset of cartridges."""
    all_names: list[str] = list(regulator_result["names"])
    idx = [all_names.index(n) for n in subset_names if n in all_names]
    if not idx:
        return {"n_carts": 0, "regulator_logdet": 0.0, "stackability_index": 1.0, "min_eigenvalue": 1.0}
    sub = np.asarray(regulator_result["gram_matrix"], dtype=np.float64)[np.ix_(idx, idx)]
    eigs = np.maximum(np.linalg.eigvalsh(sub), float(ridge))
    ld = float(np.sum(np.log(eigs)))
    return {
        "n_carts": len(idx),
        "regulator_logdet": round(ld, 6),
        "stackability_index": round(math.exp(ld / float(len(idx))), 6),
        "min_eigenvalue": round(float(eigs[0]), 6),
    }


def detect_isogeny_bridges(
    regulator_result: Mapping[str, Any],
    cart_expert_maps: Mapping[str, Mapping[int, Sequence[int]]],
    *,
    base_expert_map: Mapping[int, Sequence[int]] | None = None,
    loading_threshold: float = 0.28,
    min_domains: int = 3,
    min_domain_frac: float = 0.60,
) -> list[dict[str, Any]]:
    """Discover hidden multi-domain 'isogeny' bridges from shared & collapsed regulator eigenmodes."""
    names: list[str] = list(regulator_result["names"])
    eigs = np.asarray(regulator_result["eigenvalues"], dtype=np.float64)
    evecs = np.asarray(regulator_result["eigenvectors"], dtype=np.float64)
    base_sets: dict[int, set[int]] = {}
    if base_expert_map:
        for l, eids in base_expert_map.items():
            base_sets[int(l)] = {int(e) for e in eids}

    seen_clusters: set[tuple[str, ...]] = set()
    bridges: list[dict[str, Any]] = []

    cand_modes = [i for i in range(len(eigs) - 1, -1, -1) if eigs[i] >= 1.35] + [
        i for i in range(len(eigs)) if eigs[i] <= 0.45
    ]
    for mode_idx in cand_modes:
        vec = evecs[:, mode_idx]
        sides = [
            [names[j] for j in range(len(names)) if vec[j] >= loading_threshold],
            [names[j] for j in range(len(names)) if vec[j] <= -loading_threshold],
        ]
        for members in sides:
            members_t = tuple(sorted(members))
            if len(members_t) < int(min_domains) or members_t in seen_clusters:
                continue
            seen_clusters.add(members_t)
            need = max(int(min_domains), int(math.ceil(float(min_domain_frac) * len(members_t))))
            slot_counts: dict[tuple[int, int], int] = {}
            total_member_slots = 0
            for dom in members_t:
                emap = cart_expert_maps[dom]
                for l, eids in emap.items():
                    li = int(l)
                    bset = base_sets.get(li, set())
                    for e in eids:
                        ei = int(e)
                        if ei not in bset:
                            slot_counts[(li, ei)] = slot_counts.get((li, ei), 0) + 1
                            total_member_slots += 1
            bridge_slots = sorted(slot for slot, cnt in slot_counts.items() if cnt >= need)
            if not bridge_slots:
                continue
            extra_saved = sum(slot_counts[s] - 1 for s in bridge_slots)
            bridge_map: dict[int, list[int]] = {}
            for li, ei in bridge_slots:
                bridge_map.setdefault(li, []).append(ei)
            sub_score = regulator_stackability_score(regulator_result, members_t)
            bridges.append({
                "mode_type": "shared_cluster" if eigs[mode_idx] >= 1.35 else "near_null_collision",
                "eigenvalue": round(float(eigs[mode_idx]), 5),
                "members": list(members_t),
                "stackability_index": sub_score["stackability_index"],
                "n_bridge_experts": len(bridge_slots),
                "duplicate_slots_saved": int(extra_saved),
                "savings_frac_of_cluster": round(extra_saved / max(float(total_member_slots), 1.0), 4),
                "bridge_expert_map": bridge_map,
            })

    bridges.sort(key=lambda r: (-r["duplicate_slots_saved"], r["stackability_index"]))
    return bridges
