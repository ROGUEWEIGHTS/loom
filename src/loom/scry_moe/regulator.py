# Depends on: __future__, math, typing, numpy, loom.scry_moe.cartridge_algebra.
# Provides: Pure-CPU FP64 m-way Cartridge Regulator algebra (`cartridge_regulator_matrix`, `regulator_stackability_score`, `detect_isogeny_bridges`) for zero-data multi-cartridge stackability prediction (log det G_S) and hidden multi-domain mid-tier bridge peeling.
"""Zero-data Cartridge Regulator Gram determinants and multi-domain isogeny bridge discovery."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from loom.scry_moe.cartridge_algebra import _cart_layer_factor


def _polar_orthonormal_basis(factor: np.ndarray, *, max_rank: int = 48, rel_tol: float = 1e-3) -> np.ndarray:
    """Return orthonormal polar subspace basis Q (D, k) for Grassmannian projector P = Q Q^T."""
    if factor.shape[1] == 0:
        return np.zeros((factor.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(factor, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((factor.shape[0], 0), dtype=np.float64)
    k = min(int(max_rank), max(1, int(np.sum(s >= float(rel_tol) * s[0]))))
    return u[:, :k]


def _normalize_expert_s_out(s_arr: np.ndarray) -> np.ndarray:
    """Unit-normalize each expert's singular-value vector to immunize against massive-activation s^4 outliers."""
    s = np.asarray(s_arr, dtype=np.float64)
    norms = np.linalg.norm(s, axis=1, keepdims=True)
    return np.divide(s, np.maximum(norms, 1e-12))


def cartridge_regulator_matrix(
    cart_expert_maps: Mapping[str, Mapping[int, Sequence[int]]],
    atlas_u_out: Mapping[int, np.ndarray],
    atlas_s_out: Mapping[int, np.ndarray],
    *,
    base_expert_map: Mapping[int, Sequence[int]] | None = None,
    rank_per_expert: int = 4,
    max_rank: int = 48,
    ridge: float = 1e-6,
    normalize_mode: str = "grassmann_polar",
) -> dict[str, Any]:
    """Compute the m x m zero-data PSD Cartridge Regulator Gram matrix over direct-sum layer space.

    `normalize_mode`:
    - `'grassmann_polar'` (default): unit-normalizes each expert's `s_out`, forms layer orthonormal
      projectors `P_{i,l} = Q_{i,l} Q_{i,l}^T`, and averages layer-normalized Grassmannian overlaps
      `Tr(P_{i,l} P_{j,l}) / sqrt(r_i r_j)`. Immune to 40-90x massive-activation `s^4` outliers (397B).
    - `'expert_unit'`: unit-normalizes per-expert `s_out` before `||F_{i,l}^T F_{j,l}||_F^2`.
    - `'raw'`: unnormalized Hilbert-Schmidt `sum_l ||F_{i,l}^T F_{j,l}||_F^2` (legacy).
    """
    if float(ridge) <= 0.0:
        raise ValueError(f"ridge must be > 0, got {ridge}")
    if normalize_mode not in ("grassmann_polar", "expert_unit", "raw"):
        raise ValueError(f"Unsupported normalize_mode {normalize_mode!r}")
    names = sorted(cart_expert_maps.keys())
    m = len(names)
    layers = sorted(int(l) for l in atlas_u_out.keys())
    base_sets = {int(l): {int(e) for e in base_expert_map.get(l, ())} for l in layers} if base_expert_map else {}

    factors: dict[tuple[str, int], np.ndarray] = {}
    for l in layers:
        s_eff = atlas_s_out[l] if normalize_mode == "raw" else _normalize_expert_s_out(atlas_s_out[l])
        for name in names:
            emap = cart_expert_maps[name]
            eids = sorted({int(e) for e in emap.get(l, ())} - base_sets.get(l, set()))
            fac = _cart_layer_factor(
                atlas_u_out[l], s_eff, eids, rank_per_expert=rank_per_expert, max_rank=max_rank
            )
            if normalize_mode == "grassmann_polar":
                fac = _polar_orthonormal_basis(fac, max_rank=max_rank)
            factors[(name, l)] = fac

    k_mat = np.zeros((m, m), dtype=np.float64)
    for l in layers:
        fl = [factors[(n, l)] for n in names]
        loc = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            fi = fl[i]
            if fi.shape[1] == 0:
                continue
            for j in range(i, m):
                fj = fl[j]
                if fj.shape[1] == 0:
                    continue
                cross = fi.T @ fj
                val = float(np.sum(cross * cross))
                loc[i, j] = loc[j, i] = val
        if normalize_mode == "grassmann_polar":
            ln = np.sqrt(np.maximum(np.diag(loc), 0.0))
            for i in range(m):
                if ln[i] <= 0.0:
                    continue
                for j in range(i, m):
                    if ln[j] > 0.0:
                        v = loc[i, j] / (ln[i] * ln[j])
                        k_mat[i, j] += v
                        if i != j:
                            k_mat[j, i] += v
        else:
            k_mat += loc

    diag = np.diag(k_mat)
    norms = np.sqrt(np.maximum(diag, 0.0))
    gram = np.zeros((m, m), dtype=np.float64)
    for i in range(m):
        if norms[i] <= 0.0:
            continue
        gram[i, i] = 1.0
        for j in range(i + 1, m):
            if norms[j] > 0.0:
                c = float(k_mat[i, j] / (norms[i] * norms[j]))
                gram[i, j] = gram[j, i] = c

    gram = 0.5 * (gram + gram.T)
    eigs, evecs = np.linalg.eigh(gram)
    r_val = float(ridge)
    sign, logdet = np.linalg.slogdet(gram + r_val * np.eye(m, dtype=np.float64))
    if m > 0 and sign <= 0.0:
        raise ValueError(f"Non-positive regularized Gram determinant (sign={sign})")
    ld = float(logdet) if m > 0 else 0.0
    stack_idx = math.exp(ld / float(m)) / (1.0 + r_val) if m > 0 else 1.0

    return {
        "names": names,
        "normalize_mode": normalize_mode,
        "gram_matrix": gram,
        "eigenvalues": eigs,
        "eigenvectors": evecs,
        "regulator_logdet": round(ld, 6),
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
    """Evaluate zero-data Stackability Score log det(G_S + ridge I) for any subset of cartridges."""
    if float(ridge) <= 0.0:
        raise ValueError(f"ridge must be > 0, got {ridge}")
    all_names: list[str] = list(regulator_result["names"])
    idx = [all_names.index(n) for n in subset_names if n in all_names]
    if not idx:
        return {"n_carts": 0, "regulator_logdet": 0.0, "stackability_index": 1.0, "min_eigenvalue": 1.0}
    sub = np.asarray(regulator_result["gram_matrix"], dtype=np.float64)[np.ix_(idx, idx)]
    eigs = np.linalg.eigvalsh(sub)
    r_val = float(ridge)
    sign, logdet = np.linalg.slogdet(sub + r_val * np.eye(len(idx), dtype=np.float64))
    if sign <= 0.0:
        raise ValueError(f"Non-positive regularized subset Gram determinant (sign={sign})")
    ld = float(logdet)
    return {
        "n_carts": len(idx),
        "regulator_logdet": round(ld, 6),
        "stackability_index": round(math.exp(ld / float(len(idx))) / (1.0 + r_val), 6),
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
