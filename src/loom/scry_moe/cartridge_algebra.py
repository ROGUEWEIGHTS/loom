# Depends on: __future__, math, typing, numpy.
# Provides: Pure-FP64 Cartridge Algebra (`gram_operator_pair_metrics`, `cartridge_interference_matrix`, `project_orthogonal_complement_wdown`, `combine_weighted_expert_maps`) for zero-data static commutator interference detection ||[G_A, G_B]||_F, orthogonal-complement collateral protection, and signed/weighted cartridge skill arithmetic.
"""Zero-data Cartridge Algebra: commutator interference, orthogonal-complement guards, and skill arithmetic."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def _compress_factor(factor: np.ndarray, *, max_rank: int = 64) -> np.ndarray:
    """Compress factor F (D, m) so F @ F.T is preserved up to `max_rank` in O(D m min(D,m))."""
    f = np.asarray(factor, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] == 0:
        return np.zeros((f.shape[0] if f.ndim == 2 else 0, 0), dtype=np.float64)
    if f.shape[1] <= max_rank:
        return f
    u, s, _ = np.linalg.svd(f, full_matrices=False)
    k = min(int(max_rank), s.size)
    return u[:, :k] * s[:k][None, :]


def gram_operator_pair_metrics(
    factor_a: np.ndarray,
    factor_b: np.ndarray,
    *,
    max_rank: int = 64,
) -> dict[str, float]:
    """Exact O(D)-invariant overlap & commutator norm ||[G_A, G_B]||_F without forming D x D matrices.

    `G_A = F_A F_A^T / ||F_A F_A^T||_F`, `G_B = F_B F_B^T / ||F_B F_B^T||_F`.
    - `overlap_cos = Tr(G_A G_B)` in `[0, 1]`.
    - `commutator_frob = ||G_A G_B - G_B G_A||_F`: strictly 0 when A and B are either orthogonal
      OR share a common eigenbasis; strictly > 0 ONLY on oblique, interfering subspaces!
    """
    fa = _compress_factor(factor_a, max_rank=max_rank)
    fb = _compress_factor(factor_b, max_rank=max_rank)
    if fa.shape[0] != fb.shape[0]:
        raise ValueError(f"Ambient dim mismatch: {fa.shape[0]} vs {fb.shape[0]}")
    if fa.shape[1] == 0 or fb.shape[1] == 0:
        return {"overlap_cos": 0.0, "commutator_frob": 0.0, "norm_a": 0.0, "norm_b": 0.0}

    ka = fa.T @ fa  # (m_a, m_a)
    kb = fb.T @ fb  # (m_b, m_b)
    norm_a = math.sqrt(max(float(np.sum(ka * ka)), 0.0))
    norm_b = math.sqrt(max(float(np.sum(kb * kb)), 0.0))
    if norm_a <= 1e-30 or norm_b <= 1e-30:
        return {"overlap_cos": 0.0, "commutator_frob": 0.0, "norm_a": norm_a, "norm_b": norm_b}

    # Rescale factors so ||G_A||_F == ||G_B||_F == 1.0 (G = F F^T / ||F F^T||_F -> scale F by 1/sqrt(norm))
    sa = 1.0 / math.sqrt(norm_a)
    sb = 1.0 / math.sqrt(norm_b)
    ka_n = ka * (sa * sa)
    kb_n = kb * (sb * sb)
    c = (fa.T @ fb) * (sa * sb)  # (m_a, m_b)

    overlap_cos = float(np.clip(float(np.sum(c * c)), 0.0, 1.0))
    # ||[A, B]||_F^2 = 2 * (Tr(A^2 B^2) - Tr((AB)^2))
    # Tr(A^2 B^2) = Tr(K_A C K_B C^T);  Tr((AB)^2) = Tr((C C^T)^2) = ||C C^T||_F^2
    tr_a2b2 = float(np.sum((ka_n @ c) * (c @ kb_n)))
    cct = c @ c.T
    tr_abab = float(np.sum(cct * cct))
    comm_sq = max(0.0, 2.0 * (tr_a2b2 - tr_abab))
    return {
        "overlap_cos": round(overlap_cos, 6),
        "commutator_frob": round(math.sqrt(comm_sq), 6),
        "norm_a": round(norm_a, 6),
        "norm_b": round(norm_b, 6),
    }


def _cart_layer_factor(
    u_arr: np.ndarray,
    s_arr: np.ndarray,
    expert_ids: Sequence[int],
    *,
    rank_per_expert: int = 4,
    max_rank: int = 48,
) -> np.ndarray:
    """Build compact write/read Gram factor `(D, m)` for one cartridge at one layer from atlas arrays."""
    d_model = int(u_arr.shape[1])
    if not expert_ids:
        return np.zeros((d_model, 0), dtype=np.float64)
    r = min(int(rank_per_expert), int(u_arr.shape[2]))
    eids = [int(e) for e in expert_ids if 0 <= int(e) < u_arr.shape[0]]
    if not eids:
        return np.zeros((d_model, 0), dtype=np.float64)
    blocks = [np.asarray(u_arr[e, :, :r], dtype=np.float64) * np.asarray(s_arr[e, :r], dtype=np.float64)[None, :] for e in eids]
    return _compress_factor(np.concatenate(blocks, axis=1), max_rank=max_rank)


def cartridge_interference_matrix(
    cart_expert_maps: Mapping[str, Mapping[int, Sequence[int]]],
    atlas_u_out: Mapping[int, np.ndarray],
    atlas_s_out: Mapping[int, np.ndarray],
    *,
    atlas_u_in: Mapping[int, np.ndarray] | None = None,
    atlas_s_in: Mapping[int, np.ndarray] | None = None,
    base_expert_map: Mapping[int, Sequence[int]] | None = None,
    rank_per_expert: int = 4,
    max_rank: int = 48,
) -> dict[str, Any]:
    """Compute zero-data pairwise commutator, overlap, Jaccard, and cross-layer flow matrices across cartridges."""
    names = sorted(cart_expert_maps.keys())
    n = len(names)
    layers = sorted(int(l) for l in atlas_u_out.keys())
    base_sets = {int(l): {int(e) for e in base_expert_map.get(l, ())} for l in layers} if base_expert_map else {}

    # Pre-compress per-layer specialist-only write factors (peeling Base-Glue expert indices if provided)
    f_out: dict[tuple[str, int], np.ndarray] = {}
    f_in: dict[tuple[str, int], np.ndarray] = {}
    spec_sets: dict[tuple[str, int], set[int]] = {}
    for name in names:
        emap = cart_expert_maps[name]
        for l in layers:
            eids = sorted({int(e) for e in emap.get(l, ())} - base_sets.get(l, set()))
            spec_sets[(name, l)] = set(eids)
            f_out[(name, l)] = _cart_layer_factor(
                atlas_u_out[l], atlas_s_out[l], eids, rank_per_expert=rank_per_expert, max_rank=max_rank
            )
            if atlas_u_in is not None and atlas_s_in is not None and l in atlas_u_in:
                f_in[(name, l)] = _cart_layer_factor(
                    atlas_u_in[l], atlas_s_in[l], eids, rank_per_expert=rank_per_expert, max_rank=max_rank
                )

    comm_mat = np.zeros((n, n), dtype=np.float64)
    overlap_mat = np.eye(n, dtype=np.float64)
    jaccard_mat = np.eye(n, dtype=np.float64)
    dir_flow_mat = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            ni, nj = names[i], names[j]
            comms, ovs = [], []
            inter_tot, union_tot = 0, 0
            for l in layers:
                si, sj = spec_sets[(ni, l)], spec_sets[(nj, l)]
                inter_tot += len(si & sj)
                union_tot += len(si | sj)
                if f_out[(ni, l)].shape[1] > 0 and f_out[(nj, l)].shape[1] > 0:
                    m = gram_operator_pair_metrics(f_out[(ni, l)], f_out[(nj, l)], max_rank=max_rank)
                    comms.append(m["commutator_frob"])
                    ovs.append(m["overlap_cos"])
            c_mean = float(np.mean(comms)) if comms else 0.0
            o_mean = float(np.mean(ovs)) if ovs else 0.0
            jacc = float(inter_tot / max(union_tot, 1))
            comm_mat[i, j] = comm_mat[j, i] = c_mean
            overlap_mat[i, j] = overlap_mat[j, i] = o_mean
            jaccard_mat[i, j] = jaccard_mat[j, i] = jacc

            if atlas_u_in is not None and atlas_s_in is not None:
                f_ij, f_ji = [], []
                for idx_l in range(len(layers) - 1):
                    la, lb = layers[idx_l], layers[idx_l + 1]
                    if f_out[(ni, la)].shape[1] > 0 and f_in[(nj, lb)].shape[1] > 0:
                        f_ij.append(gram_operator_pair_metrics(f_out[(ni, la)], f_in[(nj, lb)], max_rank=max_rank)["overlap_cos"])
                    if f_out[(nj, la)].shape[1] > 0 and f_in[(ni, lb)].shape[1] > 0:
                        f_ji.append(gram_operator_pair_metrics(f_out[(nj, la)], f_in[(ni, lb)], max_rank=max_rank)["overlap_cos"])
                dir_flow_mat[i, j] = float(np.mean(f_ij)) if f_ij else 0.0
                dir_flow_mat[j, i] = float(np.mean(f_ji)) if f_ji else 0.0

    # Rank highest-interference pairs by commutator norm
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append({
                "cart_a": names[i],
                "cart_b": names[j],
                "commutator_frob": round(float(comm_mat[i, j]), 5),
                "overlap_cos": round(float(overlap_mat[i, j]), 5),
                "jaccard": round(float(jaccard_mat[i, j]), 5),
                "flow_a_to_b": round(float(dir_flow_mat[i, j]), 5),
                "flow_b_to_a": round(float(dir_flow_mat[j, i]), 5),
            })
    pairs.sort(key=lambda r: (-r["commutator_frob"], -r["overlap_cos"]))
    return {
        "names": names,
        "commutator_matrix": comm_mat,
        "overlap_matrix": overlap_mat,
        "jaccard_matrix": jaccard_mat,
        "directional_flow_matrix": dir_flow_mat,
        "ranked_pairs": pairs,
    }


def project_orthogonal_complement_wdown(
    w_down: np.ndarray,
    q_protected: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Project write matrix `W_down (D, d_ff)` onto `(I - Q Q^T)` so `Q^T (W_down_orth h) == 0` identically."""
    wd = np.asarray(w_down, dtype=np.float64)
    q = np.asarray(q_protected, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != wd.shape[0]:
        raise ValueError(f"Incompatible shapes: w_down={wd.shape}, q_protected={q.shape}")
    if q.shape[1] == 0:
        return wd.copy(), {"retained_energy_frac": 1.0, "removed_leakage_frac": 0.0, "max_residual_proj": 0.0}
    # Re-orthonormalize Q defensively so projection is exact idempotent.
    q_orth, _ = np.linalg.qr(q, mode="reduced")
    proj = q_orth @ (q_orth.T @ wd)
    wd_orth = wd - proj
    tot_sq = max(float(np.sum(wd * wd)), 1e-30)
    ret_sq = float(np.sum(wd_orth * wd_orth))
    max_leak = float(np.max(np.abs(q_orth.T @ wd_orth)))
    return wd_orth, {
        "retained_energy_frac": round(ret_sq / tot_sq, 6),
        "removed_leakage_frac": round(max(0.0, 1.0 - ret_sq / tot_sq), 6),
        "max_residual_proj": max_leak,
    }


def combine_weighted_expert_maps(
    weighted_maps: Sequence[tuple[Mapping[int, Sequence[int]], float]],
) -> dict[int, tuple[list[int], list[float]]]:
    """Compose signed/weighted expert maps (`A + alpha*B - beta*C`) into per-layer `(expert_ids, scales)`.

    Experts with combined scale `|s| <= 1e-6` cancel out cleanly (exact additive cancellation `A - A = 0`).
    """
    acc: dict[int, dict[int, float]] = {}
    for emap, weight in weighted_maps:
        w = float(weight)
        if abs(w) <= 1e-9:
            continue
        for li, eids in emap.items():
            ld = acc.setdefault(int(li), {})
            for e in eids:
                ei = int(e)
                ld[ei] = ld.get(ei, 0.0) + w
    out: dict[int, tuple[list[int], list[float]]] = {}
    for li, ld in sorted(acc.items()):
        kept = [(e, s) for e, s in sorted(ld.items()) if abs(s) > 1e-6]
        if kept:
            out[li] = ([e for e, _ in kept], [float(s) for _, s in kept])
    return out
