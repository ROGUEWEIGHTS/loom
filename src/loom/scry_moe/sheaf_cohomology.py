# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU FP64 sheaf cohomology primitives for `loom.scry_moe` (`sheaf_hodge_obstruction`, `hodge_h1_hole_fill`, `subspace_tamagawa_scale`) covering zero-model-load sparse H0/H1 diagnostics, cohomological gluing-bridge selection, and subspace-aware missing-mass compensation.
"""Sheaf Hodge H1 hole-filling and subspace-aware Tamagawa missing-mass scaling."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _laplace_lag_weights(
    src_slots: np.ndarray,
    dst_slots: np.ndarray,
    n_experts: int,
    rate: float,
) -> np.ndarray:
    """Positive-definite Laplace decay weight exp(-rate * |layer(dst) - layer(src)|)."""
    if rate <= 0.0:
        return np.ones(src_slots.shape, dtype=np.float64)
    l_src = src_slots // int(n_experts)
    l_dst = dst_slots // int(n_experts)
    return np.exp(-float(rate) * np.abs(l_dst - l_src).astype(np.float64))


def sheaf_hodge_obstruction(
    selected_slots: Sequence[int] | np.ndarray,
    fwd_idx: np.ndarray,
    fwd_val: np.ndarray,
    bwd_idx: np.ndarray,
    bwd_val: np.ndarray,
    *,
    n_layers: int,
    n_experts: int,
    laplace_rate: float = 0.20,
) -> dict[str, Any]:
    """Compute synthetic sheaf H^0 coherence, boundary H^1 obstruction, and Riemann-Roch score.

    Operates purely on sparse top-K `scry` graph shadows (`N_tot x K`, zero model weights loaded):
    - `internal_flow`: Laplace-weighted cross-layer flow glued inside `S`.
    - `boundary_h1_leak`: flow crossing `S <-> S_bar` (gluing obstruction).
    - `riemann_roch_chi`: `(internal_flow - boundary_h1_leak) / (internal_flow + boundary_h1_leak)` in `[-1, 1]`.
    - `betti0_components`: connected components of the induced subgraph on `S` (`1` = globally glued).
    """
    n_tot = int(n_layers) * int(n_experts)
    sel = np.unique(np.asarray(selected_slots, dtype=np.int64))
    sel = sel[(sel >= 0) & (sel < n_tot)]
    if sel.size == 0:
        return {
            "n_selected": 0,
            "internal_flow": 0.0,
            "boundary_h1_leak": 0.0,
            "internal_retention_ratio": 0.0,
            "riemann_roch_chi": -1.0,
            "betti0_components": 0,
            "active_layers": 0,
        }

    in_s = np.zeros(n_tot, dtype=bool)
    in_s[sel] = True

    f_dst = fwd_idx[sel]
    f_w = np.maximum(fwd_val[sel].astype(np.float64), 0.0)
    f_w = f_w * _laplace_lag_weights(sel[:, None], f_dst, n_experts, laplace_rate)
    f_in = in_s[f_dst]

    b_src = bwd_idx[sel]
    b_w = np.maximum(bwd_val[sel].astype(np.float64), 0.0)
    b_w = b_w * _laplace_lag_weights(b_src, sel[:, None], n_experts, laplace_rate)
    b_in = in_s[b_src]

    internal_flow = float(np.sum(f_w[f_in]) + np.sum(b_w[b_in])) * 0.5
    boundary_leak = float(np.sum(f_w[~f_in]) + np.sum(b_w[~b_in])) * 0.5
    tot = internal_flow + boundary_leak
    chi = (internal_flow - boundary_leak) / max(tot, 1e-30)

    m = int(sel.size)
    local_id = np.full(n_tot, -1, dtype=np.int32)
    local_id[sel] = np.arange(m, dtype=np.int32)
    parent = np.arange(m, dtype=np.int32)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for mask, nbrs in ((f_in & (f_w > 0.0), f_dst), (b_in & (b_w > 0.0), b_src)):
        rows, cols = np.nonzero(mask)
        for r, c in zip(rows.tolist(), cols.tolist()):
            u = int(r)
            v = int(local_id[int(nbrs[r, c])])
            if v >= 0:
                ru, rv = _find(u), _find(v)
                if ru != rv:
                    parent[ru] = rv
    roots = {_find(i) for i in range(m)}
    active_layers = int(np.unique(sel // int(n_experts)).size)

    return {
        "n_selected": m,
        "internal_flow": round(internal_flow, 6),
        "boundary_h1_leak": round(boundary_leak, 6),
        "internal_retention_ratio": round(internal_flow / max(tot, 1e-30), 6),
        "riemann_roch_chi": round(chi, 6),
        "betti0_components": len(roots),
        "active_layers": active_layers,
    }


def hodge_h1_hole_fill(
    seed_scores: np.ndarray,
    fwd_idx: np.ndarray,
    fwd_val: np.ndarray,
    bwd_idx: np.ndarray,
    bwd_val: np.ndarray,
    *,
    n_layers: int,
    n_experts: int,
    budget_k: int,
    seed_frac: float = 0.65,
    bridge_weight: float = 0.65,
    laplace_rate: float = 0.20,
    selmer_layer_weights: Sequence[float] | np.ndarray | None = None,
    pinned_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select `budget_k` sparse experts via Seed Core + Hodge H^1 Gluing-Bridge Hole-Filling."""
    n_tot = int(n_layers) * int(n_experts)
    scores = np.asarray(seed_scores, dtype=np.float64).reshape(n_tot).copy()
    if selmer_layer_weights is not None:
        lw = np.asarray(selmer_layer_weights, dtype=np.float64).reshape(int(n_layers))
        scores *= np.repeat(lw, int(n_experts))

    pin = (
        np.asarray(pinned_mask, dtype=bool).reshape(n_tot)
        if pinned_mask is not None
        else np.zeros(n_tot, dtype=bool)
    )
    scores_avail = np.where(pin, -1e30, scores)
    k_tot = min(int(budget_k), int(np.sum(~pin)))
    if k_tot <= 0:
        return np.zeros(0, dtype=np.int64), {"greedy_baseline": {}, "hole_filled": {}, "chi_gain": 0.0}

    k_seed = max(1, min(k_tot, int(round(float(seed_frac) * k_tot))))
    order_seed = np.argsort(-scores_avail)
    seed_slots = order_seed[:k_seed].astype(np.int64)
    greedy_slots = order_seed[:k_tot].astype(np.int64)

    before_stats = sheaf_hodge_obstruction(
        greedy_slots, fwd_idx, fwd_val, bwd_idx, bwd_val,
        n_layers=n_layers, n_experts=n_experts, laplace_rate=laplace_rate,
    )

    k_fill = k_tot - k_seed
    if k_fill <= 0:
        return seed_slots, {"greedy_baseline": before_stats, "hole_filled": before_stats, "chi_gain": 0.0, "n_seed": k_seed, "n_filled": 0}

    in_seed = np.zeros(n_tot, dtype=bool)
    in_seed[seed_slots] = True
    if np.any(pin):
        in_seed |= pin

    in_from_s = np.zeros(n_tot, dtype=np.float64)
    s_nodes = np.flatnonzero(in_seed)
    f_dst = fwd_idx[s_nodes]
    f_w = np.maximum(fwd_val[s_nodes].astype(np.float64), 0.0)
    f_w *= _laplace_lag_weights(s_nodes[:, None], f_dst, n_experts, laplace_rate)
    np.add.at(in_from_s, f_dst.reshape(-1), f_w.reshape(-1))

    out_to_s = np.zeros(n_tot, dtype=np.float64)
    b_src = bwd_idx[s_nodes]
    b_w = np.maximum(bwd_val[s_nodes].astype(np.float64), 0.0)
    b_w *= _laplace_lag_weights(b_src, s_nodes[:, None], n_experts, laplace_rate)
    np.add.at(out_to_s, b_src.reshape(-1), b_w.reshape(-1))

    bridge_raw = np.sqrt(np.maximum(in_from_s * out_to_s, 0.0)) + 0.25 * (in_from_s + out_to_s)
    cand_mask = ~in_seed

    def _z_masked(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        vals = arr[mask]
        sd = float(np.std(vals)) if vals.size else 0.0
        mu = float(np.mean(vals)) if vals.size else 0.0
        return (arr - mu) / sd if sd > 1e-12 else np.zeros_like(arr)

    bw = float(np.clip(bridge_weight, 0.0, 1.0))
    fill_score = (1.0 - bw) * _z_masked(scores, cand_mask) + bw * _z_masked(bridge_raw, cand_mask)
    fill_score = np.where(cand_mask, fill_score, -1e30)
    fill_slots = np.argsort(-fill_score)[:k_fill].astype(np.int64)
    final_slots = np.sort(np.concatenate([seed_slots, fill_slots]))

    after_stats = sheaf_hodge_obstruction(
        final_slots, fwd_idx, fwd_val, bwd_idx, bwd_val,
        n_layers=n_layers, n_experts=n_experts, laplace_rate=laplace_rate,
    )
    return final_slots, {
        "greedy_baseline": before_stats,
        "hole_filled": after_stats,
        "n_seed": int(k_seed),
        "n_filled": int(k_fill),
        "chi_gain": round(after_stats["riemann_roch_chi"] - before_stats["riemann_roch_chi"], 6),
        "retention_gain": round(
            after_stats["internal_retention_ratio"] - before_stats["internal_retention_ratio"], 6
        ),
    }


def subspace_tamagawa_scale(
    u_out_layer: np.ndarray,
    s_out_layer: np.ndarray,
    kept_ids: Sequence[int],
    router_probs: np.ndarray,
    *,
    lam: float = 0.35,
    max_scale: float = 2.5,
) -> dict[str, float]:
    """Subspace-aware Tamagawa missing-mass compensation factor generalizing `shrinkage_renorm`.

    Computes exact Hilbert-Schmidt alignment `cos_HS(G_kept, G_all)` and `cos_HS(G_kept, G_miss)`
    in `O((k*r)^2 D)` without materializing `D x D` operators. Only scales kept experts up when
    their output subspace actually aligns with the missing active experts (preventing orthogonal
    noise amplification).
    """
    p = np.asarray(router_probs, dtype=np.float64).reshape(-1)
    p_tot = float(np.sum(p))
    if p_tot <= 1e-12:
        return {
            "kept_mass": 0.0, "subspace_alignment": 0.0, "missing_alignment": 0.0,
            "subspace_vol_ratio": 0.0, "scalar_scale": 1.0, "tamagawa_scale": 1.0,
        }
    p_norm = p / p_tot
    active_ids = np.flatnonzero(p_norm > 1e-9).tolist()
    kept_set = {int(e) for e in kept_ids if 0 <= int(e) < p.size}
    kept_active = [e for e in active_ids if e in kept_set]
    miss_active = [e for e in active_ids if e not in kept_set]
    kept_mass = float(sum(p_norm[e] for e in kept_active))

    def _shrink(m_val: float) -> float:
        if m_val <= 1e-9:
            return 1.0
        raw = (1.0 + float(lam)) * m_val / (m_val * m_val + float(lam))
        return float(np.clip(raw, 1.0, float(max_scale)))

    scalar_scale = _shrink(kept_mass)
    if not kept_active or not active_ids:
        return {
            "kept_mass": round(kept_mass, 6), "subspace_alignment": 0.0, "missing_alignment": 0.0,
            "subspace_vol_ratio": 0.0, "scalar_scale": round(scalar_scale, 6), "tamagawa_scale": 1.0,
        }
    if not miss_active:
        return {
            "kept_mass": 1.0, "subspace_alignment": 1.0, "missing_alignment": 1.0,
            "subspace_vol_ratio": 1.0, "scalar_scale": 1.0, "tamagawa_scale": 1.0,
        }

    def _weighted_factor(eids: Sequence[int]) -> np.ndarray:
        blocks = [
            math.sqrt(max(float(p_norm[e]), 0.0))
            * np.asarray(u_out_layer[e], dtype=np.float64)
            * np.asarray(s_out_layer[e], dtype=np.float64)[None, :]
            for e in eids
        ]
        return np.concatenate(blocks, axis=1)

    def _hs_norm(f_mat: np.ndarray) -> float:
        k_m = f_mat.T @ f_mat
        return math.sqrt(max(float(np.sum(k_m * k_m)), 0.0))

    f_all = _weighted_factor(active_ids)
    f_kept = _weighted_factor(kept_active)
    f_miss = _weighted_factor(miss_active)
    norm_all = _hs_norm(f_all)
    norm_kept = _hs_norm(f_kept)
    norm_miss = _hs_norm(f_miss)

    # Exact Hilbert-Schmidt inner products Tr(G_kept G_all) and Tr(G_kept G_miss)
    tr_ka = float(np.sum((f_kept.T @ f_all) ** 2))
    tr_km = float(np.sum((f_kept.T @ f_miss) ** 2))
    cos_all = float(np.clip(tr_ka / max(norm_kept * norm_all, 1e-30), 0.0, 1.0))
    cos_miss = float(np.clip(tr_km / max(norm_kept * norm_miss, 1e-30), 0.0, 1.0))
    vol_ratio = float(np.clip(norm_kept / max(norm_all, 1e-30), 0.0, 1.0))

    # Boost scales smoothly with directional overlap between kept and missing subspaces
    t_scale = 1.0 + cos_miss * (scalar_scale - 1.0)
    return {
        "kept_mass": round(kept_mass, 6),
        "subspace_alignment": round(cos_all, 6),
        "missing_alignment": round(cos_miss, 6),
        "subspace_vol_ratio": round(vol_ratio, 6),
        "scalar_scale": round(scalar_scale, 6),
        "tamagawa_scale": round(float(np.clip(t_scale, 1.0, float(max_scale))), 6),
    }
