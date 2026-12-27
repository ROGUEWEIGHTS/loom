# Depends on: __future__, math, typing, numpy (optional scry.quiver_invariants).
# Provides: Pure-FP64 Universal Knowledge Extraction math (`select_layer_kept_mass_floor`, `select_adaptive_mass_experts`, `quiver_conduit_bonus`, `shrinkage_renorm_scale`, `shard_wide_pool_by_subcones`, `recommend_extraction_tier`) with zero MLX/I/O dependencies.
"""Pure-CPU math for Wavefront Cascade scry, Quiver Conduits, Shrinkage-Renorm, and Sub-Cone Sharding."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def _two_hop_core_frob(o_prev: np.ndarray, v_prev: np.ndarray, o_cur: np.ndarray, v_cur: np.ndarray) -> float:
    """Exact GL(d_h) x O(D)-invariant 2-hop quiver path Frobenius norm ||O_cur (V_cur O_prev) V_prev||_F."""
    try:
        from scry.quiver_invariants import quiver_path_core

        _, core, _ = quiver_path_core([(o_prev, v_prev), (o_cur, v_cur)])
        return float(np.linalg.norm(core))
    except ImportError:
        _, r_right = np.linalg.qr(v_prev.T, mode="reduced")
        acc = (v_cur @ o_prev) @ r_right.T
        _, r_left = np.linalg.qr(o_cur, mode="reduced")
        return float(np.linalg.norm(r_left @ acc))


def select_layer_kept_mass_floor(
    score_1d: np.ndarray,
    p_mean_1d: np.ndarray,
    *,
    target_mass: float = 0.85,
    min_k: int = 8,
    max_k: int = 48,
) -> list[int]:
    """Select the smallest prefix of experts at ONE layer hitting `target_mass` for wavefront tracking."""
    order = np.argsort(-np.asarray(score_1d, dtype=np.float64), kind="stable")
    pm = np.maximum(np.asarray(p_mean_1d, dtype=np.float64), 0.0)
    tot = max(float(np.sum(pm)), 1e-12)
    out: list[int] = []
    acc = 0.0
    for idx in order[: int(max_k)]:
        ei = int(idx)
        out.append(ei)
        acc += float(pm[ei]) / tot
        if len(out) >= int(min_k) and acc >= float(target_mass):
            break
    return sorted(out)


def select_adaptive_mass_experts(
    score_2d: np.ndarray,
    p_mean_2d: np.ndarray,
    *,
    layer_offset: int,
    k_total: int,
    min_per_layer: int = 2,
    max_per_layer: int | None = None,
    mass_boost: float = 0.5,
    layer_start_cut: int | None = None,
) -> dict[int, list[int]]:
    """Allocate `k_total` experts across active layers by marginal scry score x layer-starvation factor.

    Supports late-window pruning (`layer_start_cut`, e.g. `12` to drop `L04..L11` experts per the
    L12-L15 Ignition-Gate Law, or `20`/`32` for distinct-script lookup ROMs).
    """
    sc = np.asarray(score_2d, dtype=np.float64)
    pm = np.maximum(np.asarray(p_mean_2d, dtype=np.float64), 0.0)
    n_l, n_e = sc.shape
    cap = n_e if max_per_layer is None else min(int(max_per_layer), n_e)
    cut_rel = 0 if layer_start_cut is None else max(0, int(layer_start_cut) - int(layer_offset))
    active_layers = [l for l in range(cut_rel, n_l)]
    if not active_layers:
        return {}

    valid_sc = sc[active_layers]
    non_excl = valid_sc[valid_sc > -1e8]
    min_sc = float(np.min(non_excl)) if non_excl.size else float(np.min(valid_sc))
    sc_shift = np.where(sc > -1e8, sc - min_sc + 1e-6, -1e9)
    chosen: list[set[int]] = [set() for _ in range(n_l)]
    kept_mass = np.zeros(n_l, dtype=np.float64)
    row_tot = np.maximum(np.sum(pm, axis=1), 1e-12)

    for l in active_layers:
        if min_per_layer > 0:
            top = np.argsort(-sc[l], kind="stable")[: min(int(min_per_layer), cap)]
            for e in top:
                ei = int(e)
                chosen[l].add(ei)
                kept_mass[l] += pm[l, ei] / row_tot[l]

    remaining = max(0, int(k_total) - sum(len(s) for s in chosen))
    order = {l: list(np.argsort(-sc_shift[l], kind="stable")) for l in active_layers}
    ptr = {l: 0 for l in active_layers}
    for l in active_layers:
        while ptr[l] < n_e and int(order[l][ptr[l]]) in chosen[l]:
            ptr[l] += 1

    for _ in range(remaining):
        best_l, best_e, best_val = -1, -1, -1.0
        for l in active_layers:
            if len(chosen[l]) >= cap or ptr[l] >= n_e:
                continue
            ei = int(order[l][ptr[l]])
            starve = max(1.0 - min(kept_mass[l], 0.99), 0.01) ** float(mass_boost)
            val = float(sc_shift[l, ei]) * starve
            if val > best_val:
                best_val, best_l, best_e = val, l, ei
        if best_l < 0:
            break
        chosen[best_l].add(best_e)
        kept_mass[best_l] += pm[best_l, best_e] / row_tot[best_l]
        while ptr[best_l] < n_e and int(order[best_l][ptr[best_l]]) in chosen[best_l]:
            ptr[best_l] += 1

    return {int(layer_offset + l): sorted(chosen[l]) for l in active_layers if chosen[l]}


def quiver_conduit_bonus(
    u_out: np.ndarray,
    s_out: np.ndarray,
    u_in: np.ndarray,
    s_in: np.ndarray,
    seed_scores_2d: np.ndarray,
    *,
    top_m: int = 20,
    top_cands: int = 64,
    rank_use: int = 4,
) -> np.ndarray:
    """Exact GL x O(D)-invariant 2-hop quiver conduit bonus per candidate expert.

    Unit-normalizes each expert factor before building adjacent-layer carriers so giant-norm
    BOS-sink outliers cannot swamp the serial circuit conduit.
    """
    n_l, n_e, _, full_r = u_out.shape
    r = min(int(rank_use), int(full_r))
    bonus = np.zeros((n_l, n_e), dtype=np.float64)

    def _unit_expert(u_arr: np.ndarray, s_arr: np.ndarray, l_i: int, e_i: int) -> np.ndarray:
        f = u_arr[l_i, e_i, :, :r].astype(np.float64) * s_arr[l_i, e_i, :r].astype(np.float64)[None, :]
        return f / max(float(np.linalg.norm(f)), 1e-12)

    def _layer_carrier(u_arr: np.ndarray, s_arr: np.ndarray, l_i: int, eids: Sequence[int], k_cap: int = 16) -> np.ndarray:
        big = np.concatenate([_unit_expert(u_arr, s_arr, l_i, int(e)) for e in eids], axis=1)
        u, sv, _ = np.linalg.svd(big, full_matrices=False)
        k = min(int(k_cap), len(sv))
        v = u[:, :k] * sv[:k][None, :]
        return v / max(float(np.linalg.norm(v)), 1e-12)

    top_ids = [list(np.argsort(-seed_scores_2d[l], kind="stable")[: min(int(top_m), n_e)]) for l in range(n_l)]
    o_carriers = [_layer_carrier(u_out, s_out, l, top_ids[l]) for l in range(n_l)]
    v_carriers = [_layer_carrier(u_in, s_in, l, top_ids[l]) for l in range(n_l)]

    for l in range(n_l):
        cands = np.argsort(-seed_scores_2d[l], kind="stable")[: min(int(top_cands), n_e)]
        for e in cands:
            ei = int(e)
            oe = _unit_expert(u_out, s_out, l, ei)
            ve = _unit_expert(u_in, s_in, l, ei).T
            g_in = _two_hop_core_frob(o_carriers[l - 1], o_carriers[l - 1].T, oe, ve) if l > 0 else 0.0
            g_out = _two_hop_core_frob(oe, ve, v_carriers[l + 1], v_carriers[l + 1].T) if l + 1 < n_l else 0.0
            bonus[l, ei] = 0.5 * (g_in + g_out)
        nz = bonus[l, cands]
        sd = float(np.std(nz))
        if sd > 1e-12:
            bonus[l, cands] = np.maximum((nz - float(np.mean(nz))) / sd, 0.0)
    return bonus


def shrinkage_renorm_scale(
    kept_mass: np.ndarray | float,
    *,
    lam: float = 0.15,
    max_gain: float = 1.6,
) -> np.ndarray:
    """Bounded Bayesian shrinkage compensator `min(max_gain, (1 + lam) * m / (m^2 + lam))`.

    - `m = 0` -> `0.0` (exact silence proportionality; zero divide-by-zero).
    - `0 < m < lam` (off-domain stray hit) -> `< 1.0` (actively damps stray noise).
    - `m in (lam, 1)` (width-spread specialist hit) -> smooth bounded boost peaking at `m = sqrt(lam)`.
    - `m = 1` -> `1.0` (exact lossless identity).
    """
    m = np.clip(np.asarray(kept_mass, dtype=np.float64), 0.0, 1.0)
    lam_f = max(float(lam), 1e-9)
    mult = (1.0 + lam_f) * m / (m * m + lam_f)
    return np.minimum(mult, float(max_gain))


def shard_wide_pool_by_subcones(
    expert_pool: Mapping[int, Sequence[int]],
    r_unit: np.ndarray,
    *,
    layer_offset: int,
    n_shards: int,
    a_rw_dc: np.ndarray | None = None,
    a_cf_dc: np.ndarray | None = None,
    seed: int = 20261226,
) -> list[dict[int, list[int]]]:
    """Unsupervised spectral sharding of a wide multi-layer pool along DC-peeled router cones + scry graph."""
    n_l, n_e, _ = r_unit.shape
    nodes: list[tuple[int, int]] = []
    for l, eids in sorted(expert_pool.items()):
        li = int(l) - int(layer_offset)
        if 0 <= li < n_l:
            for e in sorted({int(x) for x in eids}):
                nodes.append((li, e))
    n = len(nodes)
    if n == 0 or n_shards <= 1:
        return [{int(k): sorted({int(x) for x in v}) for k, v in sorted(expert_pool.items())}]

    dc_r = np.zeros_like(r_unit, dtype=np.float64)
    for li in range(n_l):
        rv = r_unit[li].astype(np.float64)
        u, _, _ = np.linalg.svd(rv.T, full_matrices=False)
        pc1 = u[:, :1]
        rv = rv - (rv @ pc1) @ pc1.T
        dc_r[li] = rv / np.maximum(np.linalg.norm(rv, axis=1, keepdims=True), 1e-12)

    w_mat = np.zeros((n, n), dtype=np.float64)
    flat_idx = np.array([li * n_e + e for li, e in nodes], dtype=np.int64)
    lay_arr = np.array([li for li, _ in nodes], dtype=np.int64)

    for li in range(n_l):
        pos = np.where(lay_arr == li)[0]
        if len(pos) < 2:
            continue
        vecs = dc_r[li, [nodes[p][1] for p in pos]]
        sim = np.maximum(vecs @ vecs.T, 0.0)
        np.fill_diagonal(sim, 0.0)
        w_mat[np.ix_(pos, pos)] += sim

    if a_rw_dc is not None:
        sub_rw = np.maximum(a_rw_dc[np.ix_(flat_idx, flat_idx)].astype(np.float64), 0.0)
        sub_rw = sub_rw + sub_rw.T
        m_rw = float(np.mean(sub_rw[sub_rw > 0])) if np.any(sub_rw > 0) else 1.0
        w_mat += 0.65 * (sub_rw / max(m_rw, 1e-12)) * 0.25
    if a_cf_dc is not None:
        sub_cf = np.maximum(a_cf_dc[np.ix_(flat_idx, flat_idx)].astype(np.float64), 0.0)
        sub_cf = sub_cf + sub_cf.T
        m_cf = float(np.mean(sub_cf[sub_cf > 0])) if np.any(sub_cf > 0) else 1.0
        w_mat += 0.35 * (sub_cf / max(m_cf, 1e-12)) * 0.25
    if a_rw_dc is None and a_cf_dc is None:
        all_vecs = np.stack([dc_r[li, e] for li, e in nodes], axis=0)
        cross = np.maximum(all_vecs @ all_vecs.T, 0.0)
        np.fill_diagonal(cross, 0.0)
        w_mat += 0.5 * cross

    np.fill_diagonal(w_mat, 0.0)
    deg = np.sum(w_mat, axis=1)
    d_inv = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    _, evecs = np.linalg.eigh((w_mat * d_inv[:, None]) * d_inv[None, :])
    k = min(int(n_shards), n)
    emb = evecs[:, -k:]
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)

    rng = np.random.default_rng(seed)
    centers = np.empty((k, k), dtype=np.float64)
    centers[0] = emb[int(rng.integers(0, n))]
    for ci in range(1, k):
        d2 = np.min(np.sum((emb[:, None, :] - centers[None, :ci, :]) ** 2, axis=-1), axis=1)
        tot_d2 = float(np.sum(d2))
        probs = (d2 / tot_d2) if tot_d2 > 1e-12 else (np.ones(n, dtype=np.float64) / float(n))
        centers[ci] = emb[int(rng.choice(n, p=probs))]

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(30):
        new_labels = np.argmax(emb @ centers.T, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                c = np.mean(emb[mask], axis=0)
                centers[ci] = c / max(float(np.linalg.norm(c)), 1e-12)

    shards: list[dict[int, list[int]]] = [{} for _ in range(k)]
    for idx_n, (li, e) in enumerate(nodes):
        shards[int(labels[idx_n])].setdefault(int(layer_offset + li), []).append(int(e))
    return [{l: sorted(v) for l, v in sorted(s.items())} for s in shards if s]


def resolve_mount_routing_policy(
    manifests: Sequence[Mapping[str, Any]],
    *,
    default_policy: str = "zero_masked",
) -> str:
    """Resolve effective MoE routing_policy across 1+ mounted cartridge manifests.

    When a specialist cartridge (non-base_glue) declares an explicit non-default policy such as
    `shrinkage_renorm`, `renorm_if_hit`, or `kept_mass`, it takes precedence over a `zero_masked`
    Base-Glue manifest so `LoomCoreRuntime.mount(base_glue, specialist)` activates it automatically.
    """
    valid = {"zero_masked", "renorm_if_hit", "kept_mass", "shrinkage_renorm"}
    spec_policies: list[str] = []
    all_policies: list[str] = []
    for m in manifests:
        pol = str(m.get("routing_policy") or "").strip()
        if pol not in valid:
            continue
        all_policies.append(pol)
        role = str(m.get("cartridge_role") or "").lower()
        dom = str(m.get("domain_id") or "").lower()
        if role != "base_glue" and "base_glue" not in dom:
            spec_policies.append(pol)
    pool = spec_policies or all_policies
    for pol in pool:
        if pol != default_policy:
            return pol
    return pool[0] if pool else str(default_policy)


def recommend_extraction_tier(
    p_mean_2d: np.ndarray,
    *,
    layer_offset: int = 4,
    target_mass: float = 0.80,
    static_k_budget: int = 512,
    max_auto_k: int = 1024,
) -> dict[str, Any]:
    """Classify a domain's width/depth spread from its on-manifold router distribution into our 4-Tier Stack."""
    pm = np.maximum(np.asarray(p_mean_2d, dtype=np.float64), 0.0)
    n_l, n_e = pm.shape
    k_needed = []
    for l in range(n_l):
        row = np.sort(pm[l])[::-1]
        tot = max(float(np.sum(row)), 1e-12)
        csum = np.cumsum(row) / tot
        k_needed.append(int(np.searchsorted(csum, target_mass)) + 1)
    k_arr = np.array(k_needed, dtype=np.float64)
    total_k_at_target = int(np.sum(k_arr))
    early_end = min(max(1, n_l // 3), n_l)
    late_start = max(early_end, (2 * n_l) // 3)
    early_k = float(np.mean(k_arr[:early_end]))
    late_k = float(np.mean(k_arr[late_start:]))
    hourglass_ratio = early_k / max(late_k, 1.0)

    rungs = (256, 384, 512, 768, 1024, 1536, 2048)
    desired_k = int(round(0.75 * total_k_at_target))
    rec_k = next((r for r in rungs if r >= desired_k), rungs[-1])
    rec_k = max(256, min(rec_k, int(max_auto_k)))

    if total_k_at_target > 4 * int(static_k_budget) and hourglass_ratio >= 1.5:
        tier = "tier4_exact_dynamic_100pct"
        rec_shards = max(2, min(12, math.ceil(total_k_at_target / 512.0)))
        rec_cut = None
    elif total_k_at_target > 2 * int(static_k_budget):
        tier = "tier3_subcone_sharded"
        rec_shards = max(2, min(12, math.ceil(total_k_at_target / 512.0)))
        rec_cut = None
    elif late_k <= 0.65 * (static_k_budget / max(n_l, 1)) and early_k <= 1.2 * late_k:
        tier = "tier1_late_window"
        rec_shards = 1
        rec_cut = int(layer_offset + max(0, min(8, n_l // 4)))
    else:
        tier = "tier2_wavefront_quiver"
        rec_shards = 1
        rec_cut = None

    policy = "shrinkage_renorm" if total_k_at_target > 0.85 * int(static_k_budget) else "zero_masked"

    return {
        "recommended_tier": tier,
        "recommended_routing_policy": policy,
        "recommended_k_total": int(rec_k),
        "recommended_n_shards": int(rec_shards),
        "recommended_layer_start_cut": rec_cut,
        "total_k_for_target_mass": total_k_at_target,
        "mean_k_early": round(early_k, 2),
        "mean_k_late": round(late_k, 2),
        "hourglass_ratio": round(hourglass_ratio, 3),
        "layer_offset": int(layer_offset),
        "n_layers": int(n_l),
        "n_experts": int(n_e),
    }
