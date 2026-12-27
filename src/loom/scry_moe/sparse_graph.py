# Depends on: __future__, numpy.
# Provides: Memory-bounded pure-CPU sparse `scry` 3D MoE cartography for 28,672+ expert frontier MoEs (`exact_or_subspace_topk_svd_np`, `remove_layer_dc_fast`, `build_sparse_scry_graph`, `propagate_sparse_scry`, `diffuse_manifold_sparse`, `score_dc_static_glue`).
"""Memory-bounded sparse scry 3D MoE cartography for large-scale MoEs (pure CPU)."""

from __future__ import annotations

import numpy as np


def _z(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64).reshape(-1)
    sd = float(np.std(v))
    return (v - float(np.mean(v))) / sd if sd > 1e-12 else np.zeros_like(v)


def exact_or_subspace_topk_svd_np(
    mat: np.ndarray,
    rank: int,
    *,
    oversample: int = 8,
    n_iter: int = 2,
    seed: int = 20261226,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-rank left singular vectors U (d, r) and values s (r,) via subspace iteration."""
    m_arr = np.asarray(mat, dtype=np.float64)
    d, m = m_arr.shape
    r = min(int(rank), d, m)
    k = min(r + int(oversample), d, m)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((m, k))
    q, _ = np.linalg.qr(m_arr @ omega, mode="reduced")
    for _ in range(int(n_iter)):
        q_z, _ = np.linalg.qr(m_arr.T @ q, mode="reduced")
        q, _ = np.linalg.qr(m_arr @ q_z, mode="reduced")
    b = q.T @ m_arr
    ev, vec = np.linalg.eigh(b @ b.T)
    order = np.argsort(ev)[::-1][:r]
    s_top = np.sqrt(np.maximum(ev[order], 0.0))
    u_top = q @ vec[:, order]
    return u_top.astype(np.float32), s_top.astype(np.float32)


def remove_layer_dc_fast(
    u: np.ndarray,
    s: np.ndarray,
    *,
    n_dc: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized per-layer DC-background subspace removal for large MoEs (L, E, D, r)."""
    u_arr = np.asarray(u, dtype=np.float32)
    s_arr = np.asarray(s, dtype=np.float32)
    n_l, n_e, d_model, rank = u_arr.shape
    u_clean = np.zeros_like(u_arr, dtype=np.float16)
    s_clean = np.zeros_like(s_arr, dtype=np.float32)
    ret_frac = np.ones((n_l, n_e), dtype=np.float32)
    if n_dc <= 0:
        return u_arr.astype(np.float16), s_arr, ret_frac

    for li in range(n_l):
        ul = u_arr[li].astype(np.float32)
        sl = s_arr[li].astype(np.float32)
        sn = sl / np.maximum(np.linalg.norm(sl, axis=-1, keepdims=True), 1e-12)
        dirs_norm = ul * sn[:, None, :]
        mat = dirs_norm.transpose(1, 0, 2).reshape(d_model, n_e * rank)
        cov = (mat @ mat.T).astype(np.float64) / float(n_e)
        _, evecs = np.linalg.eigh(cov)
        q_dc = evecs[:, -int(n_dc) :].astype(np.float32)

        w = ul * sl[:, None, :]
        tot_sq = np.sum(w * w, axis=(1, 2))
        proj = np.einsum("dk,edr->ekr", q_dc, w, optimize=True)
        w_res = w - np.einsum("dk,ekr->edr", q_dc, proj, optimize=True)
        res_sq = np.sum(w_res * w_res, axis=(1, 2))
        ret_frac[li] = np.clip(res_sq / np.maximum(tot_sq, 1e-30), 0.0, 1.0)

        gram = np.einsum("edr,edq->erq", w_res, w_res, optimize=True).astype(np.float64)
        ev, vec = np.linalg.eigh(gram)
        ev_rev = np.maximum(ev[:, ::-1], 0.0)
        vec_rev = vec[:, :, ::-1].astype(np.float32)
        s_new = np.sqrt(ev_rev).astype(np.float32)
        u_new = np.einsum("edr,erq->edq", w_res, vec_rev, optimize=True)
        valid = s_new > 1e-12
        u_new = np.where(valid[:, None, :], u_new / np.maximum(s_new[:, None, :], 1e-12), 0.0)
        u_clean[li] = u_new.astype(np.float16)
        s_clean[li] = np.where(valid, s_new, 0.0)
    return u_clean, s_clean, ret_frac


def build_sparse_scry_graph(
    u_out: np.ndarray,
    s_out: np.ndarray,
    u_in: np.ndarray,
    s_in: np.ndarray,
    r_unit: np.ndarray,
    *,
    top_k: int = 48,
    alpha_rw: float = 0.6,
    rank_cf: int = 4,
) -> dict[str, np.ndarray]:
    """Stream layer-by-layer to compute exact out_rw/in_rw degrees & sparse top-K forward/backward edges."""
    n_l, n_e, d_model, rank = u_out.shape
    n_tot = n_l * n_e
    k_keep = min(int(top_k), n_tot)
    r_cf = min(int(rank_cf), rank)

    s_out_f = np.asarray(s_out, dtype=np.float32)
    s_out_n = s_out_f / np.maximum(np.linalg.norm(s_out_f, axis=-1, keepdims=True), 1e-12)
    w_out = s_out_f[:, :, :r_cf] ** 2
    w_out /= np.maximum(np.linalg.norm(w_out, axis=-1, keepdims=True), 1e-12)
    w_in = np.asarray(s_in[:, :, :r_cf], dtype=np.float32) ** 2
    w_in /= np.maximum(np.linalg.norm(w_in, axis=-1, keepdims=True), 1e-12)

    r_flat = np.asarray(r_unit, dtype=np.float32).reshape(n_tot, d_model)
    out_rw = np.zeros(n_tot, dtype=np.float64)
    in_rw = np.zeros(n_tot, dtype=np.float64)
    out_cf = np.zeros(n_tot, dtype=np.float64)

    fwd_idx = np.zeros((n_tot, k_keep), dtype=np.int32)
    fwd_val = np.zeros((n_tot, k_keep), dtype=np.float32)
    bwd_idx = np.zeros((n_tot, k_keep), dtype=np.int32)
    bwd_val = np.zeros((n_tot, k_keep), dtype=np.float32)

    ui_layers = [
        np.asarray(u_in[li, :, :, :r_cf], dtype=np.float32).transpose(0, 2, 1).reshape(n_e * r_cf, d_model)
        for li in range(n_l)
    ]

    for l1 in range(n_l - 1):
        i0, i1 = l1 * n_e, (l1 + 1) * n_e
        j_start = i1
        n_down = n_tot - j_start
        uo_l1 = np.asarray(u_out[l1], dtype=np.float32)
        sn_l1 = s_out_n[l1]
        r_down = r_flat[j_start:]

        acc_sq = np.zeros((n_e, n_down), dtype=np.float32)
        for rk in range(rank):
            mk = uo_l1[:, :, rk] * sn_l1[:, rk : rk + 1]
            proj = mk @ r_down.T
            acc_sq += proj * proj
        rw_blk = np.sqrt(np.maximum(acc_sq, 0.0))
        out_rw[i0:i1] = rw_blk.sum(axis=1, dtype=np.float64)
        in_rw[j_start:] += rw_blk.sum(axis=0, dtype=np.float64)

        cf_blk = np.zeros((n_e, n_down), dtype=np.float32)
        uo_flat = uo_l1[:, :, :r_cf].transpose(0, 2, 1).reshape(n_e * r_cf, d_model)
        wo1 = w_out[l1]
        for l2 in range(l1 + 1, n_l):
            off = (l2 - l1 - 1) * n_e
            ov2 = ((uo_flat @ ui_layers[l2].T) ** 2).reshape(n_e, r_cf, n_e, r_cf)
            blk = np.einsum("ea,eafb,fb->ef", wo1, ov2, w_in[l2], optimize=True)
            cf_blk[:, off : off + n_e] = np.clip(blk, 0.0, 1.0)
        out_cf[i0:i1] = cf_blk.sum(axis=1, dtype=np.float64)

        rw_m = float(np.mean(rw_blk)) + 1e-8
        cf_m = float(np.mean(cf_blk)) + 1e-8
        comb = np.float32(alpha_rw) * (rw_blk / np.float32(rw_m)) + np.float32(1.0 - alpha_rw) * (cf_blk / np.float32(cf_m))

        k_eff = min(k_keep, n_down)
        top_local = np.argpartition(comb, -k_eff, axis=1)[:, -k_eff:]
        rows = np.arange(n_e)[:, None]
        fwd_idx[i0:i1, :k_eff] = top_local.astype(np.int32) + j_start
        fwd_val[i0:i1, :k_eff] = comb[rows, top_local]

        for l2 in range(l1 + 1, n_l):
            j0, j1 = l2 * n_e, (l2 + 1) * n_e
            off = (l2 - l1 - 1) * n_e
            col_blk = comb[:, off : off + n_e].T
            k_in = min(k_keep, n_e)
            loc_in = np.argpartition(col_blk, -k_in, axis=1)[:, -k_in:]
            v_in = col_blk[rows, loc_in]
            cand_v = np.concatenate([bwd_val[j0:j1], v_in], axis=1)
            cand_i = np.concatenate([bwd_idx[j0:j1], loc_in.astype(np.int32) + i0], axis=1)
            keep_pos = np.argpartition(cand_v, -k_keep, axis=1)[:, -k_keep:]
            bwd_val[j0:j1] = cand_v[rows, keep_pos]
            bwd_idx[j0:j1] = cand_i[rows, keep_pos]

    return {
        "out_rw": out_rw.astype(np.float32),
        "in_rw": in_rw.astype(np.float32),
        "out_cf": out_cf.astype(np.float32),
        "fwd_idx": fwd_idx,
        "fwd_val": fwd_val,
        "bwd_idx": bwd_idx,
        "bwd_val": bwd_val,
    }


def _row_norm(vals: np.ndarray) -> np.ndarray:
    v = np.maximum(vals.astype(np.float32), 0.0)
    s = v.sum(axis=1, keepdims=True)
    return np.where(s > 1e-12, v / np.maximum(s, 1e-12), 0.0)


def propagate_sparse_scry(
    fwd_idx: np.ndarray,
    fwd_val: np.ndarray,
    bwd_idx: np.ndarray,
    bwd_val: np.ndarray,
    wu_seed: np.ndarray,
    router_seed: np.ndarray,
    read_seed: np.ndarray,
    *,
    damp: float = 0.75,
    n_hops: int = 4,
    w_backward: float = 1.0,
    w_forward: float = 0.5,
) -> np.ndarray:
    """Fast O(N * K) bidirectional multi-hop propagation over sparse top-K scry circuit graphs."""
    n = fwd_idx.shape[0]
    out = np.zeros(n, dtype=np.float64)
    if abs(float(w_backward)) > 0.0:
        w_f = _row_norm(fwd_val)
        cur = np.maximum(_z(wu_seed), 0.0).astype(np.float32)
        acc = cur.copy()
        for _ in range(int(n_hops)):
            cur = np.float32(damp) * np.sum(w_f * cur[fwd_idx], axis=1)
            acc += cur
        out += float(w_backward) * _z(acc)
    if abs(float(w_forward)) > 0.0:
        w_b = _row_norm(bwd_val)
        cur = np.maximum(0.65 * _z(router_seed) + 0.35 * _z(read_seed), 0.0).astype(np.float32)
        acc = cur.copy()
        for _ in range(int(n_hops)):
            cur = np.float32(damp) * np.sum(w_b * cur[bwd_idx], axis=1)
            acc += cur
        out += float(w_forward) * _z(acc)
    return out


def diffuse_manifold_sparse(
    local_potential: np.ndarray,
    fwd_idx: np.ndarray,
    fwd_val: np.ndarray,
    bwd_idx: np.ndarray,
    bwd_val: np.ndarray,
    *,
    damp: float = 0.5,
    n_hops: int = 2,
    w_fwd: float = 0.25,
    w_bwd: float = 0.25,
) -> np.ndarray:
    """Exact sparse O(N * K) counterpart of dense `diffuse_manifold_on_scry_graph`."""
    loc = np.asarray(local_potential, dtype=np.float64).reshape(-1)
    seed_pos = np.maximum(loc, 0.0).astype(np.float32)

    w_b, cur, fwd_acc = _row_norm(bwd_val), seed_pos.copy(), np.zeros_like(seed_pos)
    for _ in range(int(n_hops)):
        cur = np.float32(damp) * np.sum(w_b * cur[bwd_idx], axis=1)
        fwd_acc += cur

    w_f, cur, bwd_acc = _row_norm(fwd_val), seed_pos.copy(), np.zeros_like(seed_pos)
    for _ in range(int(n_hops)):
        cur = np.float32(damp) * np.sum(w_f * cur[fwd_idx], axis=1)
        bwd_acc += cur

    return loc + float(w_fwd) * fwd_acc.astype(np.float64) + float(w_bwd) * bwd_acc.astype(np.float64)


def score_dc_static_glue(out_rw: np.ndarray, out_cf: np.ndarray, n_l: int, n_e: int) -> np.ndarray:
    """Layerwise z-scored `0.65 * dc_out_rw + 0.35 * dc_out_cf` zero-prompt Base-Glue score."""
    def _lz(v: np.ndarray) -> np.ndarray:
        m = np.asarray(v, dtype=np.float64).reshape(n_l, n_e)
        return ((m - m.mean(1, keepdims=True)) / np.maximum(m.std(1, keepdims=True), 1e-12)).reshape(-1)
    return 0.65 * _lz(out_rw) + 0.35 * _lz(out_cf)
