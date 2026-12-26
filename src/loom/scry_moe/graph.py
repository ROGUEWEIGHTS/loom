# Depends on: __future__, typing, numpy, loom.scry_moe.geometry.
# Provides: Pure-FP64 per-layer DC-background removal, DC-cleaned static cross-layer circuit graphs (A_rw_dc, A_cf_dc), 4-HC bus compatibility, zero-prompt Base-Glue predictor, and exact ROC-AUC/P@K/Jaccard metrics.
"""Static DC-cleaned cross-layer MoE circuit graph math and zero-prompt Base-Glue (pure CPU)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from loom.scry_moe.geometry import top_svd_via_small_gram


def bus_compatibility_matrix(write_bus: np.ndarray, read_bus: np.ndarray) -> np.ndarray:
    """Compute normalized static 4-HC bus compatibility C_bus(l1 -> l2) for l2 > l1 (mean 1.0)."""
    wb = np.maximum(np.asarray(write_bus, dtype=np.float64), 0.0)
    rb = np.maximum(np.asarray(read_bus, dtype=np.float64), 0.0)
    wb_u = wb / np.maximum(np.linalg.norm(wb, axis=-1, keepdims=True), 1e-12)
    rb_u = rb / np.maximum(np.linalg.norm(rb, axis=-1, keepdims=True), 1e-12)
    c = wb_u @ rb_u.T
    tri = np.triu(np.ones(c.shape, dtype=bool), k=1)
    if np.any(tri):
        mean_val = float(np.mean(c[tri]))
        if mean_val > 1e-12:
            c = c / mean_val
    return np.where(tri, c, 0.0)


def remove_layer_dc_directions(
    u: np.ndarray,
    s: np.ndarray,
    *,
    n_dc: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove top-n_dc per-layer common isotropic/DC directions from expert subspaces (L, E, D, r)."""
    u_arr = np.asarray(u, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    n_l, n_e, d_model, rank = u_arr.shape
    u_clean = np.zeros_like(u_arr, dtype=np.float32)
    s_clean = np.zeros_like(s_arr, dtype=np.float32)
    ret_frac = np.ones((n_l, n_e), dtype=np.float64)
    if n_dc <= 0:
        return u_arr.astype(np.float32), s_arr.astype(np.float32), ret_frac

    for l in range(n_l):
        sn = s_arr[l] / np.maximum(np.linalg.norm(s_arr[l], axis=-1, keepdims=True), 1e-12)
        dirs_norm = u_arr[l] * sn[:, None, :]
        mat = dirs_norm.transpose(1, 0, 2).reshape(d_model, n_e * rank)
        cov = (mat @ mat.T) / float(n_e)
        _, evecs = np.linalg.eigh(cov)
        q_dc = evecs[:, -int(n_dc) :]

        for e in range(n_e):
            w_e = u_arr[l, e] * s_arr[l, e][None, :]
            tot_sq = float(np.sum(w_e * w_e))
            if tot_sq <= 1e-30:
                ret_frac[l, e] = 0.0
                continue
            w_res = w_e - q_dc @ (q_dc.T @ w_e)
            ret_frac[l, e] = float(np.clip(float(np.sum(w_res * w_res)) / tot_sq, 0.0, 1.0))
            ue, se, _ = top_svd_via_small_gram(w_res, rank, left=True)
            u_clean[l, e] = ue.astype(np.float32)
            s_clean[l, e] = se.astype(np.float32)

    return u_clean, s_clean, ret_frac


def remove_layer_router_dc(r_unit: np.ndarray, *, n_dc: int = 1) -> np.ndarray:
    """Project out top-n_dc common directions of router vectors within each layer and re-normalize."""
    r = np.asarray(r_unit, dtype=np.float64)
    n_l, _, _ = r.shape
    if n_dc <= 0:
        return r.astype(np.float32)
    out = np.zeros_like(r, dtype=np.float32)
    for l in range(n_l):
        rl = r[l]
        evals, evecs = np.linalg.eigh(rl @ rl.T)
        top_v = evecs[:, -int(n_dc) :]
        top_s = np.sqrt(np.maximum(evals[-int(n_dc) :], 0.0))
        q_dc = rl.T @ top_v
        nz = top_s > 1e-12
        q_dc[:, nz] /= top_s[nz][None, :]
        q_dc = q_dc[:, nz]
        res = rl - (rl @ q_dc) @ q_dc.T if q_dc.shape[1] > 0 else rl
        out[l] = (res / np.maximum(np.linalg.norm(res, axis=-1, keepdims=True), 1e-12)).astype(np.float32)
    return out


def compute_router_wake_matrix(
    u_out: np.ndarray,
    s_out: np.ndarray,
    r_unit: np.ndarray,
    *,
    bus_compat: np.ndarray | None = None,
) -> np.ndarray:
    """Compute strict upper-layer-triangular Router-Wake matrix A_rw (N, N) in float32."""
    n_l, n_e, d_model, rank = u_out.shape
    n_tot = n_l * n_e
    s_f = np.asarray(s_out, dtype=np.float32).reshape(n_tot, rank)
    s_norm = s_f / np.maximum(np.linalg.norm(s_f, axis=-1, keepdims=True), 1e-12)
    r_f = np.asarray(r_unit, dtype=np.float32).reshape(n_tot, d_model)
    u_f = np.asarray(u_out, dtype=np.float32).reshape(n_tot, d_model, rank)

    acc_sq = np.zeros((n_tot, n_tot), dtype=np.float32)
    for k in range(rank):
        mk = u_f[:, :, k] * s_norm[:, k : k + 1]
        proj = mk @ r_f.T
        acc_sq += proj * proj
    rw = np.sqrt(np.maximum(acc_sq, 0.0))

    for l1 in range(n_l):
        i0, i1 = l1 * n_e, (l1 + 1) * n_e
        rw[i0:i1, :i1] = 0.0
        if bus_compat is not None:
            for l2 in range(l1 + 1, n_l):
                j0, j1 = l2 * n_e, (l2 + 1) * n_e
                rw[i0:i1, j0:j1] *= np.float32(bus_compat[l1, l2])
    return rw


def compute_content_feed_matrix(
    u_out: np.ndarray,
    s_out: np.ndarray,
    u_in: np.ndarray,
    s_in: np.ndarray,
    *,
    bus_compat: np.ndarray | None = None,
    rank_use: int | None = None,
) -> np.ndarray:
    """Compute strict upper-layer-triangular scry weighted subspace cosine A_cf (N, N) in float32."""
    n_l, n_e, d_model, full_r = u_out.shape
    r = full_r if rank_use is None else min(int(rank_use), full_r)
    n_tot = n_l * n_e

    w_out = np.asarray(s_out[:, :, :r], dtype=np.float32) ** 2
    w_out /= np.maximum(np.linalg.norm(w_out, axis=-1, keepdims=True), 1e-12)
    w_in = np.asarray(s_in[:, :, :r], dtype=np.float32) ** 2
    w_in /= np.maximum(np.linalg.norm(w_in, axis=-1, keepdims=True), 1e-12)

    uo = np.asarray(u_out[:, :, :, :r], dtype=np.float32)
    ui = np.asarray(u_in[:, :, :, :r], dtype=np.float32)
    uo_flat = [uo[l].transpose(0, 2, 1).reshape(n_e * r, d_model) for l in range(n_l)]
    ui_flat = [ui[l].transpose(0, 2, 1).reshape(n_e * r, d_model) for l in range(n_l)]

    cf = np.zeros((n_tot, n_tot), dtype=np.float32)
    for l1 in range(n_l):
        i0, i1 = l1 * n_e, (l1 + 1) * n_e
        wo1 = w_out[l1]
        for l2 in range(l1 + 1, n_l):
            j0, j1 = l2 * n_e, (l2 + 1) * n_e
            ov2 = ((uo_flat[l1] @ ui_flat[l2].T) ** 2).reshape(n_e, r, n_e, r)
            blk = np.clip(np.einsum("ea,eafb,fb->ef", wo1, ov2, w_in[l2], optimize=True), 0.0, 1.0)
            if bus_compat is not None:
                blk *= np.float32(bus_compat[l1, l2])
            cf[i0:i1, j0:j1] = blk
    return cf


def build_dc_cleaned_circuit_graph(
    u_out: np.ndarray,
    s_out: np.ndarray,
    u_in: np.ndarray,
    s_in: np.ndarray,
    r_unit: np.ndarray,
    *,
    n_dc_subspace: int = 2,
    n_dc_router: int = 1,
    bus_compat: np.ndarray | None = None,
    rank_cf: int = 8,
) -> dict[str, np.ndarray]:
    """Build per-layer DC-cleaned static circuit graph (A_rw_dc, A_cf_dc) with zero prompts."""
    uo_dc, so_dc, ret_out = remove_layer_dc_directions(u_out, s_out, n_dc=n_dc_subspace)
    ui_dc, si_dc, ret_in = remove_layer_dc_directions(u_in, s_in, n_dc=n_dc_subspace)
    r_dc = remove_layer_router_dc(r_unit, n_dc=n_dc_router)
    a_rw_dc = compute_router_wake_matrix(uo_dc, so_dc, r_dc, bus_compat=bus_compat)
    a_cf_dc = compute_content_feed_matrix(uo_dc, so_dc, ui_dc, si_dc, bus_compat=bus_compat, rank_use=rank_cf)
    return {
        "a_rw_dc": a_rw_dc,
        "a_cf_dc": a_cf_dc,
        "dc_ret_out": ret_out,
        "dc_ret_in": ret_in,
    }


def graph_hub_features(
    a_rw: np.ndarray,
    a_cf: np.ndarray,
    n_layers: int,
    n_experts: int,
    *,
    top_m: int = 32,
) -> dict[str, np.ndarray]:
    """Compute depth-normalized out-degree, in-degree, and top-M hub centrality (N,) from A_rw and A_cf."""
    n_tot = n_layers * n_experts
    out_rw = np.zeros(n_tot, dtype=np.float64)
    in_rw = np.zeros(n_tot, dtype=np.float64)
    out_cf = np.zeros(n_tot, dtype=np.float64)
    in_cf = np.zeros(n_tot, dtype=np.float64)
    top_out_rw = np.zeros(n_tot, dtype=np.float64)
    top_in_rw = np.zeros(n_tot, dtype=np.float64)

    for l in range(n_layers):
        i0, i1 = l * n_experts, (l + 1) * n_experts
        n_down = (n_layers - 1 - l) * n_experts
        n_up = l * n_experts
        if n_down > 0:
            sub_rw, sub_cf = a_rw[i0:i1, i1:], a_cf[i0:i1, i1:]
            out_rw[i0:i1] = np.mean(sub_rw, axis=1, dtype=np.float64)
            out_cf[i0:i1] = np.mean(sub_cf, axis=1, dtype=np.float64)
            k = min(top_m, n_down)
            top_out_rw[i0:i1] = np.mean(np.partition(sub_rw, -k, axis=1)[:, -k:], axis=1, dtype=np.float64)
        if n_up > 0:
            sub_rw_in, sub_cf_in = a_rw[:i0, i0:i1], a_cf[:i0, i0:i1]
            in_rw[i0:i1] = np.mean(sub_rw_in, axis=0, dtype=np.float64)
            in_cf[i0:i1] = np.mean(sub_cf_in, axis=0, dtype=np.float64)
            k = min(top_m, n_up)
            top_in_rw[i0:i1] = np.mean(np.partition(sub_rw_in, -k, axis=0)[-k:, :], axis=0, dtype=np.float64)

    return {
        "out_rw": out_rw, "in_rw": in_rw,
        "out_cf": out_cf, "in_cf": in_cf,
        "top_out_rw": top_out_rw, "top_in_rw": top_in_rw,
    }


def layerwise_zscore(vals: np.ndarray, n_layers: int, n_experts: int) -> np.ndarray:
    """Z-score a (N,) feature within each layer so depth scaling does not bias selection."""
    arr = np.asarray(vals, dtype=np.float64).reshape(n_layers, n_experts)
    mu = np.mean(arr, axis=1, keepdims=True)
    sd = np.std(arr, axis=1, keepdims=True)
    return np.where(sd > 1e-12, (arr - mu) / np.maximum(sd, 1e-12), 0.0).reshape(-1)


def global_zscore(vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    sd = float(np.std(arr))
    return (arr - float(np.mean(arr))) / sd if sd > 1e-12 else np.zeros_like(arr)


def predict_static_base_glue(
    a_rw_dc: np.ndarray,
    a_cf_dc: np.ndarray,
    n_layers: int,
    n_experts: int,
    *,
    w_out_rw: float = 0.65,
    w_out_cf: float = 0.35,
) -> np.ndarray:
    """Zero-prompt static Base-Glue score (`dc_out_rw_plus_cf`: 180.33 docked PPL on Qwen4, 0 prompts)."""
    hubs = graph_hub_features(a_rw_dc, a_cf_dc, n_layers, n_experts)
    return float(w_out_rw) * layerwise_zscore(hubs["out_rw"], n_layers, n_experts) + float(w_out_cf) * layerwise_zscore(
        hubs["out_cf"], n_layers, n_experts
    )


def roc_auc_pure(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC in pure FP64 (average ranks for ties)."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos, n_neg = int(np.sum(yt == 1)), int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ys_s, yt_s = ys[order], yt[order]
    n = ys_s.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_s[j] == ys_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    u = float(np.sum(ranks[yt_s == 1])) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def eval_binary_ranking(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    top_k: int | None = None,
) -> dict[str, float]:
    """Evaluate zero-prompt ranking against binary reference (AUC, P@K, R@K, Jaccard@K)."""
    yt = np.asarray(y_true, dtype=bool).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    k = int(np.sum(yt)) if top_k is None else int(top_k)
    order = np.argsort(-ys, kind="stable")[:k]
    pred = np.zeros_like(yt)
    pred[order] = True
    tp = int(np.sum(pred & yt))
    n_pos = int(np.sum(yt))
    return {
        "roc_auc": round(roc_auc_pure(yt.astype(np.int64), ys), 4),
        "k": k,
        "tp": tp,
        "precision_at_k": round(tp / max(k, 1), 4),
        "recall_at_k": round(tp / max(n_pos, 1), 4),
        "jaccard_at_k": round(tp / max(int(np.sum(pred | yt)), 1), 4),
        "base_rate": round(n_pos / max(yt.size, 1), 4),
    }
