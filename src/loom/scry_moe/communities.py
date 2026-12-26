# Depends on: __future__, collections, typing, numpy, scipy.sparse, scipy.sparse.linalg, loom.scry_moe.geometry.
# Provides: Pure-CPU orthogonal-peeled blind unsupervised MoE community detection (normalized spectral embedding + spherical k-means++ + greedy Louvain modularity refinement) and zero-prompt W_U token auto-labeling.
"""Blind unsupervised MoE community detection on orthogonally peeled static scry graphs."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np

from loom.scry_moe.geometry import orthogonal_peel_layer


def _louvain_refine(adj: np.ndarray, labels: np.ndarray, *, max_passes: int = 12) -> tuple[np.ndarray, float]:
    """Fast greedy modularity (Louvain phase-1) refinement on symmetric nonnegative graph."""
    n = adj.shape[0]
    w = 0.5 * (adj + adj.T)
    np.fill_diagonal(w, 0.0)
    k = np.sum(w, axis=1, dtype=np.float64)
    m2 = float(np.sum(k))
    if m2 <= 1e-12:
        return labels.copy(), 0.0

    lab = np.asarray(labels, dtype=np.int64).copy()
    uniq = np.unique(lab)
    remap = {int(c): i for i, c in enumerate(uniq)}
    lab = np.array([remap[int(c)] for c in lab], dtype=np.int64)
    tot_k = np.bincount(lab, weights=k, minlength=len(uniq)).astype(np.float64)

    nbrs = [np.flatnonzero(w[i] > 0) for i in range(n)]
    nwts = [w[i, nbrs[i]].astype(np.float64) for i in range(n)]

    for _ in range(max_passes):
        moved = 0
        for i in range(n):
            nb = nbrs[i]
            if nb.size == 0:
                continue
            ci = int(lab[i])
            ki = float(k[i])
            tot_k[ci] -= ki
            nb_c = lab[nb]
            best_c, best_gain = ci, -1e30
            for c in np.unique(nb_c):
                gain = float(np.sum(nwts[i][nb_c == c])) - (ki * float(tot_k[c]) / m2)
                if gain > best_gain:
                    best_gain, best_c = gain, int(c)
            if best_c != ci:
                lab[i] = best_c
                moved += 1
            tot_k[lab[i]] += ki
        if moved == 0:
            break

    q = 0.0
    for c in np.unique(lab):
        idx = np.flatnonzero(lab == c)
        if idx.size > 0:
            q += (float(np.sum(w[np.ix_(idx, idx)])) / m2) - (float(np.sum(k[idx])) / m2) ** 2
    return lab, float(q)


def _kmeans_pp_pure(x: np.ndarray, *, n_clusters: int, seed: int, n_iter: int = 30) -> np.ndarray:
    """Deterministic pure-NumPy spherical k-means++ for spectral embeddings."""
    rng = np.random.default_rng(seed)
    n, d = x.shape
    centers = np.empty((n_clusters, d), dtype=np.float64)
    centers[0] = x[int(rng.integers(0, n))]
    d2 = np.sum((x - centers[0]) ** 2, axis=1)
    for c in range(1, n_clusters):
        tot = float(np.sum(d2))
        centers[c] = x[int(rng.integers(0, n))] if tot <= 1e-15 else x[int(rng.choice(n, p=d2 / tot))]
        d2 = np.minimum(d2, np.sum((x - centers[c]) ** 2, axis=1))

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        new_lab = np.argmax(x @ centers.T, axis=1)
        if np.array_equal(new_lab, labels):
            break
        labels = new_lab
        for c in range(n_clusters):
            pts = x[labels == c]
            if pts.shape[0] > 0:
                mu = np.mean(pts, axis=0)
                centers[c] = mu / max(float(np.linalg.norm(mu)), 1e-12)
    return labels


def discover_blind_communities(
    *,
    u_out: np.ndarray,
    s_out: np.ndarray,
    e_3d: np.ndarray,
    r_unit: np.ndarray,
    a_rw: np.ndarray,
    a_cf: np.ndarray,
    base_glue_mask: np.ndarray,
    layer_offset: int = 4,
    n_clusters: int = 24,
    top_k_knn: int = 24,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Orthogonally peel Base-Glue and run blind spectral + modularity community discovery (0 prompts)."""
    n_l, n_e, d_model, rank = u_out.shape
    bm = np.asarray(base_glue_mask, dtype=bool).reshape(n_l, n_e)

    peel_stats = []
    u_orth_all = np.zeros_like(u_out, dtype=np.float32)
    s_orth_all = np.zeros_like(s_out, dtype=np.float32)
    orth_frac_all = np.zeros((n_l, n_e), dtype=np.float64)
    for l in range(n_l):
        res = orthogonal_peel_layer(
            u_out[l], s_out[l], e_3d[l], np.flatnonzero(bm[l]), base_rank_per_expert=4, max_basis_rank=256
        )
        u_orth_all[l] = res["u_orth"].astype(np.float32)
        s_orth_all[l] = res["s_orth"].astype(np.float32)
        orth_frac_all[l] = res["orth_frac"]
        peel_stats.append({
            "layer": layer_offset + l,
            "base_count": res["base_count"],
            "base_rank": res["base_subspace_rank"],
            "mean_nonbase_orth_frac": res["mean_nonbase_orth_frac"],
        })

    spec_idx = np.flatnonzero(~bm.reshape(-1))
    n_spec = spec_idx.size
    if n_spec < n_clusters:
        raise ValueError(f"Too few specialist experts ({n_spec}) for {n_clusters} clusters")

    sub_rw = a_rw[np.ix_(spec_idx, spec_idx)]
    sub_cf = a_cf[np.ix_(spec_idx, spec_idx)]
    sym_rw = sub_rw + sub_rw.T
    sym_cf = sub_cf + sub_cf.T

    r_spec = np.asarray(r_unit, dtype=np.float32).reshape(-1, d_model)[spec_idx]
    r_sim = np.maximum(r_spec @ r_spec.T, 0.0)
    np.fill_diagonal(r_sim, 0.0)

    r_sub = min(4, rank)
    uo_s = u_orth_all.reshape(-1, d_model, rank)[spec_idx, :, :r_sub]
    so_s = s_orth_all.reshape(-1, rank)[spec_idx, :r_sub]
    so_n = so_s / np.maximum(np.linalg.norm(so_s, axis=-1, keepdims=True), 1e-12)
    out_sim = np.zeros((n_spec, n_spec), dtype=np.float32)
    for k in range(r_sub):
        mk = uo_s[:, :, k] * so_n[:, k : k + 1]
        out_sim += (mk @ mk.T) ** 2
    np.fill_diagonal(out_sim, 0.0)

    def _norm_pos(m: np.ndarray) -> np.ndarray:
        pos = m[m > 0]
        return m / np.float32(max(float(np.mean(pos)) if pos.size else 1.0, 1e-8))

    aff = 0.35 * _norm_pos(sym_rw) + 0.25 * _norm_pos(sym_cf) + 0.25 * _norm_pos(out_sim) + 0.15 * _norm_pos(r_sim)
    knn = np.zeros_like(aff, dtype=np.float32)
    k_eff = min(int(top_k_knn), n_spec - 1)
    top_i = np.argpartition(aff, -k_eff, axis=1)[:, -k_eff:]
    rows = np.arange(n_spec)[:, None]
    knn[rows, top_i] = aff[rows, top_i]
    knn = 0.5 * (knn + knn.T)

    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import eigsh

    deg = np.sum(knn, axis=1, dtype=np.float64)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    sp = csr_matrix(knn.astype(np.float64))
    d_mat = csr_matrix((inv_sqrt, (np.arange(n_spec), np.arange(n_spec))), shape=(n_spec, n_spec))
    _, vecs = eigsh(d_mat @ sp @ d_mat, k=min(int(n_clusters), n_spec - 2), which="LA", tol=1e-4)
    emb = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)

    init_labels = _kmeans_pp_pure(emb, n_clusters=int(n_clusters), seed=seed)
    labels, modularity_q = _louvain_refine(knn, init_labels, max_passes=12)

    communities = []
    for cid in sorted(int(c) for c in np.unique(labels)):
        mem_local = np.flatnonzero(labels == cid)
        if mem_local.size < 4:
            continue
        mem_global = spec_idx[mem_local]
        pairs = [(layer_offset + int(g // n_e), int(g % n_e)) for g in mem_global]
        layers_hit = sorted({l for l, _ in pairs})
        cohesion = float(np.sum(knn[np.ix_(mem_local, mem_local)])) / max(float(np.sum(knn[mem_local])), 1e-12)
        communities.append({
            "community_id": cid,
            "size": int(mem_global.size),
            "n_layers_spanned": len(layers_hit),
            "layer_min": layers_hit[0],
            "layer_max": layers_hit[-1],
            "internal_edge_frac": round(cohesion, 4),
            "mean_orth_frac": round(float(np.mean(orth_frac_all.reshape(-1)[mem_global])), 4),
            "global_indices": mem_global.tolist(),
            "expert_pairs": pairs,
        })
    communities.sort(key=lambda c: (-c["internal_edge_frac"] * np.log1p(c["size"]), -c["size"]))
    return {
        "discovery_mechanism": "static_scry_3d_blind",
        "n_specialists": int(n_spec),
        "n_communities": len(communities),
        "modularity_q": round(modularity_q, 4),
        "mean_nonbase_orth_frac": round(float(np.mean(orth_frac_all[~bm])), 4),
        "peel_stats": peel_stats,
        "communities": communities,
    }


def auto_label_communities_from_wu(
    communities: Sequence[dict[str, Any]],
    wu_top_signed_ids: np.ndarray,
    tokenizer: Any | None = None,
    *,
    top_n: int = 16,
) -> list[dict[str, Any]]:
    """Auto-label blind communities purely from cached zero-prompt W_U top-token IDs."""
    n_l, n_e, k_tok = wu_top_signed_ids.shape
    flat_ids = wu_top_signed_ids.reshape(n_l * n_e, k_tok)
    labeled: list[dict[str, Any]] = []
    for comm in communities:
        counts: Counter[int] = Counter()
        for g in comm["global_indices"]:
            for rank_i, tid in enumerate(flat_ids[int(g)]):
                counts[int(tid)] += max(1, k_tok - rank_i)
        top_pairs = counts.most_common(int(top_n))
        tokens = [
            {"id": tid, "score": sc, "tok": tokenizer.decode([tid]) if tokenizer is not None else str(tid)}
            for tid, sc in top_pairs
        ]
        labeled.append({**comm, "top_wu_tokens": tokens})
    return labeled
