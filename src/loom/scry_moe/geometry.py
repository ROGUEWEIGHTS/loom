# Depends on: __future__, math, typing, numpy.
# Provides: Pure-FP64 gauge-invariant 3D SwiGLU/GeGLU expert geometry (E_3d, signed DC mu_out, Gram-eigh U_out/U_in bases, spectral erank, scry weighted subspace cosine) and exact orthogonal-subspace peeling.
"""Pure-FP64 gauge-invariant 3D SwiGLU/GeGLU weight geometry and orthogonal peeling."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def spectral_erank(eigvals: np.ndarray, *, eps: float = 1e-30) -> float:
    """Roy-Vetterli effective rank exp(H(p)) from nonnegative squared singular values."""
    vals = np.maximum(np.asarray(eigvals, dtype=np.float64), 0.0)
    total = float(np.sum(vals))
    if total <= eps:
        return 0.0
    p = vals / total
    pos = p[p > 1e-15]
    return float(math.exp(float(-np.sum(pos * np.log(pos)))))


def weighted_subspace_cosine(
    u1: np.ndarray,
    s1: np.ndarray,
    u2: np.ndarray,
    s2: np.ndarray,
) -> float:
    """Exact scry energy-weighted Frobenius cosine between Gram projectors U diag(s^2) U^T."""
    e1 = np.asarray(s1, dtype=np.float64) ** 2
    e2 = np.asarray(s2, dtype=np.float64) ** 2
    n1 = float(np.linalg.norm(e1))
    n2 = float(np.linalg.norm(e2))
    if n1 <= 1e-30 or n2 <= 1e-30:
        return 0.0
    ov2 = (np.asarray(u1, dtype=np.float64).T @ np.asarray(u2, dtype=np.float64)) ** 2
    return float(np.clip(float(e1 @ ov2 @ e2) / (n1 * n2), 0.0, 1.0))


def top_svd_via_small_gram(mat: np.ndarray, rank: int, *, left: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact top-r singular basis, singular values, and full spectral erank via the smaller Gram matrix."""
    w = np.asarray(mat, dtype=np.float64)
    m, n = w.shape
    r = min(int(rank), m, n)
    if left:
        gram = w.T @ w
        evals, evecs = np.linalg.eigh(gram)
        evals = np.maximum(evals, 0.0)
        erank = spectral_erank(evals)
        s_top = np.sqrt(evals[-r:][::-1])
        v_top = evecs[:, -r:][:, ::-1]
        u_top = w @ v_top
        nz = s_top > 1e-12
        u_top[:, nz] /= s_top[nz][None, :]
        u_top[:, ~nz] = 0.0
        return u_top, s_top, erank

    gram = w @ w.T
    evals, evecs = np.linalg.eigh(gram)
    evals = np.maximum(evals, 0.0)
    erank = spectral_erank(evals)
    s_top = np.sqrt(evals[-r:][::-1])
    u_left = evecs[:, -r:][:, ::-1]
    v_top = w.T @ u_left
    nz = s_top > 1e-12
    v_top[:, nz] /= s_top[nz][None, :]
    v_top[:, ~nz] = 0.0
    return v_top, s_top, erank


def expert_3d_sketch(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    rank: int = 16,
) -> dict[str, Any]:
    """Compute exact gauge-invariant 3D SwiGLU/GeGLU geometry for one expert (pure FP64).

    Invariant under neuron permutation P and positive diagonal rescaling
    (W_up' = D W_up, W_down' = W_down D^{-1}, W_gate unchanged).
    """
    wg = np.asarray(w_gate, dtype=np.float64)  # (d_ff, D)
    wu = np.asarray(w_up, dtype=np.float64)    # (d_ff, D)
    wd = np.asarray(w_down, dtype=np.float64)  # (D, d_ff)
    if wg.ndim != 2 or wu.shape != wg.shape or wd.shape != (wg.shape[1], wg.shape[0]):
        raise ValueError(f"Bad SwiGLU/GeGLU shapes: gate={wg.shape}, up={wu.shape}, down={wd.shape}")

    g_n = np.linalg.norm(wg, axis=1)
    u_n = np.linalg.norm(wu, axis=1)
    d_n = np.linalg.norm(wd, axis=0)
    s_neuron = g_n * u_n * d_n
    e_3d = float(np.linalg.norm(s_neuron))
    neuron_erank = spectral_erank(s_neuron * s_neuron)

    # Exact zero-data isotropic mean output: E_{x~N(0,I)}[act(wg.x)(wu.x)] = 0.5 * (wg . wu)
    gu_dot = np.sum(wg * wu, axis=1)
    mu_out = 0.5 * (wd @ gu_dot)
    mu_norm = float(np.linalg.norm(mu_out))
    mean_gu_cos = float(np.mean(gu_dot / np.maximum(g_n * u_n, 1e-12)))

    # Gauge-invariant 3D-weighted write & stacked read matrices (column/row norms == s_neuron)
    wt_down = wd * (g_n * u_n)[None, :]
    wt_gate = wg * (u_n * d_n)[:, None]
    wt_up = wu * (g_n * d_n)[:, None]
    wt_in = np.vstack([wt_gate, wt_up]) * (2.0 ** -0.5)

    u_out, s_out, erank_out = top_svd_via_small_gram(wt_down, rank, left=True)
    u_in, s_in, erank_in = top_svd_via_small_gram(wt_in, rank, left=False)
    io_align = weighted_subspace_cosine(u_out, s_out, u_in, s_in)

    tot_sq = float(np.sum(s_neuron * s_neuron))
    return {
        "e_3d": e_3d,
        "neuron_erank": neuron_erank,
        "mu_out": mu_out,
        "mu_norm": mu_norm,
        "mean_gu_cos": mean_gu_cos,
        "u_out": u_out,
        "s_out": s_out,
        "erank_out": erank_out,
        "cap_out": float(np.sum(s_out * s_out) / max(tot_sq, 1e-30)),
        "u_in": u_in,
        "s_in": s_in,
        "erank_in": erank_in,
        "cap_in": float(np.sum(s_in * s_in) / max(tot_sq, 1e-30)),
        "io_align": io_align,
    }


def orthonormal_basis(mat: np.ndarray, *, rel_tol: float = 1e-6, max_rank: int | None = None) -> np.ndarray:
    """Return orthonormal columns spanning `mat` (D, M) with singular values > rel_tol * s_max."""
    x = np.asarray(mat, dtype=np.float64)
    if x.size == 0 or x.shape[1] == 0:
        return np.zeros((x.shape[0], 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    if s.size == 0 or float(s[0]) <= 1e-15:
        return np.zeros((x.shape[0], 0), dtype=np.float64)
    q = u[:, s > (rel_tol * float(s[0]))]
    if max_rank is not None and q.shape[1] > max_rank:
        q = q[:, : int(max_rank)]
    return q


def orthogonal_peel_layer(
    u_out: np.ndarray,
    s_out: np.ndarray,
    e_3d: np.ndarray,
    base_indices: Sequence[int],
    *,
    base_rank_per_expert: int = 4,
    max_basis_rank: int | None = None,
    rel_tol: float = 1e-4,
) -> dict[str, Any]:
    """Peel static Base-Glue output subspace from a layer and re-orthonormalize specialist residuals."""
    u = np.asarray(u_out, dtype=np.float64)
    s = np.asarray(s_out, dtype=np.float64)
    e3 = np.asarray(e_3d, dtype=np.float64)
    n_exp, d_model, rank = u.shape
    dirs = u * s[:, None, :]

    base_mask = np.zeros(n_exp, dtype=bool)
    if len(base_indices) > 0:
        base_mask[np.asarray(base_indices, dtype=np.int64)] = True

    if np.any(base_mask):
        r_b = min(int(base_rank_per_expert), rank)
        base_mat = np.concatenate([dirs[e, :, :r_b] for e in range(n_exp) if base_mask[e]], axis=1)
        q_base = orthonormal_basis(base_mat, rel_tol=rel_tol, max_rank=max_basis_rank)
    else:
        q_base = np.zeros((d_model, 0), dtype=np.float64)
    base_rank = int(q_base.shape[1])

    orth_frac = np.ones(n_exp, dtype=np.float64)
    peeled_dirs = dirs.copy()
    if base_rank > 0:
        for e in range(n_exp):
            tot_sq = float(np.sum(dirs[e] * dirs[e]))
            if tot_sq <= 1e-30:
                orth_frac[e] = 0.0
                peeled_dirs[e].fill(0.0)
                continue
            proj = q_base.T @ dirs[e]
            orth_frac[e] = float(np.clip(1.0 - float(np.sum(proj * proj)) / tot_sq, 0.0, 1.0))
            peeled_dirs[e] = dirs[e] - q_base @ proj

    u_orth = np.zeros_like(u)
    s_orth = np.zeros_like(s)
    for e in range(n_exp):
        ue, se, _ = top_svd_via_small_gram(peeled_dirs[e], rank, left=True)
        u_orth[e] = ue
        s_orth[e] = se

    unk = ~base_mask
    return {
        "base_count": int(np.sum(base_mask)),
        "base_subspace_rank": base_rank,
        "isotropic_orth_expected": round(max(0.0, 1.0 - base_rank / float(d_model)), 4),
        "mean_nonbase_orth_frac": round(float(np.mean(orth_frac[unk])) if np.any(unk) else 0.0, 4),
        "orth_frac": orth_frac,
        "orth_3d": e3 * np.sqrt(orth_frac),
        "u_orth": u_orth,
        "s_orth": s_orth,
        "base_mask": base_mask,
    }


def _merge_topk(cur_v: np.ndarray, cur_i: np.ndarray, blk: np.ndarray, v0: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Pure-CPU top-k row merge across vocab blocks, handling tail chunks smaller than `k`."""
    n_e = cur_v.shape[0]
    k_blk = min(int(k), int(blk.shape[1]))
    if k_blk <= 0:
        return cur_v, cur_i
    idx = np.argpartition(blk, -k_blk, axis=1)[:, -k_blk:] if k_blk < blk.shape[1] else np.broadcast_to(np.arange(k_blk), (n_e, k_blk))
    rows = np.arange(n_e)[:, None]
    cat_v = np.concatenate([cur_v, blk[rows, idx]], axis=1)
    cat_i = np.concatenate([cur_i, idx.astype(np.int32) + np.int32(v0)], axis=1)
    keep = np.argpartition(cat_v, -k, axis=1)[:, -k:]
    return cat_v[rows, keep], cat_i[rows, keep]
