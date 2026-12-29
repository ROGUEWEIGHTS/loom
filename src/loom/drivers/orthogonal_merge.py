# Depends on: __future__, math, numpy.
# Provides: Pure-CPU FP64 `scry` sign-aware conflict-free orthogonal-subspace full-rank weight merger (`merge_orthogonal_delta`) plus exact Triple-Gauge (`BlockH128` + folded RMSNorm + `MLP2` + `VO_diag`) transforms and parity gate.
"""Pure-CPU FP64 scry orthogonal-subspace weight merger and Triple-Gauge math."""

from __future__ import annotations

import math

import numpy as np


def sylvester_hadamard(bsz: int) -> np.ndarray:
    """Normalized symmetric orthogonal Sylvester Hadamard matrix (`R = R^T`, `R^2 = I`)."""
    if bsz < 1 or (bsz & (bsz - 1)) != 0:
        raise ValueError(f"Block Hadamard size must be a power of 2, got {bsz}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < bsz:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(bsz))


def block_hadamard_vec(x: np.ndarray, r64: np.ndarray, bsz: int) -> np.ndarray:
    """Apply `x @ (I kron R)` along the last dimension of `x` (`bsz <= 1` is identity)."""
    a = np.asarray(x, dtype=np.float64)
    if bsz <= 1:
        return a
    if a.shape[-1] % bsz != 0:
        raise ValueError(f"Last dim {a.shape[-1]} not divisible by bsz {bsz}")
    return (a.reshape(-1, bsz) @ r64).reshape(a.shape)


def right_mul_block_r(w: np.ndarray, r64: np.ndarray, bsz: int) -> np.ndarray:
    """Compute `W @ (I kron R)` for 2D matrix `W` of shape `(out_d, in_d)`."""
    a = np.asarray(w, dtype=np.float64)
    if bsz <= 1:
        return a
    out_d, in_d = a.shape
    return (a.reshape(out_d * (in_d // bsz), bsz) @ r64).reshape(out_d, in_d)


def left_mul_block_rt(w: np.ndarray, r64: np.ndarray, bsz: int) -> np.ndarray:
    """Compute `(I kron R^T) @ W` for 2D matrix `W` of shape `(out_d, in_d)` (`R^T = R`)."""
    a = np.asarray(w, dtype=np.float64)
    if bsz <= 1:
        return a
    out_d, in_d = a.shape
    n_blk = out_d // bsz
    blk = a.reshape(n_blk, bsz, in_d)
    res = r64 @ blk.transpose(1, 0, 2).reshape(bsz, n_blk * in_d)
    return res.reshape(bsz, n_blk, in_d).transpose(1, 0, 2).reshape(out_d, in_d)


def apply_mlp2_f64(w_up: np.ndarray, w_down: np.ndarray, max_scale: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact SwiGLU monomial balancing (`W_up * s`, `W_down / s`)."""
    u_norm = np.linalg.norm(w_up, axis=1)
    d_norm = np.linalg.norm(w_down, axis=0)
    s = np.clip(np.sqrt(np.maximum(d_norm, 1e-12) / np.maximum(u_norm, 1e-12)), 1.0 / max_scale, max_scale)
    return w_up * s[:, None], w_down / s[None, :]


def apply_vo_diag_f64(
    w_v: np.ndarray, w_o: np.ndarray, *, n_heads: int, n_kv: int, head_dim: int, max_scale: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """Exact GQA per-KV-channel V/O diagonal balancing (`W_v * s`, `W_o / s`)."""
    rep = n_heads // n_kv
    v3 = w_v.reshape(n_kv, head_dim, -1)
    o3 = w_o.reshape(-1, n_kv, rep, head_dim)
    v_norm = np.linalg.norm(v3, axis=2)
    o_norm = np.linalg.norm(o3, axis=(0, 2))
    s = np.clip(np.sqrt(np.maximum(o_norm, 1e-12) / np.maximum(v_norm, 1e-12)), 1.0 / max_scale, max_scale)
    return (v3 * s[:, :, None]).reshape(w_v.shape), (o3 / s[None, :, None, :]).reshape(w_o.shape)


def _top_left_subspace_f64(mat: np.ndarray, k: int, *, n_iter: int = 2, seed: int = 11) -> np.ndarray:
    """Fast randomized orthonormal basis U_k (m x k) for the dominant left singular subspace of `mat`."""
    m, n = mat.shape
    kk = min(int(k), m, n)
    if kk <= 0:
        return np.zeros((m, 0), dtype=np.float64)
    if min(m, n) <= kk + 16:
        u, _, _ = np.linalg.svd(mat, full_matrices=False)
        return np.ascontiguousarray(u[:, :kk])
    rng = np.random.default_rng(seed)
    p = min(kk + 16, m, n)
    om = rng.standard_normal((n, p))
    y = mat @ om
    q, _ = np.linalg.qr(y, mode="reduced")
    for _ in range(n_iter):
        z = mat.T @ q
        q_z, _ = np.linalg.qr(z, mode="reduced")
        y = mat @ q_z
        q, _ = np.linalg.qr(y, mode="reduced")
    b = q.T @ mat
    u_b, _, _ = np.linalg.svd(b, full_matrices=False)
    return np.ascontiguousarray(q @ u_b[:, :kk])


def merge_orthogonal_delta(
    w_base: np.ndarray,
    w_anchor: np.ndarray,
    w_donor: np.ndarray,
    *,
    alpha: float = 1.0,
    mode: str = "conflict_free",
    subspace_k: int = 64,
    seed: int = 11,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute W_merged = W_anchor + alpha * P_perp(W_donor - W_base) preserving anchor geometry.

    Modes:
      - `additive`: pure W_anchor + alpha * (W_donor - W_base) (zero projection).
      - `orth_subspace`: projects donor delta strictly orthogonal to anchor's top-k left subspace U_anchor.
      - `conflict_free`: projects out ONLY destructive (negative inner-product) components along U_anchor,
        preserving constructive agreement while guaranteeing zero interference on conflicts.
    """
    wb = w_base.astype(np.float64, copy=False)
    wa = w_anchor.astype(np.float64, copy=False)
    wd = w_donor.astype(np.float64, copy=False)
    da = wa - wb
    dd = wd - wb
    na = float(np.linalg.norm(da))
    nd = float(np.linalg.norm(dd))
    frob_cos = float(np.sum(da * dd) / max(na * nd, 1e-30))

    if mode == "additive" or nd < 1e-15 or na < 1e-15 or subspace_k <= 0:
        merged = wa + alpha * dd
        return merged, {
            "frob_cos": round(frob_cos, 6),
            "retained_energy_frac": 1.0,
            "removed_conflict_dirs": 0,
            "subspace_k": 0,
        }

    u_a = _top_left_subspace_f64(da, min(subspace_k, da.shape[0], da.shape[1]), seed=seed)
    c_a = u_a.T @ da
    c_d = u_a.T @ dd

    if mode == "orth_subspace":
        dd_eff = dd - u_a @ c_d
        removed = int(u_a.shape[1])
    elif mode == "conflict_free":
        dots = np.sum(c_d * c_a, axis=1)
        ca_norm2 = np.sum(c_a * c_a, axis=1)
        conflict_mask = (dots < 0.0) & (ca_norm2 > 1e-24)
        removed = int(np.sum(conflict_mask))
        if removed > 0:
            coeff = np.zeros_like(dots)
            coeff[conflict_mask] = dots[conflict_mask] / ca_norm2[conflict_mask]
            dd_eff = dd - u_a @ (coeff[:, None] * c_a)
        else:
            dd_eff = dd
    else:
        raise ValueError(f"Unknown merge mode: {mode}")

    retained = float(np.sum(dd_eff * dd_eff) / max(nd * nd, 1e-30))
    merged = wa + alpha * dd_eff
    return merged, {
        "frob_cos": round(frob_cos, 6),
        "retained_energy_frac": round(retained, 6),
        "removed_conflict_dirs": removed,
        "subspace_k": int(u_a.shape[1]),
    }


def verify_triple_gauge_parity_f64(bsz: int = 128) -> float:
    """Self-test exact FP64 parity (<1e-11) of weights through BlockH128+RMSNorm+MLP2+VO_diag."""
    rng = np.random.default_rng(23)
    d, h_ff, n_h, n_kv, hd = 256, 512, 4, 2, 32
    r64 = sylvester_hadamard(bsz)
    x = rng.standard_normal((3, d))
    g1 = 1.0 + 0.15 * rng.standard_normal(d)
    g2 = 1.0 + 0.15 * rng.standard_normal(d)
    eps = 1e-6

    def rms(z: np.ndarray, g: np.ndarray) -> np.ndarray:
        return (z / np.sqrt(np.mean(z * z, axis=-1, keepdims=True) + eps)) * g[None, :]

    wv = rng.standard_normal((n_kv * hd, d)) * 0.1
    wo = rng.standard_normal((d, n_h * hd)) * 0.1
    wg = rng.standard_normal((h_ff, d)) * 0.1
    wu = rng.standard_normal((h_ff, d)) * 0.1
    wd = rng.standard_normal((d, h_ff)) * 0.1
    gate_sig = 1.0 / (1.0 + np.exp(-rng.standard_normal((3, n_h * hd))))

    xn1 = rms(x, g1)
    v_ref = np.broadcast_to((xn1 @ wv.T).reshape(3, n_kv, 1, hd), (3, n_kv, n_h // n_kv, hd)).reshape(3, n_h * hd)
    h_ref = x + (v_ref * gate_sig) @ wo.T
    xn2 = rms(h_ref, g2)
    g_out = xn2 @ wg.T
    y_ref = h_ref + ((g_out / (1.0 + np.exp(-g_out))) * (xn2 @ wu.T)) @ wd.T

    wv_t = right_mul_block_r(wv * g1[None, :], r64, bsz)
    wo_t = left_mul_block_rt(wo, r64, bsz)
    wv_t, wo_t = apply_vo_diag_f64(wv_t, wo_t, n_heads=n_h, n_kv=n_kv, head_dim=hd)
    wg_t = right_mul_block_r(wg * g2[None, :], r64, bsz)
    wu_t = right_mul_block_r(wu * g2[None, :], r64, bsz)
    wd_t = left_mul_block_rt(wd, r64, bsz)
    wu_t, wd_t = apply_mlp2_f64(wu_t, wd_t)

    x_t = right_mul_block_r(x, r64, bsz)
    ones = np.ones(d)
    xn1_t = rms(x_t, ones)
    v_t = np.broadcast_to((xn1_t @ wv_t.T).reshape(3, n_kv, 1, hd), (3, n_kv, n_h // n_kv, hd)).reshape(3, n_h * hd)
    h_t = x_t + (v_t * gate_sig) @ wo_t.T
    xn2_t = rms(h_t, ones)
    gt_out = xn2_t @ wg_t.T
    y_t = h_t + ((gt_out / (1.0 + np.exp(-gt_out))) * (xn2_t @ wu_t.T)) @ wd_t.T
    y_back = right_mul_block_r(y_t, r64, bsz)
    return float(np.max(np.abs(y_ref - y_back)))
