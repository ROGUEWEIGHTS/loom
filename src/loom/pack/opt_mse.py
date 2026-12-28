# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU zero-MLX exact SwiGLU Bal+Sort algebraic gauge (`balsort_swiglu_expert_np`) and zero-data Lloyd-Max MSE-optimal affine quantization (`quantize_opt_mse_affine_np`, `pack_uint32_affine_np`) for direct BF16->Q2/Q3/2-2-3 `.loomcart/` packing across MoE donors (35B, 397B, 512B, 1.1T).
"""Pure-CPU SwiGLU Bal+Sort gauge and Lloyd-Max MSE-optimal affine MLX bit-packer."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _round_bf16_np(x: np.ndarray) -> np.ndarray:
    """Round float32 array to exact IEEE BF16 representable values (round-to-nearest-even)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)).view(np.float32)


def pack_uint32_affine_np(q_int: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer codes `q_int` (`0..2^bits-1`, last dim multiple of 32) into MLX `uint32` layout."""
    q = np.asarray(q_int, dtype=np.uint32)
    *lead, n = q.shape
    if bits == 2:
        shifts = np.arange(0, 32, 2, dtype=np.uint32)
        return np.bitwise_or.reduce(q.reshape(*lead, n // 16, 16) << shifts, axis=-1)
    if bits == 4:
        shifts = np.arange(0, 32, 4, dtype=np.uint32)
        return np.bitwise_or.reduce(q.reshape(*lead, n // 8, 8) << shifts, axis=-1)
    if bits == 3:
        if n % 32 != 0:
            raise ValueError(f"bits=3 requires last dim multiple of 32, got {n}")
        q32 = q.reshape(*lead, n // 32, 32)
        out = np.zeros((*lead, n // 32, 3), dtype=np.uint32)
        for idx in range(32):
            bp = idx * 3
            w, sh = bp // 32, bp % 32
            out[..., w] |= q32[..., idx] << np.uint32(sh)
            if sh + 3 > 32:
                out[..., w + 1] |= q32[..., idx] >> np.uint32(32 - sh)
        return out.reshape(*lead, (n * 3) // 32)
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 3, or 4")


def quantize_opt_mse_affine_np(
    w: np.ndarray,
    *,
    bits: int = 2,
    group_size: int = 64,
    n_lloyd_iters: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-data Lloyd-Max MSE-optimal affine quantizer returning MLX-ready `(packed_u32, scales_f32, biases_f32)`."""
    wf = np.asarray(w, dtype=np.float32)
    *lead, n = wf.shape
    if n % group_size != 0:
        raise ValueError(f"Last dim {n} must be divisible by group_size {group_size}")
    n_groups = n // group_size
    g = wf.reshape(-1, group_size)
    qmax = float((1 << int(bits)) - 1)

    lo0, hi0 = g.min(axis=-1, keepdims=True), g.max(axis=-1, keepdims=True)
    mid = 0.5 * (lo0 + hi0)
    half = np.maximum(0.5 * (hi0 - lo0), 1e-12)
    best_err = np.full((g.shape[0], 1), np.inf, dtype=np.float32)
    best_lo, best_sc = lo0.copy(), np.maximum((hi0 - lo0) / qmax, 1e-12)

    alphas = (1.0, 0.90, 0.80, 0.72, 0.64, 0.56, 0.48) if bits == 2 else (1.0, 0.92, 0.84, 0.76, 0.68)
    for alpha in alphas:
        lo = mid - np.float32(alpha) * half
        sc = (np.float32(2.0 * alpha) * half) / np.float32(qmax)
        q = np.clip(np.round((g - lo) / sc), 0.0, qmax)
        err = np.mean((g - (q * sc + lo)) ** 2, axis=-1, keepdims=True)
        upd = err < best_err
        best_err = np.where(upd, err, best_err)
        best_lo = np.where(upd, lo, best_lo)
        best_sc = np.where(upd, sc, best_sc)

    lo, sc = best_lo, best_sc
    gm = g.mean(axis=-1, keepdims=True)
    dg = g - gm
    for _ in range(int(n_lloyd_iters)):
        q = np.clip(np.round((g - lo) / np.maximum(sc, 1e-12)), 0.0, qmax)
        qm = q.mean(axis=-1, keepdims=True)
        dq = q - qm
        var_q = np.sum(dq * dq, axis=-1, keepdims=True)
        sc_new = np.where(var_q > 1e-12, np.sum(dq * dg, axis=-1, keepdims=True) / np.maximum(var_q, 1e-12), sc)
        sc = np.maximum(sc_new, 1e-12)
        lo = gm - sc * qm

    sc_bf16 = np.maximum(_round_bf16_np(sc), np.float32(1e-12))
    lo_bf16 = _round_bf16_np(lo)
    q_final = np.clip(np.round((g - lo_bf16) / sc_bf16), 0.0, qmax).astype(np.uint32).reshape(*lead, n)
    return pack_uint32_affine_np(q_final, int(bits)), sc_bf16.reshape(*lead, n_groups), lo_bf16.reshape(*lead, n_groups)


def balsort_swiglu_expert_np(
    wg: np.ndarray,
    wu: np.ndarray,
    wd: np.ndarray,
    *,
    monomial_balance: bool = True,
    sort_neurons: bool = True,
    energy_keep_frac: float = 0.0,
    scale_clip: tuple[float, float] = (0.1, 10.0),
    work_dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact zero-runtime-overhead SwiGLU Monomial Balancing + Scale-Sorted Neuron Permutation (`0 ms`)."""
    wg_f = np.asarray(wg, dtype=work_dtype)
    wu_f = np.asarray(wu, dtype=work_dtype)
    wd_f = np.asarray(wd, dtype=work_dtype)
    d_ff = wg_f.shape[0]
    if monomial_balance:
        nu = np.linalg.norm(wu_f, axis=1) + 1e-12
        nd = np.linalg.norm(wd_f, axis=0) + 1e-12
        s = np.clip(np.sqrt(nd / nu), scale_clip[0], scale_clip[1])
        wu_f, wd_f = wu_f * s[:, None], wd_f / s[None, :]
    if sort_neurons or (0.0 < energy_keep_frac < 1.0):
        imp = np.linalg.norm(wg_f, axis=1) * np.linalg.norm(wu_f, axis=1) * np.linalg.norm(wd_f, axis=0)
        order = np.argsort(-imp)
        if 0.0 < energy_keep_frac < 1.0:
            cs = np.cumsum(imp[order]) / (np.sum(imp) + 1e-12)
            raw_k = int(np.searchsorted(cs, energy_keep_frac) + 1)
            k_eff = min(d_ff, max(64, int(math.ceil(raw_k / 64.0) * 64)))
            order = order[:k_eff]
        wg_f, wu_f, wd_f = wg_f[order, :], wu_f[order, :], wd_f[:, order]
    return wg_f, wu_f, wd_f


def balsort_relu2_expert_np(
    wu: np.ndarray,
    wd: np.ndarray,
    *,
    monomial_balance: bool = True,
    sort_neurons: bool = True,
    energy_keep_frac: float = 0.0,
    scale_clip: tuple[float, float] = (0.1, 10.0),
    work_dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-overhead `ReLU^2` `Bal+Sort` gauge (`u_i*=s_i, d_i/=s_i^2, s=(||d||/||u||)^(1/3)` for Ergo-1.1T)."""
    wu_f = np.asarray(wu, dtype=work_dtype)
    wd_f = np.asarray(wd, dtype=work_dtype)
    d_ff = wu_f.shape[0]
    if monomial_balance:
        nu = np.linalg.norm(wu_f, axis=1) + 1e-12
        nd = np.linalg.norm(wd_f, axis=0) + 1e-12
        s = np.clip(np.cbrt(nd / nu), scale_clip[0], scale_clip[1])
        wu_f, wd_f = wu_f * s[:, None], wd_f / (s * s)[None, :]
    if sort_neurons or (0.0 < energy_keep_frac < 1.0):
        imp = (np.linalg.norm(wu_f, axis=1) ** 2) * np.linalg.norm(wd_f, axis=0)
        order = np.argsort(-imp)
        if 0.0 < energy_keep_frac < 1.0:
            cs = np.cumsum(imp[order]) / (np.sum(imp) + 1e-12)
            raw_k = int(np.searchsorted(cs, energy_keep_frac) + 1)
            k_eff = min(d_ff, max(64, int(math.ceil(raw_k / 64.0) * 64)))
            order = order[:k_eff]
        wu_f, wd_f = wu_f[order, :], wd_f[:, order]
    return wu_f, wd_f
