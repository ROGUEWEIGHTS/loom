# Depends on: __future__, typing, mlx.core, mlx.nn.
# Provides: Pure-MLX building blocks (`RMSNormMLX`, `rope_tables_mlx`, `apply_hybrid_rope_mlx`, `SwiGLUMLX`, `ContractiveGateMLX`, `apply_householder_pair_mlx`, `CartanHouseholderGateMLX`) for `LoomVResLoopPlus` (v1.1) and `LoomVResLoopV12` (v1.2) native looped Core OS inference.
"""Pure-MLX neural building blocks for LoomVResLoopPlus and LoomVResLoopV12 inference."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn


class RMSNormMLX(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (y * self.weight.astype(mx.float32)).astype(x.dtype)


def rope_tables_mlx(max_len: int, head_dim: int, base: float = 100_000.0) -> tuple[mx.array, mx.array]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (mx.arange(0, half, dtype=mx.float32) / half))
    pos = mx.arange(0, max_len, dtype=mx.float32)
    ang = pos[:, None] * inv_freq[None, :]
    return mx.cos(ang)[None, None, :, :], mx.sin(ang)[None, None, :, :]


def apply_hybrid_rope_mlx(x: mx.array, cos: mx.array, sin: mx.array, offset: int = 0) -> mx.array:
    half_h = x.shape[1] // 2
    if half_h == 0:
        return x
    xr, xn = x[:, :half_h], x[:, half_h:]
    t = xr.shape[2]
    c = cos[:, :, offset : offset + t, :].astype(xr.dtype)
    s = sin[:, :, offset : offset + t, :].astype(xr.dtype)
    x1, x2 = xr[..., 0::2], xr[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    xr_rot = mx.stack([out1, out2], axis=-1).reshape(xr.shape)
    return mx.concatenate([xr_rot, xn], axis=1)


class SwiGLUMLX(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class ContractiveGateMLX(nn.Module):
    """Krasnoselskii-Mann contractive transition gate with optional reset path (`g_max=0.92`)."""

    def __init__(self, d_model: int, g_max: float = 0.92, use_reset: bool = False):
        super().__init__()
        self.g_max = g_max
        self.use_reset = use_reset
        self.cur_norm = RMSNormMLX(d_model)
        self.cand_norm = RMSNormMLX(d_model)
        if use_reset:
            self.prop_norm = RMSNormMLX(d_model)
            self.gate_proj = nn.Linear(2 * d_model, 2 * d_model, bias=True)
        else:
            self.gate_proj = nn.Linear(2 * d_model, d_model, bias=True)

    def __call__(self, cur: mx.array, delta: mx.array, alpha: float = 1.0) -> mx.array:
        if self.use_reset:
            feats = mx.concatenate([self.cur_norm(cur), self.prop_norm(cur + delta)], axis=-1)
            z_raw, r_raw = mx.split(self.gate_proj(feats), 2, axis=-1)
            z = (self.g_max * alpha) * mx.sigmoid(z_raw)
            r = mx.sigmoid(r_raw)
            cand = self.cand_norm(r * cur + delta)
            return cur + z * (cand - cur)
        cand = self.cand_norm(cur + delta)
        z = (self.g_max * alpha) * mx.sigmoid(self.gate_proj(mx.concatenate([self.cur_norm(cur), cand], axis=-1)))
        return cur + z * (cand - cur)


def apply_householder_pair_mlx(
    x: mx.array, u1: mx.array, du: mx.array, *, eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Apply exact O(d) FP32-stabilized SO(d) Cartan-Dieudonne pair H_2 = H(u1_hat) H(u2_hat)."""
    xf = x.astype(mx.float32)
    u1f = u1.astype(mx.float32)
    duf = du.astype(mx.float32)
    u1_hat = u1f / mx.maximum(mx.sqrt(mx.sum(u1f * u1f, axis=-1, keepdims=True)), eps)
    u2_raw = u1_hat + duf
    u2_hat = u2_raw / mx.maximum(mx.sqrt(mx.sum(u2_raw * u2_raw, axis=-1, keepdims=True)), eps)

    dot2 = mx.sum(u2_hat * xf, axis=-1, keepdims=True)
    t1 = xf - 2.0 * dot2 * u2_hat
    dot1 = mx.sum(u1_hat * t1, axis=-1, keepdims=True)
    y = t1 - 2.0 * dot1 * u1_hat

    cos_half = mx.clip(mx.abs(mx.sum(u1_hat * u2_hat, axis=-1)), 0.0, 1.0 - 1e-6)
    angle = 2.0 * mx.arccos(cos_half)
    return y.astype(x.dtype), angle


class CartanHouseholderGateMLX(nn.Module):
    """Loom-Core v1.2 Option-B Cartan-Dieudonne KM-Householder transition gate."""

    def __init__(
        self, d_model: int, *, g_max: float = 0.92, n_pairs: int = 1, d_orth: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.g_max = float(g_max)
        self.n_pairs = max(1, int(n_pairs))
        self.d_orth = int(d_orth) if d_orth is not None else max(32, self.d_model // 2)
        self.use_reset = True

        self.cur_norm = RMSNormMLX(self.d_model)
        self.prop_norm = RMSNormMLX(self.d_model)
        self.cand_norm = RMSNormMLX(self.d_model)
        self.gate_proj = nn.Linear(2 * self.d_model, 2 * self.d_model, bias=True)
        self.orth_down = nn.Linear(2 * self.d_model, self.d_orth, bias=False)
        self.u1_proj = nn.Linear(self.d_orth, self.n_pairs * self.d_model, bias=True)
        self.du_proj = nn.Linear(self.d_orth, self.n_pairs * self.d_model, bias=True)
        self.du_proj.weight = mx.zeros_like(self.du_proj.weight)
        self.du_proj.bias = mx.zeros_like(self.du_proj.bias)
        self.last_token_rot_angle: Any = None
        self.last_token_z: Any = None

    def __call__(self, cur: mx.array, delta: mx.array, alpha: float = 1.0) -> mx.array:
        feats = mx.concatenate([self.cur_norm(cur), self.prop_norm(cur + delta)], axis=-1)
        z_raw, r_raw = mx.split(self.gate_proj(feats), 2, axis=-1)
        z = (self.g_max * alpha) * mx.sigmoid(z_raw)
        r = mx.sigmoid(r_raw)

        h_orth = nn.silu(self.orth_down(feats))
        lead = cur.shape[:-1]
        u1_all = self.u1_proj(h_orth).reshape(*lead, self.n_pairs, self.d_model)
        du_all = self.du_proj(h_orth).reshape(*lead, self.n_pairs, self.d_model)

        cur_rot = cur
        ang_acc: Any = None
        for p in range(self.n_pairs):
            cur_rot, ang = apply_householder_pair_mlx(cur_rot, u1_all[..., p, :], du_all[..., p, :])
            ang_acc = ang if ang_acc is None else (ang_acc + ang)
        self.last_token_rot_angle = ang_acc / float(self.n_pairs)
        self.last_token_z = mx.mean(z.astype(mx.float32), axis=-1)

        cand = self.cand_norm(r * cur_rot + delta)
        return cur_rot + z * (cand - cur_rot)


class KnowledgeCartridgeMLX(nn.Module):
    """Zero-FLOP folded SwiGLU Cartridge with RateCappedSparseReader silence gate."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.router = nn.Linear(d_model, 1, bias=True)
        self.write_s0_s2 = mx.array([0.8, 0.8], dtype=mx.float32)

    def __call__(self, h: mx.array) -> tuple[mx.array, mx.array]:
        hx = h.astype(self.gate_proj.weight.dtype)
        g = mx.sigmoid(self.router(hx))
        y = (g * self.down_proj(nn.silu(self.gate_proj(hx)) * self.up_proj(hx))).astype(h.dtype)
        return self.write_s0_s2[0].astype(h.dtype) * y, self.write_s0_s2[1].astype(h.dtype) * y


class VResLoopKVCacheMLX:
    """Incremental KV cache supporting live k-loop streaming across prelude, k core loops, and exit."""

    def __init__(self, n_core: int, k_loops: int):
        self.offset = 0
        self.k_loops = k_loops
        self.prelude: list[tuple[mx.array, mx.array] | None] = [None, None]
        self.core: list[list[tuple[mx.array, mx.array] | None]] = [[None] * n_core for _ in range(k_loops)]
        self.exit_layers: list[tuple[mx.array, mx.array] | None] = [None, None]
