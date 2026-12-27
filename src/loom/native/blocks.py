# Depends on: __future__, mlx.core, mlx.nn.
# Provides: Pure-MLX building blocks (`RMSNormMLX`, `rope_tables_mlx`, `apply_hybrid_rope_mlx`, `SwiGLUMLX`, `ContractiveGateMLX`) for `LoomVResLoopPlus` native looped Core OS inference.
"""Pure-MLX neural building blocks for LoomVResLoopPlus inference."""

from __future__ import annotations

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
