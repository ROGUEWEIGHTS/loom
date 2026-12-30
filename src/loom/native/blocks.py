# Depends on: __future__, math, typing, mlx.core, mlx.nn.
# Provides: Pure-MLX building blocks (`RMSNormMLX`, `rope_tables_mlx`, `apply_hybrid_rope_mlx`, `SwiGLUMLX`, `ContractiveGateMLX`, `apply_householder_pair_mlx`, `CartanHouseholderGateMLX`, `apply_block_v0_householder_mlx`, `BlockV0CartanGateMLX`, `PythagoreanBlockV0GateMLX`, `CausalSphericalNoPETapMLX`) for `LoomVResLoopPlus` (v1.1), `V12` (v1.2), `V13Induct` (v1.3), and `V14SO2` (v1.4) native looped Core OS inference.
"""Pure-MLX neural building blocks for LoomVResLoop v1.1–v1.4 inference."""

from __future__ import annotations

import math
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
        self.prelude: list[tuple[Any, ...] | None] = [None, None]
        self.core: list[list[tuple[Any, ...] | None]] = [[None] * n_core for _ in range(k_loops)]
        self.exit_layers: list[tuple[Any, ...] | None] = [None, None]


def apply_block_v0_householder_mlx(
    x: mx.array, u1: mx.array, du: mx.array, v0_ref: mx.array | None = None, *, n_blocks: int = 2, eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Apply P strictly commuting disjoint SO(d_p) reflection pairs with dynamic V0-orthogonal protection (FP32)."""
    d_model = int(x.shape[-1])
    p = max(1, int(n_blocks))
    if d_model % p != 0:
        raise ValueError(f"d_model ({d_model}) must be divisible by n_blocks ({p})")
    d_p, lead = d_model // p, x.shape[:-1]
    xf = x.astype(mx.float32).reshape(*lead, p, d_p)
    u1f = u1.astype(mx.float32).reshape(*lead, p, d_p)
    duf = du.astype(mx.float32).reshape(*lead, p, d_p)
    if v0_ref is not None:
        v0f = v0_ref.astype(mx.float32).reshape(*lead, p, d_p)
        v0_hat = v0f / mx.maximum(mx.sqrt(mx.sum(v0f * v0f, axis=-1, keepdims=True)), eps)
        u1f = u1f - mx.sum(u1f * v0_hat, axis=-1, keepdims=True) * v0_hat
        duf = duf - mx.sum(duf * v0_hat, axis=-1, keepdims=True) * v0_hat
    u1_hat = u1f / mx.maximum(mx.sqrt(mx.sum(u1f * u1f, axis=-1, keepdims=True)), eps)
    u2_raw = u1_hat + duf
    u2_hat = u2_raw / mx.maximum(mx.sqrt(mx.sum(u2_raw * u2_raw, axis=-1, keepdims=True)), eps)
    t1 = xf - 2.0 * mx.sum(u2_hat * xf, axis=-1, keepdims=True) * u2_hat
    y = (t1 - 2.0 * mx.sum(u1_hat * t1, axis=-1, keepdims=True) * u1_hat).reshape(*lead, d_model)
    cos_half = mx.clip(mx.abs(mx.sum(u1_hat * u2_hat, axis=-1)), 0.0, 1.0 - 1e-6)
    return y.astype(x.dtype), mx.mean(2.0 * mx.arccos(cos_half), axis=-1)


class BlockV0CartanGateMLX(nn.Module):
    """Loom-Core v1.3 Head-Aligned Block-Orthogonal V0-Protected Cartan-Dieudonne Gate."""

    def __init__(
        self, d_model: int, *, g_max: float = 0.92, n_blocks: int = 2,
        d_orth: int | None = None, contrastive_delta: bool = True,
    ) -> None:
        super().__init__()
        self.d_model, self.g_max, self.n_blocks = int(d_model), float(g_max), max(1, int(n_blocks))
        self.d_orth = int(d_orth) if d_orth is not None else max(32, self.d_model // 2)
        self.contrastive_delta, self.use_reset = bool(contrastive_delta), True
        self.cur_norm, self.prop_norm, self.cand_norm = RMSNormMLX(d_model), RMSNormMLX(d_model), RMSNormMLX(d_model)
        self.gate_proj = nn.Linear(2 * d_model, 2 * d_model, bias=True)
        self.orth_down = nn.Linear(2 * d_model, self.d_orth, bias=False)
        self.u1_proj = nn.Linear(self.d_orth, d_model, bias=True)
        self.du_proj = nn.Linear(self.d_orth, d_model, bias=True)
        self.du_proj.weight = mx.zeros_like(self.du_proj.weight)
        self.du_proj.bias = mx.zeros_like(self.du_proj.bias)
        self._last_token_rot_angle: Any = None
        self._last_token_z: Any = None
        self._last_token_cov_H_t: Any = None
        self._last_token_rot_disp: Any = None

    @property
    def last_token_rot_angle(self) -> Any:
        return self._last_token_rot_angle

    @property
    def last_token_z(self) -> Any:
        return self._last_token_z

    @property
    def last_token_cov_H_t(self) -> Any:
        return self._last_token_cov_H_t

    @property
    def last_token_rot_disp(self) -> Any:
        return self._last_token_rot_disp

    def __call__(self, cur: mx.array, delta: mx.array, v0_ref: mx.array | None = None, alpha: float = 1.0) -> mx.array:
        rhs = delta if self.contrastive_delta else (cur + delta)
        feats = mx.concatenate([self.cur_norm(cur), self.prop_norm(rhs)], axis=-1)
        z_raw, r_raw = mx.split(self.gate_proj(feats), 2, axis=-1)
        z, r = (self.g_max * alpha) * mx.sigmoid(z_raw), mx.sigmoid(r_raw)
        h_orth = nn.silu(self.orth_down(feats))
        cur_rot, ang = apply_block_v0_householder_mlx(
            cur, self.u1_proj(h_orth), self.du_proj(h_orth), v0_ref=v0_ref, n_blocks=self.n_blocks,
        )
        x_next = cur_rot + z * (self.cand_norm(r * cur_rot + delta) - cur_rot)
        self._last_token_rot_angle = ang
        self._last_token_z = mx.mean(z.astype(mx.float32), axis=-1)
        cur_f, rot_f, nxt_f = cur.astype(mx.float32), cur_rot.astype(mx.float32), x_next.astype(mx.float32)
        denom = mx.sqrt(mx.sum(cur_f * cur_f, axis=-1)) + 1e-6
        self._last_token_cov_H_t = mx.sqrt(mx.sum((nxt_f - rot_f) ** 2, axis=-1)) / denom
        self._last_token_rot_disp = mx.sqrt(mx.sum((rot_f - cur_f) ** 2, axis=-1)) / denom
        return x_next


class PythagoreanBlockV0GateMLX(nn.Module):
    """Loom-Core v1.4 angle-parameterized norm-preserving SO(2) gate coupled to Block-V0 Householder H_2."""

    def __init__(self, d_model: int, *, g_max: float = 0.92, n_blocks: int = 2, d_orth: int | None = None) -> None:
        super().__init__()
        self.d_model, self.g_max, self.n_blocks = int(d_model), float(g_max), max(1, int(n_blocks))
        self.d_orth = max(64, d_model // 2) if d_orth is None else int(d_orth)
        self.cur_norm, self.u_norm = RMSNormMLX(d_model), RMSNormMLX(d_model)
        self.w_chan = mx.full((d_model,), -1.1, dtype=mx.float32)
        self.gate_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.orth_down = nn.Linear(2 * d_model, self.d_orth, bias=False)
        self.u1_proj = nn.Linear(self.d_orth, d_model, bias=False)
        self.du_proj = nn.Linear(self.d_orth, d_model, bias=False)
        self._last_token_rot_angle: Any = None
        self._last_token_z: Any = None
        self._last_token_cov_H_t: Any = None
        self._last_token_rot_disp: Any = None

    @property
    def last_token_rot_angle(self) -> Any:
        return self._last_token_rot_angle

    @property
    def last_token_z(self) -> Any:
        return self._last_token_z

    @property
    def last_token_cov_H_t(self) -> Any:
        return self._last_token_cov_H_t

    @property
    def last_token_rot_disp(self) -> Any:
        return self._last_token_rot_disp

    def __call__(self, x: mx.array, delta: mx.array, v0_ref: mx.array | None = None) -> mx.array:
        x_n, u = self.cur_norm(x), self.u_norm(delta)
        feat = mx.concatenate([x_n, u], axis=-1)
        h_orth = nn.silu(self.orth_down(feat))
        x_rot, ang = apply_block_v0_householder_mlx(
            x, self.u1_proj(h_orth), self.du_proj(h_orth), v0_ref=v0_ref, n_blocks=self.n_blocks,
        )
        g = self.w_chan.astype(mx.float32) + self.gate_proj(feat).astype(mx.float32)
        theta = (0.5 * math.pi * self.g_max) * mx.sigmoid(g)
        c, s = mx.cos(theta), mx.sin(theta)
        xf, x_orig = x_rot.astype(mx.float32), x.astype(mx.float32)
        target = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
        uf = u.astype(mx.float32) * (target / math.sqrt(self.d_model))
        mixed = c * xf + s * uf
        actual = mx.sqrt(mx.sum(mixed * mixed, axis=-1, keepdims=True))
        out_f = mx.where(actual > 1e-6, mixed * (target / mx.maximum(actual, 1e-6)), xf)
        denom = mx.maximum(target.squeeze(-1), 1e-6)
        x_norm = mx.maximum(mx.sqrt(mx.sum(x_orig * x_orig, axis=-1)), 1e-6)
        self._last_token_rot_angle = ang
        self._last_token_z = mx.mean(s, axis=-1)
        self._last_token_cov_H_t = mx.sqrt(mx.sum((out_f - xf) ** 2, axis=-1)) / denom
        self._last_token_rot_disp = mx.sqrt(mx.sum((xf - x_orig) ** 2, axis=-1)) / x_norm
        return out_f.astype(x.dtype)


class CausalSphericalNoPETapMLX(nn.Module):
    """Order-preserving continuous spherical window induction on NoPE heads with streaming history."""

    def __init__(self, n_heads: int, n_kv_heads: int, head_dim: int, window: int = 3, max_gain: float = 0.5) -> None:
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = int(n_heads), int(n_kv_heads), int(head_dim)
        self.window, self.max_gain = max(2, int(window)), float(max_gain)
        self.n_lags = self.window - 1
        self.n_nope_q = self.n_heads - (self.n_heads // 2)
        self.n_nope_k = self.n_kv_heads - (self.n_kv_heads // 2)
        self.nope_tap_k = mx.zeros((self.n_nope_k, self.n_lags), dtype=mx.float32)
        self.nope_tap_q = mx.zeros((self.n_nope_q, self.n_lags), dtype=mx.float32)

    def _mix_nope(self, x: mx.array, alpha_param: mx.array, hist: mx.array | None = None) -> tuple[mx.array, mx.array]:
        b, h, t, d = x.shape
        full = x if hist is None else mx.concatenate([hist, x], axis=2)
        h_len = 0 if hist is None else int(hist.shape[2])
        scales = (self.max_gain * mx.tanh(alpha_param)).astype(x.dtype)
        out, step = x, max(1, d // 4)
        for m in range(1, self.window):
            need_left, start, end = max(0, m - h_len), max(0, h_len - m), h_len + t - m
            if end <= start:
                continue
            seg = full[:, :, start:end, :]
            shifted = mx.concatenate([mx.zeros((b, h, need_left, d), dtype=x.dtype), seg], axis=2) if need_left > 0 else seg
            out = out + scales[None, :, m - 1, None, None] * mx.roll(shifted, shift=(m * step) % d, axis=-1)
        return out, full[:, :, -self.n_lags :, :]

    def apply_q(self, q: mx.array, hist: mx.array | None = None) -> tuple[mx.array, mx.array | None]:
        half = self.n_heads // 2
        if half >= self.n_heads:
            return q, None
        mixed, new_h = self._mix_nope(q[:, half:], self.nope_tap_q, hist=hist)
        return mx.concatenate([q[:, :half], mixed], axis=1), new_h

    def apply_k(self, k: mx.array, hist: mx.array | None = None) -> tuple[mx.array, mx.array | None]:
        half = self.n_kv_heads // 2
        if half >= self.n_kv_heads:
            return k, None
        mixed, new_h = self._mix_nope(k[:, half:], self.nope_tap_k, hist=hist)
        return mx.concatenate([k[:, :half], mixed], axis=1), new_h
