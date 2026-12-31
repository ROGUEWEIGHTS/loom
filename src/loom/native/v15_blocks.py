# Depends on: __future__, math, typing, mlx.core, mlx.nn, loom.native.blocks.
# Provides: Pure-MLX Loom-Core v1.5 loop primitives (`ASYM_RAD_LO`, `ASYM_RAD_HI`, `ASYM_RAD_B0`, `AsymmetricAnchoredRadialGateMLX`, `CausalKeyShiftMLX`) implementing Orthogon's asymmetric prelude-anchored soft-radial SO(2) gate and Cascade-3 1-token key-lag induction tap.
"""Loom-Core v1.5 pure-MLX loop primitives: AsymmetricAnchoredRadialGateMLX and CausalKeyShiftMLX."""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from loom.native.blocks import RMSNormMLX, apply_block_v0_householder_mlx

# Asymmetric soft-clip bounds: log r_t in [-0.70, +0.25] => [0.4966, 1.2840] * ||x_pre||
# At w_r = 0, b_0 = ln(0.70 / 0.25) gives exact r_t = 1.000000 (v1.4 step-0 identity).
ASYM_RAD_LO: float = -0.70
ASYM_RAD_HI: float = 0.25
ASYM_RAD_B0: float = math.log(abs(ASYM_RAD_LO) / ASYM_RAD_HI)


class AsymmetricAnchoredRadialGateMLX(nn.Module):
    """Prelude-anchored soft-radial SO(2) + V0-protected block-Householder gate for Loom-Core v1.5."""

    def __init__(
        self,
        d_model: int,
        *,
        g_max: float = 0.92,
        n_blocks: int = 2,
        d_orth: int | None = None,
        lo: float = ASYM_RAD_LO,
        hi: float = ASYM_RAD_HI,
    ) -> None:
        super().__init__()
        if not (lo < 0.0 < hi):
            raise ValueError(f"Expected lo < 0 < hi for step-0 identity, got lo={lo}, hi={hi}")
        b0 = math.log(-float(lo) / float(hi))
        self.d_model, self.g_max, self.n_blocks = int(d_model), float(g_max), max(1, int(n_blocks))
        self.d_orth = max(64, d_model // 2) if d_orth is None else int(d_orth)
        self.lo, self.hi = float(lo), float(hi)
        self.cur_norm = RMSNormMLX(d_model)
        self.u_norm = RMSNormMLX(d_model)
        self.w_chan = mx.full((d_model,), -1.1, dtype=mx.float32)
        self.gate_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.rad_proj = nn.Linear(2 * d_model, 1, bias=True)
        self.rad_proj.weight = mx.zeros_like(self.rad_proj.weight)
        self.rad_proj.bias = mx.array([b0], dtype=mx.float32)
        self.orth_down = nn.Linear(2 * d_model, self.d_orth, bias=False)
        self.u1_proj = nn.Linear(self.d_orth, d_model, bias=False)
        self.du_proj = nn.Linear(self.d_orth, d_model, bias=False)
        self._last_token_rot_angle: Any = None
        self._last_token_z: Any = None
        self._last_token_cov_H_t: Any = None
        self._last_token_rot_disp: Any = None
        self._last_token_rad_ratio: Any = None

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

    @property
    def last_token_rad_ratio(self) -> Any:
        return self._last_token_rad_ratio

    def __call__(self, x: mx.array, delta: mx.array, v0_ref: mx.array | None = None) -> mx.array:
        x_n = self.cur_norm(x)
        u = self.u_norm(delta)
        feat = mx.concatenate([x_n, u], axis=-1)
        h_orth = nn.silu(self.orth_down(feat))
        x_rot, ang = apply_block_v0_householder_mlx(
            x, self.u1_proj(h_orth), self.du_proj(h_orth), v0_ref=v0_ref, n_blocks=self.n_blocks,
        )

        g = self.w_chan.astype(mx.float32) + self.gate_proj(feat).astype(mx.float32)
        theta = (0.5 * math.pi * self.g_max) * mx.sigmoid(g)
        c, s = mx.cos(theta), mx.sin(theta)
        xf = x_rot.astype(mx.float32)
        x_orig = x.astype(mx.float32)
        cur_norm = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
        anchor = mx.sqrt(mx.sum(v0_ref.astype(mx.float32) ** 2, axis=-1, keepdims=True)) if v0_ref is not None else cur_norm
        log_r = self.lo + (self.hi - self.lo) * mx.sigmoid(self.rad_proj(feat).astype(mx.float32))
        rad_scale = mx.exp(log_r)
        target_out = anchor * rad_scale

        uf = u.astype(mx.float32) * (cur_norm / math.sqrt(self.d_model))
        mixed = c * xf + s * uf
        actual = mx.sqrt(mx.sum(mixed * mixed, axis=-1, keepdims=True))
        fallback = xf * (target_out / mx.maximum(cur_norm, 1e-6))
        out_f = mx.where(actual > 1e-6, mixed * (target_out / mx.maximum(actual, 1e-6)), fallback)

        denom = mx.maximum(cur_norm.squeeze(-1), 1e-6)
        x_norm = mx.maximum(mx.sqrt(mx.sum(x_orig * x_orig, axis=-1)), 1e-6)
        self._last_token_rot_angle = ang
        self._last_token_z = mx.mean(s, axis=-1)
        self._last_token_cov_H_t = mx.sqrt(mx.sum((out_f - xf) ** 2, axis=-1)) / denom
        self._last_token_rot_disp = mx.sqrt(mx.sum((xf - x_orig) ** 2, axis=-1)) / x_norm
        self._last_token_rad_ratio = rad_scale.squeeze(-1)
        return out_f.astype(x.dtype)


class CausalKeyShiftMLX(nn.Module):
    """Cascade-3 1-token lag key-shift induction tap with streaming KV-cache history."""

    def __init__(self, n_kv_heads: int, max_gain: float = 1.0) -> None:
        super().__init__()
        self.n_kv_heads, self.max_gain = int(n_kv_heads), float(max_gain)
        self.k_shift_logit = mx.zeros((self.n_kv_heads,), dtype=mx.float32)

    def delta(self, k_raw: mx.array, hist: mx.array | None = None, keep_extra: int = 0) -> tuple[mx.array, mx.array]:
        b, h, t, d = k_raw.shape
        if hist is None:
            prev = mx.zeros((b, h, 1, d), dtype=k_raw.dtype)
        else:
            prev = hist[:, :, -1:, :].astype(k_raw.dtype)
        shifted = prev if t == 1 else mx.concatenate([prev, k_raw[:, :, :-1, :]], axis=2)
        beta = (self.max_gain * mx.tanh(self.k_shift_logit.astype(mx.float32))).astype(k_raw.dtype)
        full = k_raw if hist is None else mx.concatenate([hist.astype(k_raw.dtype), k_raw], axis=2)
        keep = 1 + max(0, int(keep_extra))
        return beta[None, :, None, None] * shifted, full[:, :, -keep:, :]
