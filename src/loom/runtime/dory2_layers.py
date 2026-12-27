# Depends on: __future__, dataclasses, math, os, typing, mlx.core, mlx.nn, mlx_lm.layers.{attention,recurrent}.
# Provides: Self-contained pure-MLX NVIDIA Nemotron-Labs Dory 2.0 recurrent transformer layer blocks (`Dory2Args`, `GatedDeltaProduct`, `Attention`, `MLP`, `LoopConditioning`, `DecoderLayer`, `LoopConditioner`, `LoopSeam`, `StateUpdate`).
"""Pure-MLX layer primitives for NVIDIA Nemotron-Labs Dory 2.0 (adapted from NetProjects MIT MLX impl)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn

try:
    from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention
    from mlx_lm.layers.recurrent import create_ssm_mask, gated_delta_kernel, gated_delta_ops, normalize_qk
except ImportError:  # pragma: no cover - legacy mlx-lm <0.30 fallback
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask, scaled_dot_product_attention  # type: ignore[no-redef]
    from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_ops, normalize_qk  # type: ignore[no-redef]

from mlx_lm.models.base import BaseModelArgs

__all__ = [
    "Attention",
    "DecoderLayer",
    "Dory2Args",
    "GatedDeltaProduct",
    "LoopConditioner",
    "LoopConditioning",
    "LoopSeam",
    "MLP",
    "StateUpdate",
    "create_attention_mask",
    "create_ssm_mask",
]


@dataclass
class Dory2Args(BaseModelArgs):
    model_type: str = "dory2"
    vocab_size: int = 131072
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_hidden_layers: int = 52
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    n_recurrent_loops: int = 4
    recurrent_kv_cache_mode: str = "per_loop"
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    layer_types: list[str] | None = None
    block_types: list[str] | None = None
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 262144
    hidden_act: str = "relu2"

    def __post_init__(self) -> None:
        if os.environ.get("DORY2_LOOPS"):
            self.n_recurrent_loops = int(os.environ["DORY2_LOOPS"])
        if os.environ.get("DORY2_KV_CACHE"):
            self.recurrent_kv_cache_mode = os.environ["DORY2_KV_CACHE"]
        if self.layer_types is None:
            self.layer_types = self.block_types
        if self.layer_types is None:
            raise ValueError("Dory 2.0 config requires layer_types or block_types")
        if self.hidden_act != "relu2":
            raise ValueError(f"Unsupported Dory 2.0 hidden_act: {self.hidden_act}")
        tot = self.n_input_layers + self.n_recurrent_layers + self.n_output_layers
        if tot != self.num_hidden_layers or tot != len(self.layer_types):
            raise ValueError("Dory 2.0 layer counts do not match layer_types length")
        if not 1 <= self.n_recurrent_loops <= self.loop_conditioning_max_loops:
            raise ValueError(f"n_recurrent_loops must be 1..{self.loop_conditioning_max_loops}")
        if self.recurrent_kv_cache_mode not in ("per_loop", "last_loop"):
            raise ValueError("recurrent_kv_cache_mode must be 'per_loop' or 'last_loop'")


def _relu2(x: mx.array) -> mx.array:
    return mx.square(nn.relu(x))


class GatedDeltaProduct(nn.Module):
    """Multi-Householder Gated DeltaProduct linear-attention mixer."""

    def __init__(self, args: Dory2Args) -> None:
        super().__init__()
        self.m = m = args.linear_num_householder
        self.hv, self.hk = args.linear_num_value_heads, args.linear_num_key_heads
        self.dv, self.dk = args.linear_value_head_dim, args.linear_key_head_dim
        self.vd, self.kd = self.hv * self.dv, self.hk * self.dk
        self.eps, self.kernel_size = args.rms_norm_eps, args.linear_conv_kernel_dim
        self.conv_dim = m * self.vd + (m + 1) * self.kd
        h = args.hidden_size
        self.q_proj = nn.Linear(h, self.kd, bias=False)
        self.k_proj = nn.Linear(h, m * self.kd, bias=False)
        self.v_proj = nn.Linear(h, m * self.vd, bias=False)
        self.z_proj = nn.Linear(h, self.vd, bias=False)
        self.a_proj = nn.Linear(h, self.hv, bias=False)
        self.b_proj = nn.Linear(h, m * self.hv, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=self.kernel_size, groups=self.conv_dim, bias=False)
        self.A_log = mx.zeros((self.hv,))
        self.dt_bias = mx.ones((self.hv,))
        self.norm = nn.RMSNorm(self.vd, eps=self.eps)
        self.out_proj = nn.Linear(self.vd, h, bias=False)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        b, s, _ = x.shape
        m, hv, hk, dv, dk = self.m, self.hv, self.hk, self.dv, self.dk
        mixed = mx.concatenate([self.v_proj(x), self.k_proj(x), self.q_proj(x)], -1)
        if mask is not None:
            mixed = mx.where(mask[..., None], mixed, 0)
        conv_state = cache[0] if (cache is not None and cache[0] is not None) else mx.zeros((b, self.kernel_size - 1, self.conv_dim), x.dtype)
        conv_in = mx.concatenate([conv_state, mixed], axis=1)
        if cache is not None:
            keep = self.kernel_size - 1
            if getattr(cache, "lengths", None) is not None:
                ends = mx.clip(cache.lengths, 0, s)
                pos = (ends[:, None] + mx.arange(keep))[..., None]
                cache[0] = mx.take_along_axis(conv_in, pos, axis=1)
            else:
                cache[0] = mx.contiguous(conv_in[:, -keep:, :])
        conv = nn.silu(self.conv1d(conv_in))
        v, k, q = mx.split(conv, [m * self.vd, m * (self.vd + self.kd)], axis=-1)
        v = v.reshape(b, s * m, hv, dv)
        k = k.reshape(b, s * m, hk, dk)
        q = q.reshape(b, s, 1, hk, dk)
        q, k = normalize_qk(q, k, inv_scale=dk**-0.5, eps=1e-6)
        if m > 1:
            q = mx.concatenate([mx.zeros((b, s, m - 1, hk, dk), q.dtype), q], axis=2)
        q = q.reshape(b, s * m, hk, dk)

        a = self.a_proj(x).astype(mx.float32)
        g = mx.exp(-mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(a + self.dt_bias))
        if m > 1:
            g = mx.concatenate([g[:, :, None], mx.ones((b, s, m - 1, hv), mx.float32)], axis=2)
        g = g.reshape(b, s * m, hv)
        beta = mx.sigmoid(self.b_proj(x)).reshape(b, s * m, hv)
        vmask = None if mask is None else mx.repeat(mask, m, axis=1)

        state = cache[1] if cache is not None else None
        if state is None:
            state = mx.zeros((b, hv, dv, dk), dtype=mx.float32)
        if self.training or mx.default_device() != mx.gpu or not mx.metal.is_available():
            out, state = gated_delta_ops(q, k, v, g, beta, state, vmask)
        else:
            out, state = gated_delta_kernel(q, k, v, g, beta, state, vmask)
        if cache is not None:
            cache[1] = state
            cache.advance(s)

        out = out.reshape(b, s, m, hv, dv)[:, :, -1].reshape(b, s, self.vd)
        y = out.astype(mx.float32) * nn.silu(self.z_proj(x).astype(mx.float32))
        y = mx.fast.rms_norm(y.reshape(b, s, hk, self.vd // hk), None, self.eps)
        return self.out_proj((y.reshape(b, s, self.vd) * self.norm.weight).astype(x.dtype))


class Attention(nn.Module):
    """Grouped-query NoPE attention."""

    def __init__(self, args: Dory2Args) -> None:
        super().__init__()
        self.nh, self.nkv, self.hd = args.num_attention_heads, args.num_key_value_heads, args.head_dim
        self.scale = self.hd**-0.5
        h = args.hidden_size
        self.q_proj = nn.Linear(h, self.nh * self.hd, bias=False)
        self.k_proj = nn.Linear(h, self.nkv * self.hd, bias=False)
        self.v_proj = nn.Linear(h, self.nkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.nh * self.hd, h, bias=False)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        b, s, _ = x.shape
        q = self.q_proj(x).reshape(b, s, self.nh, self.hd).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, s, self.nkv, self.hd).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, s, self.nkv, self.hd).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        o = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(b, s, -1))


class MLP(nn.Module):
    def __init__(self, args: Dory2Args) -> None:
        super().__init__()
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(_relu2(self.up_proj(x)))


class LoopConditioning(nn.Module):
    """Per-sublayer FiLM heads, branch gate, and low-rank loop adapter."""

    def __init__(self, args: Dory2Args) -> None:
        super().__init__()
        h, c, r = args.hidden_size, args.loop_conditioning_hidden_size, args.loop_adapter_rank
        self.gamma_head, self.beta_head, self.gate_head = nn.Linear(c, h), nn.Linear(c, h), nn.Linear(c, h)
        self.rank = r
        if r:
            self.up_proj = nn.Linear(r, h, bias=False)
            self.down_proj = nn.Linear(h, r, bias=False)
            self.adapter_gate = nn.Linear(c, r)

    def vectors(self, c: mx.array) -> tuple[Any, ...]:
        return (1 + self.gamma_head(c), self.beta_head(c), self.adapter_gate(c) if self.rank else None, 1 + self.gate_head(c))

    def modulate(self, normed: mx.array, vec: tuple[Any, ...]) -> mx.array:
        y = vec[0] * normed + vec[1]
        return y + self.up_proj(vec[2] * self.down_proj(y)) if self.rank else y


class DecoderLayer(nn.Module):
    def __init__(self, args: Dory2Args, idx: int) -> None:
        super().__init__()
        assert args.layer_types is not None
        self.layer_type = args.layer_types[idx]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer: nn.Module = GatedDeltaProduct(args)
        elif self.layer_type == "full_attention":
            self.mixer = Attention(args)
        elif self.layer_type == "mlp":
            self.mixer = MLP(args)
        else:
            raise ValueError(f"Unknown Dory 2.0 layer type: {self.layer_type}")
        if idx >= args.n_input_layers:
            self.loop_conditioning = LoopConditioning(args)

    def __call__(self, x: mx.array, vec: Any = None, attn_mask: Any = None, ssm_mask: Any = None, cache: Any = None) -> mx.array:
        h = self.norm(x)
        if vec is not None:
            h = self.loop_conditioning.modulate(h, vec)
        if self.layer_type == "mlp":
            h = self.mixer(h)
        elif self.layer_type == "full_attention":
            h = self.mixer(h, attn_mask, cache)
        else:
            h = self.mixer(h, ssm_mask, cache)
        return x + (h * vec[3] if vec is not None else h)


class LoopConditioner(nn.Module):
    """Sinusoidal (progress, budget) MLP conditioner."""

    def __init__(self, args: Dory2Args) -> None:
        super().__init__()
        c = args.loop_conditioning_hidden_size
        self.dim = c
        self.mlp = [nn.Linear(2 * c, c), nn.SiLU(), nn.Linear(c, c)]

    def _embed(self, value: float) -> mx.array:
        half = self.dim // 2
        freqs = mx.exp(-math.log(100.0) * mx.arange(half, dtype=mx.float32) / half)
        a = value * freqs * 100.0
        return mx.concatenate([mx.cos(a), mx.sin(a)])

    def __call__(self, progress: float, budget: float) -> mx.array:
        x = mx.concatenate([self._embed(progress), self._embed(budget)]).astype(self.mlp[0].bias.dtype)
        for layer in self.mlp:
            x = layer(x)
        return x


class LoopSeam(nn.Module):
    def __init__(self, args: Dory2Args) -> None:
        super().__init__()
        h, c = args.hidden_size, args.loop_conditioning_hidden_size
        self.entry_norm = nn.RMSNorm(h, eps=args.rms_norm_eps)
        self.entry_gamma, self.entry_beta, self.exit_gate = nn.Linear(c, h), nn.Linear(c, h), nn.Linear(c, h)
        self.mixing = args.loop_input_mixing
        if self.mixing:
            self.input_mix = nn.Linear(c, h)

    def vectors(self, c: mx.array, loop: int) -> tuple[Any, ...]:
        return (1 + self.entry_gamma(c), self.entry_beta(c), self.input_mix(c) if self.mixing else None, (1.0 if loop == 0 else 0.0) + self.exit_gate(c))

    def entry(self, loop_input: mx.array, input_h: mx.array, vec: tuple[Any, ...]) -> mx.array:
        out = vec[0] * self.entry_norm(loop_input) + vec[1]
        return out + vec[2] * input_h if vec[2] is not None else out


class StateUpdate(nn.Module):
    def __init__(self, args: Dory2Args) -> None:
        super().__init__()
        self.proj = nn.Linear(args.hidden_size, args.hidden_size, bias=True)
        self.base_alpha_raw = mx.zeros((args.hidden_size,))

    def __call__(self, state: mx.array, new_state: mx.array, loop_input: mx.array) -> mx.array:
        beta = mx.sigmoid(self.proj(loop_input)) * nn.softplus(self.base_alpha_raw)
        return state + beta * (new_state - state)
