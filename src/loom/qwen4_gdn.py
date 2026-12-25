# Depends on: __future__, typing, mlx.core, mlx.nn.
# Provides: Self-contained pure-MLX Qwen4GatedDeltaNet, Qwen4RMSNormGated, Qwen4ArraysCache, and fused Metal gated-delta recurrence (zero omlx/mlx_vlm dependencies).
"""Self-contained pure-MLX GatedDeltaNet module for standalone LoomCore."""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn


class Qwen4ArraysCache:
    """Minimal 2-slot [conv_state, recurrent_state] cache for GatedDeltaNet layers."""

    def __init__(self, size: int = 2):
        self.cache: list[mx.array | None] = [None] * size

    def __getitem__(self, idx: int) -> mx.array | None:
        return self.cache[idx]

    def __setitem__(self, idx: int, val: mx.array | None) -> None:
        self.cache[idx] = val

    @property
    def state(self) -> list[mx.array | None]:
        return self.cache

    @state.setter
    def state(self, v: list[mx.array | None]) -> None:
        self.cache = list(v)

    def is_trimmable(self) -> bool:
        return False


def _make_gated_delta_kernel() -> Any:
    if not mx.metal.is_available():
        return None
    source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * g_[hv_idx];
            kv_mem += state[i] * k_[s_idx];
          }
          kv_mem = simd_sum(kv_mem);
          auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_[s_idx] * delta;
            out += state[i] * q_[s_idx];
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
    """
    return mx.fast.metal_kernel(
        name="loom_qwen4_gated_delta_step",
        input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out"],
        source=source,
    )


_GDN_KERNEL = None
_GDN_KERNEL_INIT = False


def _get_gdn_kernel() -> Any:
    global _GDN_KERNEL, _GDN_KERNEL_INIT
    if not _GDN_KERNEL_INIT:
        _GDN_KERNEL = _make_gated_delta_kernel()
        _GDN_KERNEL_INIT = True
    return _GDN_KERNEL


@mx.compile
def _compute_g_beta(A_log: mx.array, a: mx.array, b: mx.array, dt_bias: mx.array) -> tuple[mx.array, mx.array]:
    g = mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a.astype(mx.float32) + dt_bias.astype(mx.float32)))
    beta = mx.sigmoid(b.astype(mx.float32))
    return g, beta


@mx.compile
def _normalize_qk(q: mx.array, k: mx.array) -> tuple[mx.array, mx.array]:
    scale = q.shape[-1] ** -0.5
    q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6)
    k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
    return q * scale, k


def _gated_delta_ops(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
) -> tuple[mx.array, mx.array]:
    """Reference pure-MLX gated delta recurrence (fallback when Metal is unavailable or Dk % 32 != 0)."""
    B, T, Hk, _ = q.shape
    Hv = v.shape[-2]
    if (rep := Hv // Hk) > 1:
        q = mx.repeat(q, rep, axis=-2)
        k = mx.repeat(k, rep, axis=-2)
    ys = []
    for t in range(T):
        state = state * g[:, t, :, None, None]
        kv_mem = (state * k[:, t, :, None, :]).sum(axis=-1)
        delta = (v[:, t] - kv_mem) * beta[:, t, :, None]
        state = state + k[:, t, :, None, :] * delta[..., None]
        y = (state * q[:, t, :, None, :]).sum(axis=-1)
        ys.append(y.astype(q.dtype))
    return mx.stack(ys, axis=1), state


def gated_delta_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    A_log: mx.array,
    dt_bias: mx.array,
    state: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    g, beta = _compute_g_beta(A_log, a, b, dt_bias)
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    kernel = _get_gdn_kernel()
    if kernel is None or mx.default_device() != mx.gpu or Dk % 32 != 0:
        return _gated_delta_ops(q, k, v, g, beta, state)

    y, new_state = kernel(
        inputs=[q, k, v, g, beta, state, T],
        template=[
            ("InT", q.dtype),
            ("StT", state.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ],
        grid=(32, Dv, B * Hv),
        threadgroup=(32, 4, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=[q.dtype, state.dtype],
    )
    return y, new_state


class Qwen4RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, activation: str = "sigmoid"):
        super().__init__()
        self.eps = float(eps)
        self.activation = str(activation)
        self.weight = mx.ones(dim)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        dtype = x.dtype
        y = mx.fast.rms_norm(x, self.weight, self.eps).astype(mx.float32)
        g = gate.astype(mx.float32)
        g = mx.sigmoid(g) if self.activation == "sigmoid" else nn.silu(g)
        return (y * g).astype(dtype)


class Qwen4GatedDeltaNet(nn.Module):
    """Exact Qwen4-Exp GatedDeltaNet linear-attention block (zero omlx/mlx_vlm imports)."""

    def __init__(self, cfg: Any):
        super().__init__()
        self.hidden_size = int(cfg.hidden_size)
        self.num_v_heads = int(cfg.linear_num_value_heads)
        self.num_k_heads = int(cfg.linear_num_key_heads)
        self.head_k_dim = int(cfg.linear_key_head_dim)
        self.head_v_dim = int(cfg.linear_value_head_dim)
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = int(cfg.linear_conv_kernel_dim)
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.dt_bias = mx.ones(self.num_v_heads)
        self.A_log = mx.zeros(self.num_v_heads)
        self.norm = Qwen4RMSNormGated(
            self.head_v_dim,
            eps=cfg.rms_norm_eps,
            activation=cfg.output_gate_type or cfg.hidden_act,
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def __call__(self, inputs: mx.array, mask: Optional[mx.array] = None, cache: Optional[Any] = None) -> mx.array:
        del mask
        B, S, _ = inputs.shape
        mixed_qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, -1, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)

        if cache is not None and cache[0] is not None and cache[0].shape[0] == B:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)

        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            cache[0] = conv_input[:, -(self.conv_kernel_size - 1) :, :]
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1),
                (self.num_k_heads, self.num_k_heads, self.num_v_heads),
                (self.head_k_dim, self.head_k_dim, self.head_v_dim),
            )
        ]
        q, k = _normalize_qk(q, k)

        rec_state = None
        if cache is not None and cache[1] is not None and cache[1].shape[0] == B:
            rec_state = cache[1]
        out, new_state = gated_delta_recurrence(q, k, v, a, b, self.A_log, self.dt_bias, state=rec_state)
        if cache is not None:
            cache[1] = new_state

        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))
