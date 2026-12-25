# Depends on: __future__, dataclasses, functools, math, typing, mlx.core, mlx.nn, loom.qwen4_gdn, loom.sparse_moe.
# Provides: 100% self-contained pure-MLX Qwen4-Exp 4-Bus LoomCore backbone (zero omlx/mlx_vlm/mlx_lm imports) loading loomcore.safetensors strict=True with QSA indexer and SparseCartridgeMoeBlock.
"""Self-contained pure-MLX Qwen4 4-Bus Structural OS backbone for standalone LoomCore."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from typing import Any, Mapping, Optional

import mlx.core as mx
import mlx.nn as nn

from loom.qwen4_gdn import Qwen4ArraysCache, Qwen4GatedDeltaNet
from loom.sparse_moe import SparseCartridgeMoeBlock


@dataclass
class Qwen4Config:
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    linear_num_value_heads: int = 32
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    num_experts: int = 256
    num_experts_per_tok: int = 8
    shared_expert_intermediate_size: int = 512
    moe_intermediate_size: int = 512
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    hc_count: int = 4
    hc_lowrank: int = 320
    full_attention_interval: int = 4
    layer_types: Optional[list[str]] = None
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    output_gate_type: str = "sigmoid"
    hidden_act: str = "silu"
    norm_topk_prob: bool = True
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    rope_parameters: dict[str, Any] = field(
        default_factory=lambda: {"rope_theta": 10_000_000, "partial_rotary_factor": 0.25}
    )

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Qwen4Config":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        kw = {k: v for k, v in d.items() if k in valid}
        cfg = cls(**kw)
        if cfg.head_dim is None:
            cfg.head_dim = cfg.hidden_size // cfg.num_attention_heads
        if cfg.layer_types is None:
            cfg.layer_types = [
                "linear_attention" if (i + 1) % cfg.full_attention_interval else "qwen_sparse_attention"
                for i in range(cfg.num_hidden_layers)
            ]
        else:
            cfg.layer_types = [
                "qwen_sparse_attention" if kind == "full_attention" else kind for kind in cfg.layer_types
            ]
        return cfg


@lru_cache(maxsize=None)
def _rms_norm_fn(group_size: int | None, eps: float):
    @mx.compile
    def _norm(x: mx.array, weight: mx.array) -> mx.array:
        dtype = x.dtype
        y = x.astype(mx.float32)
        if group_size is not None:
            y = y.reshape(*y.shape[:-1], -1, group_size)
            weight = weight.reshape(-1, group_size)
        y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + eps)
        y = y * (1.0 + weight.astype(mx.float32))
        return y.reshape(x.shape).astype(dtype)

    return _norm


class Qwen4RMSNorm(nn.Module):
    """Zero-centered Qwen4 RMSNorm (`(1 + weight) * rms_norm(x)`), optionally grouped per HC bus."""

    def __init__(self, dim: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.group_size = group_size
        self.weight = mx.zeros(dim)

    def __call__(self, x: mx.array) -> mx.array:
        return _rms_norm_fn(self.group_size, self.eps)(x, self.weight)


class PartialRoPE(nn.Module):
    """Exact FP32 half-split partial RoPE matching Qwen4 text-only MRoPE."""

    def __init__(self, dims: int, base: float = 10_000_000.0):
        super().__init__()
        self.dims = int(dims)
        self.base = float(base)
        self._inv_freq = 1.0 / (self.base ** (mx.arange(0, self.dims, 2, dtype=mx.float32) / self.dims))

    def __call__(self, x: mx.array, offset: int = 0) -> mx.array:
        L = x.shape[2]
        pos = mx.arange(offset, offset + L, dtype=mx.float32)
        freqs = pos[:, None] * self._inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        cos = mx.cos(emb)[None, None, :, :]
        sin = mx.sin(emb)[None, None, :, :]
        x_rot = x[..., : self.dims].astype(mx.float32)
        half = self.dims // 2
        rot = mx.concatenate([-x_rot[..., half:], x_rot[..., :half]], axis=-1)
        out = (x_rot * cos + rot * sin).astype(x.dtype)
        return out if self.dims >= x.shape[-1] else mx.concatenate([out, x[..., self.dims :]], axis=-1)


class Qwen4QSAKVCache:
    """Minimal single-stream QSA KV + indexer cache with O(1) preallocation and trim()."""

    step = 256

    def __init__(self):
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0
        self.index_keys: mx.array | None = None
        self.index_block_keys: mx.array | None = None

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        prev = self.offset
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            B, H, _, Dk = keys.shape
            Dv = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            k_buf = mx.zeros((B, H, n_steps * self.step, Dk), dtype=keys.dtype)
            v_buf = mx.zeros((B, H, n_steps * self.step, Dv), dtype=values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, k_buf], axis=2)
                self.values = mx.concatenate([self.values, v_buf], axis=2)
            else:
                self.keys, self.values = k_buf, v_buf
        self.offset += keys.shape[2]
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def update_indexer(self, raw_keys: mx.array) -> mx.array:
        self.index_keys = raw_keys if self.index_keys is None else mx.concatenate([self.index_keys, raw_keys], axis=1)
        return self.index_keys

    def trim(self, n: int) -> int:
        n = min(self.offset, int(n))
        self.offset -= n
        if self.index_keys is not None:
            self.index_keys = self.index_keys[:, : self.offset]
        self.index_block_keys = None
        return n

    def is_trimmable(self) -> bool:
        return True


class Qwen4QSAIndexer(nn.Module):
    """Qwen Sparse Attention compressed-block selector (matches Qwen4ExpQSAIndexer weights strictly)."""

    def __init__(self, cfg: Qwen4Config, rotary_emb: PartialRoPE):
        super().__init__()
        self.n_heads = int(cfg.indexer_n_heads)
        self.kv_heads = int(cfg.indexer_kv_heads)
        self.head_dim = int(cfg.indexer_head_dim)
        self.token_budget = int(cfg.indexer_budget)
        self.compress_ratio = int(cfg.indexer_compress_ratio)
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_emb = rotary_emb
        self.index_qk_proj = nn.Linear(cfg.hidden_size, (self.n_heads + self.kv_heads) * self.head_dim, bias=False)
        self.q_layernorm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def build_sparse_mask(
        self,
        hidden_states: mx.array,
        cache: Optional[Qwen4QSAKVCache],
        offset: int,
    ) -> Optional[mx.array]:
        B, L, _ = hidden_states.shape
        qk = self.index_qk_proj(hidden_states).reshape(B, L, self.n_heads + self.kv_heads, self.head_dim)
        query = self.q_layernorm(qk[:, :, : self.n_heads]).transpose(0, 2, 1, 3)
        raw_keys = qk[:, :, self.n_heads :].squeeze(2)
        all_keys = cache.update_indexer(raw_keys) if cache is not None else raw_keys

        key_len = int(all_keys.shape[1])
        max_blocks = key_len // self.compress_ratio
        if max_blocks <= self.block_topk:
            return None

        query = self.rotary_emb(query, offset=offset)
        pooled = all_keys[:, : max_blocks * self.compress_ratio].reshape(B, max_blocks, self.compress_ratio, self.head_dim)
        pooled = mx.expand_dims(self.k_layernorm(mx.mean(pooled.astype(mx.float32), axis=2).astype(all_keys.dtype)), axis=1)
        b_pos = mx.arange(max_blocks, dtype=mx.float32) * self.compress_ratio
        freqs = b_pos[:, None] * self.rotary_emb._inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        cos, sin = mx.cos(emb)[None, None, :, :], mx.sin(emb)[None, None, :, :]
        p_rot = pooled[..., : self.rotary_emb.dims].astype(mx.float32)
        half = self.rotary_emb.dims // 2
        rot = mx.concatenate([-p_rot[..., half:], p_rot[..., :half]], axis=-1)
        pooled = mx.concatenate([(p_rot * cos + rot * sin).astype(pooled.dtype), pooled[..., self.rotary_emb.dims :]], axis=-1)

        scores = query.astype(mx.float32) @ pooled.astype(mx.float32).transpose(0, 1, 3, 2)
        scores = mx.sum(mx.maximum(scores, 0.0), axis=1) / math.sqrt(self.head_dim)

        q_ends = offset + mx.arange(L, dtype=mx.int32) + 1
        complete_counts = q_ends // self.compress_ratio
        block_ids = mx.arange(max_blocks, dtype=mx.int32)
        scores = mx.where(block_ids[None, None] < complete_counts[None, :, None], scores, -mx.inf)
        sel = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[..., -self.block_topk :].astype(mx.int32)
        sel = mx.where(sel < complete_counts[None, :, None], sel, -1)

        tok_idx = (sel[..., None] * self.compress_ratio + mx.arange(self.compress_ratio, dtype=mx.int32)).reshape(B, L, -1)
        valid = (tok_idx >= 0) & (tok_idx < key_len)
        safe = mx.where(valid, tok_idx, key_len)
        selected = mx.put_along_axis(mx.zeros((B, L, key_len + 1), dtype=mx.bool_), safe, valid, axis=-1)[..., :key_len]

        t_idx = mx.arange(key_len, dtype=mx.int32)[None, None, :]
        tail = (t_idx >= (complete_counts * self.compress_ratio)[None, :, None]) & (t_idx < q_ends[None, :, None])
        causal = t_idx < q_ends[None, :, None]
        use_sparse = (complete_counts > self.block_topk)[None, :, None]
        return mx.where(use_sparse, selected | tail, causal)[:, None]


class Qwen4Attention(nn.Module):
    def __init__(self, cfg: Qwen4Config):
        super().__init__()
        self.num_attention_heads = int(cfg.num_attention_heads)
        self.num_key_value_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_attention_heads * self.head_dim * 2, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_key_value_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_key_value_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.num_attention_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

        rp = cfg.rope_parameters or {}
        rot_dims = int(self.head_dim * float(rp.get("partial_rotary_factor", 0.25)))
        self.rotary_emb = PartialRoPE(rot_dims, base=float(rp.get("rope_theta", 10_000_000.0)))
        self.indexer = Qwen4QSAIndexer(cfg, self.rotary_emb)

    def __call__(self, x: mx.array, mask: Any = None, cache: Optional[Qwen4QSAKVCache] = None, offset: int | None = None) -> mx.array:
        B, L, _ = x.shape
        pos_off = (cache.offset if cache is not None else 0) if offset is None else int(offset)
        qsa_mask = self.indexer.build_sparse_mask(x, cache, offset=pos_off)
        eff_mask = qsa_mask if qsa_mask is not None else mask

        q_and_g = self.q_proj(x).reshape(B, L, self.num_attention_heads, -1)
        queries, gate = mx.split(q_and_g, 2, axis=-1)
        gate = gate.reshape(B, L, -1)
        queries = self.rotary_emb(self.q_norm(queries).transpose(0, 2, 1, 3), offset=pos_off)
        keys = self.rotary_emb(
            self.k_norm(self.k_proj(x).reshape(B, L, self.num_key_value_heads, -1)).transpose(0, 2, 1, 3),
            offset=pos_off,
        )
        values = self.v_proj(x).reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=self.scale, mask=eff_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out * mx.sigmoid(gate))


class Qwen4GatedResidual(nn.Module):
    """Qwen4 4-bus additive Hyper-Connection mixer + stream injector."""

    def __init__(self, cfg: Qwen4Config, *, use_combine: bool = True):
        super().__init__()
        self.hc_count = int(cfg.hc_count)
        self.hidden_size = int(cfg.hidden_size)
        hc_w = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4RMSNorm(hc_w, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_w, int(cfg.hc_lowrank), bias=False)
        self.input_mix_weight_up = nn.Linear(int(cfg.hc_lowrank), hc_w, bias=False)
        if use_combine:
            self.block_inject_weight = nn.Linear(hc_w, self.hc_count, bias=False)

    def __call__(self, hyper_input: mx.array):
        normed = self.hc_norm(hyper_input)
        mix = nn.silu(self.input_mix_weight_down(normed) / self.hc_count)
        up = mx.sigmoid(self.input_mix_weight_up(mix)).reshape(*hyper_input.shape[:-1], self.hc_count, self.hidden_size)
        streams = normed.reshape(*hyper_input.shape[:-1], self.hc_count, self.hidden_size)
        mixed = mx.mean(up * streams, axis=-2)
        if "block_inject_weight" not in self:
            return mixed
        inj = 2.0 * mx.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        return mixed, hyper_input, inj


class Qwen4SharedMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen4Config, layer_idx: int, *, expert_quant: Mapping[str, Any]):
        super().__init__()
        self.layer_type = cfg.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        if self.is_linear:
            self.linear_attn = Qwen4GatedDeltaNet(cfg)
        else:
            self.self_attn = Qwen4Attention(cfg)
        self.mlp = SparseCartridgeMoeBlock(
            gate=nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False),
            shared_expert=Qwen4SharedMLP(cfg.hidden_size, cfg.shared_expert_intermediate_size),
            shared_expert_gate=nn.Linear(cfg.hidden_size, 1, bias=False),
            num_experts=cfg.num_experts,
            top_k=cfg.num_experts_per_tok,
            norm_topk_prob=cfg.norm_topk_prob,
            bits=int(expert_quant["bits"]),
            group_size=int(expert_quant["group_size"]),
            mode=str(expert_quant.get("mode", "affine")),
        )
        self.attn_hyper_connection = Qwen4GatedResidual(cfg, use_combine=True)
        self.mlp_hyper_connection = Qwen4GatedResidual(cfg, use_combine=True)

    def __call__(self, hidden_states: mx.array, mask: Any = None, cache: Any = None, offset: int | None = None) -> mx.array:
        mixed, h_in, inj = self.attn_hyper_connection(hidden_states)
        branch = self.linear_attn(mixed, mask=None, cache=cache) if self.is_linear else self.self_attn(mixed, mask=mask, cache=cache, offset=offset)
        hidden_states = h_in + (branch[..., None, :] * inj[..., None]).reshape(*h_in.shape)

        mixed, h_in, inj = self.mlp_hyper_connection(hidden_states)
        branch = self.mlp(mixed)
        return h_in + (branch[..., None, :] * inj[..., None]).reshape(*h_in.shape)


class Qwen4Model(nn.Module):
    def __init__(self, cfg: Qwen4Config, *, expert_quant: Mapping[str, Any]):
        super().__init__()
        self.args = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [Qwen4DecoderLayer(cfg, i, expert_quant=expert_quant) for i in range(cfg.num_hidden_layers)]
        self.hyper_connection_mixer = Qwen4GatedResidual(cfg, use_combine=False)

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> mx.array:
        h = mx.tile(self.embed_tokens(inputs), (1, 1, self.args.hc_count))
        fa_mask = "causal" if h.shape[1] > 1 else None
        for idx, layer in enumerate(self.layers):
            l_cache = None if cache is None else cache[idx]
            h = layer(h, mask=(None if layer.is_linear else fa_mask), cache=l_cache)
        return self.hyper_connection_mixer(h)


class Qwen4LanguageModel(nn.Module):
    """Drop-in standalone LoomCore model loading loomcore.safetensors strict=True (zero omlx/mlx_vlm)."""

    def __init__(self, cfg: Qwen4Config, *, expert_quant: Mapping[str, Any]):
        super().__init__()
        self.args = cfg
        self.model = Qwen4Model(cfg, expert_quant=expert_quant)
        if not cfg.tie_word_embeddings:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self) -> list[Any]:
        return [Qwen4ArraysCache(2) if l.is_linear else Qwen4QSAKVCache() for l in self.model.layers]

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> mx.array:
        mixed = self.model(inputs, cache=cache)
        proj = self.model.embed_tokens.as_linear if self.args.tie_word_embeddings else self.lm_head
        return proj(mixed)
