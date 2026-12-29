# Depends on: __future__, json, math, pathlib, time, typing, mlx.core, mlx.nn, numpy, loom.drivers.speculative.
# Provides: Pure-MLX `MTPTransplantHead` loading Triple-Gauge `mtp_geoq4.safetensors` with shared host `lm_head` projection (`BlockH128` ratio transform) and exact zero-replay greedy self-speculative decoding `generate_mtp_speculative` (`K=1..3`).
"""Pure-MLX transplanted Qwen3.8-27B MTP head & zero-replay self-speculative decoder."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from loom.drivers.speculative import (
    _rollback_target_cache,
    _set_spec_record,
    enable_deltanet_spec_snapshots,
)


def _sylvester_hadamard_f32(bsz: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < bsz:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(bsz))).astype(np.float32)


def block_hadamard_mlx(x: mx.array, r_mat: mx.array, bsz: int) -> mx.array:
    """Apply `x @ (I kron R)` along the last dimension of `x` (`R = R^T = R^-1`)."""
    if bsz <= 1:
        return x
    shape = x.shape
    return (x.reshape(-1, bsz) @ r_mat).reshape(shape)


class AffineQuantLinear(nn.Module):
    """Minimal pure-MLX affine quantized linear layer supporting arbitrary per-layer bit widths."""

    def __init__(self, weight: mx.array, scales: mx.array, biases: mx.array, *, bits: int, group_size: int) -> None:
        super().__init__()
        self.weight, self.scales, self.biases = weight, scales, biases
        self.bits, self.group_size = int(bits), int(group_size)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x, self.weight, scales=self.scales, biases=self.biases,
            transpose=True, group_size=self.group_size, bits=self.bits, mode="affine",
        )


def _load_qlinear(
    weights: Mapping[str, mx.array], q_map: Mapping[str, Mapping[str, Any]], prefix: str, dtype: Any
) -> AffineQuantLinear:
    q = q_map[prefix]
    return AffineQuantLinear(
        weights[f"{prefix}.weight"], weights[f"{prefix}.scales"].astype(dtype),
        weights[f"{prefix}.biases"].astype(dtype), bits=int(q["bits"]), group_size=int(q["group_size"]),
    )


class MTPAttentionMLX(nn.Module):
    """Qwen3.5/3.8 gated-Q full self-attention for the transplanted MTP head."""

    def __init__(
        self,
        arch: Mapping[str, Any],
        weights: Mapping[str, mx.array],
        q_map: Mapping[str, Mapping[str, Any]],
        *,
        dtype: Any,
    ) -> None:
        super().__init__()
        from mlx_lm.layers.rope import initialize_rope

        self.num_attention_heads = int(arch["num_attention_heads"])
        self.num_key_value_heads = int(arch["num_key_value_heads"])
        self.head_dim = int(arch["head_dim"])
        self.scale = self.head_dim ** -0.5
        eps = float(arch.get("rms_norm_eps", 1e-6))

        self.q_proj = _load_qlinear(weights, q_map, "layer.self_attn.q_proj", dtype)
        self.k_proj = _load_qlinear(weights, q_map, "layer.self_attn.k_proj", dtype)
        self.v_proj = _load_qlinear(weights, q_map, "layer.self_attn.v_proj", dtype)
        self.o_proj = _load_qlinear(weights, q_map, "layer.self_attn.o_proj", dtype)

        self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.q_norm.weight = weights["layer.self_attn.q_norm.weight"].astype(dtype)
        self.k_norm.weight = weights["layer.self_attn.k_norm.weight"].astype(dtype)

        rp = dict(arch.get("rope_parameters") or {})
        if "type" not in rp and "rope_type" in rp:
            rp["type"] = rp.pop("rope_type")
        partial = float(rp.get("partial_rotary_factor", 0.25))
        theta = float(rp.get("rope_theta", 10_000_000.0))
        max_pos = int(arch.get("max_position_embeddings", 262144))
        self.rope = initialize_rope(
            int(self.head_dim * partial),
            base=theta,
            traditional=False,
            scaling_config=rp or None,
            max_position_embeddings=max_pos,
        )

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        from mlx_lm.layers.attention import scaled_dot_product_attention

        B, L, _ = x.shape
        q_out = self.q_proj(x)
        queries, gate = mx.split(q_out.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, L, -1)

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(self.k_proj(x).reshape(B, L, self.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
        values = self.v_proj(x).reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        out = scaled_dot_product_attention(queries, keys, values, cache=cache, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out * mx.sigmoid(gate))


class MTPTransplantHead(nn.Module):
    """Triple-Gauge transplanted Qwen3.8-27B MTP head sharing the host model's `lm_head`."""

    def __init__(self, cfg: Mapping[str, Any], weights: Mapping[str, mx.array], *, dtype: Any = None) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        arch, q_map = cfg["architecture"], cfg["quantization"]
        act_dtype = mx.bfloat16 if dtype is None else dtype
        self.act_dtype = act_dtype
        self.hidden_size = int(arch["hidden_size"])
        self.rms_norm_eps = float(arch.get("rms_norm_eps", 1e-6))
        self.bsz = int(arch.get("block_hadamard_size", 128))

        self.fc = _load_qlinear(weights, q_map, "fc", act_dtype)
        self.attn = MTPAttentionMLX(arch, weights, q_map, dtype=act_dtype)
        self.gate_proj = _load_qlinear(weights, q_map, "layer.mlp.gate_proj", act_dtype)
        self.up_proj = _load_qlinear(weights, q_map, "layer.mlp.up_proj", act_dtype)
        self.down_proj = _load_qlinear(weights, q_map, "layer.mlp.down_proj", act_dtype)

        self.ones_act = mx.ones((self.hidden_size,), dtype=act_dtype)
        self.ones_f32 = mx.ones((self.hidden_size,), dtype=mx.float32)
        self.ratio_f32 = weights["mtp_to_lm_head_ratio"].astype(mx.float32)
        self.r_mat_f32 = mx.array(_sylvester_hadamard_f32(self.bsz)) if self.bsz > 1 else mx.ones((1, 1), dtype=mx.float32)

    @classmethod
    def from_pretrained(cls, mtp_dir: str | Path, *, dtype: Any = None) -> "MTPTransplantHead":
        p = Path(mtp_dir)
        cfg = json.loads((p / "mtp_config.json").read_text(encoding="utf-8"))
        sf_path = p / str(cfg.get("weights_file", "mtp_geoq4.safetensors"))
        head = cls(cfg, mx.load(str(sf_path)), dtype=dtype)
        mx.eval(head.parameters(), head.ones_act, head.ones_f32, head.ratio_f32, head.r_mat_f32)
        return head

    def make_cache(self) -> Any:
        from mlx_lm.models.cache import KVCache

        return KVCache()

    def forward_hidden(self, emb_forge: mx.array, hid_forge: mx.array, cache: Any = None) -> mx.array:
        """Run one MTP layer in BlockH128 forge basis; returns pre-norm hidden state `y_forge`."""
        from mlx_lm.layers.attention import create_attention_mask
        from mlx_lm.layers.common import swiglu

        e_n = mx.fast.rms_norm(emb_forge, self.ones_act, self.rms_norm_eps)
        h_n = mx.fast.rms_norm(hid_forge, self.ones_act, self.rms_norm_eps)
        x = self.fc(mx.concatenate([e_n, h_n], axis=-1))
        mask = create_attention_mask(x, cache)
        x = x + self.attn(mx.fast.rms_norm(x, self.ones_act, self.rms_norm_eps), mask=mask, cache=cache)
        xn2 = mx.fast.rms_norm(x, self.ones_act, self.rms_norm_eps)
        return x + self.down_proj(swiglu(self.gate_proj(xn2), self.up_proj(xn2)))

    def to_lm_head_input(self, y_forge: mx.array) -> mx.array:
        """Apply exact `g_mtp / g_f` ratio in unrotated basis and rotate back into host `lm_head`."""
        y_n = mx.fast.rms_norm(y_forge.astype(mx.float32), self.ones_f32, self.rms_norm_eps)
        if self.bsz > 1:
            u = block_hadamard_mlx(block_hadamard_mlx(y_n, self.r_mat_f32, self.bsz) * self.ratio_f32, self.r_mat_f32, self.bsz)
        else:
            u = y_n * self.ratio_f32
        return u.astype(y_forge.dtype)

    def project_logits(self, y_forge: mx.array, target_model: Any) -> mx.array:
        """Project `y_forge` through the host model's shared `lm_head` (zero extra vocab weights)."""
        return _apply_host_lm_head(target_model, self.to_lm_head_input(y_forge))


def _get_lm(model: Any) -> Any:
    m_sub = getattr(model, "model", model)
    return getattr(m_sub, "language_model", None) or getattr(model, "language_model", m_sub)


def _apply_host_lm_head(model: Any, h: mx.array) -> mx.array:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None:
        return lm_head(h)
    return _get_lm(model).embed_tokens.as_linear(h)


def _prefill_target_and_mtp(
    model: Any,
    lm: Any,
    mtp_head: MTPTransplantHead,
    ids: list[int],
    t_cache: list[Any],
    mtp_cache: Any,
    chunk_size: int = 256,
) -> tuple[int, mx.array]:
    """Chunked prefill populating both target cache (`0..n-1`) and MTP cache (`0..n-2`)."""
    n = len(ids)
    for start in range(0, n - 1, chunk_size):
        end = min(start + chunk_size, n - 1)
        h_chunk = lm(mx.array([ids[start:end]], dtype=mx.int32), cache=t_cache)
        e_chunk = lm.embed_tokens(mx.array([ids[start + 1 : end + 1]], dtype=mx.int32))
        y_pre = mtp_head.forward_hidden(e_chunk, h_chunk, cache=mtp_cache)
        mx.eval(y_pre)
    cur_h = lm(mx.array([[ids[-1]]], dtype=mx.int32), cache=t_cache)
    cur_tok = int(mx.argmax(_apply_host_lm_head(model, cur_h)[0, -1, :]).item())
    mx.eval(cur_h)
    return cur_tok, cur_h


def generate_mtp_speculative(
    model: Any,
    mtp_head: MTPTransplantHead,
    tokenizer: Any,
    prompt_ids: Sequence[int] | str,
    *,
    max_tokens: int = 256,
    draft_k: int = 2,
    eos_ids: Optional[set[int]] = None,
) -> dict[str, Any]:
    """Zero-replay exact greedy self-speculative decoding for Triple-Gauge LoopRes R>=2 + MTP."""
    enable_deltanet_spec_snapshots(model)
    ids = list(tokenizer.encode(prompt_ids, add_special_tokens=False)) if isinstance(prompt_ids, str) else [int(x) for x in prompt_ids]
    if not ids:
        raise ValueError("prompt_ids must be non-empty")
    if eos_ids is None:
        eos_ids = {int(getattr(tokenizer, "eos_token_id", 248044) or 248044), 248044, 248046}

    lm = _get_lm(model)
    t_cache = model.make_cache()
    mtp_cache = mtp_head.make_cache()
    K = max(1, int(draft_k))

    t0_pre = time.perf_counter()
    cur_tok, cur_h = _prefill_target_and_mtp(model, lm, mtp_head, ids, t_cache, mtp_cache)
    prefill_s = time.perf_counter() - t0_pre

    if cur_tok in eos_ids:
        return {"text": "", "token_ids": [], "n_tokens": 0, "tok_s": 0.0, "prefill_s": round(prefill_s, 3), "accept_rate": 0.0, "draft_k": K}

    gen: list[int] = [cur_tok]
    pending_toks: list[int] = []
    pending_h: Optional[mx.array] = None
    n_drafted, n_accepted, n_cycles = 0, 0, 0
    pos_trials, pos_hits = [0] * K, [0] * K
    t0_dec = time.perf_counter()

    while len(gen) < max_tokens:
        k_this = min(K, max_tokens - len(gen))
        step0_toks = pending_toks + [cur_tok]
        e0 = lm.embed_tokens(mx.array([step0_toks], dtype=mx.int32))
        h0 = cur_h if pending_h is None else mx.concatenate([pending_h, cur_h], axis=1)
        y_step = mtp_head.forward_hidden(e0, h0, cache=mtp_cache)[:, -1:, :]
        d0 = int(mx.argmax(mtp_head.project_logits(y_step, model)[0, -1, :]).item())
        draft_toks = [d0]
        pending_toks, pending_h = [], None

        tok_step = d0
        for _ in range(1, k_this):
            e_j = lm.embed_tokens(mx.array([[tok_step]], dtype=mx.int32))
            y_step = mtp_head.forward_hidden(e_j, y_step, cache=mtp_cache)
            tok_step = int(mx.argmax(mtp_head.project_logits(y_step, model)[0, -1, :]).item())
            draft_toks.append(tok_step)
        if k_this > 1:
            mtp_cache.trim(k_this - 1)

        n_drafted += k_this
        n_cycles += 1

        verify_ids = [cur_tok] + draft_toks
        _set_spec_record(model, True)
        try:
            h_ver = lm(mx.array([verify_ids], dtype=mx.int32), cache=t_cache)
            t_preds_mx = mx.argmax(_apply_host_lm_head(model, h_ver)[0], axis=-1)
            mx.eval(h_ver, t_preds_mx)
        finally:
            _set_spec_record(model, False)
        t_preds = [int(x) for x in t_preds_mx.tolist()]

        m = 0
        while m < k_this and t_preds[m] == draft_toks[m]:
            m += 1
        n_accepted += m
        for j in range(k_this):
            pos_trials[j] += 1
            if j < m:
                pos_hits[j] += 1

        _rollback_target_cache(t_cache, keep_idx=m, total_steps=k_this + 1)
        hit_eos = False
        for tok_out in draft_toks[:m] + [t_preds[m]]:
            if tok_out in eos_ids:
                hit_eos = True
                break
            gen.append(tok_out)
            if len(gen) >= max_tokens:
                break
        if hit_eos or len(gen) >= max_tokens:
            break
        cur_tok = t_preds[m]
        cur_h = h_ver[:, m : m + 1, :]
        if m > 0:
            pending_toks = draft_toks[:m]
            pending_h = h_ver[:, :m, :]

    dec_s = max(1e-6, time.perf_counter() - t0_dec)
    return {
        "text": tokenizer.decode(gen, skip_special_tokens=True),
        "token_ids": gen,
        "n_tokens": len(gen),
        "decode_s": round(dec_s, 3),
        "prefill_s": round(prefill_s, 3),
        "tok_s": round(len(gen) / dec_s, 2),
        "accept_rate": round(n_accepted / max(1, n_drafted), 3),
        "per_pos_accept_rate": [round(pos_hits[j] / max(1, pos_trials[j]), 3) for j in range(K)],
        "mean_toks_per_cycle": round((len(gen) - 1) / max(1, n_cycles), 2),
        "n_cycles": n_cycles,
        "draft_k": K,
    }
