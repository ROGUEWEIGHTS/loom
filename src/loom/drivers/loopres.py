# Depends on: __future__, json, math, pathlib, types, typing, mlx.core, mlx.nn, numpy.
# Provides: Pure-MLX exact LoopRes depth-attention router (`LoopResRouterMLX`) with transparent `BlockH128` gauge-basis support and zero-edit `attach_loopres_if_present(model, model_dir)` hook for `mlx_lm` Qwen3.5/3.8 checkpoints (e.g. `Noema-Riemann-27B`, `Clean-5`, `Sabi-Noema-1.5`).
"""Pure-MLX LoopRes (R>=2) depth-attention router and attach hook for Qwen3.5/3.8."""

from __future__ import annotations

import json
import math
from pathlib import Path
import types
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _sylvester_hadamard_f32(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(float(n))).astype(np.float32)


class LoopResRouterMLX:
    """Exact FP32 MLX implementation of LoopRes depth-attention routing with BlockH128 gauge support."""

    def __init__(
        self,
        cfg: dict[str, Any],
        weights: dict[str, mx.array],
        *,
        hidden_size: int = 5120,
        rms_norm_eps: float = 1e-6,
        block_hadamard_size: int = 0,
        exact_cpu_fp32: bool = False,
    ) -> None:
        self.exact_cpu_fp32 = bool(exact_cpu_fp32)
        self.loop_start = int(cfg.get("loop_start", 16))
        self.loop_end = int(cfg.get("loop_end", 48))
        self.num_loops = int(cfg.get("num_loops", 2))
        self.max_loops = int(cfg.get("max_loops", 3))
        self.num_superblocks = (self.loop_end - self.loop_start) // 4
        self.granularity = str(cfg.get("loopres_granularity", "superblock"))
        self.window = int(cfg.get("loopres_window", 2))
        self.include_prelude = bool(cfg.get("loopres_include_prelude", True))
        self.query_rank = int(cfg.get("loopres_query_rank", 128))
        self.exit_attn = bool(cfg.get("loopres_exit_attn", True))
        self.num_heads = int(cfg.get("loopres_num_heads", 8))
        self.hidden_size = int(hidden_size)
        self.head_dim = self.hidden_size // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.rms_norm_eps = float(rms_norm_eps)

        self.num_sites = self.num_superblocks + (1 if self.exit_attn else 0)
        self.num_pass_slots = max(1, self.max_loops - 1)
        self.num_key_ids = 1 + self.max_loops * self.num_superblocks
        self.num_rel_slots = 1 + self.max_loops * self.num_superblocks

        # Gemma-style RMSNorm: scale = 1.0 + weight.float()
        self.norm_key_scale = 1.0 + weights["loopres.norm_key.weight"].astype(mx.float32)
        self.k_loop = weights["loopres.k_loop"].astype(mx.float32)
        self.w_pseudo = weights["loopres.w_pseudo"].astype(mx.float32)
        self.rel_bias = weights["loopres.rel_bias"].astype(mx.float32)

        self.norm_query_scale: Optional[mx.array] = None
        self.a_q_t: list[mx.array] = []
        self.b_q_t: list[mx.array] = []
        if self.query_rank > 0:
            self.norm_query_scale = 1.0 + weights["loopres.norm_query.weight"].astype(mx.float32)
            for s in range(self.num_sites):
                self.a_q_t.append(weights[f"loopres.A_q.{s}"].astype(mx.float32).T)
                self.b_q_t.append(weights[f"loopres.B_q.{s}"].astype(mx.float32).T)

        # Transparent BlockH128 basis rotation (R is symmetric orthogonal: R^T = R = R^-1)
        self.block_hadamard_size = int(block_hadamard_size)
        self.r_mx: Optional[mx.array] = (
            mx.array(_sylvester_hadamard_f32(self.block_hadamard_size))
            if self.block_hadamard_size > 0
            else None
        )

        self._sources: dict[tuple[int, int], tuple[list[Any], mx.array, mx.array]] = {}
        for r in range(2, self.max_loops + 1):
            for s in range(self.num_sites):
                keys, kids, rids = self._compute_static_sources(r, s)
                k_idx = mx.array(kids, dtype=mx.int32)
                r_idx = mx.array(rids, dtype=mx.int32)
                k_g = mx.take(self.k_loop, k_idx, axis=0).reshape(len(kids), self.num_heads, self.head_dim)
                if self.num_heads == 1:
                    b_g = mx.take(self.rel_bias[s], r_idx, axis=0).reshape(1, len(rids))
                else:
                    b_g = mx.take(self.rel_bias[s], r_idx, axis=1)
                mx.eval(k_g, b_g)
                self._sources[(r, s)] = (keys, k_g, b_g)

        eval_list = [self.norm_key_scale, self.k_loop, self.w_pseudo, self.rel_bias]
        if self.norm_query_scale is not None:
            eval_list.append(self.norm_query_scale)
            eval_list.extend(self.a_q_t)
            eval_list.extend(self.b_q_t)
        if self.r_mx is not None:
            eval_list.append(self.r_mx)
        mx.eval(*eval_list)

    def _compute_static_sources(self, pass_idx: int, site_idx: int) -> tuple[list[Any], list[int], list[int]]:
        S = self.num_superblocks
        keys: list[Any] = []
        key_ids: list[int] = []
        rel_ids: list[int] = []
        if self.include_prelude:
            keys.append("pre")
            key_ids.append(0)
            rel_ids.append(0)
        r_start = 1 if self.window == 0 else max(1, pass_idx - self.window)
        for r_prev in range(r_start, pass_idx):
            lag = pass_idx - r_prev
            sb_iter = range(S) if self.granularity == "superblock" else (S - 1,)
            for s_prev in sb_iter:
                keys.append((r_prev, s_prev))
                key_ids.append(min(1 + (r_prev - 1) * S + s_prev, self.num_key_ids - 1))
                rel_ids.append(min(1 + lag * S + s_prev, self.num_rel_slots - 1))
        if site_idx > 0:
            if self.granularity == "superblock":
                s_upper = S if site_idx >= S else site_idx
                for s_cur in range(s_upper):
                    keys.append((pass_idx, s_cur))
                    key_ids.append(min(1 + (pass_idx - 1) * S + s_cur, self.num_key_ids - 1))
                    rel_ids.append(min(1 + s_cur, self.num_rel_slots - 1))
            else:
                keys.append((pass_idx, S - 1))
                key_ids.append(min(1 + (pass_idx - 1) * S + (S - 1), self.num_key_ids - 1))
                rel_ids.append(min(1 + (S - 1), self.num_rel_slots - 1))
        return keys, key_ids, rel_ids

    def to_orig_basis(self, h: mx.array) -> mx.array:
        if self.r_mx is None:
            return h
        orig_dtype = h.dtype
        bsz = self.block_hadamard_size
        shape = h.shape
        x = h.astype(mx.float32).reshape(-1, bsz)
        y = mx.matmul(x, self.r_mx, stream=mx.cpu) if self.exact_cpu_fp32 else (x @ self.r_mx)
        return y.reshape(shape).astype(orig_dtype)

    def to_model_basis(self, h: mx.array) -> mx.array:
        return self.to_orig_basis(h)

    def compute_key_norm(self, v_orig: mx.array) -> mx.array:
        v_f = v_orig.astype(mx.float32)
        var_k = mx.mean(v_f * v_f, axis=-1, keepdims=True)
        return v_f * mx.rsqrt(var_k + self.rms_norm_eps) * self.norm_key_scale

    def route(
        self,
        bank: dict[Any, mx.array],
        norm_bank: dict[Any, mx.array],
        *,
        pass_idx: int,
        site_idx: int,
    ) -> mx.array:
        keys, k_loop_g, rel_bias_g = self._sources[(pass_idx, site_idx)]
        h_curr = bank[keys[-1]]
        B, T, D = h_curr.shape
        H, d_h = self.num_heads, self.head_dim
        p_idx = min(pass_idx - 2, self.num_pass_slots - 1)

        hc_f = h_curr.astype(mx.float32)
        q = self.w_pseudo[p_idx, site_idx][None, None, :]
        if self.query_rank > 0 and self.norm_query_scale is not None:
            var_q = mx.mean(hc_f * hc_f, axis=-1, keepdims=True)
            hc_norm = hc_f * mx.rsqrt(var_q + self.rms_norm_eps) * self.norm_query_scale
            if self.exact_cpu_fp32:
                q_tok = mx.matmul(
                    nn.silu(mx.matmul(hc_norm, self.a_q_t[site_idx], stream=mx.cpu)),
                    self.b_q_t[site_idx],
                    stream=mx.cpu,
                )
            else:
                q_tok = nn.silu(hc_norm @ self.a_q_t[site_idx]) @ self.b_q_t[site_idx]
            q = q + q_tok
        else:
            q = mx.broadcast_to(q, (B, T, D))
        q_h = q.reshape(B, T, H, d_h)

        vn_stack = mx.stack([norm_bank[k].reshape(B, T, H, d_h) for k in keys], axis=3)
        k_h = vn_stack + k_loop_g.transpose(1, 0, 2)[None, None, :, :, :]
        logits = mx.sum(q_h[:, :, :, None, :] * k_h, axis=-1) * self.scale + rel_bias_g[None, None, :, :]
        alpha = mx.softmax(logits, axis=-1)

        v_stack = mx.stack([bank[k].astype(mx.float32).reshape(B, T, H, d_h) for k in keys], axis=3)
        h_acc = mx.sum(alpha[..., None] * v_stack, axis=3)
        return h_acc.reshape(B, T, D).astype(h_curr.dtype)


def attach_loopres_if_present(
    model: Any,
    model_dir: str | Path,
    *,
    num_loops: Optional[int] = None,
) -> Optional[LoopResRouterMLX]:
    """Attach LoopRes (R>=2) depth-routing and 96-slot A_FULL caches to an mlx_lm Qwen3.5/3.8 model if bundled."""
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask
    from mlx_lm.models.cache import ArraysCache, KVCache

    mdir = Path(model_dir)
    adapter_dir = mdir / "loopres_adapter"
    sf_path = adapter_dir / "adapter.safetensors"
    cfg_path = adapter_dir / "adapter_config.json"
    if not sf_path.is_file() or not cfg_path.is_file():
        return None

    acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if num_loops is not None:
        acfg["num_loops"] = int(num_loops)
    R = int(acfg.get("num_loops", 2))
    if R <= 1:
        return None

    mcfg_path = mdir / "config.json"
    mcfg = json.loads(mcfg_path.read_text(encoding="utf-8")) if mcfg_path.is_file() else {}
    bsz = int(mcfg.get("loom_geo_forge", {}).get("block_hadamard_size", 0))
    tc = mcfg.get("text_config", {})
    hidden_size = int(tc.get("hidden_size", model.args.text.hidden_size))
    rms_eps = float(tc.get("rms_norm_eps", model.args.text.rms_norm_eps))

    router = LoopResRouterMLX(
        acfg,
        mx.load(str(sf_path)),
        hidden_size=hidden_size,
        rms_norm_eps=rms_eps,
        block_hadamard_size=bsz,
    )
    lm = model.model.language_model
    lm.loopres_router = router
    model.loopres_router = router

    loop_start = router.loop_start
    loop_end = router.loop_end
    n_core = loop_end - loop_start
    num_sb = router.num_superblocks
    n_layers = len(lm.layers)

    def _loopres_make_cache(self_m: Any) -> list[Any]:
        layers = self_m.layers
        base = [ArraysCache(size=2) if l.is_linear else KVCache() for l in layers]
        for _ in range(R - 1):
            for i in range(loop_start, loop_end):
                base.append(ArraysCache(size=2) if layers[i].is_linear else KVCache())
        return base

    def _loopres_call(
        self_lm: Any,
        inputs: mx.array,
        cache: Optional[Any] = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        h = input_embeddings if input_embeddings is not None else self_lm.embed_tokens(inputs)
        layers = self_lm.layers
        expected_slots = n_layers + (R - 1) * n_core
        if cache is None:
            cache = [None] * expected_slots
        elif len(cache) < expected_slots:
            cache = list(cache) + [None] * (expected_slots - len(cache))

        fa_mask = create_attention_mask(h, cache[self_lm.fa_idx]) if self_lm.fa_idx is not None else None
        ssm_mask = create_ssm_mask(h, cache[self_lm.ssm_idx]) if self_lm.ssm_idx is not None else None

        for i in range(0, loop_start):
            lyr = layers[i]
            h = lyr(h, mask=(ssm_mask if lyr.is_linear else fa_mask), cache=cache[i])

        h_pre_orig = router.to_orig_basis(h)
        bank: dict[Any, mx.array] = {"pre": h_pre_orig}
        norm_bank: dict[Any, mx.array] = {"pre": router.compute_key_norm(h_pre_orig)}

        for s in range(num_sb):
            sb_base = loop_start + 4 * s
            for k in range(4):
                li = sb_base + k
                lyr = layers[li]
                h = lyr(h, mask=(ssm_mask if lyr.is_linear else fa_mask), cache=cache[li])
            h_sb_orig = router.to_orig_basis(h)
            bank[(1, s)] = h_sb_orig
            norm_bank[(1, s)] = router.compute_key_norm(h_sb_orig)

        h_core_last = h
        for r in range(2, R + 1):
            slot_base = n_layers + (r - 2) * n_core
            for s in range(num_sb):
                if router.granularity == "superblock" or s == 0:
                    h_orig = router.route(bank, norm_bank, pass_idx=r, site_idx=s)
                    h = router.to_model_basis(h_orig)
                sb_base = loop_start + 4 * s
                for k in range(4):
                    li = sb_base + k
                    lyr = layers[li]
                    c_slot = cache[slot_base + (li - loop_start)]
                    h = lyr(h, mask=(ssm_mask if lyr.is_linear else fa_mask), cache=c_slot)
                h_sb_orig = router.to_orig_basis(h)
                bank[(r, s)] = h_sb_orig
                norm_bank[(r, s)] = router.compute_key_norm(h_sb_orig)
            if router.exit_attn:
                h_core_last = router.to_model_basis(
                    router.route(bank, norm_bank, pass_idx=r, site_idx=num_sb)
                )
            else:
                h_core_last = h

        h = h_core_last
        for i in range(loop_end, n_layers):
            lyr = layers[i]
            h = lyr(h, mask=(ssm_mask if lyr.is_linear else fa_mask), cache=cache[i])
        return self_lm.norm(h)

    model.make_cache = types.MethodType(_loopres_make_cache, model)
    lm.__class__ = type(
        "LoopResQwen3_5TextModel",
        (lm.__class__,),
        {"__call__": _loopres_call},
    )
    return router
