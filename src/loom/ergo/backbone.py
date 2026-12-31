# Depends on: __future__, json, math, pathlib, time, typing, mlx.core, mlx.nn.
# Provides: Pure-MLX standalone runtime for `LoomCore-Ergo-1.1T-GeoQ4Mix` (exact F32 SO(2) Pythagorean residual gates, 48 SWA-512 RoPE + 16 Global NoPE GQA, QK-Norm, ReLU^2 shared expert + output_norm).
"""Pure-MLX standalone backbone for LoomCore-Ergo-1.1T."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn


def rms_norm(x: mx.array, weight: mx.array, eps: float = 1e-12) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv) * weight.astype(mx.float32)


def ergo_residual_gate(res: mx.array, branch: mx.array, scale_w: mx.array) -> mx.array:
    """Exact SO(2) Pythagorean geodesic blend: cos(theta)*res + sin(theta)*branch."""
    w = scale_w.astype(mx.float32)
    s = mx.sigmoid(w)
    sp = mx.maximum(w, 0.0) + mx.log1p(mx.exp(-mx.abs(w)))
    c = mx.sqrt(1.0 + s) * mx.exp(-0.5 * sp)
    return c * res.astype(mx.float32) + s * branch.astype(mx.float32)


class QuantLinearRef:
    """Zero-copy wrapper around pre-quantized MLX affine weight triples."""

    def __init__(self, w: mx.array, scales: mx.array, biases: mx.array, bits: int, group_size: int = 64) -> None:
        self.w = w
        self.scales = scales
        self.biases = biases
        self.bits = bits
        self.group_size = group_size

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x.astype(mx.bfloat16),
            self.w,
            scales=self.scales,
            biases=self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode="affine",
        )


def make_causal_mask(t_q: int, t_k: int, offset: int, window: int | None) -> mx.array:
    q_pos = mx.arange(offset, offset + t_q)[:, None]
    k_pos = mx.arange(t_k)[None, :]
    allowed = k_pos <= q_pos
    if window is not None:
        allowed = allowed & ((q_pos - k_pos) < window)
    return mx.where(allowed, mx.array(0.0, dtype=mx.bfloat16), mx.array(-1e9, dtype=mx.bfloat16))


class StandaloneErgoCore:
    """Standalone pure-MLX runtime for 1.1T Amazon-FMR/Ergo LoomCore (0 routed experts by default)."""

    def __init__(self, core_dir: Path, *, rope_traditional: bool = True) -> None:
        self.core_dir = Path(core_dir)
        self.cfg = json.loads((self.core_dir / "config.json").read_text(encoding="utf-8"))
        self.manifest = json.loads((self.core_dir / "loomcore_manifest.json").read_text(encoding="utf-8"))
        self.qspec: dict[str, dict[str, int]] = self.manifest["quant_spec"]
        self.n_layers = int(self.cfg["num_hidden_layers"])
        self.d_model = int(self.cfg["hidden_size"])
        self.n_heads = int(self.cfg["num_attention_heads"])
        self.n_kv = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.window = int(self.cfg.get("local_attention_window", 512))
        self.global_every = int(self.cfg.get("global_attention_every_n_layers", 4))
        self.eps = float(self.cfg.get("rms_norm_eps", 1e-12))
        self.rope_theta = float(self.cfg.get("rope_theta", 1000000.0))
        self.rope = nn.RoPE(self.head_dim, traditional=rope_traditional, base=self.rope_theta)
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)

        t0 = time.perf_counter()
        raw: dict[str, mx.array] = {}
        idx = json.loads((self.core_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        for shard in sorted(set(idx["weight_map"].values())):
            raw.update(mx.load(str(self.core_dir / shard)))

        def qref(base: str) -> QuantLinearRef:
            sp = self.qspec[base]
            return QuantLinearRef(
                raw[f"{base}.weight"], raw[f"{base}.scales"], raw[f"{base}.biases"],
                bits=int(sp["bits"]), group_size=int(sp["group_size"]),
            )

        self.embed_w = raw["tok_embeddings.weight"]
        self.embed_s = raw["tok_embeddings.scales"]
        self.embed_b = raw["tok_embeddings.biases"]
        self.embed_bits = int(self.qspec["tok_embeddings"]["bits"])
        self.embed_gs = int(self.qspec["tok_embeddings"]["group_size"])
        self.output = qref("output")
        self.final_norm = raw["norm.weight"].astype(mx.float32)

        self.layers: list[dict[str, Any]] = []
        for li in range(self.n_layers):
            ld: dict[str, Any] = {
                "is_global": (li % self.global_every) == (self.global_every - 1),
                "attn_norm": raw[f"layers.{li}.attention_norm.weight"].astype(mx.float32),
                "post_attn_norm": raw[f"layers.{li}.post_attention_norm.weight"].astype(mx.float32),
                "post_attn_res": raw[f"layers.{li}.post_attention_residual.scale"].astype(mx.float32),
                "ffn_norm": raw[f"layers.{li}.ffn_norm.weight"].astype(mx.float32),
                "post_ffn_norm": raw[f"layers.{li}.post_ffn_norm.weight"].astype(mx.float32),
                "post_ffn_res": raw[f"layers.{li}.post_ffn_residual.scale"].astype(mx.float32),
                "q_norm": raw[f"layers.{li}.attention.q_norm.weight"].astype(mx.float32),
                "k_norm": raw[f"layers.{li}.attention.k_norm.weight"].astype(mx.float32),
                "wqkv": qref(f"layers.{li}.attention.wqkv"),
                "wo": qref(f"layers.{li}.attention.wo"),
            }
            if li == 0:
                ld["up"] = qref("layers.0.feed_forward.up")
                ld["down"] = qref("layers.0.feed_forward.down")
            else:
                ld["shared_up"] = qref(f"layers.{li}.feed_forward.shared_up_proj")
                ld["shared_down"] = qref(f"layers.{li}.feed_forward.shared_down_proj")
                ld["shared_out_norm"] = raw[f"layers.{li}.feed_forward.shared_expert_output_norm.scale"].astype(mx.float32)
                ld["router"] = raw[f"layers.{li}.feed_forward.gate_kernel"].astype(mx.bfloat16)
                ld["router_bias"] = raw[f"layers.{li}.feed_forward.router_bias"].astype(mx.float32)
            self.layers.append(ld)

        raw.clear()
        mx.clear_cache()
        self.load_sec = time.perf_counter() - t0

    def embed_tokens(self, ids: mx.array) -> mx.array:
        flat = ids.reshape(-1)
        rows = mx.dequantize(
            self.embed_w[flat], self.embed_s[flat], self.embed_b[flat],
            group_size=self.embed_gs, bits=self.embed_bits, mode="affine",
        )
        return rows.reshape(ids.shape + (self.d_model,)).astype(mx.float32)

    def make_cache(self) -> list[tuple[mx.array, mx.array] | None]:
        return [None] * self.n_layers
