# Depends on: __future__, typing, numpy, loom.drivers.orthogonal_merge.
# Provides: Pure-CPU FP64 Triple-Gauge alignment (`transform_mtp_weights_f64`) transplanting stock `Qwen/Qwen3.8-27B` MTP onto `BlockH128` GeoQ4Mix drivers (`Noema-Riemann`, `Clean-5`), exact `<1e-11` FP64 forward parity gate (`verify_mtp_transplant_parity_f64`), and bit-exact pure-NumPy MLX affine quantization.
"""Pure-CPU FP64 math for zero-retraining Qwen3.8-27B MTP transplant onto Triple-Gauge drivers."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from loom.drivers.orthogonal_merge import (
    apply_mlp2_f64,
    apply_vo_diag_f64,
    block_hadamard_vec,
    left_mul_block_rt,
    right_mul_block_r,
    sylvester_hadamard,
)

QWEN38_MTP_KEYS: tuple[str, ...] = (
    "mtp.fc.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.norm.weight",
    "mtp.layers.0.input_layernorm.weight", "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight", "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight", "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.mlp.gate_proj.weight", "mtp.layers.0.mlp.up_proj.weight", "mtp.layers.0.mlp.down_proj.weight",
)

QWEN38_MTP_SPEC: dict[str, Any] = {
    "hidden_size": 5120, "intermediate_size": 17408, "num_attention_heads": 24,
    "num_key_value_heads": 4, "head_dim": 256, "rms_norm_eps": 1e-6,
    "partial_rotary_factor": 0.25, "rope_theta": 10_000_000.0,
    "max_position_embeddings": 262144, "block_hadamard_size": 128,
}


def transform_mtp_weights_f64(
    mtp_raw: Mapping[str, np.ndarray],
    anchor_model_norm_weight: np.ndarray,
    *,
    bsz: int = 128,
    n_heads: int = 24,
    n_kv: int = 4,
    head_dim: int = 256,
    zero_centered_norms: bool = True,
    max_scale: float = 2.0,
) -> dict[str, np.ndarray]:
    """Apply exact FP64 Triple-Gauge alignment + shared `lm_head` ratio to stock Qwen3.8 MTP."""
    r64 = sylvester_hadamard(bsz) if bsz > 1 else np.ones((1, 1), dtype=np.float64)
    off = 1.0 if zero_centered_norms else 0.0
    f64 = lambda k: np.asarray(mtp_raw[k], dtype=np.float64)

    w_fc = f64("mtp.fc.weight")
    d = w_fc.shape[0]
    if w_fc.shape != (d, 2 * d):
        raise ValueError(f"Expected mtp.fc.weight shape (D, 2D), got {w_fc.shape}")

    g_emb = off + f64("mtp.pre_fc_norm_embedding.weight").reshape(d)
    g_hid = off + f64("mtp.pre_fc_norm_hidden.weight").reshape(d)
    g1 = off + f64("mtp.layers.0.input_layernorm.weight").reshape(d)
    g2 = off + f64("mtp.layers.0.post_attention_layernorm.weight").reshape(d)
    g_mtp = off + f64("mtp.norm.weight").reshape(d)
    g_f = off + np.asarray(anchor_model_norm_weight, dtype=np.float64).reshape(d)
    q_norm = off + f64("mtp.layers.0.self_attn.q_norm.weight").reshape(head_dim)
    k_norm = off + f64("mtp.layers.0.self_attn.k_norm.weight").reshape(head_dim)

    w_emb_a = left_mul_block_rt(right_mul_block_r(w_fc[:, :d] * g_emb[None, :], r64, bsz), r64, bsz)
    w_hid_a = left_mul_block_rt(right_mul_block_r(w_fc[:, d:] * g_hid[None, :], r64, bsz), r64, bsz)
    w_fc_aligned = np.concatenate([w_emb_a, w_hid_a], axis=1)

    wq = right_mul_block_r(f64("mtp.layers.0.self_attn.q_proj.weight") * g1[None, :], r64, bsz)
    wk = right_mul_block_r(f64("mtp.layers.0.self_attn.k_proj.weight") * g1[None, :], r64, bsz)
    wv = right_mul_block_r(f64("mtp.layers.0.self_attn.v_proj.weight") * g1[None, :], r64, bsz)
    wo = left_mul_block_rt(f64("mtp.layers.0.self_attn.o_proj.weight"), r64, bsz)
    wv, wo = apply_vo_diag_f64(wv, wo, n_heads=n_heads, n_kv=n_kv, head_dim=head_dim, max_scale=max_scale)

    wg = right_mul_block_r(f64("mtp.layers.0.mlp.gate_proj.weight") * g2[None, :], r64, bsz)
    wu = right_mul_block_r(f64("mtp.layers.0.mlp.up_proj.weight") * g2[None, :], r64, bsz)
    wd = left_mul_block_rt(f64("mtp.layers.0.mlp.down_proj.weight"), r64, bsz)
    wu, wd = apply_mlp2_f64(wu, wd, max_scale=max_scale)

    ratio = g_mtp / np.where(np.abs(g_f) < 1e-12, 1e-12, g_f)
    ones = np.ones(d, dtype=np.float64)
    return {
        "fc.weight": w_fc_aligned,
        "pre_fc_norm_embedding.weight": ones.copy(), "pre_fc_norm_hidden.weight": ones.copy(),
        "layer.input_layernorm.weight": ones.copy(), "layer.post_attention_layernorm.weight": ones.copy(),
        "layer.self_attn.q_proj.weight": wq, "layer.self_attn.k_proj.weight": wk,
        "layer.self_attn.v_proj.weight": wv, "layer.self_attn.o_proj.weight": wo,
        "layer.self_attn.q_norm.weight": q_norm, "layer.self_attn.k_norm.weight": k_norm,
        "layer.mlp.gate_proj.weight": wg, "layer.mlp.up_proj.weight": wu, "layer.mlp.down_proj.weight": wd,
        "mtp_to_lm_head_ratio": ratio,
    }


def _rms_norm_f64(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def _apply_partial_rope_f64(x: np.ndarray, rope_dim: int, theta: float = 10_000_000.0) -> np.ndarray:
    """Apply NeoX (non-traditional half-split) partial RoPE to `x` of shape `(H, T, D_h)`."""
    if rope_dim <= 0:
        return x
    half = rope_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / float(rope_dim)))
    angles = np.outer(np.arange(x.shape[1], dtype=np.float64), inv_freq)[None, :, :]
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    x1, x2 = x[..., :half], x[..., half:rope_dim]
    return np.concatenate([x1 * cos_a - x2 * sin_a, x2 * cos_a + x1 * sin_a, x[..., rope_dim:]], axis=-1)


def _mtp_forward_f64(
    e_in: np.ndarray,
    h_in: np.ndarray,
    p: Mapping[str, np.ndarray],
    *,
    n_heads: int,
    n_kv: int,
    head_dim: int,
    rope_dim: int,
    eps: float = 1e-6,
) -> np.ndarray:
    """Exact FP64 forward pass of one Qwen3.5/3.8 gated-Q MTP layer (returns pre-`mtp.norm` y)."""
    t = e_in.shape[0]
    x = np.concatenate([_rms_norm_f64(e_in, p["g_emb"], eps), _rms_norm_f64(h_in, p["g_hid"], eps)], axis=-1) @ p["w_fc"].T
    xn1 = _rms_norm_f64(x, p["g1"], eps)

    qg = (xn1 @ p["wq"].T).reshape(t, n_heads, 2 * head_dim)
    q = _apply_partial_rope_f64(_rms_norm_f64(qg[:, :, :head_dim], p["q_norm"], eps).transpose(1, 0, 2), rope_dim)
    gate = qg[:, :, head_dim:].reshape(t, n_heads * head_dim)
    k = _apply_partial_rope_f64(_rms_norm_f64((xn1 @ p["wk"].T).reshape(t, n_kv, head_dim), p["k_norm"], eps).transpose(1, 0, 2), rope_dim)
    v = (xn1 @ p["wv"].T).reshape(t, n_kv, head_dim).transpose(1, 0, 2)

    rep = n_heads // n_kv
    k_rep, v_rep = np.repeat(k, rep, axis=0), np.repeat(v, rep, axis=0)
    scores = (q @ k_rep.transpose(0, 2, 1)) * (head_dim ** -0.5)
    scores = scores + np.triu(np.full((t, t), -1e30, dtype=np.float64), k=1)[None, :, :]
    probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    attn_out = (probs @ v_rep).transpose(1, 0, 2).reshape(t, n_heads * head_dim)
    h_mid = x + (attn_out * (1.0 / (1.0 + np.exp(-gate)))) @ p["wo"].T

    xn2 = _rms_norm_f64(h_mid, p["g2"], eps)
    g_act = xn2 @ p["wg"].T
    return h_mid + ((g_act / (1.0 + np.exp(-g_act))) * (xn2 @ p["wu"].T)) @ p["wd"].T


def verify_mtp_transplant_parity_f64(
    d_model: int = 256,
    bsz: int = 64,
    h_ff: int = 512,
    n_heads: int = 8,
    n_kv: int = 2,
    head_dim: int = 32,
    vocab_size: int = 96,
    seq_len: int = 5,
    seed: int = 29,
    tol: float = 1e-11,
) -> dict[str, float]:
    """Run synthetic FP64 end-to-end MTP parity gate (original vs Triple-Gauge + shared lm_head)."""
    rng = np.random.default_rng(seed)
    r64, rope_dim, eps = sylvester_hadamard(bsz), head_dim // 4, 1e-6
    raw: dict[str, np.ndarray] = {
        "mtp.fc.weight": rng.standard_normal((d_model, 2 * d_model)) * 0.05,
        "mtp.pre_fc_norm_embedding.weight": 0.25 * rng.standard_normal(d_model) - 0.35,
        "mtp.pre_fc_norm_hidden.weight": 0.15 * rng.standard_normal(d_model) - 0.10,
        "mtp.norm.weight": 0.20 * rng.standard_normal(d_model),
        "mtp.layers.0.input_layernorm.weight": 0.18 * rng.standard_normal(d_model),
        "mtp.layers.0.post_attention_layernorm.weight": 0.18 * rng.standard_normal(d_model),
        "mtp.layers.0.self_attn.q_proj.weight": rng.standard_normal((2 * n_heads * head_dim, d_model)) * 0.05,
        "mtp.layers.0.self_attn.k_proj.weight": rng.standard_normal((n_kv * head_dim, d_model)) * 0.05,
        "mtp.layers.0.self_attn.v_proj.weight": rng.standard_normal((n_kv * head_dim, d_model)) * 0.05,
        "mtp.layers.0.self_attn.o_proj.weight": rng.standard_normal((d_model, n_heads * head_dim)) * 0.05,
        "mtp.layers.0.self_attn.q_norm.weight": 0.20 * rng.standard_normal(head_dim),
        "mtp.layers.0.self_attn.k_norm.weight": 0.20 * rng.standard_normal(head_dim),
        "mtp.layers.0.mlp.gate_proj.weight": rng.standard_normal((h_ff, d_model)) * 0.05,
        "mtp.layers.0.mlp.up_proj.weight": rng.standard_normal((h_ff, d_model)) * 0.05,
        "mtp.layers.0.mlp.down_proj.weight": rng.standard_normal((d_model, h_ff)) * 0.05,
    }
    anchor_norm_w = 0.22 * rng.standard_normal(d_model) + 0.15
    w_lm_orig = rng.standard_normal((vocab_size, d_model)) * 0.05
    e_orig, h_orig = rng.standard_normal((seq_len, d_model)), rng.standard_normal((seq_len, d_model)) * 2.5

    ref_p = {
        "w_fc": raw["mtp.fc.weight"], "g_emb": 1.0 + raw["mtp.pre_fc_norm_embedding.weight"],
        "g_hid": 1.0 + raw["mtp.pre_fc_norm_hidden.weight"], "g1": 1.0 + raw["mtp.layers.0.input_layernorm.weight"],
        "g2": 1.0 + raw["mtp.layers.0.post_attention_layernorm.weight"], "wq": raw["mtp.layers.0.self_attn.q_proj.weight"],
        "wk": raw["mtp.layers.0.self_attn.k_proj.weight"], "wv": raw["mtp.layers.0.self_attn.v_proj.weight"],
        "wo": raw["mtp.layers.0.self_attn.o_proj.weight"], "q_norm": 1.0 + raw["mtp.layers.0.self_attn.q_norm.weight"],
        "k_norm": 1.0 + raw["mtp.layers.0.self_attn.k_norm.weight"], "wg": raw["mtp.layers.0.mlp.gate_proj.weight"],
        "wu": raw["mtp.layers.0.mlp.up_proj.weight"], "wd": raw["mtp.layers.0.mlp.down_proj.weight"],
    }
    al = transform_mtp_weights_f64(raw, anchor_norm_w, bsz=bsz, n_heads=n_heads, n_kv=n_kv, head_dim=head_dim)
    al_p = {
        "w_fc": al["fc.weight"], "g_emb": al["pre_fc_norm_embedding.weight"], "g_hid": al["pre_fc_norm_hidden.weight"],
        "g1": al["layer.input_layernorm.weight"], "g2": al["layer.post_attention_layernorm.weight"],
        "wq": al["layer.self_attn.q_proj.weight"], "wk": al["layer.self_attn.k_proj.weight"],
        "wv": al["layer.self_attn.v_proj.weight"], "wo": al["layer.self_attn.o_proj.weight"],
        "q_norm": al["layer.self_attn.q_norm.weight"], "k_norm": al["layer.self_attn.k_norm.weight"],
        "wg": al["layer.mlp.gate_proj.weight"], "wu": al["layer.mlp.up_proj.weight"], "wd": al["layer.mlp.down_proj.weight"],
    }
    w_lm_forge = right_mul_block_r(w_lm_orig * (1.0 + anchor_norm_w)[None, :], r64, bsz)
    ones = np.ones(d_model, dtype=np.float64)
    kw = {"n_heads": n_heads, "n_kv": n_kv, "head_dim": head_dim, "rope_dim": rope_dim, "eps": eps}

    def _ref(ex: np.ndarray, hx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = _mtp_forward_f64(ex, hx, ref_p, **kw)
        return y, _rms_norm_f64(y, 1.0 + raw["mtp.norm.weight"], eps) @ w_lm_orig.T

    def _aligned(ef: np.ndarray, hf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        yf = _mtp_forward_f64(ef, hf, al_p, **kw)
        u = block_hadamard_vec(block_hadamard_vec(_rms_norm_f64(yf, ones, eps), r64, bsz) * al["mtp_to_lm_head_ratio"], r64, bsz)
        return yf, u @ w_lm_forge.T

    y_ref, lg_ref = _ref(e_orig, h_orig)
    y_forge, lg_al = _aligned(block_hadamard_vec(e_orig, r64, bsz), block_hadamard_vec(h_orig, r64, bsz))
    e2_orig = rng.standard_normal((seq_len, d_model))
    _, lg2_ref = _ref(e2_orig, y_ref)
    _, lg2_al = _aligned(block_hadamard_vec(e2_orig, r64, bsz), y_forge)

    errs = {
        "max_hidden_err": float(np.max(np.abs(y_ref - block_hadamard_vec(y_forge, r64, bsz)))),
        "max_logit_err": float(np.max(np.abs(lg_ref - lg_al))),
        "max_chain_logit_err": float(np.max(np.abs(lg2_ref - lg2_al))),
    }
    if max(errs.values()) >= tol:
        raise AssertionError(f"MTP FP64 parity failed: {errs}")
    return errs


def pack_uint32_affine_numpy(q_int: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer codes `0..(2^bits-1)` into exact MLX little-endian `uint32` layout."""
    q = np.asarray(q_int, dtype=np.uint32)
    *lead, n = q.shape
    if bits in (2, 4, 8):
        per_word = 32 // bits
        if n % per_word != 0:
            raise ValueError(f"Last dim {n} not divisible by {per_word} for bits={bits}")
        shifts = np.arange(0, 32, bits, dtype=np.uint32)
        return np.bitwise_or.reduce(q.reshape(*lead, n // per_word, per_word) << shifts, axis=-1)
    if bits == 6:
        if n % 16 != 0:
            raise ValueError(f"Last dim {n} not divisible by 16 for bits=6")
        q16 = q.reshape(*lead, n // 16, 16)
        out = np.zeros((*lead, n // 16, 3), dtype=np.uint32)
        for idx in range(16):
            bp = idx * 6
            w, sh = bp // 32, bp % 32
            out[..., w] |= q16[..., idx] << np.uint32(sh)
            if sh + 6 > 32:
                out[..., w + 1] |= q16[..., idx] >> np.uint32(32 - sh)
        return out.reshape(*lead, (n * 6) // 32)
    raise ValueError(f"Unsupported bits={bits}; expected one of (2, 4, 6, 8)")


def unpack_uint32_affine_numpy(w_u32: np.ndarray, bits: int, last_dim: int) -> np.ndarray:
    """Unpack MLX little-endian `uint32` affine codes back to unsigned integers `0..(2^bits-1)`."""
    w = np.asarray(w_u32, dtype=np.uint32)
    *lead, n_words = w.shape
    mask = np.uint32((1 << bits) - 1)
    if bits in (2, 4, 8):
        per_word = 32 // bits
        if n_words * per_word != last_dim:
            raise ValueError(f"Expected {last_dim // per_word} uint32 words, got {n_words}")
        shifts = np.arange(0, 32, bits, dtype=np.uint32)
        return ((w[..., None] >> shifts) & mask).reshape(*lead, last_dim)
    if bits == 6:
        if last_dim % 16 != 0 or n_words != (last_dim * 6) // 32:
            raise ValueError(f"Invalid packed shape for bits=6 and last_dim={last_dim}")
        w3 = w.reshape(*lead, last_dim // 16, 3)
        out = np.zeros((*lead, last_dim // 16, 16), dtype=np.uint32)
        for idx in range(16):
            bp = idx * 6
            wi, sh = bp // 32, bp % 32
            val = w3[..., wi] >> np.uint32(sh)
            if sh + 6 > 32:
                val |= w3[..., wi + 1] << np.uint32(32 - sh)
            out[..., idx] = val & mask
        return out.reshape(*lead, last_dim)
    raise ValueError(f"Unsupported bits={bits}; expected one of (2, 4, 6, 8)")


def quantize_affine_numpy(
    w_f32: np.ndarray, bits: int = 4, group_size: int = 64, *, scale_dtype: Any = np.float16
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy MLX-compatible affine quantizer (`mode='affine'`, zero GPU)."""
    wf = np.asarray(w_f32, dtype=np.float32)
    *lead, n = wf.shape
    if n % group_size != 0:
        raise ValueError(f"Last dim {n} must be divisible by group_size={group_size}")
    n_groups = n // group_size
    g = wf.reshape(-1, group_size)
    qmax = np.float32((1 << int(bits)) - 1)
    lo, hi = g.min(axis=-1, keepdims=True), g.max(axis=-1, keepdims=True)
    sc_out, bi_out = ((hi - lo) / qmax).astype(scale_dtype), lo.astype(scale_dtype)
    sc_f32, bi_f32 = sc_out.astype(np.float32), bi_out.astype(np.float32)
    inv_sc = np.divide(np.float32(1.0), sc_f32, out=np.zeros_like(sc_f32), where=sc_f32 > 0.0)
    q = np.clip(np.rint((g - bi_f32) * inv_sc), 0.0, qmax).astype(np.uint32).reshape(*lead, n)
    return pack_uint32_affine_numpy(q, int(bits)), sc_out.reshape(*lead, n_groups), bi_out.reshape(*lead, n_groups)


def dequantize_affine_numpy(
    w_u32: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int = 4, group_size: int = 64
) -> np.ndarray:
    """Exact pure-NumPy inverse of `quantize_affine_numpy` (`w = q * scale + bias`)."""
    *lead, n_groups = scales.shape
    last_dim = n_groups * int(group_size)
    q = unpack_uint32_affine_numpy(w_u32, int(bits), last_dim).reshape(*lead, n_groups, int(group_size))
    deq = q.astype(np.float32) * scales.astype(np.float32)[..., None] + biases.astype(np.float32)[..., None]
    return deq.reshape(*lead, last_dim)
