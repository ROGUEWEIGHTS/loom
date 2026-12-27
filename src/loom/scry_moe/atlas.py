# Depends on: __future__, gc, json, math, time, pathlib, typing, mlx.core, numpy.
# Provides: MLX 1-layer shard-streaming zero-prompt Static scry 3D MoE Atlas extractor (supporting Qwen4 SwiGLU + 4-HC bus profiles and Google Gemma-4 GeGLU) plus chunked full-vocab W_U/W_E/L00 lenses.
"""Shard-streaming MLX extractor for zero-prompt Static scry 3D MoE Atlases (Qwen4 & Gemma-4)."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import numpy as np


def _load_key(key: str, wmap: dict[str, str], src_dir: Path, cache: dict[str, dict[str, mx.array]]) -> mx.array:
    sn = wmap[key]
    if sn not in cache:
        cache[sn] = mx.load(str(src_dir / sn))
    return cache[sn][key]


def _deq_prefix(prefix: str, wmap: dict[str, str], src_dir: Path, cache: dict[str, dict[str, mx.array]], q_cfg: dict[str, Any], *, default_bits: int = 6) -> mx.array:
    w = _load_key(f"{prefix}.weight", wmap, src_dir, cache)
    if f"{prefix}.scales" not in wmap:
        return w.astype(mx.float32)
    ov = q_cfg.get(prefix) if isinstance(q_cfg.get(prefix), dict) else {}
    bits = int(ov.get("bits", q_cfg.get("bits", default_bits)))
    gs = int(ov.get("group_size", q_cfg.get("group_size", 64)))
    mode = str(ov.get("mode", q_cfg.get("mode", "affine")))
    sc = _load_key(f"{prefix}.scales", wmap, src_dir, cache)
    bi = _load_key(f"{prefix}.biases", wmap, src_dir, cache) if f"{prefix}.biases" in wmap else None
    return mx.dequantize(w, sc, bi, group_size=gs, bits=bits, mode=mode).astype(mx.float32)


def _deq_expert_chunk(prefix: str, e0: int, e1: int, wmap: dict[str, str], src_dir: Path, cache: dict[str, dict[str, mx.array]], q_cfg: dict[str, Any], *, default_bits: int = 6) -> mx.array:
    w = _load_key(f"{prefix}.weight", wmap, src_dir, cache)[e0:e1]
    if f"{prefix}.scales" not in wmap:
        return w.astype(mx.float32)
    ov = q_cfg.get(prefix) if isinstance(q_cfg.get(prefix), dict) else {}
    bits = int(ov.get("bits", q_cfg.get("bits", default_bits)))
    gs = int(ov.get("group_size", q_cfg.get("group_size", 64)))
    mode = str(ov.get("mode", q_cfg.get("mode", "affine")))
    sc = _load_key(f"{prefix}.scales", wmap, src_dir, cache)[e0:e1]
    bi = _load_key(f"{prefix}.biases", wmap, src_dir, cache)[e0:e1] if f"{prefix}.biases" in wmap else None
    return mx.dequantize(w, sc, bi, group_size=gs, bits=bits, mode=mode).astype(mx.float32)


def _spectral_erank_batch(evals: np.ndarray) -> np.ndarray:
    ev = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    p = ev / np.maximum(np.sum(ev, axis=-1, keepdims=True), 1e-30)
    ent = -np.sum(np.where(p > 1e-15, p * np.log(np.maximum(p, 1e-15)), 0.0), axis=-1)
    return np.exp(ent).astype(np.float32)


def _batched_subspace_svd_mx(mat: mx.array, rank: int, *, oversample: int = 8, n_iter: int = 2) -> tuple[mx.array, mx.array, mx.array]:
    """Fast GPU batched top-rank left SVD of (B, D, M) via power iteration + tiny (k, k) eigh."""
    _, d_dim, m_dim = mat.shape
    k = min(int(rank) + int(oversample), d_dim, m_dim)
    rng = np.random.default_rng(20261226)
    omega = mx.array(rng.standard_normal((m_dim, k)).astype(np.float32))
    y = mx.matmul(mat, omega)
    mat_t = mx.swapaxes(mat, -1, -2)
    for _ in range(int(n_iter)):
        y = y / mx.maximum(mx.sqrt(mx.sum(y * y, axis=1, keepdims=True)), 1e-12)
        y = mx.matmul(mat, mx.matmul(mat_t, y))
    gy = mx.matmul(mx.swapaxes(y, -1, -2), y)
    mx.eval(gy)
    ev_y, vec_y = mx.linalg.eigh(gy, stream=mx.cpu)
    q = mx.matmul(y, vec_y) / mx.maximum(mx.sqrt(mx.maximum(ev_y, 1e-12))[:, None, :], 1e-12)
    b = mx.matmul(mx.swapaxes(q, -1, -2), mat)
    gb = mx.matmul(b, mx.swapaxes(b, -1, -2))
    mx.eval(gb)
    ev_b, vec_b = mx.linalg.eigh(gb, stream=mx.cpu)
    s_top = mx.sqrt(mx.maximum(ev_b[:, -rank:][:, ::-1], 0.0))
    u_top = mx.matmul(q, vec_b[:, :, -rank:][:, :, ::-1])
    u_top = u_top / mx.maximum(mx.sqrt(mx.sum(u_top * u_top, axis=1, keepdims=True)), 1e-12)
    return u_top, s_top, ev_b


def _merge_topk(cur_v: np.ndarray, cur_i: np.ndarray, blk: np.ndarray, v0: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_e = cur_v.shape[0]
    k_blk = min(int(k), int(blk.shape[1]))
    if k_blk <= 0:
        return cur_v, cur_i
    idx = np.argpartition(blk, -k_blk, axis=1)[:, -k_blk:] if k_blk < blk.shape[1] else np.broadcast_to(np.arange(k_blk), (n_e, k_blk))
    rows = np.arange(n_e)[:, None]
    cat_v = np.concatenate([cur_v, blk[rows, idx]], axis=1)
    cat_i = np.concatenate([cur_i, idx.astype(np.int32) + np.int32(v0)], axis=1)
    keep = np.argpartition(cat_v, -k, axis=1)[:, -k:]
    return cat_v[rows, keep], cat_i[rows, keep]


def _sort_rows(v: np.ndarray, i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = np.arange(v.shape[0])[:, None]
    ord_i = np.argsort(-v, axis=1)
    return v[rows, ord_i], i[rows, ord_i]


def _entropy_from_sums(se: np.ndarray, sel: np.ndarray, n_v: int) -> np.ndarray:
    safe = np.maximum(se, 1e-30)
    return np.clip(np.log(safe) - sel / safe, 0.0, math.log(n_v)).astype(np.float32)


def vocab_lens_layer(
    u_out_l: np.ndarray,
    s_out_l: np.ndarray,
    mu_out_l: np.ndarray,
    r_unit_l: np.ndarray,
    wu_raw: mx.array,
    wu_unit: mx.array,
    we_unit: mx.array,
    *,
    we_l00_unit: mx.array | None = None,
    chunk_v: int = 32768,
    top_k_wu: int = 24,
    top_k_we: int = 16,
) -> dict[str, np.ndarray]:
    """Compute exact full-vocab output W_U & input W_E/L00 lenses in memory-bounded chunks."""
    n_e, d_model, rank = u_out_l.shape
    n_v = int(wu_raw.shape[0])
    s_norm = s_out_l / np.maximum(np.linalg.norm(s_out_l, axis=-1, keepdims=True), 1e-12)
    w_sk_flat = mx.array((u_out_l * s_norm[:, None, :]).astype(np.float16)).transpose(0, 2, 1).reshape(n_e * rank, d_model)
    mu_mx = mx.array(mu_out_l.astype(np.float16))
    r_mx = mx.array(r_unit_l.astype(np.float16))

    wu_se, wu_sel = np.zeros(n_e, dtype=np.float64), np.zeros(n_e, dtype=np.float64)
    we_se, we_sel = np.zeros(n_e, dtype=np.float64), np.zeros(n_e, dtype=np.float64)
    l00_se, l00_sel = np.zeros(n_e, dtype=np.float64), np.zeros(n_e, dtype=np.float64)
    b_sig_v, b_sig_i = np.full((n_e, top_k_wu), -1e9, dtype=np.float32), np.zeros((n_e, top_k_wu), dtype=np.int32)
    b_eng_v, b_eng_i = np.full((n_e, top_k_wu), -1e9, dtype=np.float32), np.zeros((n_e, top_k_wu), dtype=np.int32)
    b_we_v, b_we_i = np.full((n_e, top_k_we), -1e9, dtype=np.float32), np.zeros((n_e, top_k_we), dtype=np.int32)
    b_l00_v, b_l00_i = np.full((n_e, top_k_we), -1e9, dtype=np.float32), np.zeros((n_e, top_k_we), dtype=np.int32)

    for v0 in range(0, n_v, chunk_v):
        v1 = min(v0 + chunk_v, n_v)
        proj = (w_sk_flat @ wu_unit[v0:v1].T).reshape(n_e, rank, v1 - v0)
        eng_mx = mx.sum(proj.astype(mx.float32) ** 2, axis=1)
        sig_mx = (mu_mx @ wu_raw[v0:v1].T).astype(mx.float32)
        rwe_mx = (r_mx @ we_unit[v0:v1].T).astype(mx.float32)
        evals: list[Any] = [eng_mx, sig_mx, rwe_mx]
        if we_l00_unit is not None:
            rl00_mx = (r_mx @ we_l00_unit[v0:v1].T).astype(mx.float32)
            evals.append(rl00_mx)
        mx.eval(*evals)

        eng, sig, rwe = np.asarray(eng_mx, dtype=np.float32), np.asarray(sig_mx, dtype=np.float32), np.asarray(rwe_mx, dtype=np.float32)
        e64 = np.maximum(eng.astype(np.float64), 0.0)
        wu_se += np.sum(e64, axis=1)
        wu_sel += np.sum(np.where(e64 > 1e-20, e64 * np.log(np.maximum(e64, 1e-20)), 0.0), axis=1)
        rw2 = (rwe.astype(np.float64)) ** 2
        we_se += np.sum(rw2, axis=1)
        we_sel += np.sum(np.where(rw2 > 1e-20, rw2 * np.log(np.maximum(rw2, 1e-20)), 0.0), axis=1)
        b_sig_v, b_sig_i = _merge_topk(b_sig_v, b_sig_i, sig, v0, top_k_wu)
        b_eng_v, b_eng_i = _merge_topk(b_eng_v, b_eng_i, eng, v0, top_k_wu)
        b_we_v, b_we_i = _merge_topk(b_we_v, b_we_i, rwe, v0, top_k_we)
        if we_l00_unit is not None:
            rl00 = np.asarray(rl00_mx, dtype=np.float32)
            rl2 = (rl00.astype(np.float64)) ** 2
            l00_se += np.sum(rl2, axis=1)
            l00_sel += np.sum(np.where(rl2 > 1e-20, rl2 * np.log(np.maximum(rl2, 1e-20)), 0.0), axis=1)
            b_l00_v, b_l00_i = _merge_topk(b_l00_v, b_l00_i, rl00, v0, top_k_we)

    b_sig_v, b_sig_i = _sort_rows(b_sig_v, b_sig_i)
    b_eng_v, b_eng_i = _sort_rows(b_eng_v, b_eng_i)
    _, b_we_i = _sort_rows(b_we_v, b_we_i)
    out = {
        "wu_entropy": _entropy_from_sums(wu_se, wu_sel, n_v),
        "wu_global_row_sq_mean": (wu_se / float(n_v)).astype(np.float32),
        "wu_top_signed_ids": b_sig_i,
        "wu_top_signed_vals": b_sig_v.astype(np.float16),
        "wu_top_energy_ids": b_eng_i,
        "wu_top_energy_vals": b_eng_v.astype(np.float16),
        "we_router_entropy": _entropy_from_sums(we_se, we_sel, n_v),
        "we_global_row_sq_mean": (we_se / float(n_v)).astype(np.float32),
        "we_top_ids": b_we_i,
    }
    if we_l00_unit is not None:
        _, b_l00_i = _sort_rows(b_l00_v, b_l00_i)
        out["we_l00_router_entropy"] = _entropy_from_sums(l00_se, l00_sel, n_v)
        out["we_l00_global_row_sq_mean"] = (l00_se / float(n_v)).astype(np.float32)
        out["we_l00_top_ids"] = b_l00_i
    return out


def compute_l00_vocab_table(core_dir: Path, out_path: Path, *, batch_size: int = 2048) -> np.ndarray:
    """Optional explicitly-flagged 1-layer L00 single-token vocab table (T=1, zero prompts)."""
    from loom.runtime.engine import LoomCoreRuntime

    rt = LoomCoreRuntime(core_dir, load_l00_forge=True, verify_sha=False)
    n_v, d_model = int(rt.cfg["text_config"]["vocab_size"]), int(rt.cfg["text_config"]["hidden_size"])
    out = np.empty((n_v, d_model), dtype=np.float16)
    for v0 in range(0, n_v, batch_size):
        v1 = min(v0 + batch_size, n_v)
        inp = mx.arange(v0, v1, dtype=mx.int32)[:, None]
        h = mx.tile(rt.model.embed_tokens(inp), (1, 1, rt.model.args.hc_count))
        s3 = rt.layers[0](h, mask=None, cache=None)[:, 0, 3 * d_model : 4 * d_model].astype(mx.float16)
        mx.eval(s3)
        out[v0:v1] = np.asarray(s3, dtype=np.float16)
    np.save(out_path, out)
    del rt
    gc.collect()
    mx.clear_cache()
    return out


def _detect_donor_layout(wmap: dict[str, str], layer_start: int) -> dict[str, str]:
    if f"language_model.model.layers.{layer_start}.mlp.switch_mlp.gate_proj.weight" in wmap:
        return {
            "arch": "qwen4_swiglu",
            "layer_tpl": "language_model.model.layers.{li}",
            "switch_sub": "mlp.switch_mlp",
            "router_sub": "mlp.gate",
            "embed": "language_model.model.embed_tokens",
            "lm_head": "language_model.lm_head",
        }
    if f"model.layers.{layer_start}.mlp.switch_mlp.gate_proj.weight" in wmap:
        return {
            "arch": "qwen3_swiglu",
            "layer_tpl": "model.layers.{li}",
            "switch_sub": "mlp.switch_mlp",
            "router_sub": "mlp.gate",
            "embed": "model.embed_tokens",
            "lm_head": "lm_head" if "lm_head.weight" in wmap else "model.embed_tokens",
        }
    if f"language_model.model.layers.{layer_start}.experts.switch_glu.gate_proj.weight" in wmap:
        return {
            "arch": "gemma4_geglu",
            "layer_tpl": "language_model.model.layers.{li}",
            "switch_sub": "experts.switch_glu",
            "router_sub": "router.proj",
            "embed": "language_model.model.embed_tokens",
            "lm_head": "language_model.model.embed_tokens",
        }
    raise ValueError("Unsupported MoE donor tensor layout; expected Qwen4 switch_mlp or Gemma-4 switch_glu.")


def extract_static_moe_atlas(
    donor_dir: Path,
    out_dir: Path,
    *,
    layer_start: int | None = None,
    layer_end: int | None = None,
    rank: int = 16,
    expert_chunk: int = 64,
    core_dir: Path | None = None,
) -> dict[str, Any]:
    """Stream any supported MoE donor 1 layer at a time to build a reusable zero-prompt Static scry Atlas."""
    t0 = time.perf_counter()
    mx.set_cache_limit(256 * 1024 * 1024)
    mx.reset_peak_memory()
    donor_dir, out_dir = Path(donor_dir).expanduser(), Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((donor_dir / "config.json").read_text())
    tcfg = cfg.get("text_config", cfg)
    q_cfg = cfg.get("quantization", {})
    wmap: dict[str, str] = json.loads((donor_dir / "model.safetensors.index.json").read_text())["weight_map"]
    n_total_l = int(tcfg["num_hidden_layers"])
    n_e, d_model = int(tcfg["num_experts"]), int(tcfg["hidden_size"])
    probe_l = 4 if layer_start is None and n_total_l > 4 else int(layer_start or 0)
    layout = _detect_donor_layout(wmap, probe_l)
    l0 = (4 if layout["arch"] == "qwen4_swiglu" else 0) if layer_start is None else int(layer_start)
    l1 = n_total_l if layer_end is None else int(layer_end)
    n_l = l1 - l0

    we_l00_unit: mx.array | None = None
    if core_dir is not None and layout["arch"] == "qwen4_swiglu":
        l00_p = out_dir / "we_l00_s3_fp16.npy"
        arr = np.load(l00_p) if l00_p.is_file() else compute_l00_vocab_table(Path(core_dir), l00_p)
        l00_mx = mx.array(arr, dtype=mx.float32)
        we_l00_unit = (l00_mx / mx.sqrt(mx.sum(l00_mx * l00_mx, axis=-1, keepdims=True) + 1e-12)).astype(mx.float16)
        mx.eval(we_l00_unit)
        del arr, l00_mx

    tmp_cache: dict[str, dict[str, mx.array]] = {}
    wu_f32 = _deq_prefix(layout["lm_head"], wmap, donor_dir, tmp_cache, q_cfg)
    we_f32 = wu_f32 if layout["embed"] == layout["lm_head"] else _deq_prefix(layout["embed"], wmap, donor_dir, tmp_cache, q_cfg)
    wu_raw = wu_f32.astype(mx.float16)
    wu_unit = (wu_f32 / mx.sqrt(mx.sum(wu_f32 * wu_f32, axis=-1, keepdims=True) + 1e-12)).astype(mx.float16)
    we_unit = (we_f32 / mx.sqrt(mx.sum(we_f32 * we_f32, axis=-1, keepdims=True) + 1e-12)).astype(mx.float16)
    mx.eval(wu_raw, wu_unit, we_unit)
    del tmp_cache, wu_f32, we_f32
    gc.collect()
    mx.clear_cache()

    u_out_all = np.zeros((n_l, n_e, d_model, rank), dtype=np.float16)
    s_out_all = np.zeros((n_l, n_e, rank), dtype=np.float32)
    u_in_all = np.zeros((n_l, n_e, d_model, rank), dtype=np.float16)
    s_in_all = np.zeros((n_l, n_e, rank), dtype=np.float32)
    mu_out_all = np.zeros((n_l, n_e, d_model), dtype=np.float16)
    r_unit_all = np.zeros((n_l, n_e, d_model), dtype=np.float16)
    r_norm_all = np.zeros((n_l, n_e), dtype=np.float32)
    e_3d_all = np.zeros((n_l, n_e), dtype=np.float32)
    erank_out_all = np.zeros((n_l, n_e), dtype=np.float32)
    erank_in_all = np.zeros((n_l, n_e), dtype=np.float32)
    lens_accum: dict[str, list[np.ndarray]] = {}

    shard_last: dict[str, int] = {}
    for li in range(l0, l1):
        pref = layout["layer_tpl"].format(li=li) + "."
        for k, sn in wmap.items():
            if k.startswith(pref):
                shard_last[sn] = max(shard_last.get(sn, -1), li)

    shard_cache: dict[str, dict[str, mx.array]] = {}
    for idx_l, li in enumerate(range(l0, l1)):
        lpref = layout["layer_tpl"].format(li=li)
        r_raw = _deq_prefix(f"{lpref}.{layout['router_sub']}", wmap, donor_dir, shard_cache, q_cfg)
        rs_key = f"{lpref}.router.scale"
        if rs_key in wmap:
            r_raw = r_raw * _load_key(rs_key, wmap, donor_dir, shard_cache).astype(mx.float32)[None, :]
        rn = mx.sqrt(mx.sum(r_raw * r_raw, axis=-1))
        ru = r_raw / mx.maximum(rn[:, None], 1e-12)
        mx.eval(rn, ru)
        r_norm_all[idx_l] = np.asarray(rn, dtype=np.float32)
        r_unit_l = np.asarray(ru, dtype=np.float32)
        r_unit_all[idx_l] = r_unit_l.astype(np.float16)

        u_out_l = np.zeros((n_e, d_model, rank), dtype=np.float32)
        s_out_l = np.zeros((n_e, rank), dtype=np.float32)
        mu_out_l = np.zeros((n_e, d_model), dtype=np.float32)
        sw = f"{lpref}.{layout['switch_sub']}"
        for e0 in range(0, n_e, expert_chunk):
            e1 = min(e0 + expert_chunk, n_e)
            wg = _deq_expert_chunk(f"{sw}.gate_proj", e0, e1, wmap, donor_dir, shard_cache, q_cfg)
            wu = _deq_expert_chunk(f"{sw}.up_proj", e0, e1, wmap, donor_dir, shard_cache, q_cfg)
            wd = _deq_expert_chunk(f"{sw}.down_proj", e0, e1, wmap, donor_dir, shard_cache, q_cfg)

            g_n, u_n, d_n = mx.sqrt(mx.sum(wg * wg, axis=-1)), mx.sqrt(mx.sum(wu * wu, axis=-1)), mx.sqrt(mx.sum(wd * wd, axis=-2))
            s_neu = g_n * u_n * d_n
            e3 = mx.sqrt(mx.sum(s_neu * s_neu, axis=-1))
            mu = 0.5 * mx.einsum("ej,edj->ed", mx.sum(wg * wu, axis=-1), wd)
            wt_d = wd * (g_n * u_n)[:, None, :]
            wt_in = mx.concatenate([wg * (u_n * d_n)[:, :, None], wu * (g_n * d_n)[:, :, None]], axis=1) * (2.0 ** -0.5)
            uo, sd_top, ev_d = _batched_subspace_svd_mx(wt_d, rank)
            ui, si_top, ev_i = _batched_subspace_svd_mx(mx.swapaxes(wt_in, -1, -2), rank)
            mx.eval(e3, mu, ev_d, ev_i, sd_top, si_top, uo, ui)

            e_3d_all[idx_l, e0:e1] = np.asarray(e3, dtype=np.float32)
            mu_np = np.asarray(mu, dtype=np.float32)
            mu_out_l[e0:e1], mu_out_all[idx_l, e0:e1] = mu_np, mu_np.astype(np.float16)
            uo_np, sd_np = np.asarray(uo, dtype=np.float32), np.asarray(sd_top, dtype=np.float32)
            u_out_l[e0:e1], s_out_l[e0:e1] = uo_np, sd_np
            u_out_all[idx_l, e0:e1], s_out_all[idx_l, e0:e1] = uo_np.astype(np.float16), sd_np
            u_in_all[idx_l, e0:e1], s_in_all[idx_l, e0:e1] = np.asarray(ui, dtype=np.float16), np.asarray(si_top, dtype=np.float32)
            erank_out_all[idx_l, e0:e1] = _spectral_erank_batch(np.asarray(ev_d))
            erank_in_all[idx_l, e0:e1] = _spectral_erank_batch(np.asarray(ev_i))
            del wg, wu, wd, wt_d, wt_in, ev_d, ev_i, uo, ui

        lens = vocab_lens_layer(u_out_l, s_out_l, mu_out_l, r_unit_l, wu_raw, wu_unit, we_unit, we_l00_unit=we_l00_unit)
        for lk, lv in lens.items():
            lens_accum.setdefault(lk, []).append(lv)
        for sn in [s for s in shard_cache if shard_last.get(s, -1) <= li]:
            del shard_cache[sn]
        gc.collect()
        mx.clear_cache()

    atlas_path = out_dir / f"scry_moe_atlas_L{l0:02d}_L{l1 - 1:02d}.npz"
    arrays: dict[str, np.ndarray] = {
        "layer_indices": np.arange(l0, l1, dtype=np.int32),
        "u_out": u_out_all, "s_out": s_out_all, "u_in": u_in_all, "s_in": s_in_all,
        "mu_out": mu_out_all, "r_unit": r_unit_all, "r_norm": r_norm_all,
        "e_3d": e_3d_all, "erank_out": erank_out_all, "erank_in": erank_in_all,
        **{lk: np.stack(lst, axis=0) for lk, lst in lens_accum.items()},
    }
    np.savez(atlas_path, **arrays)
    meta = {
        "discovery_mechanism": "static_scry_3d",
        "arch": layout["arch"],
        "layer_start": l0, "layer_end": l1, "n_layers": n_l,
        "n_experts_per_layer": n_e, "total_experts": n_l * n_e, "rank": rank,
        "atlas_file": atlas_path.name, "atlas_bytes": int(atlas_path.stat().st_size),
        "peak_mlx_gb": round(mx.get_peak_memory() / 1e9, 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "atlas_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
