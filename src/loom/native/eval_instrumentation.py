# Depends on: __future__, resource, sys, time, typing, numpy (lazy mlx.core, mlx.nn, loom.native.kv_cache, loom.native.memory_b, loom.native.mlx_hooks).
# Provides: Reusable Loom-Core evaluation instrumentation (`reconciled_active_memory_bytes`, `count_dead_heads_mlx`, `reset_model_episode_state`, `encode_memory_b_texts_mlx`, `score_continuation_mlx`, `score_loop_surface_mlx`, `greedy_generate_mlx`) for exact teacher-forced diagnostics, verified single-pass `k=1..16` loop sweeps, unified-memory accounting, and deterministic KV-cached greedy generation.
"""Reusable MLX evaluation instrumentation for Loom-Core native checkpoints."""

from __future__ import annotations

import resource
import sys
import time
from typing import Any, Sequence

import numpy as np


def reconciled_active_memory_bytes() -> dict[str, int]:
    """Return unified-memory-reconciled RSS and Metal memory bytes without double-counting."""
    ru_max = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rss_peak_bytes = ru_max if sys.platform == "darwin" else ru_max * 1024
    metal_active = 0
    metal_peak = 0
    try:
        import mlx.core as mx

        if hasattr(mx, "get_active_memory"):
            metal_active = int(mx.get_active_memory())
        if hasattr(mx, "get_peak_memory"):
            metal_peak = int(mx.get_peak_memory())
    except Exception:
        pass
    return {
        "rss_peak_bytes": rss_peak_bytes,
        "metal_active_bytes": metal_active,
        "metal_peak_bytes": metal_peak,
        "reconciled_bytes": max(rss_peak_bytes, metal_active),
    }


def count_dead_heads_mlx(model: Any, thresh: float = 1e-4) -> dict[str, Any]:
    """Count collapsed attention heads across prelude, core, and exit layers (supports GeoQ4 & FP32/BF16)."""
    import mlx.core as mx
    import mlx.nn as nn

    n_heads = int(getattr(getattr(model, "cfg", None), "n_heads", 0))
    if n_heads <= 0:
        return {"dead_heads": 0, "total_heads": 0, "min_head_norm": 0.0}
    dead = 0
    total = 0
    min_norm = float("inf")
    for attr in ("prelude", "core", "exit_layers"):
        for blk in getattr(model, attr, ()):
            o_proj = getattr(getattr(blk, "attn", None), "o_proj", None)
            if o_proj is None:
                continue
            if isinstance(o_proj, nn.QuantizedLinear):
                w = mx.dequantize(
                    o_proj.weight,
                    o_proj.scales,
                    o_proj.biases,
                    group_size=int(o_proj.group_size),
                    bits=int(o_proj.bits),
                ).astype(mx.float32)
            else:
                w = o_proj.weight.astype(mx.float32)
            hd = int(w.shape[1]) // n_heads
            if hd <= 0:
                continue
            w_heads = w.reshape(int(w.shape[0]), n_heads, hd)
            norms = mx.sqrt(mx.sum(w_heads * w_heads, axis=(0, 2)))
            mx.eval(norms)
            arr = np.asarray(norms, dtype=np.float64)
            total += int(arr.size)
            dead += int(np.sum(arr < float(thresh)))
            if arr.size:
                min_norm = min(min_norm, float(np.min(arr)))
    return {
        "dead_heads": dead,
        "total_heads": total,
        "min_head_norm": round(0.0 if min_norm == float("inf") else min_norm, 6),
    }


def reset_model_episode_state(
    model: Any,
    *,
    clear_fact_bank: bool = False,
    clear_cart_mask: bool = True,
) -> None:
    """Reset all ephemeral per-episode state on `LoomVResLoopMLX` without touching frozen weights."""
    if hasattr(model, "_routed_names"):
        model._routed_names = None
    if hasattr(model, "_cached_adaptive_exit"):
        model._cached_adaptive_exit = None
    if hasattr(model, "last_halt_trace"):
        model.last_halt_trace = None
    if clear_cart_mask and hasattr(model, "_cart_pass_mask"):
        model._cart_pass_mask = None
    if clear_fact_bank and hasattr(model, "_fact_bank"):
        model._fact_bank = None
    for cart in getattr(model, "_cartridges", {}).values():
        if hasattr(cart, "reset_request"):
            cart.reset_request()
    mem_b = getattr(model, "mem_b", None)
    if mem_b is not None:
        if hasattr(mem_b, "clear_aux"):
            mem_b.clear_aux()
        if hasattr(mem_b, "capture_aux"):
            mem_b.capture_aux = False
        if hasattr(mem_b, "force_gate_one"):
            mem_b.force_gate_one = False
        if hasattr(mem_b, "force_include_idx"):
            mem_b.force_include_idx = None
        if hasattr(mem_b, "s_null_override"):
            mem_b.s_null_override = None


def encode_memory_b_texts_mlx(
    model: Any, tok: Any, facts: Sequence[str], *, max_tokens: int = 32, truncate: bool = False,
) -> tuple[Any | None, list[dict[str, Any]]]:
    """Encode facts into `FactBankMLX`, optionally truncating to `max_tokens` and returning per-fact metadata."""
    import mlx.core as mx
    from loom.native.memory_b import FactBankMLX

    if not facts:
        return None, []
    if getattr(model, "mem_b", None) is None:
        raise ValueError("Host model does not support Memory B (mem_b is None)")
    eos_raw = tok.token_to_id("<eos>") if hasattr(tok, "token_to_id") else None
    eos_id, lim = (0 if eos_raw is None else int(eos_raw)), max(1, int(max_tokens))
    enc_all, meta = [], []
    for txt in facts:
        s = str(txt).strip()
        enc = tok.encode(s)
        raw_ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
        if not raw_ids:
            raise ValueError(f"Fact encoded to 0 tokens: {s!r}")
        was_trunc = len(raw_ids) > lim
        if was_trunc and not truncate:
            raise ValueError(f"Fact exceeds {lim}-token Memory B limit ({len(raw_ids)} tokens): {s[:64]!r}")
        ids = raw_ids[:lim]
        enc_all.append(ids)
        meta.append({"raw_tokens": len(raw_ids), "used_tokens": len(ids), "truncated": was_trunc})

    ks, vs = [], []
    for st in range(0, len(enc_all), 128):
        batch = enc_all[st : st + 128]
        ml = max(max(len(e) for e in batch), 2)
        arr, msk = np.full((len(batch), ml), eos_id, dtype=np.int32), np.zeros((len(batch), ml), dtype=np.bool_)
        for i, e in enumerate(batch):
            arr[i, : len(e)], msk[i, : len(e)] = e, True
        x, v0 = model.embed(mx.array(arr, dtype=mx.int32)), None
        for layer in model.prelude:
            x, v0, _ = layer(x, model._cos, model._sin, 0, v0, None)
        k_b, v_b = model.mem_b.encode_kv(x, fact_mask=mx.array(msk))
        mx.eval(k_b, v_b)
        ks.append(k_b); vs.append(v_b)
    return FactBankMLX(keys=mx.concatenate(ks, axis=0), values=mx.concatenate(vs, axis=0)), meta


def _log_softmax_np(logits_2d: np.ndarray) -> np.ndarray:
    shifted = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def score_continuation_mlx(
    model: Any, prompt_ids: Sequence[int], cont_ids: Sequence[int], *,
    k_loops: int = 4, capture_mem_b: bool = False, diff_offset: int = 0,
    topk_vocab: int = 5, force_gate_one: bool = False, force_include_idx: int | None = None,
) -> dict[str, Any]:
    """Single-forward-pass teacher-forced scoring of `cont_ids` given `prompt_ids` with zero-leakage routing."""
    import mlx.core as mx

    p_ids, c_ids = [int(i) for i in prompt_ids], [int(i) for i in cont_ids]
    if not p_ids or not c_ids:
        raise ValueError("prompt_ids and cont_ids must both be non-empty")
    seq = p_ids + c_ids
    x, a_start = mx.array([seq[:-1]], dtype=mx.int32), len(p_ids) - 1
    d_pos = min(len(seq) - 2, a_start + max(0, int(diff_offset)))

    mem_b = getattr(model, "mem_b", None)
    if mem_b is not None:
        mem_b.capture_aux = bool(capture_mem_b)
        mem_b.force_gate_one = bool(force_gate_one)
        mem_b.force_include_idx = force_include_idx
        if capture_mem_b and hasattr(mem_b, "clear_aux"):
            mem_b.clear_aux()

    # Astra P0-3 fix: prevent gold continuation tokens from leaking into loop-0 cartridge routing!
    saved_router = getattr(model, "_cart_router", None)
    saved_carts = None
    routed_frozen: tuple[str, ...] | None = None
    if saved_router is not None and len(getattr(model, "_cartridges", {})) > 1:
        _ = model(mx.array([p_ids], dtype=mx.int32), k_loops=1)
        routed_frozen = tuple(getattr(model, "_routed_names", None) or ())
        saved_carts = dict(model._cartridges)
        model._cart_router = None
        model._cartridges = {k: saved_carts[k] for k in routed_frozen if k in saved_carts}

    t0 = time.perf_counter()
    try:
        logits = model(x, k_loops=int(k_loops))
        ans_lg_mx = logits[0, a_start:, :].astype(mx.float32)
        mx.eval(ans_lg_mx)
        aux_raw = mem_b.last_aux if (capture_mem_b and mem_b is not None) else None
        if aux_raw is not None:
            mx.eval(*aux_raw.values())
    finally:
        if saved_carts is not None:
            model._cartridges = saved_carts
            model._cart_router = saved_router
            model._routed_names = routed_frozen
        if mem_b is not None:
            mem_b.capture_aux = False
            mem_b.force_gate_one = False
            mem_b.force_include_idx = None
    wall_s = time.perf_counter() - t0

    ans_lg = np.asarray(ans_lg_mx, dtype=np.float64)
    log_probs = _log_softmax_np(ans_lg)
    tgt = np.asarray(c_ids, dtype=np.int64)
    per_tok_logp = log_probs[np.arange(len(c_ids)), tgt]
    preds = np.argmax(ans_lg, axis=-1)

    lg0, lp0, g0 = ans_lg[0], log_probs[0], int(c_ids[0])
    gold_rank = 1 + int(np.sum(lg0 > lg0[g0]))
    d_idx = min(len(c_ids) - 1, max(0, int(diff_offset)))
    lg_d, lp_d, g_d = ans_lg[d_idx], log_probs[d_idx], int(c_ids[d_idx])
    gold_diff_rank = 1 + int(np.sum(lg_d > lg_d[g_d]))
    k_v = max(1, min(int(topk_vocab), int(lg0.size)))
    top_idx = np.argpartition(-lg0, k_v - 1)[:k_v]
    top_idx = top_idx[np.argsort(-lg0[top_idx])]

    out: dict[str, Any] = {
        "sum_logp": float(np.sum(per_tok_logp)),
        "mean_nll": float(-np.mean(per_tok_logp)),
        "n_tokens": len(c_ids),
        "first_tok_hit": bool(int(preds[0]) == g0),
        "diff_tok_hit": bool(int(preds[d_idx]) == g_d),
        "all_tok_hit": bool(np.all(preds == tgt)),
        "pred_first_id": int(preds[0]),
        "gold_first_id": g0,
        "gold_first_rank": gold_rank,
        "gold_first_prob": float(np.exp(lp0[g0])),
        "diff_offset": d_idx,
        "pred_diff_id": int(preds[d_idx]),
        "gold_diff_id": g_d,
        "gold_diff_rank": gold_diff_rank,
        "gold_diff_prob": float(np.exp(lp_d[g_d])),
        "top_first_ids": [int(i) for i in top_idx.tolist()],
        "top_first_probs": [round(float(np.exp(lp0[i])), 5) for i in top_idx.tolist()],
        "per_tok_nll": [round(float(-v), 5) for v in per_tok_logp.tolist()],
        "per_tok_pred_ids": [int(i) for i in preds.tolist()],
        "wall_s": round(wall_s, 6),
    }

    if aux_raw is not None:
        sc_np = np.asarray(aux_raw["scores"][0], dtype=np.float64)
        tk_np = np.asarray(aux_raw["topk_idx"][0], dtype=np.int64)
        ss_np = np.asarray(aux_raw["s_sel"][0], dtype=np.float64)
        pf_np = np.asarray(aux_raw["p_facts"][0], dtype=np.float64)
        pn_np = np.asarray(aux_raw["p_null"][0], dtype=np.float64)
        mt_np = np.asarray(aux_raw["m_t"][0], dtype=np.float64)
        dh_np = np.asarray(aux_raw["dh_norm"][0], dtype=np.float64)
        hn_np = np.asarray(aux_raw["h_norm"][0], dtype=np.float64)
        out["mem_b_aux"] = {
            "scores_first": sc_np[a_start], "topk_first": tk_np[a_start].tolist(),
            "s_sel_first": [round(float(v), 5) for v in ss_np[a_start].tolist()],
            "p_facts_first": [round(float(v), 5) for v in pf_np[a_start].tolist()],
            "scores_diff": sc_np[d_pos], "topk_diff": tk_np[d_pos].tolist(),
            "p_null_first": float(pn_np[a_start]), "m_t_first": float(mt_np[a_start]),
            "p_null_ans_mean": float(np.mean(pn_np[a_start:])), "m_t_ans_mean": float(np.mean(mt_np[a_start:])),
            "dh_over_h_first": float(dh_np[a_start] / max(hn_np[a_start], 1e-8)),
            "tau": float(np.asarray(aux_raw["tau"]).item()), "s_null": float(np.asarray(aux_raw["s_null"]).item()),
        }
    return out


def score_loop_surface_mlx(
    model: Any, prompt_ids: Sequence[int], cont_ids: Sequence[int], *, ks: Sequence[int] = tuple(range(1, 17)),
) -> dict[int, dict[str, Any]]:
    """Evaluate exact teacher-forced continuation scores across all requested `ks` in ONE core rollout."""
    import mlx.core as mx
    from loom.native.memory_b import causal_window_mean_mlx
    from loom.native.mlx_hooks import apply_cartridge_pass_mlx

    k_list = sorted(set(int(k) for k in ks))
    if not k_list or k_list[0] < 1:
        raise ValueError(f"ks must contain positive integers, got {ks!r}")
    p_ids, c_ids = [int(i) for i in prompt_ids], [int(i) for i in cont_ids]
    seq, a_start, tgt = p_ids + c_ids, len(p_ids) - 1, np.asarray(c_ids, dtype=np.int64)
    x_in, k_set, k_max = mx.array([seq[:-1]], dtype=mx.int32), set(k_list), k_list[-1]
    for c_mod in getattr(model, "_cartridges", {}).values():
        if hasattr(c_mod, "reset_request"):
            c_mod.reset_request()

    x, v0 = model.embed(x_in), None
    for layer in model.prelude:
        x, v0, _ = layer(x, model._cos, model._sin, 0, v0, None)
    x_pre, x_pre_pool = x, None
    if model.mem_b is not None and model._fact_bank is not None:
        x_pre_pool, _ = causal_window_mean_mlx(x_pre, window=model.cfg.mem_b_pool_window, hist=None)

    use_router = model._cart_router is not None and len(model._cartridges) > 1
    active_carts, pmask = list(model._cartridges.items()), model._cart_pass_mask
    use_v0_gate = bool(model.cfg.v13_block_v0 or model.cfg.use_v14_so2 or model.cfg.use_v15_asym_rad)

    saved_logits: dict[int, mx.array] = {}
    for li in range(k_max):
        h = x + model.prelude_mix.astype(x.dtype) * (x_pre - x)
        for layer in model.core:
            h, v0, _ = layer(h, model._cos, model._sin, 0, v0, None)
        h, active_carts = apply_cartridge_pass_mlx(
            model, h, active_carts, use_router=use_router, offset=0, pass_idx=li, pass_mask=pmask,
        )
        if x_pre_pool is not None and model.mem_b is not None:
            h = h + model.mem_b(x_pre_pool, h, model._fact_bank)
        x = model.gate(x, h - x, v0_ref=x_pre) if use_v0_gate else model.gate(x, h - x)
        k_now = li + 1
        if k_now in k_set:
            y, v_cur = x, v0
            for elayer in model.exit_layers:
                y, v_cur, _ = elayer(y, model._cos, model._sin, 0, v_cur, None)
            saved_logits[k_now] = model._project_logits(model.final_norm(y))[0, a_start:, :].astype(mx.float32)

    mx.eval(*saved_logits.values())
    results: dict[int, dict[str, Any]] = {}
    for k_now in k_list:
        ans_lg = np.asarray(saved_logits[k_now], dtype=np.float64)
        per_tok_logp = _log_softmax_np(ans_lg)[np.arange(len(c_ids)), tgt]
        preds = np.argmax(ans_lg, axis=-1)
        results[k_now] = {
            "sum_logp": float(np.sum(per_tok_logp)), "mean_nll": float(-np.mean(per_tok_logp)),
            "first_tok_hit": bool(int(preds[0]) == int(c_ids[0])), "all_tok_hit": bool(np.all(preds == tgt)),
            "pred_ids": [int(i) for i in preds.tolist()],
        }
    return results


def greedy_generate_mlx(
    model: Any, tok: Any, prompt_ids: Sequence[int], *, k_loops: int = 4, max_tokens: int = 64,
    stop_ids: Sequence[int] = (), stop_strings: Sequence[str] = (), adaptive_halt: Any | None = None,
) -> dict[str, Any]:
    """Deterministic KV-cached greedy decode with TTFT, tok/s, bytes/s, and adaptive-halt accounting."""
    import mlx.core as mx
    from loom.native.kv_cache import VResLoopKVCacheMLX

    p_ids = [int(i) for i in prompt_ids]
    if not p_ids or int(max_tokens) <= 0:
        return {"text": "", "out_ids": [], "tokens_out": 0, "bytes_out": 0, "ttft_ms": 0.0, "wall_s": 0.0, "tok_s": 0.0, "bytes_s": 0.0, "mean_k": float(k_loops), "stopped_reason": "empty"}
    stop_id_set = set(int(i) for i in stop_ids)
    eos_id = tok.token_to_id("<eos>") if hasattr(tok, "token_to_id") else None
    if eos_id is not None:
        stop_id_set.add(int(eos_id))

    cache = VResLoopKVCacheMLX(n_core=len(model.core), k_loops=(adaptive_halt.k_max if adaptive_halt is not None else int(k_loops)))
    t0 = time.perf_counter()
    logits = model(mx.array([p_ids], dtype=mx.int32), k_loops=int(k_loops), cache=cache, adaptive_halt=adaptive_halt)
    nxt = mx.argmax(logits[0, -1, :].astype(mx.float32), axis=-1)
    mx.eval(nxt)
    ttft_ms = (time.perf_counter() - t0) * 1000.0
    loops_acc = [float(model.last_halt_trace.mean_loops)] if getattr(model, "last_halt_trace", None) is not None else []

    out_ids, stopped_reason = [], "length"
    for step_i in range(int(max_tokens)):
        tok_id = int(nxt.item())
        if tok_id in stop_id_set:
            stopped_reason = "eos"
            break
        out_ids.append(tok_id)
        if stop_strings and any(s and s in tok.decode(out_ids) for s in stop_strings):
            stopped_reason = "stop_string"
            break
        if step_i + 1 >= int(max_tokens):
            break
        logits = model(mx.array([[tok_id]], dtype=mx.int32), k_loops=int(k_loops), cache=cache, adaptive_halt=adaptive_halt)
        nxt = mx.argmax(logits[0, -1, :].astype(mx.float32), axis=-1)
        mx.eval(nxt)
        if getattr(model, "last_halt_trace", None) is not None:
            loops_acc.append(float(model.last_halt_trace.mean_loops))

    wall_s = max(1e-9, time.perf_counter() - t0)
    text = tok.decode(out_ids) if out_ids else ""
    if stop_strings and stopped_reason == "stop_string":
        for s in stop_strings:
            if s and s in text:
                text = text.split(s, 1)[0]
                break
    bytes_out = len(text.encode("utf-8"))
    return {
        "text": text, "out_ids": out_ids, "tokens_out": len(out_ids), "bytes_out": bytes_out,
        "ttft_ms": round(ttft_ms, 3), "wall_s": round(wall_s, 6),
        "tok_s": round(len(out_ids) / wall_s, 2), "bytes_s": round(bytes_out / wall_s, 2),
        "mean_k": round(float(np.mean(loops_acc)), 4) if loops_acc else float(k_loops), "stopped_reason": stopped_reason,
    }
