# Depends on: __future__, gc, json, pathlib, time, typing, mlx.core, mlx.nn.
# Provides: Zero-replay, bit-exact greedy speculative decoding for hybrid GatedDeltaNet + Full-Attention + LoopRes (R>=2) Qwen3.5/3.8 models via O(1) per-step `(conv_state, ssm_state)` snapshot rollback inside batched `[1, K+1, D]` verify passes.
"""Zero-replay bit-exact speculative decoding for hybrid GatedDeltaNet + LoopRes R>=2 models."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn


def load_speculative_draft(model_spec: str | Path, *, bits: int = 8, group_size: int = 64) -> Any:
    """Load an external draft model (standard mlx_lm OR `qwen3_5_text` like NVIDIA 0.8B draft) in Q8/Q4."""
    p = Path(str(model_spec)).expanduser()
    if not p.is_dir():
        from huggingface_hub import snapshot_download

        p = Path(snapshot_download(repo_id=str(model_spec)))

    cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model_type") == "qwen3_5_text":
        from mlx_lm.models.qwen3_5.config import ModelArgs
        from mlx_lm.models.qwen3_5.model import Model as Q35Model

        margs = ModelArgs(model_type="qwen3_5", text_config=cfg)
        m = Q35Model(margs)
        weights: dict[str, mx.array] = {}
        for sf in sorted(p.glob("*.safetensors")):
            weights.update(mx.load(str(sf)))
        weights = m.sanitize(weights)
        m.load_weights(list(weights.items()), strict=False)
        del weights
    else:
        from mlx_lm import load as mlx_load

        m, _ = mlx_load(str(p))
    if bits in (4, 8):
        nn.quantize(m, group_size=int(group_size), bits=int(bits))
    mx.eval(m.parameters())
    gc.collect()
    mx.clear_cache()
    return m


def enable_deltanet_spec_snapshots(model: Any) -> int:
    """Wrap every `GatedDeltaNet` layer so `S>1` verify passes record per-step `(conv, ssm)` snapshots for O(1) rollback."""
    from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk

    lm = getattr(model, "language_model", None) or getattr(getattr(model, "model", model), "language_model", model)
    layers = getattr(lm, "layers", [])
    patched = 0
    _spec_cls_cache: dict[type, type] = {}
    for lyr in layers:
        if not getattr(lyr, "is_linear", False):
            continue
        gdn = lyr.linear_attn
        if getattr(gdn, "_spec_patched", False):
            patched += 1
            continue
        base_cls = gdn.__class__
        if base_cls not in _spec_cls_cache:
            orig_cls_call = base_cls.__call__

            def _spec_gdn_call(
                self_g: Any,
                inputs: mx.array,
                mask: Any = None,
                cache: Any = None,
                _orig: Any = orig_cls_call,
            ) -> mx.array:
                B, S, _ = inputs.shape
                if (not getattr(self_g, "_spec_record", False)) or cache is None or S <= 1:
                    return _orig(self_g, inputs, mask=mask, cache=cache)

                qkv = self_g.in_proj_qkv(inputs)
                z = self_g.in_proj_z(inputs).reshape(B, S, self_g.num_v_heads, self_g.head_v_dim)
                b = self_g.in_proj_b(inputs)
                a = self_g.in_proj_a(inputs)

                conv_state = cache[0] if cache[0] is not None else mx.zeros(
                    (B, self_g.conv_kernel_size - 1, self_g.conv_dim), dtype=inputs.dtype
                )
                if mask is not None:
                    qkv = mx.where(mask[..., None], qkv, 0)
                conv_input = mx.concatenate([conv_state, qkv], axis=1)
                n_keep = self_g.conv_kernel_size - 1
                conv_out = nn.silu(self_g.conv1d(conv_input))

                q, k, v = [
                    t.reshape(B, S, h, d)
                    for t, h, d in zip(
                        mx.split(conv_out, [self_g.key_dim, 2 * self_g.key_dim], -1),
                        [self_g.num_k_heads, self_g.num_k_heads, self_g.num_v_heads],
                        [self_g.head_k_dim, self_g.head_k_dim, self_g.head_v_dim],
                    )
                ]
                q, k = normalize_qk(q, k, inv_scale=self_g.head_k_dim**-0.5, eps=1e-6)

                state = cache[1]
                outs: list[mx.array] = []
                hist_conv: list[mx.array] = []
                hist_ssm: list[mx.array] = []
                for t in range(S):
                    m_t = None if mask is None else mask[:, t : t + 1]
                    o_t, state = gated_delta_update(
                        q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1],
                        a[:, t : t + 1], b[:, t : t + 1],
                        self_g.A_log, self_g.dt_bias, state, m_t, use_kernel=True,
                    )
                    outs.append(o_t)
                    hist_conv.append(mx.contiguous(conv_input[:, t + 1 : t + 1 + n_keep, :]))
                    hist_ssm.append(state)

                cache._spec_hist_conv = hist_conv
                cache._spec_hist_ssm = hist_ssm
                cache[0] = hist_conv[-1]
                cache[1] = state
                cache.advance(S)

                out = self_g.norm(mx.concatenate(outs, axis=1), z)
                return self_g.out_proj(out.reshape(B, S, -1))

            _spec_cls_cache[base_cls] = type(f"Spec{base_cls.__name__}", (base_cls,), {"__call__": _spec_gdn_call})

        gdn._spec_record = False
        gdn._spec_patched = True
        gdn.__class__ = _spec_cls_cache[base_cls]
        patched += 1
    return patched


def _set_spec_record(model: Any, enabled: bool) -> None:
    lm = getattr(model, "language_model", None) or getattr(getattr(model, "model", model), "language_model", model)
    for lyr in getattr(lm, "layers", []):
        if getattr(lyr, "is_linear", False):
            lyr.linear_attn._spec_record = bool(enabled)


def _rollback_target_cache(cache: list[Any], *, keep_idx: int, total_steps: int) -> None:
    """O(1) zero-replay rollback of 96-slot KVCache + ArraysCache to step `keep_idx` (`0..total_steps-1`)."""
    n_trim = int(total_steps) - 1 - int(keep_idx)
    if n_trim <= 0:
        return
    for c in cache:
        if c is None:
            continue
        if hasattr(c, "trim") and c.is_trimmable():
            c.trim(n_trim)
        elif hasattr(c, "_spec_hist_conv"):
            c[0] = c._spec_hist_conv[keep_idx]
            c[1] = c._spec_hist_ssm[keep_idx]


def _snapshot_draft_step(cache: list[Any]) -> list[Any]:
    """Zero-copy pointer snapshot of draft model's hybrid cache after one `S=1` step."""
    snap = []
    for c in cache:
        if c is None:
            snap.append(None)
        elif hasattr(c, "trim") and c.is_trimmable():
            snap.append(("kv", int(c.offset)))
        else:
            snap.append(("arr", c[0], c[1]))
    return snap


def _restore_draft_snapshot(cache: list[Any], snap: list[Any]) -> None:
    """O(1) rollback of draft model's hybrid cache to a saved zero-copy snapshot."""
    for c, s in zip(cache, snap):
        if c is None or s is None:
            continue
        if s[0] == "kv":
            n_trim = int(c.offset) - int(s[1])
            if n_trim > 0:
                c.trim(n_trim)
        else:
            c[0], c[1] = s[1], s[2]


def _prefill_backbone_only(model: Any, ids: Sequence[int], cache: list[Any], chunk_size: int = 256) -> None:
    for i in range(0, len(ids), chunk_size):
        sl = ids[i : min(i + chunk_size, len(ids))]
        x_ids = mx.array([list(sl)], dtype=mx.int32)
        m_sub = getattr(model, "model", model)
        lm = getattr(m_sub, "language_model", None) or getattr(model, "language_model", None)
        out = lm(x_ids, cache=cache) if (lm is not None and callable(lm)) else model(x_ids, cache=cache)
        mx.eval(out)


def speculative_generate_greedy(
    target_model: Any,
    draft_model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_tokens: int = 256,
    num_draft_tokens: int = 3,
    eos_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Bit-exact greedy speculative decoding for hybrid GatedDeltaNet + LoopRes R>=2 models."""
    enable_deltanet_spec_snapshots(target_model)
    ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    if eos_ids is None:
        eos_ids = {int(getattr(tokenizer, "eos_token_id", 248044) or 248044), 248044, 248046}

    t_cache = target_model.make_cache()
    d_cache = draft_model.make_cache()
    K = max(1, int(num_draft_tokens))

    t0_pre = time.perf_counter()
    if len(ids) > 1:
        _prefill_backbone_only(target_model, ids[:-1], t_cache)
        _prefill_backbone_only(draft_model, ids[:-1], d_cache)
    t_lg0 = target_model(mx.array([[ids[-1]]], dtype=mx.int32), cache=t_cache)[0, -1, :]
    d_lg0 = draft_model(mx.array([[ids[-1]]], dtype=mx.int32), cache=d_cache)[0, -1, :]
    cur_tok = int(mx.argmax(t_lg0).item())
    mx.eval(d_lg0)
    prefill_s = time.perf_counter() - t0_pre

    if cur_tok in eos_ids:
        return {"text": "", "token_ids": [], "n_tokens": 0, "tok_s": 0.0, "prefill_s": round(prefill_s, 3), "accept_rate": 0.0}

    gen: list[int] = [cur_tok]
    n_drafted, n_accepted, n_cycles = 0, 0, 0
    t0_dec = time.perf_counter()

    while len(gen) < max_tokens:
        k_this = min(K, max_tokens - len(gen))
        draft_toks: list[int] = []
        draft_snaps: list[list[Any]] = []
        d_in = cur_tok
        for _ in range(k_this):
            d_lg = draft_model(mx.array([[d_in]], dtype=mx.int32), cache=d_cache)[0, -1, :]
            d_next = int(mx.argmax(d_lg).item())
            draft_snaps.append(_snapshot_draft_step(d_cache))
            draft_toks.append(d_next)
            d_in = d_next
        n_drafted += k_this
        n_cycles += 1

        verify_ids = [cur_tok] + draft_toks
        _set_spec_record(target_model, True)
        try:
            t_lgs = target_model(mx.array([verify_ids], dtype=mx.int32), cache=t_cache)[0]
            t_preds_mx = mx.argmax(t_lgs, axis=-1)
            mx.eval(t_preds_mx)
        finally:
            _set_spec_record(target_model, False)
        t_preds = [int(x) for x in t_preds_mx.tolist()]

        m = 0
        while m < k_this and t_preds[m] == draft_toks[m]:
            m += 1
        n_accepted += m

        _rollback_target_cache(t_cache, keep_idx=m, total_steps=k_this + 1)
        if m < k_this:
            _restore_draft_snapshot(d_cache, draft_snaps[m])
        else:
            _prefill_backbone_only(draft_model, [draft_toks[-1]], d_cache)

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

    dec_s = max(1e-6, time.perf_counter() - t0_dec)
    return {
        "text": tokenizer.decode(gen, skip_special_tokens=True),
        "token_ids": gen,
        "n_tokens": len(gen),
        "decode_s": round(dec_s, 3),
        "prefill_s": round(prefill_s, 3),
        "tok_s": round(len(gen) / dec_s, 2),
        "accept_rate": round(n_accepted / max(1, n_drafted), 3),
        "mean_toks_per_cycle": round((len(gen) - 1) / max(1, n_cycles), 2),
        "n_cycles": n_cycles,
    }
