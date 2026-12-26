# Depends on: __future__, time, pathlib, typing, numpy, mlx.core, mlx_lm.models.cache, loom.pack.{bridge,schema}, loom.runtime.engine.
# Provides: CrossFamilyStreamer (O(1) incremental KV-cached Host + LoomCore streaming decoder with automatic BPE boundary rewind and clean multi-byte UTF-8 output) and stream_host_alone_cached.
"""Incremental KV-cached cross-family streaming decode for Loom."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import mlx.core as mx
import numpy as np

from loom.pack.bridge import align_prompt_tokens_by_char, token_char_end_map
from loom.pack.schema import load_loomkey
from loom.runtime.engine import LoomCoreRuntime


class _TapEarlyStop(Exception):
    pass


class _TapHook:
    def __init__(self, orig_layer: Any, layer_idx: int, sink: dict[int, mx.array], stop_after: bool):
        self._orig, self._idx, self._sink, self._stop_after = orig_layer, layer_idx, sink, stop_after

    def __call__(self, x: mx.array, *args: Any, **kwargs: Any):
        self._sink[self._idx] = x[0]
        if self._stop_after:
            raise _TapEarlyStop()
        return self._orig(x, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


def longest_common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def compute_host_token_delta(prev_ids: Sequence[int], new_ids: Sequence[int]) -> tuple[int, list[int]]:
    lcp = longest_common_prefix_len(prev_ids, new_ids)
    return len(prev_ids) - lcp, list(new_ids[lcp:])


class CrossFamilyStreamer:
    """O(1) KV-cached streaming generator coupling any mlx_lm Host + .loomkey + Standalone LoomCore."""

    def __init__(self, runtime: LoomCoreRuntime, host_model: Any, host_tokenizer: Any, key_dir: Path, *, use_compact_key: bool = True):
        self.rt = runtime
        self.host_m = host_model
        self.host_tok = host_tokenizer
        km, karr = load_loomkey(Path(key_dir), preserve_compact=use_compact_key)
        self.key_manifest = km
        self.cut_layer = int(km["donor"]["cut_layer"])
        self.taps = tuple(int(x) for x in km["host"]["tap_layers"])
        self.max_tap = max(self.taps)

        d_m = int(self.rt.model.args.hidden_size)
        w_np = karr["W_key"]
        scale = float(karr["W_scale"].reshape(-1)[0]) if "W_scale" in karr else 1.0
        if use_compact_key:
            w_mx = mx.array(w_np, dtype=mx.float32) * scale if scale != 1.0 else mx.array(w_np, dtype=mx.float32)
            self.W_mx = w_mx[:, : 3 * d_m].astype(mx.bfloat16)
        else:
            w_f32 = w_np.astype(np.float32) * scale if scale != 1.0 else w_np.astype(np.float32)
            self.W_mx = mx.array(w_f32[:, : 3 * d_m], dtype=mx.float32)
        mx.eval(self.W_mx)

    def _step_host_taps(self, token_ids: Sequence[int], host_cache: list[Any] | None) -> mx.array:
        layers = self.host_m.model.layers
        sink: dict[int, mx.array] = {}
        saved = {li: layers[li] for li in self.taps}
        for li in self.taps:
            layers[li] = _TapHook(saved[li], li, sink, stop_after=(li == self.max_tap))
        try:
            self.host_m.model(mx.array([list(token_ids)], dtype=mx.int32), cache=host_cache)
        except _TapEarlyStop:
            pass
        finally:
            for li, orig in saved.items():
                layers[li] = orig
        return mx.concatenate([sink[t] for t in self.taps], axis=-1)

    def _project_s012(self, xh: mx.array) -> mx.array:
        return (xh.astype(self.W_mx.dtype) @ self.W_mx).astype(mx.bfloat16)

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 48,
        stop_strings: Sequence[str] = ("\n",),
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[tuple[int, str]]:
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

        t0 = time.perf_counter()
        host_cache = make_prompt_cache(self.host_m)
        loom_cache = self.rt.make_cache()

        h_ids = list(self.host_tok.encode(prompt, add_special_tokens=True))
        d_ids = list(self.rt.tokenizer.encode(prompt, add_special_tokens=False))
        xh = self._step_host_taps(h_ids, host_cache)
        s3 = self.rt.capture_l00_s3_mx(d_ids, cache=loom_cache)

        hcm = token_char_end_map(self.host_tok, prompt, h_ids)
        dcm = token_char_end_map(self.rt.tokenizer, prompt, d_ids)
        idx = align_prompt_tokens_by_char(hcm, len(h_ids), dcm, len(d_ids))
        s012 = self._project_s012(xh[mx.array(idx, dtype=mx.int32)])[None, :, :]
        h_in = mx.concatenate([s012, s3.astype(mx.bfloat16)], axis=-1)

        logits = self.rt.forward_from_cut(self.cut_layer, h_in, cache=loom_cache, offset=0)
        tok = int(mx.argmax(logits[0, -1, :]).item())
        t_first = time.perf_counter()

        last_host_tap = xh[-1:, :]
        d_all_ids = list(d_ids)
        prev_decoded = self.rt.tokenizer.decode(d_all_ids)
        prev_h_ids = h_ids
        d_offset = len(d_ids)
        eos = self.rt.tokenizer.eos_token_id
        acc = ""
        n_gen = 0
        n_rewinds = 0

        try:
            for step in range(max_tokens):
                if eos is not None and tok == eos:
                    break
                d_all_ids.append(tok)
                clean_decoded = self.rt.tokenizer.decode(d_all_ids).rstrip("\ufffd")
                piece = clean_decoded[len(prev_decoded) :] if len(clean_decoded) >= len(prev_decoded) else ""
                if piece:
                    prev_decoded = clean_decoded

                hit_stop = next((s for s in stop_strings if s and s in piece and acc), None) if piece else None
                if hit_stop is not None:
                    head = piece.split(hit_stop)[0]
                    if head:
                        acc += head
                        n_gen += 1
                        yield tok, head
                    break

                n_gen += 1
                if piece:
                    acc += piece
                    yield tok, piece
                    if any(s and s in acc for s in stop_strings):
                        break
                if step + 1 >= max_tokens:
                    break

                new_h_ids = list(self.host_tok.encode(prompt + acc, add_special_tokens=True))
                n_rewind, delta_ids = compute_host_token_delta(prev_h_ids, new_h_ids)
                if n_rewind > 0:
                    trim_prompt_cache(host_cache[: self.max_tap], n_rewind)
                    n_rewinds += 1
                if delta_ids:
                    last_host_tap = self._step_host_taps(delta_ids, host_cache)[-1:, :]
                prev_h_ids = new_h_ids

                s3_step = self.rt.capture_l00_s3_mx([tok], cache=loom_cache)
                s012_step = self._project_s012(last_host_tap)[None, :, :]
                logits = self.rt.forward_from_cut(
                    self.cut_layer, mx.concatenate([s012_step, s3_step.astype(mx.bfloat16)], axis=-1),
                    cache=loom_cache, offset=d_offset,
                )
                d_offset += 1
                tok = int(mx.argmax(logits[0, -1, :]).item())
        finally:
            t_end = time.perf_counter()
            if stats_out is not None:
                decode_dt = max(1e-6, t_end - t_first)
                stats_out.update({
                    "text": acc, "n_tokens": n_gen,
                    "ttft_ms": round((t_first - t0) * 1000.0, 1),
                    "decode_tok_s": round(max(0, n_gen - 1) / decode_dt, 1) if n_gen > 1 else 0.0,
                    "total_ms": round((t_end - t0) * 1000.0, 1),
                    "n_rewinds": n_rewinds,
                })

    def generate(self, prompt: str, *, max_tokens: int = 48, stop_strings: Sequence[str] = ("\n",)) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        for _ in self.stream(prompt, max_tokens=max_tokens, stop_strings=stop_strings, stats_out=stats):
            pass
        return stats


def stream_host_alone_cached(
    host_model: Any,
    host_tokenizer: Any,
    prompt: str,
    *,
    max_tokens: int = 48,
    stop_strings: Sequence[str] = ("\n",),
    stats_out: dict[str, Any] | None = None,
) -> Iterator[tuple[int, str]]:
    from mlx_lm.models.cache import make_prompt_cache

    t0 = time.perf_counter()
    cache = make_prompt_cache(host_model)
    ids = list(host_tokenizer.encode(prompt, add_special_tokens=True))
    logits = host_model(mx.array([ids], dtype=mx.int32), cache=cache)
    tok = int(mx.argmax(logits[0, -1, :]).item())
    t_first = time.perf_counter()

    all_ids = list(ids)
    prev_dec = host_tokenizer.decode(all_ids)
    eos = host_tokenizer.eos_token_id
    acc, n_gen = "", 0
    for step in range(max_tokens):
        if eos is not None and tok == eos:
            break
        all_ids.append(tok)
        clean_dec = host_tokenizer.decode(all_ids).rstrip("\ufffd")
        piece = clean_dec[len(prev_dec) :] if len(clean_dec) >= len(prev_dec) else ""
        if piece:
            prev_dec = clean_dec
        hit_stop = next((s for s in stop_strings if s and s in piece and acc), None) if piece else None
        if hit_stop is not None:
            head = piece.split(hit_stop)[0]
            if head:
                acc += head
                n_gen += 1
                yield tok, head
            break
        n_gen += 1
        if piece:
            acc += piece
            yield tok, piece
            if any(s and s in acc for s in stop_strings):
                break
        if step + 1 >= max_tokens:
            break
        logits = host_model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(logits[0, -1, :]).item())

    t_end = time.perf_counter()
    if stats_out is not None:
        decode_dt = max(1e-6, t_end - t_first)
        stats_out.update({
            "text": acc, "n_tokens": n_gen,
            "ttft_ms": round((t_first - t0) * 1000.0, 1),
            "decode_tok_s": round(max(0, n_gen - 1) / decode_dt, 1) if n_gen > 1 else 0.0,
            "total_ms": round((t_end - t0) * 1000.0, 1),
        })
