# Depends on: __future__, time, typing, numpy, loom.pack.bridge, loom.runtime.qwen35_engine (lazy mlx.core on GPU).
# Provides: `Native397BStreamer` (zero-host O(1) KV+SSM streaming for 5.52 GB LoomCore-Qwen3.5-397B) and `CrossFamily397BStreamer` (1B Host -> 397B `Embed+Delta`/Pure streaming with BPE rewind & SVD low-rank Plato's Key).
"""Incremental KV/SSM-cached Native & Cross-Family streaming decoders for LoomCore-Qwen3.5-397B."""

from __future__ import annotations

import time
from typing import Any, Iterator, Sequence

import numpy as np

from loom.pack.bridge import align_prompt_tokens_by_char, compress_key_svd, token_char_end_map
from loom.runtime.qwen35_engine import Qwen35LoomRuntime


def longest_common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def compute_host_token_delta(prev_ids: Sequence[int], new_ids: Sequence[int]) -> tuple[int, list[int]]:
    lcp = longest_common_prefix_len(prev_ids, new_ids)
    return len(prev_ids) - lcp, list(new_ids[lcp:])


def _decode_utf8_delta(tokenizer: Any, all_ids: Sequence[int], prev_decoded: str) -> tuple[str, str]:
    clean = tokenizer.decode(all_ids).rstrip("\ufffd")
    piece = clean[len(prev_decoded):] if len(clean) >= len(prev_decoded) else ""
    return piece, (clean if piece else prev_decoded)


def _argmax_id(logits_row: Any) -> int:
    if hasattr(logits_row, "item") and not isinstance(logits_row, np.ndarray):
        try:
            import mlx.core as mx

            if isinstance(logits_row, mx.array):
                return int(mx.argmax(logits_row).item())
        except Exception:
            pass
    return int(np.argmax(np.asarray(logits_row)))


def _eos_id_set(tokenizer: Any) -> set[int]:
    out: set[int] = set()
    raw = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw, int):
        out.add(raw)
    elif isinstance(raw, (list, tuple, set)):
        out.update(int(x) for x in raw if x is not None)
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        for tok_s in ("<|im_end|>", "<|endoftext|>"):
            try:
                tid = conv(tok_s)
                if isinstance(tid, int) and tid >= 0:
                    out.add(tid)
            except Exception:
                pass
    return out


class Native397BStreamer:
    """True O(1) incremental KV+SSM-cached streaming decoder for standalone LoomCore-Qwen3.5-397B."""

    def __init__(self, runtime: Qwen35LoomRuntime):
        self.rt = runtime

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        stop_strings: Sequence[str] = (),
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[tuple[int, str]]:
        t0 = time.perf_counter()
        cache = self.rt.make_cache()
        ids = list(self.rt.tokenizer.encode(prompt, add_special_tokens=False))
        logits = self.rt.forward_native(ids, cache=cache)
        tok = _argmax_id(logits[0, -1, :])
        t_first = time.perf_counter()

        all_ids = list(ids)
        prev_dec = self.rt.tokenizer.decode(all_ids)
        eos_ids = _eos_id_set(self.rt.tokenizer)
        acc, n_gen = "", 0
        try:
            for step in range(max_tokens):
                if tok in eos_ids:
                    break
                all_ids.append(tok)
                piece, prev_dec = _decode_utf8_delta(self.rt.tokenizer, all_ids, prev_dec)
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
                logits = self.rt.forward_native([tok], cache=cache)
                tok = _argmax_id(logits[0, -1, :])
        finally:
            t_end = time.perf_counter()
            if stats_out is not None:
                dt = max(1e-6, t_end - t_first)
                stats_out.update({
                    "text": acc,
                    "n_tokens": n_gen,
                    "ttft_ms": round((t_first - t0) * 1000.0, 1),
                    "decode_tok_s": round(max(0, n_gen - 1) / dt, 1) if n_gen > 1 else 0.0,
                    "total_ms": round((t_end - t0) * 1000.0, 1),
                })

    def generate(self, prompt: str, *, max_tokens: int = 128, stop_strings: Sequence[str] = ()) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        for _ in self.stream(prompt, max_tokens=max_tokens, stop_strings=stop_strings, stats_out=stats):
            pass
        return stats


class _TapEarlyStop(Exception):
    pass


class _TapHook:
    def __init__(self, orig_layer: Any, layer_idx: int, sink: dict[int, Any], stop_after: bool):
        self._orig, self._idx, self._sink, self._stop_after = orig_layer, layer_idx, sink, stop_after

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        self._sink[self._idx] = x[0]
        if self._stop_after:
            raise _TapEarlyStop()
        return self._orig(x, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


class CrossFamily397BStreamer:
    """O(1) KV+SSM-cached 1B Host -> LoomCore-Qwen3.5-397B streamer (Emb+Delta/Pure, full or SVD key)."""

    def __init__(
        self,
        runtime: Qwen35LoomRuntime,
        host_model: Any,
        host_tokenizer: Any,
        *,
        W_key: np.ndarray,
        tap_layers: Sequence[int] = (0, 4, 8, 12),
        cut_layer: int = 4,
        mode: str = "emb_delta",
        svd_rank: int | None = None,
        use_mlx: bool = True,
    ):
        self.rt, self.host_m, self.host_tok = runtime, host_model, host_tokenizer
        self.taps = tuple(int(t) for t in tap_layers)
        self.max_tap = max(self.taps)
        self.cut_layer, self.mode, self.use_mlx = int(cut_layer), str(mode), bool(use_mlx)
        self.key_meta: dict[str, Any] = {"mode": self.mode, "svd_rank": svd_rank, "shape": list(W_key.shape)}

        if svd_rank is not None and int(svd_rank) > 0:
            u_r, vt_r, meta = compress_key_svd(W_key, int(svd_rank))
            self.key_meta.update(meta)
            if use_mlx:
                import mlx.core as mx

                self._U, self._Vt = mx.array(u_r, dtype=mx.bfloat16), mx.array(vt_r, dtype=mx.bfloat16)
                mx.eval(self._U, self._Vt)
                self._W = None
            else:
                self._U, self._Vt, self._W = u_r, vt_r, None
        else:
            if use_mlx:
                import mlx.core as mx

                self._W = mx.array(W_key, dtype=mx.bfloat16)
                mx.eval(self._W)
                self._U, self._Vt = None, None
            else:
                self._W, self._U, self._Vt = np.asarray(W_key, dtype=np.float32), None, None

    def project(self, xh: Any) -> Any:
        if self._W is not None:
            return (xh.astype(self._W.dtype) @ self._W) if self.use_mlx else (xh @ self._W)
        return ((xh.astype(self._U.dtype) @ self._U) @ self._Vt) if self.use_mlx else ((xh @ self._U) @ self._Vt)

    def _step_host_taps(self, token_ids: Sequence[int], host_cache: list[Any]) -> Any:
        layers = self.host_m.model.layers
        sink: dict[int, Any] = {}
        saved = {li: layers[li] for li in self.taps}
        for li in self.taps:
            layers[li] = _TapHook(saved[li], li, sink, stop_after=(li == self.max_tap))
        try:
            if self.use_mlx:
                import mlx.core as mx

                inp = mx.array([list(token_ids)], dtype=mx.int32)
            else:
                inp = np.asarray([list(token_ids)], dtype=np.int32)
            self.host_m.model(inp, cache=host_cache)
        except _TapEarlyStop:
            pass
        finally:
            for li, orig in saved.items():
                layers[li] = orig
        if self.use_mlx:
            import mlx.core as mx

            return mx.concatenate([sink[t] for t in self.taps], axis=-1)
        return np.concatenate([sink[t] for t in self.taps], axis=-1)

    def _make_host_cache(self) -> list[Any]:
        if hasattr(self.host_m, "make_cache"):
            return self.host_m.make_cache()
        from mlx_lm.models.cache import make_prompt_cache

        return make_prompt_cache(self.host_m)

    def _trim_host_cache(self, host_cache: list[Any], n_rewind: int) -> None:
        if n_rewind <= 0:
            return
        if hasattr(self.host_m, "trim_cache"):
            self.host_m.trim_cache(host_cache[: self.max_tap], n_rewind)
            return
        from mlx_lm.models.cache import trim_prompt_cache

        trim_prompt_cache(host_cache[: self.max_tap], n_rewind)

    def _compose_h_in(self, proj: Any, donor_ids: Sequence[int]) -> Any:
        return (self.rt.embed_tokens(donor_ids) + proj[None, :, :]) if self.mode == "emb_delta" else proj[None, :, :]

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        stop_strings: Sequence[str] = (),
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[tuple[int, str]]:
        t0 = time.perf_counter()
        host_cache, loom_cache = self._make_host_cache(), self.rt.make_cache()
        h_ids = list(self.host_tok.encode(prompt, add_special_tokens=True))
        d_ids = list(self.rt.tokenizer.encode(prompt, add_special_tokens=False))
        xh = self._step_host_taps(h_ids, host_cache)

        hcm = token_char_end_map(self.host_tok, prompt, h_ids)
        dcm = token_char_end_map(self.rt.tokenizer, prompt, d_ids)
        idx = align_prompt_tokens_by_char(hcm, len(h_ids), dcm, len(d_ids))
        if self.use_mlx:
            import mlx.core as mx

            xh_aligned = xh[mx.array(idx, dtype=mx.int32)]
        else:
            xh_aligned = xh[np.asarray(idx, dtype=np.int32)]

        logits = self.rt.forward_from_cut(self.cut_layer, self._compose_h_in(self.project(xh_aligned), d_ids), cache=loom_cache)
        tok = _argmax_id(logits[0, -1, :])
        t_first = time.perf_counter()

        last_tap, d_all_ids, prev_h_ids = xh[-1:, :], list(d_ids), h_ids
        prev_dec = self.rt.tokenizer.decode(d_all_ids)
        eos_ids = _eos_id_set(self.rt.tokenizer)
        acc, n_gen, n_rewinds = "", 0, 0
        try:
            for step in range(max_tokens):
                if tok in eos_ids:
                    break
                d_all_ids.append(tok)
                piece, prev_dec = _decode_utf8_delta(self.rt.tokenizer, d_all_ids, prev_dec)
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
                    self._trim_host_cache(host_cache, n_rewind)
                    n_rewinds += 1
                if delta_ids:
                    last_tap = self._step_host_taps(delta_ids, host_cache)[-1:, :]
                prev_h_ids = new_h_ids

                h_step = self._compose_h_in(self.project(last_tap), [tok])
                logits = self.rt.forward_from_cut(self.cut_layer, h_step, cache=loom_cache)
                tok = _argmax_id(logits[0, -1, :])
        finally:
            t_end = time.perf_counter()
            if stats_out is not None:
                dt = max(1e-6, t_end - t_first)
                stats_out.update({
                    "text": acc,
                    "n_tokens": n_gen,
                    "ttft_ms": round((t_first - t0) * 1000.0, 1),
                    "decode_tok_s": round(max(0, n_gen - 1) / dt, 1) if n_gen > 1 else 0.0,
                    "total_ms": round((t_end - t0) * 1000.0, 1),
                    "n_rewinds": n_rewinds,
                    "key_meta": self.key_meta,
                })

    def generate(self, prompt: str, *, max_tokens: int = 128, stop_strings: Sequence[str] = ()) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        for _ in self.stream(prompt, max_tokens=max_tokens, stop_strings=stop_strings, stats_out=stats):
            pass
        return stats
