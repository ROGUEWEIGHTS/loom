# Depends on: __future__, dataclasses, time, typing, numpy, loom.runtime.pager (lazy mlx.core, loom.pack.bridge, loom.runtime.streamer on live MLX streaming).
# Provides: Pure-CPU `topk_to_flat_mass`, `AutoPagingController` (runtime-agnostic router-telemetry -> CartridgePager -> hot-swap bridge with optional static `scry` lookahead), and `AutoPagingStreamer` (mid-conversation automatic delta cartridge paging without losing KV/SSM cache).
"""Runtime-agnostic Auto-Paging Controller and mid-stream automatic Cartridge Paging wrapper."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from loom.runtime.pager import CartridgePager, PageDecision, apply_scry_lookahead


@dataclass(frozen=True)
class PageEvent:
    """Recorded paging event with decision details and live mount latency."""

    token_step: int
    decision: PageDecision
    mount_ms: float
    is_prefill: bool


def topk_to_flat_mass(
    layer_topk: Mapping[int, Sequence[tuple[np.ndarray, np.ndarray]]],
    *,
    layer_start: int,
    num_layers: int,
    num_experts: int,
) -> np.ndarray:
    """Convert per-layer top-k `(inds, scores)` batches into flat layer-averaged router mass `(L * E,)`."""
    flat = np.zeros((num_layers, num_experts), dtype=np.float32)
    for li, batches in layer_topk.items():
        rel = int(li) - layer_start
        if not (0 <= rel < num_layers) or not batches:
            continue
        acc = np.zeros(num_experts, dtype=np.float64)
        n_toks = 0
        for inds_raw, scores_raw in batches:
            inds = np.asarray(inds_raw, dtype=np.int64)
            scores = np.asarray(scores_raw, dtype=np.float64)
            if inds.size == 0:
                continue
            k = inds.shape[-1]
            n_toks += inds.size // max(k, 1)
            np.add.at(acc, inds.reshape(-1), scores.reshape(-1))
        if n_toks > 0:
            flat[rel] = (acc / float(n_toks)).astype(np.float32)
    return flat.reshape(-1)


def _eval_and_convert_topk(
    raw_by_layer: Mapping[int, Sequence[tuple[Any, Any]]],
) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    to_eval: list[Any] = []
    for batches in raw_by_layer.values():
        for inds, scores in batches:
            if not isinstance(inds, np.ndarray):
                to_eval.append(inds)
            if not isinstance(scores, np.ndarray):
                to_eval.append(scores)
    if to_eval:
        import mlx.core as mx

        mx.eval(*to_eval)
    out: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for li, batches in raw_by_layer.items():
        conv: list[tuple[np.ndarray, np.ndarray]] = []
        for inds, scores in batches:
            if not isinstance(scores, np.ndarray) and hasattr(scores, "astype"):
                import mlx.core as mx

                scores = scores.astype(mx.float32)
            conv.append((np.asarray(inds, dtype=np.int32), np.asarray(scores, dtype=np.float32)))
        out[int(li)] = conv
    return out


class AutoPagingController:
    """Connects any `LoomCore` runtime's router telemetry to `CartridgePager` + automatic `mount()`."""

    def __init__(
        self,
        runtime: Any,
        pager: CartridgePager,
        *,
        scry_edges: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        lookahead_gamma: float = 0.0,
        mount_fn: Callable[[Sequence[Any]], dict[str, Any]] | None = None,
    ):
        self.rt = runtime
        self.pager = pager
        self.scry_edges = scry_edges
        self.lookahead_gamma = float(lookahead_gamma)
        self._mount_fn = mount_fn
        self.events: list[PageEvent] = []

    def _target_layers(self) -> list[tuple[int, Any]]:
        layers = getattr(self.rt, "layers", None)
        if layers is None and hasattr(self.rt, "model") and hasattr(self.rt.model, "model"):
            layers = self.rt.model.model.layers
        if layers is None:
            return []
        idx = self.pager.index
        out = []
        for li in range(idx.layer_start, min(idx.layer_start + idx.num_layers, len(layers))):
            mlp = getattr(layers[li], "mlp", None)
            if mlp is not None and hasattr(mlp, "set_telemetry"):
                out.append((li, mlp))
        return out

    def enable_telemetry(self, enabled: bool = True) -> int:
        targets = self._target_layers()
        for _, mlp in targets:
            mlp.set_telemetry(enabled)
        return len(targets)

    def drain_flat_mass(self) -> np.ndarray:
        raw: dict[int, list[tuple[Any, Any]]] = {}
        for li, mlp in self._target_layers():
            buf = mlp.drain_telemetry()
            if buf:
                raw[li] = buf
        idx = self.pager.index
        if not raw:
            return np.zeros(idx.n_slots, dtype=np.float32)
        np_topk = _eval_and_convert_topk(raw)
        mass = topk_to_flat_mass(
            np_topk,
            layer_start=idx.layer_start,
            num_layers=idx.num_layers,
            num_experts=idx.num_experts,
        )
        if self.scry_edges is not None and self.lookahead_gamma > 0.0:
            src, dst, w = self.scry_edges
            mass = apply_scry_lookahead(mass, src, dst, w, gamma=self.lookahead_gamma)
        return mass

    def _apply_mount(self, paths: Sequence[Any]) -> float:
        t0 = time.perf_counter()
        if self._mount_fn is not None:
            self._mount_fn(paths)
        elif paths:
            self.rt.mount(*paths)
        else:
            self.rt.unmount()
        return round((time.perf_counter() - t0) * 1000.0, 2)

    def step_from_mass(
        self,
        mass_flat: np.ndarray,
        *,
        token_step: int = 0,
        is_prefill: bool = False,
        apply_mount: bool = True,
    ) -> PageEvent:
        if self.scry_edges is not None and self.lookahead_gamma > 0.0:
            src, dst, w = self.scry_edges
            mass_flat = apply_scry_lookahead(mass_flat, src, dst, w, gamma=self.lookahead_gamma)
        dec = self.pager.observe(mass_flat, is_prefill=is_prefill)
        mount_ms = self._apply_mount(dec.active_paths) if (apply_mount and dec.changed) else 0.0
        ev = PageEvent(token_step=int(token_step), decision=dec, mount_ms=mount_ms, is_prefill=bool(is_prefill))
        self.events.append(ev)
        return ev

    def step_from_telemetry(
        self,
        *,
        token_step: int = 0,
        is_prefill: bool = False,
        apply_mount: bool = True,
        force_mount: bool = False,
    ) -> PageEvent:
        mass = self.drain_flat_mass()
        dec = self.pager.observe(mass, is_prefill=is_prefill)
        need_mount = apply_mount and (dec.changed or force_mount)
        mount_ms = self._apply_mount(dec.active_paths) if need_mount else 0.0
        ev = PageEvent(token_step=int(token_step), decision=dec, mount_ms=mount_ms, is_prefill=bool(is_prefill))
        self.events.append(ev)
        return ev

    def ensure_base_mounted(self) -> float:
        """Mount pinned Base-Glue alone (or unmount all specialists if no Base-Glue) for unbiased probing."""
        bg = self.pager.index.base_glue
        if bg is None or bg.path is None:
            return self._apply_mount(())
        return self._apply_mount((bg.path,))


class AutoPagingStreamer:
    """Wraps `CrossFamilyStreamer` to auto-page `.loomcart/` deltas on prefill & every `page_every` tokens."""

    def __init__(
        self,
        streamer: Any,
        controller: AutoPagingController,
        *,
        page_every: int = 16,
        reprefill_on_mount: bool = True,
    ):
        self.streamer = streamer
        self.ctrl = controller
        self.page_every = max(1, int(page_every))
        self.reprefill_on_mount = bool(reprefill_on_mount)

    def stream_turn(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        stop_strings: Sequence[str] = ("\n",),
        on_page: Callable[[PageEvent], None] | None = None,
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[tuple[int, str]]:
        """Stream a turn with automatic prefill cartridge discovery + mid-stream chunk paging."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from loom.pack.bridge import align_prompt_tokens_by_char, token_char_end_map
        from loom.runtime.streamer import compute_host_token_delta

        st = self.streamer
        rt = st.rt
        t0 = time.perf_counter()
        t_first = t0
        acc = ""
        n_gen = 0
        self.ctrl.enable_telemetry(True)
        n_swaps = 0
        total_mount_ms = 0.0

        try:
            host_cache = make_prompt_cache(st.host_m)
            loom_cache = rt.make_cache()
            h_ids = list(st.host_tok.encode(prompt, add_special_tokens=True))
            d_ids = list(rt.tokenizer.encode(prompt, add_special_tokens=False))
            xh = st._step_host_taps(h_ids, host_cache)
            s3 = rt.capture_l00_s3_mx(d_ids, cache=loom_cache)
            hcm = token_char_end_map(st.host_tok, prompt, h_ids)
            dcm = token_char_end_map(rt.tokenizer, prompt, d_ids)
            idx = align_prompt_tokens_by_char(hcm, len(h_ids), dcm, len(d_ids))
            s012 = st._project_s012(xh[mx.array(idx, dtype=mx.int32)])[None, :, :]
            h_in = mx.concatenate([s012, s3.astype(mx.bfloat16)], axis=-1)

            # Probe prefill on neutral Base-Glue/bare OS (cures sticky previous-turn specialist feedback)
            cleared_for_probe = bool(self.ctrl.pager.active_domains)
            if cleared_for_probe:
                self.ctrl.ensure_base_mounted()

            logits = rt.forward_from_cut(st.cut_layer, h_in, cache=loom_cache, offset=0)
            ev0 = self.ctrl.step_from_telemetry(
                token_step=0,
                is_prefill=True,
                apply_mount=True,
                force_mount=cleared_for_probe and bool(self.ctrl.pager.index.entries),
            )
            if ev0.decision.changed or (cleared_for_probe and bool(ev0.decision.active_domains)):
                n_swaps += 1
                total_mount_ms += ev0.mount_ms
                if on_page is not None:
                    on_page(ev0)
                if self.reprefill_on_mount:
                    fresh_cache = rt.make_cache()
                    fresh_cache[0] = loom_cache[0]
                    loom_cache = fresh_cache
                    logits = rt.forward_from_cut(st.cut_layer, h_in, cache=loom_cache, offset=0)
                    self.ctrl.drain_flat_mass()

            tok = int(mx.argmax(logits[0, -1, :]).item())
            t_first = time.perf_counter()

            last_host_tap = xh[-1:, :]
            d_all_ids = list(d_ids)
            prev_decoded = rt.tokenizer.decode(d_all_ids)
            prev_h_ids = h_ids
            d_offset = len(d_ids)
            eos = rt.tokenizer.eos_token_id
            acc = ""
            n_gen = 0

            for step in range(max_tokens):
                if eos is not None and tok == eos:
                    break
                d_all_ids.append(tok)
                clean_dec = rt.tokenizer.decode(d_all_ids).rstrip("\ufffd")
                piece = clean_dec[len(prev_decoded):] if len(clean_dec) >= len(prev_decoded) else ""
                if piece:
                    prev_decoded = clean_dec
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

                if n_gen % self.page_every == 0:
                    ev = self.ctrl.step_from_telemetry(token_step=n_gen, is_prefill=False, apply_mount=True)
                    if ev.decision.changed:
                        n_swaps += 1
                        total_mount_ms += ev.mount_ms
                        if on_page is not None:
                            on_page(ev)

                new_h_ids = list(st.host_tok.encode(prompt + acc, add_special_tokens=True))
                n_rewind, delta_ids = compute_host_token_delta(prev_h_ids, new_h_ids)
                if n_rewind > 0:
                    trim_prompt_cache(host_cache[: st.max_tap], n_rewind)
                if delta_ids:
                    last_host_tap = st._step_host_taps(delta_ids, host_cache)[-1:, :]
                prev_h_ids = new_h_ids

                s3_step = rt.capture_l00_s3_mx([tok], cache=loom_cache)
                s012_step = st._project_s012(last_host_tap)[None, :, :]
                h_step = mx.concatenate([s012_step, s3_step.astype(mx.bfloat16)], axis=-1)
                logits = rt.forward_from_cut(st.cut_layer, h_step, cache=loom_cache, offset=d_offset)
                d_offset += 1
                tok = int(mx.argmax(logits[0, -1, :]).item())
        finally:
            self.ctrl.enable_telemetry(False)
            t_end = time.perf_counter()
            if stats_out is not None:
                decode_dt = max(1e-6, t_end - t_first)
                stats_out.update({
                    "text": acc,
                    "n_tokens": n_gen,
                    "ttft_ms": round((t_first - t0) * 1000.0, 1),
                    "decode_tok_s": round(max(0, n_gen - 1) / decode_dt, 1) if n_gen > 1 else 0.0,
                    "total_ms": round((t_end - t0) * 1000.0, 1),
                    "n_swaps": n_swaps,
                    "total_mount_ms": round(total_mount_ms, 2),
                    "final_active_domains": list(self.ctrl.pager.active_domains),
                })
