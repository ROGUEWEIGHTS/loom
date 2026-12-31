# Depends on: __future__, time, typing (lazy mlx.core, loom.native.kv_cache).
# Provides: Live token-by-token streaming MLX generator (`StreamResult`, `stream_generate_native`, `generate_native`) with uniform stop-string/UTF-8 emission, budgeted Silicon Co-Processor injection, Memory B epistemic telemetry, Vision Sensory `prefix_embeds`, pass-selective masks, and graceful interrupt handling.
"""Live token-by-token streaming generator for LoomVResLoopMLX with TTFT, routing, and co-processor telemetry."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Iterator


@dataclass(frozen=True)
class StreamResult:
    """Final telemetry summary produced at the end of a streaming native generation."""

    text: str
    tokens: int
    tok_s: float
    ttft_ms: float
    mean_k: float | None
    stopped_reason: str
    routed_names: tuple[str, ...] | None = None
    coproc_events: tuple[str, ...] = ()


def _trim_stop_delta(prev_text: str, new_text: str, stop_strings: tuple[str, ...]) -> tuple[str, bool]:
    best_idx: int | None = None
    for s in stop_strings:
        if not s:
            continue
        idx = new_text.find(s)
        if idx != -1 and (best_idx is None or idx < best_idx):
            best_idx = idx
    if best_idx is not None:
        cut = new_text[:best_idx]
        return (cut[len(prev_text) :] if len(cut) > len(prev_text) else ""), True
    return new_text[len(prev_text) :], False


def _partial_stop_suffix_len(text: str, stop_strings: tuple[str, ...]) -> int:
    """Return length of longest suffix of `text` that is a prefix of any stop string (zero lag otherwise)."""
    best = 0
    for s in stop_strings:
        max_k = min(len(text), len(s) - 1)
        for k in range(max_k, best, -1):
            if text.endswith(s[:k]):
                best = k
                break
    return best


def _emit_incremental(emitted: str, decoded: str, stop_strings: tuple[str, ...]) -> tuple[str, str, bool]:
    """Uniform stop-string holdback and UTF-8 safe incremental delta for sampled and injected output."""
    safe_dec = decoded.rstrip("\ufffd")
    if stop_strings:
        delta, hit = _trim_stop_delta(emitted, safe_dec, stop_strings)
        if hit:
            return (emitted + delta, delta, True) if delta else (emitted, "", True)
        hold = _partial_stop_suffix_len(safe_dec, stop_strings)
        safe_end = len(safe_dec) - hold
        if safe_end > len(emitted):
            return safe_dec[:safe_end], safe_dec[len(emitted) : safe_end], False
        return emitted, "", False
    if len(safe_dec) > len(emitted):
        return safe_dec, safe_dec[len(emitted) :], False
    return emitted, "", False


def _format_routed_names(model: Any) -> tuple[str, ...] | None:
    carts = getattr(model, "_cartridges", {})
    dec = getattr(model, "last_route_decision", None) if len(carts) > 1 else None
    names = list(dec.active_names) if dec is not None else (list(carts.keys()) if len(carts) == 1 else None)
    if names is None:
        return None
    out: list[str] = []
    for nm in names:
        mod = carts.get(nm)
        in_dec = getattr(mod, "last_decision", None) if mod is not None else None
        if in_dec is not None and hasattr(in_dec, "selected_names"):
            sub = ",".join(in_dec.selected_names) if in_dec.selected_names else "NULL"
            out.append(f"{nm}:{sub}")
        else:
            out.append(nm)
    return tuple(out)


def stream_generate_native(
    model: Any,
    tok: Any,
    prompt: str,
    *,
    k_loops: int = 4,
    max_tokens: int = 160,
    temp: float = 0.0,
    adaptive_halt: Any | None = None,
    stop_strings: tuple[str, ...] = (),
    rep_penalty: float = 1.0,
    prefix_embeds: Any | None = None,
    pass_mask: Any | None = None,
    coprocessors: Any | None = None,
    user_query: str | None = None,
    trigger_prefix: str | None = None,
) -> Iterator[tuple[str, StreamResult | None]]:
    """Yield `(text_delta, None)` per token and a final `("", StreamResult)` when finished."""
    import mlx.core as mx
    from loom.native.kv_cache import VResLoopKVCacheMLX

    if not (rep_penalty >= 1.0 and rep_penalty == rep_penalty and rep_penalty != float("inf")):
        raise ValueError(f"rep_penalty must be a finite number >= 1.0, got {rep_penalty!r}")
    if int(max_tokens) <= 0:
        yield "", StreamResult("", 0, 0.0, 0.0, None, "length", None)
        return
    eos_raw = tok.token_to_id("<eos>")
    eos_id = -1 if eos_raw is None else int(eos_raw)
    enc = tok.encode(prompt)
    ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
    if not ids:
        yield "", StreamResult("", 0, 0.0, 0.0, None, "empty_prompt", None)
        return

    n_limit = int(max_tokens)
    cfg_max_len = getattr(getattr(model, "cfg", None), "max_len", None)
    prefix_n = 0 if prefix_embeds is None else int(prefix_embeds.shape[1])
    k_cache = adaptive_halt.k_max if adaptive_halt is not None else int(k_loops)
    cache = VResLoopKVCacheMLX(n_core=len(model.core), k_loops=k_cache)
    t0 = time.perf_counter()
    logits = model(
        mx.array([ids], dtype=mx.int32),
        k_loops=k_loops,
        cache=cache,
        adaptive_halt=adaptive_halt,
        cartridge_pass_mask=pass_mask,
        prefix_embeds=prefix_embeds,
    )
    mx.eval(logits)
    ttft_ms = 0.0

    loops_hist: list[tuple[int, float]] = []
    if getattr(model, "last_halt_trace", None) is not None:
        loops_hist.append((len(ids), float(model.last_halt_trace.mean_loops)))

    out_ids: list[int] = []
    emitted = ""
    stop_reason = "length"
    active_cones: dict[str, bool] = {}
    cone_scores: dict[str, float] = {}
    coproc_events: list[str] = []
    fired_keys: set[Any] = set()
    mask_next_digits = False
    digit_mask_ids = getattr(coprocessors, "digit_mask_ids", None) if coprocessors is not None else None
    if coprocessors is not None and coprocessors.has_active_cones():
        active_cones, cone_scores = coprocessors.score_prompt(model, tok, user_query if user_query is not None else prompt)
    first_entropy_nats = 0.0
    if active_cones.get("fact", False):
        lg0 = logits[0, -1, :].astype(mx.float32)
        p0 = mx.softmax(lg0, axis=-1)
        first_entropy_nats = float((-mx.sum(p0 * mx.log(mx.maximum(p0, 1e-12)))).item())
    any_trigger_cone = any(active_cones.get(k, False) for k in ("science", "util", "logic", "alu"))
    cur_turn_prefix = trigger_prefix if trigger_prefix is not None else (user_query if user_query is not None else prompt)

    try:
        while len(out_ids) < n_limit:
            rem_out = n_limit - len(out_ids)
            rem_ctx = None if cfg_max_len is None else (int(cfg_max_len) - (prefix_n + len(ids) + len(out_ids)))
            if rem_ctx is not None and rem_ctx <= 0:
                stop_reason = "length"
                break
            max_add = rem_out if rem_ctx is None else min(rem_out, rem_ctx)
            if any_trigger_cone and coprocessors is not None:
                use_uq = (len(out_ids) == 0) and (user_query is not None)
                probe_txt = user_query if use_uq else (cur_turn_prefix + tok.decode(out_ids))
                fkey: Any = "u0" if use_uq else len(probe_txt)
                if fkey not in fired_keys:
                    hit_cp = coprocessors.probe_trigger(probe_txt, active_cones, is_user_query=use_uq, stop_strings=stop_strings)
                    if hit_cp is not None:
                        ckind, inj_txt = hit_cp
                        enc_inj = tok.encode(inj_txt)
                        raw_inj_ids = list(enc_inj.ids) if hasattr(enc_inj, "ids") else list(enc_inj)
                        was_truncated = len(raw_inj_ids) > max_add
                        inj_ids = raw_inj_ids[:max_add]
                        if inj_ids:
                            fired_keys.add(fkey)
                            coproc_events.append(f"{ckind.upper()}({cone_scores.get(ckind, 0.0):.2f})")
                            out_ids.extend(inj_ids)
                            if ttft_ms == 0.0:
                                ttft_ms = (time.perf_counter() - t0) * 1000.0
                            emitted, delta, hit_s = _emit_incremental(emitted, tok.decode(out_ids), stop_strings)
                            if delta:
                                yield delta, None
                            if hit_s:
                                stop_reason = "stop"
                                break
                            if was_truncated:
                                stop_reason = "length"
                                break
                            if use_uq:
                                stop_reason = "coproc"
                                break
                            if len(out_ids) >= n_limit or (cfg_max_len is not None and (prefix_n + len(ids) + len(out_ids)) >= int(cfg_max_len)):
                                stop_reason = "length"
                                break
                            logits = model(
                                mx.array([inj_ids], dtype=mx.int32),
                                k_loops=k_loops,
                                cache=cache,
                                adaptive_halt=adaptive_halt,
                                cartridge_pass_mask=pass_mask,
                            )
                            mx.eval(logits)
                            if getattr(model, "last_halt_trace", None) is not None:
                                loops_hist.append((len(inj_ids), float(model.last_halt_trace.mean_loops)))
                            mask_next_digits = True
                            continue

            last = logits[0, -1, :].astype(mx.float32)
            if mask_next_digits and digit_mask_ids is not None:
                last = last.at[digit_mask_ids].add(-1e9)
                mask_next_digits = False
            if rep_penalty > 1.0 and out_ids:
                recent = mx.array(sorted(set(out_ids[-64:])), dtype=mx.int32)
                vals = last[recent]
                last = last.at[recent].add(mx.where(vals > 0.0, vals / rep_penalty - vals, vals * rep_penalty - vals))
            nxt = int(mx.argmax(last).item()) if temp <= 1e-4 else int(mx.random.categorical(last / temp).item())
            if ttft_ms == 0.0:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if nxt == eos_id:
                stop_reason = "eos"
                break
            out_ids.append(nxt)
            emitted, delta, hit_s = _emit_incremental(emitted, tok.decode(out_ids), stop_strings)
            if delta:
                yield delta, None
            if hit_s:
                stop_reason = "stop"
                break
            if len(out_ids) >= n_limit or (cfg_max_len is not None and (prefix_n + len(ids) + len(out_ids)) >= int(cfg_max_len)):
                break
            logits = model(
                mx.array([[nxt]], dtype=mx.int32),
                k_loops=k_loops,
                cache=cache,
                adaptive_halt=adaptive_halt,
                cartridge_pass_mask=pass_mask,
            )
            mx.eval(logits)
            if getattr(model, "last_halt_trace", None) is not None:
                loops_hist.append((1, float(model.last_halt_trace.mean_loops)))
    except KeyboardInterrupt:
        stop_reason = "interrupted"

    final_full = tok.decode(out_ids).rstrip("\ufffd")
    if stop_strings:
        delta, _ = _trim_stop_delta(emitted, final_full, stop_strings)
        if delta:
            emitted += delta
            yield delta, None
    elif len(final_full) > len(emitted):
        tail = final_full[len(emitted) :]
        emitted = final_full
        yield tail, None

    if coprocessors is not None and active_cones.get("fact", False) and hasattr(coprocessors, "assess_fact_epistemic"):
        ev = coprocessors.assess_fact_epistemic(model, cone_scores.get("fact", 0.0), emitted, entropy_nats=first_entropy_nats)
        if ev:
            coproc_events.append(ev)

    dt = max(1e-6, time.perf_counter() - t0)
    tot_w = sum(n for n, _ in loops_hist)
    mean_k = round(sum(n * k for n, k in loops_hist) / tot_w, 3) if tot_w > 0 else None
    res = StreamResult(
        text=emitted,
        tokens=len(out_ids),
        tok_s=round(len(out_ids) / dt, 1),
        ttft_ms=round(ttft_ms, 1),
        mean_k=mean_k,
        stopped_reason=stop_reason,
        routed_names=_format_routed_names(model),
        coproc_events=tuple(coproc_events),
    )
    yield "", res


def generate_native(model: Any, tok: Any, prompt: str, **kwargs: Any) -> StreamResult:
    """Non-streaming convenience wrapper returning the final `StreamResult`."""
    final: StreamResult | None = None
    for _, res in stream_generate_native(model, tok, prompt, **kwargs):
        if res is not None:
            final = res
    assert final is not None
    return final
