# Depends on: __future__, pathlib, threading, time, typing, numpy, loom.runtime.{arch,auto_pager,catalog,pager,server_protocol} (lazy mlx.core, mlx_lm, loom.pack, loom.runtime.{console,engine} on live GPU use).
# Provides: Round-Trip Co-Processor (`RoundTripCoProcessorStreamer`, `LiveCoProcessorBackend`) keeping an intact dense Instruct host (e.g. Qwen3.5-4B) in charge while auto-paged LoomCore specialist cartridges inject contrastive logit deltas (`z_cart - z_base`).
"""Round-Trip Co-Processor: intact Instruct Host + auto-paged LoomCore specialist cartridges."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from loom.runtime.arch import CoreArchSpec
from loom.runtime.auto_pager import AutoPagingController, PageEvent
from loom.runtime.catalog import HOST_SPECS
from loom.runtime.compat import assess_combo
from loom.runtime.pager import CartridgeLibraryIndex, CartridgePager
from loom.runtime.server_protocol import ChatRequest, format_chat_prompt, serialize_page_event


class _HostTapHook:
    def __init__(self, orig: Any, li: int, sink: dict[int, Any]):
        self._orig, self._li, self._sink = orig, li, sink

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        self._sink[self._li] = x[0]
        return self._orig(x, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


def _host_layers(model: Any) -> list[Any]:
    inner = getattr(model, "model", model)
    return inner.language_model.layers if hasattr(inner, "language_model") else inner.layers


def _eos_id_set(tok: Any) -> set[int]:
    out: set[int] = set()
    raw = getattr(tok, "eos_token_id", None)
    if isinstance(raw, int):
        out.add(raw)
    elif isinstance(raw, (list, tuple, set)):
        out.update(int(x) for x in raw if x is not None)
    conv = getattr(tok, "convert_tokens_to_ids", None)
    if callable(conv):
        for s in ("<|im_end|>", "<|endoftext|>"):
            try:
                tid = conv(s)
                if isinstance(tid, int) and tid >= 0:
                    out.add(tid)
            except Exception:
                pass
    return out


def _drain_focused_mass(ctrl: AutoPagingController, u_start: int, u_end: int) -> np.ndarray:
    """Focus router mass on user-turn content + final intent token (avoids ChatML wrapper dilution)."""
    import mlx.core as mx

    raw: dict[int, list[tuple[Any, Any]]] = {}
    for li, mlp in ctrl._target_layers():
        buf = mlp.drain_telemetry()
        if buf:
            raw[li] = buf
    idx = ctrl.pager.index
    if not raw:
        return np.zeros(idx.n_slots, dtype=np.float32)
    mx.eval(*[x for batches in raw.values() for pair in batches for x in pair])
    flat = np.zeros((idx.num_layers, idx.num_experts), dtype=np.float32)
    for li, batches in raw.items():
        rel = int(li) - idx.layer_start
        if not (0 <= rel < idx.num_layers):
            continue
        inds, scores = batches[-1]
        ii = np.asarray(inds, dtype=np.int64)[0]
        ss = np.asarray(scores.astype(mx.float32), dtype=np.float64)[0]
        t_len = ii.shape[0]
        s0 = min(max(0, u_start), max(0, t_len - 1))
        s1 = min(max(u_end, s0 + 1), t_len)
        acc_u = np.zeros(idx.num_experts, dtype=np.float64)
        np.add.at(acc_u, ii[s0:s1].reshape(-1), ss[s0:s1].reshape(-1))
        acc_u /= max(1, s1 - s0)
        acc_last = np.zeros(idx.num_experts, dtype=np.float64)
        np.add.at(acc_last, ii[-1].reshape(-1), ss[-1].reshape(-1))
        flat[rel] = (0.65 * acc_u + 0.35 * acc_last).astype(np.float32)
    return flat.reshape(-1)


class RoundTripCoProcessorStreamer:
    """Streams intact Host + auto-paged LoomCore specialist co-processor via contrastive logit deltas."""

    def __init__(
        self, host_model: Any, host_tok: Any, runtime: Any, key_dir: Path, controller: AutoPagingController,
        *, alpha_delta: float = 0.70, alpha_cont: float = 0.25, quotient_gate: bool = False,
        dark_layer_rescuer: Any | None = None,
    ) -> None:
        import mlx.core as mx
        from loom.pack.schema import load_loomkey

        self.host_m, self.tok, self.rt, self.ctrl = host_model, host_tok, runtime, controller
        self.layers, self.eos = _host_layers(host_model), _eos_id_set(host_tok)
        self.alpha_delta, self.alpha_cont, self.quotient_gate = float(alpha_delta), float(alpha_cont), bool(quotient_gate)
        self.dark_layer_rescuer = dark_layer_rescuer
        km, karr = load_loomkey(Path(key_dir), preserve_compact=True)
        self.cut_layer = int(km["donor"]["cut_layer"])
        self.taps = tuple(int(t) for t in km["host"]["tap_layers"])
        d_m = int(self.rt.model.args.hidden_size)
        scale = float(karr["W_scale"].reshape(-1)[0]) if "W_scale" in karr else 1.0
        self.W_mx = (mx.array(karr["W_key"], dtype=mx.float32) * scale)[:, : 3 * d_m].astype(mx.bfloat16)
        mx.eval(self.W_mx)

    def _host_step(self, ids: Sequence[int], cache: list[Any], *, capture_taps: bool = True) -> tuple[Any, Any | None]:
        import mlx.core as mx

        if not capture_taps:
            lg = self.host_m(mx.array([list(ids)], dtype=mx.int32), cache=cache)
            return lg[0, -1, :], None
        sink: dict[int, Any] = {}
        saved = {li: self.layers[li] for li in self.taps}
        for li in self.taps:
            self.layers[li] = _HostTapHook(saved[li], li, sink)
        try:
            lg = self.host_m(mx.array([list(ids)], dtype=mx.int32), cache=cache)
        finally:
            for li, orig in saved.items():
                self.layers[li] = orig
        xh = mx.concatenate([sink[li] for li in self.taps], axis=-1)
        return lg[0, -1, :], xh

    def _build_h_in(self, ids: Sequence[int], xh: Any, cache: list[Any]) -> Any:
        import mlx.core as mx
        s3 = self.rt.capture_l00_s3_mx(ids, cache=cache)
        s012 = (xh.astype(self.W_mx.dtype) @ self.W_mx).astype(mx.bfloat16)[None, :, :]
        return mx.concatenate([s012, s3.astype(mx.bfloat16)], axis=-1)

    def _coproc_step(self, ids: Sequence[int], xh: Any, cache: list[Any], offset: int) -> Any:
        return self.rt.forward_from_cut(self.cut_layer, self._build_h_in(ids, xh, cache), cache=cache, offset=offset)[0, -1, :]

    def _coproc_contrastive_step(self, ids: Sequence[int], xh: Any, b_cache: list[Any], c_cache: list[Any], offset: int) -> tuple[Any, Any]:
        h_in = self._build_h_in(ids, xh, c_cache)
        self.rt.set_base_only(True)
        lg_b = self.rt.forward_from_cut(self.cut_layer, h_in, cache=b_cache, offset=offset)[0, -1, :]
        self.rt.set_base_only(False)
        return lg_b, self.rt.forward_from_cut(self.cut_layer, h_in, cache=c_cache, offset=offset)[0, -1, :]

    @staticmethod
    def _log_softmax(x: Any) -> Any:
        import mlx.core as mx

        xf = x.astype(mx.float32)
        return xf - mx.logsumexp(xf, axis=-1, keepdims=True)

    def stream_turn(
        self, prompt: str, *, user_span: tuple[int, int] | None = None, max_tokens: int = 512,
        stop_strings: Sequence[str] = ("<|im_end|>", "<|endoftext|>"), auto_page: bool = True,
        manual_paths: Sequence[Path] | None = None, on_page: Callable[[PageEvent], None] | None = None,
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[tuple[int, str]]:
        import mlx.core as mx

        t0 = t_first = time.perf_counter()
        acc, n_gen, active_doms = "", 0, []
        try:
            ids = list(self.tok.encode(prompt, add_special_tokens=False))
            h_cache = self.host_m.make_cache()
            lg_h0, xh0 = self._host_step(ids, h_cache, capture_taps=True)
            use_coproc, c_cache, b_cache, lp_b0, last_mass, h_in0 = False, None, None, None, None, None
            b_policy: str | None = None
            base_map = self.ctrl.pager.index.base_glue.expert_map if self.ctrl.pager.index.base_glue else None

            if auto_page and len(self.ctrl.pager.index.entries) > 0:
                if self.ctrl.pager.active_domains:
                    self.ctrl.ensure_base_mounted()
                l_cache = self.rt.make_cache()
                b_policy = str(getattr(self.rt, "mounted_meta", {}).get("routing_policy", ""))
                self.ctrl.enable_telemetry(True)
                h_in0 = self._build_h_in(ids, xh0, l_cache)
                lg_b0 = self.rt.forward_from_cut(self.cut_layer, h_in0, cache=l_cache, offset=0)[0, -1, :]
                u0, u1 = user_span if user_span else (0, len(ids))
                mass = _drain_focused_mass(self.ctrl, u0, u1)
                last_mass = mass
                self.ctrl.enable_telemetry(False)
                dec = self.ctrl.pager.observe(mass, is_prefill=True)
                mount_ms = self.ctrl._apply_mount(dec.active_paths) if dec.active_paths else 0.0
                ev = PageEvent(token_step=0, decision=dec, mount_ms=mount_ms, is_prefill=True)
                self.ctrl.events.append(ev)
                if dec.active_domains:
                    if on_page is not None:
                        on_page(ev)
                    active_doms, lp_b0, b_cache = list(dec.active_domains), self._log_softmax(lg_b0), l_cache
                    mx.eval(lp_b0)
                    c_cache = self.rt.make_cache(); c_cache[0] = l_cache[0]; use_coproc = True
            elif manual_paths:
                self.ctrl.ensure_base_mounted()
                l_cache = self.rt.make_cache()
                b_policy = str(getattr(self.rt, "mounted_meta", {}).get("routing_policy", ""))
                h_in0 = self._build_h_in(ids, xh0, l_cache)
                lg_b0 = self.rt.forward_from_cut(self.cut_layer, h_in0, cache=l_cache, offset=0)[0, -1, :]
                lp_b0, b_cache = self._log_softmax(lg_b0), l_cache
                mx.eval(lp_b0)
                self.rt.mount(*manual_paths)
                c_cache = self.rt.make_cache(); c_cache[0] = l_cache[0]
                active_doms = [Path(p).name.split("__")[0] for p in manual_paths if "base_glue" not in Path(p).name]
                use_coproc = True

            if use_coproc and c_cache is not None and h_in0 is not None:
                if self.quotient_gate and hasattr(self.rt, "set_base_subset_map"):
                    self.rt.set_base_subset_map(base_map)
                c_policy = str(getattr(self.rt, "mounted_meta", {}).get("routing_policy", ""))
                if b_policy and c_policy and b_policy != c_policy and hasattr(self.rt, "set_base_only"):
                    b_cache = self.rt.make_cache(); b_cache[0] = c_cache[0]
                    self.rt.set_base_only(True)
                    lp_b0 = self._log_softmax(self.rt.forward_from_cut(self.cut_layer, h_in0, cache=b_cache, offset=0)[0, -1, :])
                    self.rt.set_base_only(False); mx.eval(lp_b0)
                lg_c0 = self.rt.forward_from_cut(self.cut_layer, h_in0, cache=c_cache, offset=0)[0, -1, :]
                lp_h0, lp_c0 = self._log_softmax(lg_h0), self._log_softmax(lg_c0)
                if self.quotient_gate:
                    from loom.runtime.equivariant_bsd_gate import quotient_gate_with_sha_mx
                    comb0, sha0 = quotient_gate_with_sha_mx(lp_h0, lp_c0, lp_b0, alpha_max=self.alpha_delta)
                    if self.dark_layer_rescuer is not None and sha0.get("sha_action") == "page_in_or_fallback" and last_mass is not None:
                        comb0, sha0, rmeta = self.dark_layer_rescuer.try_rescue(self, ids, xh0, lp_h0, lp_b0, comb0, sha0, last_mass)
                        if stats_out is not None:
                            stats_out["dark_layer_rescue"] = rmeta
                    if stats_out is not None:
                        stats_out["sha_gate"] = sha0
                else:
                    comb0 = lp_h0 + self.alpha_delta * (lp_c0 - lp_b0)
                tok = int(mx.argmax(comb0).item())
            else:
                tok = int(mx.argmax(lg_h0).item())
            t_first = time.perf_counter()
            all_ids, prev_dec, off = list(ids), self.tok.decode(ids), len(ids)

            for step in range(max_tokens):
                if tok in self.eos:
                    break
                all_ids.append(tok)
                clean = self.tok.decode(all_ids).rstrip("\ufffd")
                piece = clean[len(prev_dec):] if len(clean) >= len(prev_dec) else ""
                if piece:
                    prev_dec = clean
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
                lg_h, xh = self._host_step([tok], h_cache, capture_taps=use_coproc)
                if use_coproc and c_cache is not None:
                    if self.quotient_gate and b_cache is not None and hasattr(self.rt, "set_base_only"):
                        from loom.runtime.equivariant_bsd_gate import quotient_gate_with_sha_mx
                        lg_b, lg_c = self._coproc_contrastive_step([tok], xh, b_cache, c_cache, offset=off)
                        comb, _ = quotient_gate_with_sha_mx(self._log_softmax(lg_h), self._log_softmax(lg_c), self._log_softmax(lg_b), alpha_max=self.alpha_delta)
                        tok = int(mx.argmax(comb).item())
                    else:
                        lg_c = self._coproc_step([tok], xh, c_cache, offset=off)
                        tok = int(mx.argmax(self._log_softmax(lg_h) + self.alpha_cont * self._log_softmax(lg_c)).item())
                    off += 1
                else:
                    tok = int(mx.argmax(lg_h).item())
        finally:
            if hasattr(self.rt, "set_base_only"):
                self.rt.set_base_only(False)
            self.ctrl.enable_telemetry(False)
            t_end = time.perf_counter()
            if stats_out is not None:
                dt = max(1e-6, t_end - t_first)
                stats_out.update({
                    "text": acc, "n_tokens": n_gen, "ttft_ms": round((t_first - t0) * 1000.0, 1),
                    "decode_tok_s": round(max(0, n_gen - 1) / dt, 1) if n_gen > 1 else 0.0,
                    "total_ms": round((t_end - t0) * 1000.0, 1), "final_active_domains": active_doms,
                })


class LiveCoProcessorBackend:
    """`loom serve` backend pairing an intact Instruct Host with an auto-paged LoomCore Co-Processor."""

    def __init__(
        self, *, core_dir: Path, spec: CoreArchSpec, cart_dirs: Sequence[Path], host_key: str = "qwen35_4b",
        key_dir: Path | None = None, base_glue_dir: Path | None = None, max_active: int = 1,
        bf16_host: bool = False, verify_sha: bool = False, isotypical_beta: float = 0.80, quotient_gate: bool = True,
    ) -> None:
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from loom.pack.quantize import quantize_host_in_memory
        from loom.runtime.console import resolve_local_hf_snapshot
        from loom.runtime.engine import LoomCoreRuntime

        self._mx, self._lock, self.spec = mx, threading.Lock(), spec
        self.host_spec = HOST_SPECS[host_key]
        self.model_id = f"loom-coproc-{self.host_spec.key}+{core_dir.name}"
        self.auto_page, self.active_manual = len(cart_dirs) > 0, []
        self.index = CartridgeLibraryIndex.from_cartridge_dirs(
            cart_dirs, base_glue_dir=base_glue_dir, layer_start=spec.layer_start, num_layers=spec.num_moe_layers, num_experts=spec.num_experts,
        ) if (cart_dirs or base_glue_dir) else CartridgeLibraryIndex([], layer_start=spec.layer_start, num_layers=spec.num_moe_layers, num_experts=spec.num_experts)
        self.pager = CartridgePager(self.index, max_active=max_active, idf_alpha=0.70, mount_threshold=0.055, evict_threshold=0.025, swap_margin=0.015, min_hold_steps=1, secondary_ratio=0.72, isotypical_beta=isotypical_beta)
        if key_dir is None:
            raise FileNotFoundError(f"Missing .loomkey for co-processor host {host_key!r}; pass --key.")
        print(f"[loom serve] Loading Intact Host: {self.host_spec.repo} ...", flush=True)
        host_m, host_tok = mlx_load(resolve_local_hf_snapshot(self.host_spec.repo) or self.host_spec.repo)
        if not bf16_host and self.host_spec.default_q4:
            quantize_host_in_memory(host_m, bits=4, group_size=64)
        mx.eval(host_m.parameters())
        print(f"[loom serve] Loading Co-Processor LoomCore: {core_dir.name} ...", flush=True)
        self.rt = LoomCoreRuntime(core_dir, load_l00_forge=True, verify_sha=verify_sha)
        self.ctrl = AutoPagingController(self.rt, self.pager)
        self.ctrl.ensure_base_mounted()
        self.coproc = RoundTripCoProcessorStreamer(host_m, host_tok, self.rt, key_dir, self.ctrl, alpha_delta=(0.95 if quotient_gate else 0.70), quotient_gate=quotient_gate)
        if len(self.index.entries) > 1:
            from loom.runtime.quotient_routing import calibrate_neutral_coset_mass
            self.pager.set_neutral_baseline(calibrate_neutral_coset_mass(self.coproc, self.ctrl, self._format_chat))
        print(f"[loom serve] Ready ({self.model_id} | mode=roundtrip_coprocessor | carts={len(self.index.entries)} | RAM={mx.get_active_memory()/1e9:.2f} GB)", flush=True)

    def _active_domains(self) -> list[str]:
        return list(self.pager.active_domains) if self.auto_page else list(self.active_manual)

    def status(self) -> dict[str, Any]:
        return {
            "mode": "roundtrip_coprocessor", "arch": self.spec.arch, "model_id": self.model_id,
            "host": self.host_spec.key, "auto_page": self.auto_page, "max_active": self.pager.max_active,
            "pinned_base_glue": self.index.base_glue.domain_id if self.index.base_glue else None,
            "active_cartridges": self._active_domains(), "library_size": len(self.index.entries),
            "memory_gb": round(self._mx.get_active_memory() / 1e9, 3), "peak_memory_gb": round(self._mx.get_peak_memory() / 1e9, 3),
            "recent_events": [serialize_page_event(e) for e in self.ctrl.events[-8:]],
        }

    def list_cartridges(self) -> list[dict[str, Any]]:
        act = set(self._active_domains())
        return [{"domain_id": e.domain_id, "discovery_mechanism": e.discovery_mechanism, "active": e.domain_id in act, "n_distinctive_experts": int(self.index.distinctive_counts[i]), "host_compatibility": assess_combo(self.host_spec.key, self.spec.arch, "coprocessor", e.domain_id)["tier"]} for i, e in enumerate(self.index.entries)]

    def mount_domains(self, domains: Sequence[str]) -> dict[str, Any]:
        with self._lock:
            unknown = [d for d in domains if d not in self.index.domain_to_idx]
            if unknown:
                raise ValueError(f"Unknown cartridge domain(s): {unknown}")
            self.auto_page, self.active_manual = False, list(dict.fromkeys(domains))
            mount_ms = self.ctrl.ensure_base_mounted() if not self.active_manual else 0.0
            return {"active_cartridges": list(self.active_manual), "auto_page": False, "mount_ms": mount_ms}

    def set_autopage(self, enabled: bool, max_active: int | None = None) -> dict[str, Any]:
        with self._lock:
            self.auto_page = bool(enabled)
            if max_active is not None:
                self.pager.max_active = max(1, int(max_active))
            return {"auto_page": self.auto_page, "max_active": self.pager.max_active, "active_cartridges": self._active_domains()}

    def _format_chat(self, messages: Sequence[dict[str, str]]) -> tuple[str, tuple[int, int]]:
        tok = self.coproc.tok
        last_u = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        if callable(getattr(tok, "apply_chat_template", None)) and getattr(tok, "chat_template", None):
            try:
                p = str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False))
            except TypeError:
                p = str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True))
        else:
            p = format_chat_prompt(messages)
        ids, q_ids = list(tok.encode(p, add_special_tokens=False)), (list(tok.encode(last_u, add_special_tokens=False)) if last_u else [])
        for pos in range(len(ids) - len(q_ids), -1, -1) if q_ids else ():
            if ids[pos : pos + len(q_ids)] == q_ids:
                return p, (pos, pos + len(q_ids))
        return p, (0, len(ids))

    def stream_chat(self, req: ChatRequest) -> tuple[Iterator[str], dict[str, Any]]:
        prompt, u_span = self._format_chat(req.messages)
        meta: dict[str, Any] = {"active_cartridges": [], "page_events": [], "prompt_tokens": len(self.coproc.tok.encode(prompt, add_special_tokens=False)), "completion_tokens": 0, "decode_tok_s": 0.0, "ttft_ms": 0.0}

        def _gen() -> Iterator[str]:
            with self._lock:
                use_auto = (self.auto_page if req.auto_page is None else req.auto_page) and (req.mount_domains is None)
                manual_paths: list[Path] | None = None
                if not use_auto:
                    doms = list(req.mount_domains) if req.mount_domains is not None else list(self.active_manual)
                    if doms:
                        manual_paths = ([self.index.base_glue.path] if (self.index.base_glue and self.index.base_glue.path) else []) + [self.index.entries[self.index.domain_to_idx[d]].path for d in doms if d in self.index.domain_to_idx and self.index.entries[self.index.domain_to_idx[d]].path]
                stats: dict[str, Any] = {}
                stops = req.stop or ("<|im_end|>", "<|endoftext|>")
                def _on_page(ev: PageEvent) -> None:
                    ser = serialize_page_event(ev); meta["page_events"].append(ser)
                    print(f"  [COPROC PAGE] +{ser['mounted']} -{ser['evicted']} ({ser['mount_ms']} ms)", flush=True)
                try:
                    for _tok, piece in self.coproc.stream_turn(prompt, user_span=u_span, max_tokens=req.max_tokens, stop_strings=stops, auto_page=use_auto, manual_paths=manual_paths, on_page=_on_page, stats_out=stats):
                        yield piece
                finally:
                    meta.update({"active_cartridges": stats.get("final_active_domains", self._active_domains()), "completion_tokens": int(stats.get("n_tokens", 0)), "decode_tok_s": float(stats.get("decode_tok_s", 0.0)), "ttft_ms": float(stats.get("ttft_ms", 0.0))})

        return _gen(), meta
