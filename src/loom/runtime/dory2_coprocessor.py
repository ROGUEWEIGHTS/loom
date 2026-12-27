# Depends on: __future__, pathlib, threading, time, typing, loom.runtime.{arch,auto_pager,catalog,coprocessor,pager,server_protocol,static_wu} (lazy mlx.core, loom.pack.{bridge,schema}, loom.runtime.{dory2_model,engine} on GPU).
# Provides: `Dory2CoProcessorStreamer` and `LiveDory2CoProcessorBackend` pairing looped Dory 2.0 4B (131K) with auto-paged LoomCore-Qwen4 (248K) via zero-data static W_U `post_norm` residual write-back.
"""Cross-tokenizer Round-Trip Co-Processor for looped NVIDIA Dory 2.0 4B (131K) <-> LoomCore-Qwen4 (248K)."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Sequence

from loom.runtime.arch import CoreArchSpec
from loom.runtime.auto_pager import AutoPagingController, PageEvent
from loom.runtime.catalog import HOST_SPECS
from loom.runtime.compat import assess_combo
from loom.runtime.coprocessor import _drain_focused_mass, _eos_id_set
from loom.runtime.pager import CartridgeLibraryIndex, CartridgePager
from loom.runtime.server_protocol import ChatRequest, serialize_page_event
from loom.runtime.static_wu import incremental_prefix_diff, load_or_build_static_wu_key


def _qwen4_mixed_step(rt: Any, cut_layer: int, h_in: Any, cache: list[Any], offset: int) -> Any:
    import mlx.core as mx

    h = h_in.astype(mx.bfloat16)
    fa_mask = "causal" if h.shape[1] > 1 else None
    for li in range(cut_layer, len(rt.layers)):
        lyr = rt.layers[li]
        h = lyr(h, mask=(None if lyr.is_linear else fa_mask), cache=cache[li], offset=offset)
    return rt.model.hyper_connection_mixer(h)[0, -1, :]


class Dory2CoProcessorStreamer:
    """Fast incremental cross-tokenizer Co-Processor: looped Dory 2.0 4B (131K) + LoomCore-Qwen4 (248K)."""

    def __init__(
        self,
        dory_m: Any,
        dory_tok: Any,
        rt_base: Any,
        rt_cart: Any,
        key_dir: Path,
        ctrl_base: AutoPagingController,
        *,
        alpha_wu: float = 1.35,
        contrast_steps: int = 80,
    ) -> None:
        import mlx.core as mx
        from loom.pack.schema import load_loomkey

        self.dory_m, self.tok = dory_m, dory_tok
        self.rt_base, self.rt_cart, self.ctrl_base = rt_base, rt_cart, ctrl_base
        self.alpha_wu, self.contrast_steps = float(alpha_wu), int(contrast_steps)
        self.eos = _eos_id_set(dory_tok) | {t for s in ("<|eot_id|>", "</s>") if isinstance(t := dory_tok.convert_tokens_to_ids(s), int) and t >= 0}
        self._mounted_cart_key: tuple[str, ...] = ()

        km, karr = load_loomkey(Path(key_dir), preserve_compact=True)
        self.cut_layer = int(km["donor"]["cut_layer"])
        d_m = int(rt_base.model.args.hidden_size)
        scale = float(karr["W_scale"].reshape(-1)[0]) if "W_scale" in karr else 1.0
        self.W_fwd = (mx.array(karr["W_key"], dtype=mx.float32) * scale)[:, : 3 * d_m].astype(mx.bfloat16)
        self.M_wu, self.wu_stats = load_or_build_static_wu_key(dory_m, dory_tok, rt_base, Path(key_dir) / "static_wu_reverse.npz")
        mx.eval(self.W_fwd, self.M_wu)

    def _ensure_cart_mounted(self, paths: Sequence[Path]) -> float:
        key = tuple(str(p) for p in paths)
        if key == self._mounted_cart_key:
            return 0.0
        info = self.rt_cart.mount(*paths) if paths else self.rt_cart.mount()
        self._mounted_cart_key = key
        return float(info.get("mount_ms", 0.0))

    def _stack_taps(self, taps: dict[str, Any]) -> Any:
        import mlx.core as mx

        return mx.concatenate([taps["embed"], taps["post_input"], taps["mid_loop"], taps["post_loop"]], axis=-1)

    def _align_s012(self, plain_full: str, d_ids: list[int], d_taps: Any, q_ids: list[int], start_q: int = 0) -> Any:
        import mlx.core as mx
        from loom.pack.bridge import align_prompt_tokens_by_char, token_char_end_map

        hcm = token_char_end_map(self.tok, plain_full, d_ids)
        dcm = token_char_end_map(self.rt_base.tokenizer, plain_full, q_ids)
        idx = align_prompt_tokens_by_char(hcm, len(d_ids), dcm, len(q_ids))
        idx[-1] = len(d_ids) - 1
        sl = idx[start_q:]
        return (d_taps[mx.array(sl, dtype=mx.int32)].astype(self.W_fwd.dtype) @ self.W_fwd).astype(mx.bfloat16)[None, :, :]

    def _step_qwen(self, rt: Any, q_slice: list[int], s012: Any, cache: list[Any], offset: int) -> Any:
        import mlx.core as mx

        s3 = rt.capture_l00_s3_mx(q_slice, cache=cache)
        return _qwen4_mixed_step(rt, self.cut_layer, mx.concatenate([s012, s3.astype(mx.bfloat16)], axis=-1), cache, offset=offset)

    def stream_turn(
        self,
        chat_prompt: str,
        plain_prompt: str,
        *,
        focus_query: str = "",
        max_tokens: int = 512,
        stop_strings: Sequence[str] = ("<|im_end|>", "<|eot_id|>", "</s>"),
        auto_page: bool = True,
        manual_paths: Sequence[Path] | None = None,
        on_page: Callable[[PageEvent], None] | None = None,
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[tuple[int, str]]:
        import mlx.core as mx

        t0 = time.perf_counter()
        t_first = t0
        acc, n_gen = "", 0
        active_doms: list[str] = []
        try:
            chat_ids = list(self.tok.encode(chat_prompt, add_special_tokens=False))
            d_cache = self.dory_m.make_cache()
            h_pn0, _ = self.dory_m.forward_post_norm(mx.array([chat_ids], dtype=mx.int32), cache=d_cache, capture_taps=False)
            h_pn_last = h_pn0[:, -1:, :]

            plain_p = plain_prompt
            p_ids = list(self.tok.encode(plain_p, add_special_tokens=False))
            p_cache = self.dory_m.make_cache()
            q_ids = list(self.rt_base.tokenizer.encode(plain_p, add_special_tokens=False))
            u_end = max(1, len(q_ids) - 2)
            u_start = 0
            if focus_query:
                fq_ids = list(self.rt_base.tokenizer.encode(focus_query, add_special_tokens=False))
                if fq_ids:
                    u_start = max(0, u_end - len(fq_ids) - 1)
            b_cache = self.rt_base.make_cache()
            c_cache: list[Any] | None = None
            p_taps: Any = None
            use_coproc = False
            mix_b0: Any = None
            s012_0: Any = None

            if (auto_page and len(self.ctrl_base.pager.index.entries) > 0) or manual_paths:
                _, pt0 = self.dory_m.forward_post_norm(mx.array([p_ids], dtype=mx.int32), cache=p_cache, capture_taps=True)
                p_taps = self._stack_taps(pt0)
                s012_0 = self._align_s012(plain_p, p_ids, p_taps, q_ids, start_q=0)
                if auto_page:
                    self.ctrl_base.enable_telemetry(True)
                    mix_b0 = self._step_qwen(self.rt_base, q_ids, s012_0, b_cache, offset=0)
                    mass = _drain_focused_mass(self.ctrl_base, u_start, u_end)
                    self.ctrl_base.enable_telemetry(False)
                    dec = self.ctrl_base.pager.observe(mass, is_prefill=True)
                    mount_ms = self._ensure_cart_mounted(dec.active_paths) if dec.active_paths else 0.0
                    ev = PageEvent(token_step=0, decision=dec, mount_ms=mount_ms, is_prefill=True)
                    self.ctrl_base.events.append(ev)
                    if dec.active_domains:
                        if on_page is not None:
                            on_page(ev)
                        active_doms = list(dec.active_domains)
                        use_coproc = True
                elif manual_paths:
                    mix_b0 = self._step_qwen(self.rt_base, q_ids, s012_0, b_cache, offset=0)
                    self._ensure_cart_mounted(manual_paths)
                    active_doms = [Path(p).name.split("__")[0] for p in manual_paths if "base_glue" not in Path(p).name]
                    use_coproc = True

            last_dh: Any = None
            if use_coproc and s012_0 is not None:
                c_cache = self.rt_cart.make_cache()
                mix_c0 = self._step_qwen(self.rt_cart, q_ids, s012_0, c_cache, offset=0)
                last_dh = (mix_c0 - mix_b0).astype(mx.bfloat16)
                delta = (self.alpha_wu * (last_dh @ self.M_wu)).astype(h_pn_last.dtype)
                tok = int(mx.argmax(self.dory_m.project_logits(h_pn_last + delta[None, None, :])[0, 0, :]).item())
            else:
                tok = int(mx.argmax(self.dory_m.project_logits(h_pn_last)[0, 0, :]).item())
            t_first = time.perf_counter()

            gen_ids: list[int] = []
            prev_dec = ""
            q_prev = list(q_ids)

            for step in range(max_tokens):
                if tok in self.eos:
                    break
                gen_ids.append(tok)
                clean = self.tok.decode(gen_ids, skip_special_tokens=True).rstrip("\ufffd")
                piece = clean[len(prev_dec) :] if len(clean) >= len(prev_dec) else ""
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

                tok_arr = mx.array([[tok]], dtype=mx.int32)
                h_pn, _ = self.dory_m.forward_post_norm(tok_arr, cache=d_cache, capture_taps=False)
                h_pn_last = h_pn[:, -1:, :]

                if use_coproc and c_cache is not None and p_taps is not None and (step + 1) < self.contrast_steps:
                    _, pt_s = self.dory_m.forward_post_norm(tok_arr, cache=p_cache, capture_taps=True)
                    p_ids.append(tok)
                    p_taps = mx.concatenate([p_taps, self._stack_taps(pt_s)], axis=0)
                    plain_cur = plain_p + acc
                    q_new = list(self.rt_base.tokenizer.encode(plain_cur, add_special_tokens=False))
                    kind, off = incremental_prefix_diff(q_prev, q_new)
                    if kind == "append":
                        s012_inc = self._align_s012(plain_cur, p_ids, p_taps, q_new, start_q=off)
                        mb = self._step_qwen(self.rt_base, q_new[off:], s012_inc, b_cache, offset=off)
                        mc = self._step_qwen(self.rt_cart, q_new[off:], s012_inc, c_cache, offset=off)
                        last_dh = (mc - mb).astype(mx.bfloat16)
                        q_prev = q_new
                    elif kind == "resync" and (step + 1) < 64:
                        b_cache, c_cache = self.rt_base.make_cache(), self.rt_cart.make_cache()
                        s012_all = self._align_s012(plain_cur, p_ids, p_taps, q_new, start_q=0)
                        mb = self._step_qwen(self.rt_base, q_new, s012_all, b_cache, offset=0)
                        mc = self._step_qwen(self.rt_cart, q_new, s012_all, c_cache, offset=0)
                        last_dh = (mc - mb).astype(mx.bfloat16)
                        q_prev = q_new
                    elif kind == "resync":
                        last_dh = mx.zeros_like(last_dh)
                        q_prev = q_new
                    a_step = self.alpha_wu if (step + 1) < 64 else (0.5 * self.alpha_wu)
                    delta = (a_step * (last_dh @ self.M_wu)).astype(h_pn_last.dtype)
                    tok = int(mx.argmax(self.dory_m.project_logits(h_pn_last + delta[None, None, :])[0, 0, :]).item())
                else:
                    tok = int(mx.argmax(self.dory_m.project_logits(h_pn_last)[0, 0, :]).item())
        finally:
            self.ctrl_base.enable_telemetry(False)
            t_end = time.perf_counter()
            if stats_out is not None:
                dt = max(1e-6, t_end - t_first)
                stats_out.update({
                    "text": acc, "n_tokens": n_gen,
                    "ttft_ms": round((t_first - t0) * 1000.0, 1),
                    "decode_tok_s": round(max(0, n_gen - 1) / dt, 1) if n_gen > 1 else 0.0,
                    "total_ms": round((t_end - t0) * 1000.0, 1),
                    "final_active_domains": active_doms,
                })


class LiveDory2CoProcessorBackend:
    """`loom serve` backend pairing looped NVIDIA Dory 2.0 4B (131K) + auto-paged LoomCore-Qwen4 (248K)."""

    def __init__(
        self, *, core_dir: Path, spec: CoreArchSpec, cart_dirs: Sequence[Path], host_key: str = "dory2_4b",
        key_dir: Path | None = None, base_glue_dir: Path | None = None, max_active: int = 1,
        bf16_host: bool = False, verify_sha: bool = False,
    ) -> None:
        import mlx.core as mx
        from loom.runtime.dory2_model import load_dory2_host
        from loom.runtime.engine import LoomCoreRuntime

        self._mx, self._lock, self.spec = mx, threading.Lock(), spec
        self.host_spec = HOST_SPECS[host_key]
        self.model_id = f"loom-coproc-{self.host_spec.key}+{core_dir.name}"
        self.auto_page, self.active_manual = len(cart_dirs) > 0, []
        self.index = CartridgeLibraryIndex.from_cartridge_dirs(
            cart_dirs, base_glue_dir=base_glue_dir, layer_start=spec.layer_start, num_layers=spec.num_moe_layers, num_experts=spec.num_experts,
        ) if (cart_dirs or base_glue_dir) else CartridgeLibraryIndex([], layer_start=spec.layer_start, num_layers=spec.num_moe_layers, num_experts=spec.num_experts)
        self.pager = CartridgePager(
            self.index, max_active=max_active, idf_alpha=0.90, mount_threshold=0.055,
            evict_threshold=0.025, swap_margin=0.015, min_hold_steps=1, secondary_ratio=0.72,
        )
        if key_dir is None:
            raise FileNotFoundError(f"Missing .loomkey for co-processor host {host_key!r}; pass --key.")
        print(f"[loom serve] Loading Looped Host: {self.host_spec.repo} ...", flush=True)
        dory_m, dory_tok = load_dory2_host(self.host_spec.repo, loops=4, quantize_q4=(not bf16_host))
        print(f"[loom serve] Loading Dual Co-Processor LoomCore ({core_dir.name}, Base + Specialist) ...", flush=True)
        self.rt_base = LoomCoreRuntime(core_dir, load_l00_forge=True, verify_sha=verify_sha)
        self.rt_cart = LoomCoreRuntime(core_dir, load_l00_forge=True, verify_sha=verify_sha)
        self.ctrl = AutoPagingController(self.rt_base, self.pager)
        self.ctrl.ensure_base_mounted()
        self.coproc = Dory2CoProcessorStreamer(dory_m, dory_tok, self.rt_base, self.rt_cart, key_dir, self.ctrl)
        print(f"[loom serve] Ready ({self.model_id} | mode=dory2_static_wu_coprocessor | carts={len(self.index.entries)} | RAM={mx.get_active_memory()/1e9:.2f} GB)", flush=True)

    def _active_domains(self) -> list[str]:
        return list(self.pager.active_domains) if self.auto_page else list(self.active_manual)

    def status(self) -> dict[str, Any]:
        return {
            "mode": "dory2_static_wu_coprocessor", "arch": self.spec.arch, "model_id": self.model_id,
            "host": self.host_spec.key, "auto_page": self.auto_page, "max_active": self.pager.max_active,
            "pinned_base_glue": self.index.base_glue.domain_id if self.index.base_glue else None,
            "active_cartridges": self._active_domains(), "library_size": len(self.index.entries),
            "memory_gb": round(self._mx.get_active_memory() / 1e9, 3),
            "peak_memory_gb": round(self._mx.get_peak_memory() / 1e9, 3),
            "recent_events": [serialize_page_event(e) for e in self.ctrl.events[-8:]],
        }

    def list_cartridges(self) -> list[dict[str, Any]]:
        act = set(self._active_domains())
        return [{
            "domain_id": e.domain_id, "discovery_mechanism": e.discovery_mechanism,
            "active": e.domain_id in act, "n_distinctive_experts": int(self.index.distinctive_counts[i]),
            "host_compatibility": assess_combo(self.host_spec.key, self.spec.arch, "coprocessor", e.domain_id)["tier"],
        } for i, e in enumerate(self.index.entries)]

    def mount_domains(self, domains: Sequence[str]) -> dict[str, Any]:
        with self._lock:
            unknown = [d for d in domains if d not in self.index.domain_to_idx]
            if unknown:
                raise ValueError(f"Unknown cartridge domain(s): {unknown}")
            self.auto_page, self.active_manual = False, list(dict.fromkeys(domains))
            return {"active_cartridges": list(self.active_manual), "auto_page": False, "mount_ms": 0.0}

    def set_autopage(self, enabled: bool, max_active: int | None = None) -> dict[str, Any]:
        with self._lock:
            self.auto_page = bool(enabled)
            if max_active is not None:
                self.pager.max_active = max(1, int(max_active))
            return {"auto_page": self.auto_page, "max_active": self.pager.max_active, "active_cartridges": self._active_domains()}

    def _format_chat(self, messages: Sequence[dict[str, str]]) -> tuple[str, str, str]:
        tok = self.coproc.tok
        last_u = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        try:
            p = str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False))
        except TypeError:
            p = str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True))
        if p.endswith("</think>"):
            p += "\n\n"
        if len(messages) <= 1:
            plain_p = f"{last_u}\nAnswer:\n"
        else:
            hist = [f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '').strip()}" for m in messages[-5:-1]]
            plain_p = "\n".join(hist) + f"\nUser: {last_u}\nAnswer:\n"
        return p, plain_p, last_u

    def stream_chat(self, req: ChatRequest) -> tuple[Iterator[str], dict[str, Any]]:
        prompt, plain_p, last_u = self._format_chat(req.messages)
        meta: dict[str, Any] = {
            "active_cartridges": [], "page_events": [],
            "prompt_tokens": len(self.coproc.tok.encode(prompt, add_special_tokens=False)),
            "completion_tokens": 0, "decode_tok_s": 0.0, "ttft_ms": 0.0,
        }

        def _gen() -> Iterator[str]:
            with self._lock:
                use_auto = (self.auto_page if req.auto_page is None else req.auto_page) and (req.mount_domains is None)
                manual_paths: list[Path] | None = None
                if not use_auto:
                    doms = list(req.mount_domains) if req.mount_domains is not None else list(self.active_manual)
                    if doms:
                        manual_paths = [self.index.base_glue.path] if (self.index.base_glue and self.index.base_glue.path) else []
                        manual_paths += [self.index.entries[self.index.domain_to_idx[d]].path for d in doms if d in self.index.domain_to_idx and self.index.entries[self.index.domain_to_idx[d]].path]
                stats: dict[str, Any] = {}
                stops = req.stop or ("<|im_end|>", "<|eot_id|>", "</s>")

                def _on_page(ev: PageEvent) -> None:
                    ser = serialize_page_event(ev)
                    meta["page_events"].append(ser)
                    print(f"  [DORY2 PAGE] +{ser['mounted']} -{ser['evicted']} ({ser['mount_ms']} ms)", flush=True)

                try:
                    for _tok, piece in self.coproc.stream_turn(
                        prompt, plain_p, focus_query=last_u, max_tokens=req.max_tokens, stop_strings=stops,
                        auto_page=use_auto, manual_paths=manual_paths, on_page=_on_page, stats_out=stats,
                    ):
                        yield piece
                finally:
                    meta["active_cartridges"] = stats.get("final_active_domains", self._active_domains())
                    meta["completion_tokens"] = int(stats.get("n_tokens", 0))
                    meta["decode_tok_s"] = float(stats.get("decode_tok_s", 0.0))
                    meta["ttft_ms"] = float(stats.get("ttft_ms", 0.0))

        return _gen(), meta
