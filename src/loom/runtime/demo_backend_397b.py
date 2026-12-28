# Depends on: __future__, gc, json, pathlib, time, typing, loom.runtime.{catalog,demo_backends,demo_scenarios,demo_ui} (lazy mlx.core, mlx_lm, loom.pack, loom.runtime.{console,equivariant_bsd_gate,qwen35_engine}).
# Provides: `Qwen35CoprocDemoEngine` — live pure-MLX Zero-Key 4B/9B + 5.52 GB LoomCore-Qwen3.5-397B X-Ray Co-Processor engine with pinned Hodge H^1 Base-Glue and zero-copy dynamic specialist hot-swap.
"""Live pure-MLX Zero-Key 4B/9B + LoomCore-Qwen3.5-397B X-Ray Co-Processor demo engine."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time
from typing import Any, Iterator

from loom.runtime.catalog import HOST_SPECS, default_loom_dir
from loom.runtime.demo_backends import (
    collect_eos_ids,
    decode_delta,
    find_core_dir,
    format_demo_prompt,
    log_softmax_mx,
    scan_cart_dirs,
    stream_host_mlx,
)
from loom.runtime.demo_scenarios import DemoAct
from loom.runtime.demo_ui import TokenTrace, host_total_ram_gb


class Qwen35CoprocDemoEngine:
    """Live pure-MLX Zero-Key 4B/9B + 5.52 GB LoomCore-Qwen3.5-397B X-Ray Co-Processor engine."""

    def __init__(
        self, *, models_dir: Path | None, core_dir: Path | None, base_glue: Path | None,
        carts_dir: Path | None, host_key: str = "qwen35_4b", host_path: Path | None = None,
        bf16_host: bool = False, alpha_max: float = 0.75,
    ) -> None:
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from loom.pack.quantize import quantize_host_in_memory
        from loom.runtime.console import resolve_local_hf_snapshot
        from loom.runtime.qwen35_engine import Qwen35LoomRuntime

        self._mx, self.simulated, self.alpha_max = mx, False, float(alpha_max)
        self.total_ram_gb = host_total_ram_gb()
        root = Path(models_dir).expanduser() if models_dir else default_loom_dir()
        c_dir = find_core_dir(root, ("LoomCore-Qwen3.5-397B",), core_dir)
        glue_found, carts = scan_cart_dirs([p for p in (carts_dir, root) if p is not None])
        self.base_glue = Path(base_glue).expanduser() if base_glue else glue_found
        self.carts, self.available_domains = carts, set(carts.keys())
        if self.base_glue is None:
            raise FileNotFoundError("Missing 397B Hodge H^1 Base-Glue cartridge. Pass --base-glue or --carts-dir.")

        if host_path is not None:
            self.host_m, self.tok = mlx_load(str(Path(host_path).expanduser()))
            self.host_label = Path(host_path).name
        else:
            hspec = HOST_SPECS[host_key]
            self.host_m, self.tok = mlx_load(resolve_local_hf_snapshot(hspec.repo) or hspec.repo)
            if hspec.default_q4 and not bf16_host:
                quantize_host_in_memory(self.host_m, bits=4, group_size=64)
            mx.eval(self.host_m.parameters())
            short_host = hspec.display_name.split(" ", 1)[-1] if hspec.display_name.startswith(("Alibaba ", "AllenAI ", "Google ", "NVIDIA ", "HuggingFace ")) else hspec.display_name
            self.host_label = f"{short_host} ({'BF16' if bf16_host else 'Q4'})"
        self.core_label = c_dir.name
        self.eos = collect_eos_ids(self.tok)

        self.rt = Qwen35LoomRuntime(c_dir, routing_policy="shrinkage_renorm")
        self.glue_meta = self.rt.mount(self.base_glue, auto_routing_policy=False)
        self._apply_policy("shrinkage_renorm")
        self._saved_dyn_luts: dict[int, Any] = {}
        gc.collect(); mx.clear_cache(); mx.reset_peak_memory()

    def _apply_policy(self, policy: str) -> None:
        for lyr in self.rt.model.model.layers:
            lyr.mlp.routing_policy, lyr.mlp.shrinkage_lam, lyr.mlp.shrinkage_max_gain = policy, 0.15, 1.6

    def _set_spec_enabled(self, enabled: bool) -> None:
        layers = self.rt.model.model.layers
        if not enabled and not self._saved_dyn_luts:
            for li, lyr in enumerate(layers):
                if lyr.mlp._dyn_lut is not None:
                    self._saved_dyn_luts[li], lyr.mlp._dyn_lut = lyr.mlp._dyn_lut, None
        elif enabled and self._saved_dyn_luts:
            for li, lut in self._saved_dyn_luts.items():
                layers[li].mlp._dyn_lut = lut
            self._saved_dyn_luts.clear()

    def ram_gb(self) -> tuple[float, float]:
        return round(self._mx.get_active_memory() / (1024 ** 3), 2), round(self._mx.get_peak_memory() / (1024 ** 3), 2)

    def mount_domain(self, domain: str | None, *, is_ctrl: bool = False) -> dict[str, Any]:
        mx = self._mx
        t0 = time.perf_counter()
        self._set_spec_enabled(True)
        self._saved_dyn_luts.clear()
        self.rt.core.unmount_dynamic()
        if not domain or domain not in self.carts:
            return {"domain": None, "union_k": int(self.glue_meta.get("union_k", 0)), "mount_ms": 0.0, "is_ctrl": is_ctrl}
        cd = self.carts[domain]
        m = json.loads((cd / "manifest.json").read_text(encoding="utf-8"))
        sf = mx.load(str(cd / "experts.safetensors"))
        spec_k = 0
        for l_str, eids in m["expert_map"].items():
            li = int(l_str)
            clean = [int(e) for e in eids]
            if not clean:
                continue
            spec_k += len(clean)
            projs = {p: (sf[f"L{li}_{p}_weight"], sf[f"L{li}_{p}_scales"], sf[f"L{li}_{p}_biases"]) for p in ("gate_proj", "up_proj", "down_proj")}
            self.rt.model.model.layers[li].mlp.mount_dynamic(clean, projs)
            mx.eval(*[t for tup in projs.values() for t in tup])
        del sf
        self._apply_policy("shrinkage_renorm")
        gc.collect(); mx.clear_cache()
        return {"domain": domain, "union_k": int(self.glue_meta.get("union_k", 0)) + spec_k, "mount_ms": round((time.perf_counter() - t0) * 1000.0, 1), "is_ctrl": is_ctrl}

    def stream_host(self, act: DemoAct, *, stats_out: dict[str, Any]) -> Iterator[TokenTrace]:
        yield from stream_host_mlx(self.host_m, self.tok, self.eos, act, stats_out=stats_out)

    def stream_coproc(self, act: DemoAct, *, is_ctrl: bool, stats_out: dict[str, Any]) -> Iterator[TokenTrace]:
        from loom.runtime.equivariant_bsd_gate import quotient_gate_with_sha_mx

        mx = self._mx
        t0 = time.perf_counter()
        prompt = format_demo_prompt(self.tok, act.prompt, use_chat_template=act.use_chat_template)
        ids = list(self.tok.encode(prompt, add_special_tokens=False))
        h_cache, b_cache, c_cache = self.host_m.make_cache(), self.rt.make_cache(), self.rt.make_cache()
        pending_397b: list[int] = []

        def _step_once(step_ids: list[int], *, allow_bypass: bool) -> tuple[int, TokenTrace]:
            nonlocal pending_397b
            lg_h = self.host_m(mx.array([step_ids], dtype=mx.int32), cache=h_cache)[0, -1, :]
            lp_h = log_softmax_mx(lg_h)
            host_top = int(mx.argmax(lp_h).item())
            p_max = float(mx.exp(mx.max(lp_h)).item())
            if allow_bypass and p_max >= 0.94:
                pending_397b.extend(step_ids)
                return host_top, TokenTrace(piece="", host_p_max=p_max, bypassed=True)
            run_ids = pending_397b + step_ids
            pending_397b = []
            self._set_spec_enabled(False)
            lg_b = self.rt.forward_native(run_ids, cache=b_cache)[0, -1, :]
            self._set_spec_enabled(True)
            lg_c = self.rt.forward_native(run_ids, cache=c_cache)[0, -1, :]
            comb, sha = quotient_gate_with_sha_mx(lp_h, log_softmax_mx(lg_c), log_softmax_mx(lg_b), alpha_max=self.alpha_max)
            final_top = int(mx.argmax(comb).item())
            return final_top, TokenTrace(
                piece="", kl_surge=float(sha["kl_surge"]), alpha_eff=float(sha["alpha_eff"]),
                sha_score=float(sha["sha_score"]), sha_action=str(sha["sha_action"]),
                host_p_max=float(sha["host_p_max"]), overridden=(final_top != host_top),
            )

        tok, tr = _step_once(ids, allow_bypass=False)
        t_first = time.perf_counter()
        all_ids, prev, acc, n_gen = list(ids), self.tok.decode(ids), "", 0
        try:
            for step in range(act.max_tokens):
                if tok in self.eos:
                    break
                all_ids.append(tok)
                piece, prev = decode_delta(self.tok, all_ids, prev)
                n_gen += 1
                if piece:
                    acc += piece
                    tr.piece = piece
                    dt = max(1e-6, time.perf_counter() - t_first)
                    stats_out.update({"ttft_ms": round((t_first - t0) * 1000.0, 1), "decode_tok_s": round(max(1, n_gen - 1) / dt, 1) if n_gen > 1 else 0.0, "text": acc.strip()})
                    yield tr
                    if "\n" in acc and n_gen >= 3:
                        break
                if step + 1 >= act.max_tokens:
                    break
                tok, tr = _step_once([tok], allow_bypass=True)
        finally:
            self._set_spec_enabled(True)
            stats_out.setdefault("text", acc.strip())
