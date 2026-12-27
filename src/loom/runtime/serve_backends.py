# Depends on: __future__, json, pathlib, threading, typing, numpy, loom.runtime.{arch,auto_pager,catalog,nvme_store,pager,server_protocol} (lazy MLX & engines on live GPU use).
# Provides: Multi-donor live MLX backends for `loom serve`: `LiveLoomBackend` (Qwen4 4-bus), `LiveQwen35Backend` (5.52 GB Qwen3.5-397B with SVD keys, Auto-Paging, and optional live `os.pread` Prompt-Compiled NVMe Dynamic Expert Paging), and `create_live_backend` auto-dispatcher.
"""Multi-donor live MLX backends (`Qwen4` + `Qwen3.5-397B` + NVMe Dynamic Paging) for `loom serve`."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Iterator, Sequence

import numpy as np

from loom.runtime.arch import CoreArchSpec, detect_core_arch
from loom.runtime.auto_pager import AutoPagingController, AutoPagingStreamer
from loom.runtime.catalog import HOST_SPECS, discover_loom_assets
from loom.runtime.nvme_store import PromptCompiledExpertPager, RawSafetensorsExpertStore
from loom.runtime.pager import CartridgeLibraryIndex, CartridgePager
from loom.runtime.server_protocol import ChatRequest, format_chat_prompt, serialize_page_event


def load_sparse_scry_edges(npz_path: Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load sparse static `scry` cross-layer edges `(src, dst, weight)` if present."""
    if npz_path is None or not Path(npz_path).is_file():
        return None
    z = np.load(npz_path, allow_pickle=False)
    for ks in (("fwd_src", "fwd_dst", "fwd_w"), ("edge_src", "edge_dst", "edge_weight")):
        if all(k in z.files for k in ks):
            return z[ks[0]].astype(np.int64), z[ks[1]].astype(np.int64), z[ks[2]].astype(np.float32)
    return None


def _build_index_or_empty(
    cart_dirs: Sequence[Path],
    spec: CoreArchSpec,
    base_glue_dir: Path | None,
) -> CartridgeLibraryIndex:
    if cart_dirs or base_glue_dir is not None:
        return CartridgeLibraryIndex.from_cartridge_dirs(
            cart_dirs,
            base_glue_dir=base_glue_dir,
            layer_start=spec.layer_start,
            num_layers=spec.num_moe_layers,
            num_experts=spec.num_experts,
        )
    return CartridgeLibraryIndex([], layer_start=spec.layer_start, num_layers=spec.num_moe_layers, num_experts=spec.num_experts)


class _BaseLiveBackend:
    """Shared Cartridge Bay status/mount/autopage controls for live MLX backends."""

    index: CartridgeLibraryIndex
    pager: CartridgePager
    rt: Any
    _lock: threading.Lock
    auto_page: bool
    active_manual: list[str]

    def _active_domains(self) -> list[str]:
        return list(self.pager.active_domains) if self.auto_page else list(self.active_manual)

    def list_cartridges(self) -> list[dict[str, Any]]:
        act = set(self._active_domains())
        return [{"domain_id": e.domain_id, "discovery_mechanism": e.discovery_mechanism, "active": e.domain_id in act, "n_distinctive_experts": int(self.index.distinctive_counts[i])} for i, e in enumerate(self.index.entries)]

    def mount_domains(self, domains: Sequence[str]) -> dict[str, Any]:
        with self._lock:
            unknown = [d for d in domains if d not in self.index.domain_to_idx]
            if unknown:
                raise ValueError(f"Unknown cartridge domain(s): {unknown}")
            self.auto_page = False
            self.active_manual = list(dict.fromkeys(domains))
            paths = [self.index.base_glue.path] if (self.index.base_glue and self.index.base_glue.path) else []
            for d in self.active_manual:
                p = self.index.entries[self.index.domain_to_idx[d]].path
                if p is not None:
                    paths.append(p)
            info = self.rt.mount(*paths) if paths else self.rt.mount()
            return {"active_cartridges": list(self.active_manual), "auto_page": False, "mount_ms": info.get("mount_ms", 0.0)}

    def set_autopage(self, enabled: bool, max_active: int | None = None) -> dict[str, Any]:
        with self._lock:
            self.auto_page = bool(enabled)
            if max_active is not None:
                self.pager.max_active = max(1, int(max_active))
            return {"auto_page": self.auto_page, "max_active": self.pager.max_active, "active_cartridges": self._active_domains()}


class LiveLoomBackend(_BaseLiveBackend):
    """Pure-MLX standalone Qwen4 4-Bus LoomCore + Host + AutoPagingStreamer backend."""

    def __init__(
        self,
        *,
        core_dir: Path,
        spec: CoreArchSpec,
        cart_dirs: Sequence[Path],
        host_key: str = "olmo2_1b",
        key_dir: Path | None = None,
        base_glue_dir: Path | None = None,
        scry_graph: Path | None = None,
        lookahead_gamma: float = 0.15,
        max_active: int = 3,
        page_every: int = 16,
        bf16_host: bool = False,
        verify_sha: bool = False,
        native: bool = False,
    ) -> None:
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from loom.pack.quantize import quantize_host_in_memory
        from loom.runtime.console import resolve_local_hf_snapshot
        from loom.runtime.engine import LoomCoreRuntime
        from loom.runtime.streamer import CrossFamilyStreamer

        self._mx = mx
        self._lock = threading.Lock()
        self.spec = spec
        self.native = bool(native)
        self.model_id = f"loom-{core_dir.name}"
        self.host_spec = HOST_SPECS[host_key]
        self.auto_page = len(cart_dirs) > 0
        self.active_manual: list[str] = []

        self.index = _build_index_or_empty(cart_dirs, spec, base_glue_dir)
        self.pager = CartridgePager(
            self.index, max_active=max_active, idf_alpha=0.90, mount_threshold=0.060, evict_threshold=0.025,
            swap_margin=0.015, min_hold_steps=1, secondary_ratio=0.72,
        )

        print(f"[loom serve] Loading Qwen4 LoomCore: {core_dir.name} ...", flush=True)
        self.rt = LoomCoreRuntime(core_dir, load_l00_forge=True, verify_sha=verify_sha)
        self.streamer: Any = None
        self.auto_streamer: Any = None
        self.ctrl = AutoPagingController(self.rt, self.pager, scry_edges=load_sparse_scry_edges(scry_graph), lookahead_gamma=lookahead_gamma)
        if not self.native:
            if key_dir is None:
                raise FileNotFoundError(f"Missing .loomkey for host {host_key!r}; pass --key or --native.")
            print(f"[loom serve] Loading Host: {self.host_spec.repo} ...", flush=True)
            host_m, host_tok = mlx_load(resolve_local_hf_snapshot(self.host_spec.repo) or self.host_spec.repo)
            if not bf16_host and self.host_spec.default_q4:
                quantize_host_in_memory(host_m, bits=4, group_size=64)
            self.streamer = CrossFamilyStreamer(self.rt, host_m, host_tok, key_dir, use_compact_key=True)
            self.auto_streamer = AutoPagingStreamer(self.streamer, self.ctrl, page_every=max(1, int(page_every)), reprefill_on_mount=True)
        self.ctrl.ensure_base_mounted()
        print(f"[loom serve] Ready ({self.model_id} | arch=qwen4 | carts={len(self.index.entries)} | RAM={mx.get_active_memory()/1e9:.2f} GB)", flush=True)

    def status(self) -> dict[str, Any]:
        return {
            "mode": "live_mlx", "arch": self.spec.arch, "model_id": self.model_id,
            "host": "native" if self.native else self.host_spec.key,
            "auto_page": self.auto_page, "max_active": self.pager.max_active,
            "pinned_base_glue": self.index.base_glue.domain_id if self.index.base_glue else None,
            "active_cartridges": self._active_domains(), "library_size": len(self.index.entries),
            "memory_gb": round(self._mx.get_active_memory() / 1e9, 3),
            "peak_memory_gb": round(self._mx.get_peak_memory() / 1e9, 3),
            "recent_events": [serialize_page_event(e) for e in self.ctrl.events[-8:]],
        }

    def stream_chat(self, req: ChatRequest) -> tuple[Iterator[str], dict[str, Any]]:
        prompt = format_chat_prompt(req.messages)
        meta: dict[str, Any] = {
            "active_cartridges": [], "page_events": [],
            "prompt_tokens": len(self.rt.tokenizer.encode(prompt, add_special_tokens=False)),
            "completion_tokens": 0, "decode_tok_s": 0.0, "ttft_ms": 0.0,
        }

        def _gen() -> Iterator[str]:
            with self._lock:
                use_auto = (self.auto_page if req.auto_page is None else req.auto_page) and (not self.native) and len(self.index.entries) > 0
                if req.mount_domains is not None:
                    paths = [self.index.base_glue.path] if (self.index.base_glue and self.index.base_glue.path) else []
                    paths += [self.index.entries[self.index.domain_to_idx[d]].path for d in req.mount_domains if d in self.index.domain_to_idx and self.index.entries[self.index.domain_to_idx[d]].path]
                    self.rt.mount(*paths)
                    use_auto = False
                stats: dict[str, Any] = {}
                stops = req.stop or ("\nUser:", "\n\n\n")
                if self.native:
                    n = 0
                    try:
                        for _tok, piece in self.rt.stream_generate_native(prompt, max_tokens=req.max_tokens, stop_strings=stops):
                            n += 1
                            yield piece
                    finally:
                        meta["completion_tokens"] = n
                        meta["active_cartridges"] = self._active_domains()
                elif use_auto:
                    def _on_page(ev: Any) -> None:
                        ser = serialize_page_event(ev)
                        meta["page_events"].append(ser)
                        print(f"  [PAGE step={ser['step']}] +{ser['mounted']} -{ser['evicted']} ({ser['mount_ms']} ms)", flush=True)

                    try:
                        for _tok, piece in self.auto_streamer.stream_turn(prompt, max_tokens=req.max_tokens, stop_strings=stops, on_page=_on_page, stats_out=stats):
                            yield piece
                    finally:
                        meta["active_cartridges"] = stats.get("final_active_domains", self._active_domains())
                        meta["completion_tokens"] = int(stats.get("n_tokens", 0))
                        meta["decode_tok_s"] = float(stats.get("decode_tok_s", 0.0))
                        meta["ttft_ms"] = float(stats.get("ttft_ms", 0.0))
                else:
                    try:
                        for _tok, piece in self.streamer.stream(prompt, max_tokens=req.max_tokens, stop_strings=stops, stats_out=stats):
                            yield piece
                    finally:
                        meta["active_cartridges"] = list(req.mount_domains) if req.mount_domains is not None else self._active_domains()
                        meta["completion_tokens"] = int(stats.get("n_tokens", 0))
                        meta["decode_tok_s"] = float(stats.get("decode_tok_s", 0.0))
                        meta["ttft_ms"] = float(stats.get("ttft_ms", 0.0))

        return _gen(), meta


class LiveQwen35Backend(_BaseLiveBackend):
    """Standalone 5.52 GB LoomCore-Qwen3.5-397B backend with SVD keys & optional live NVMe `os.pread` paging."""

    def __init__(
        self,
        *,
        core_dir: Path,
        spec: CoreArchSpec,
        cart_dirs: Sequence[Path],
        host_key: str = "olmo2_1b",
        key_dir: Path | None = None,
        base_glue_dir: Path | None = None,
        scry_graph: Path | None = None,
        donor_dir: Path | None = None,
        budget_k: int = 1024,
        svd_rank: int | None = None,
        lookahead_gamma: float = 0.15,
        max_active: int = 3,
        bf16_host: bool = False,
        native: bool = True,
    ) -> None:
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from loom.pack.quantize import quantize_host_in_memory
        from loom.pack.schema import load_loomkey
        from loom.runtime.console import resolve_local_hf_snapshot
        from loom.runtime.qwen35_engine import Qwen35LoomRuntime
        from loom.runtime.qwen35_streamer import CrossFamily397BStreamer, Native397BStreamer

        self._mx = mx
        self._lock = threading.Lock()
        self.spec = spec
        self.model_id = f"loom-{core_dir.name}"
        self.native = bool(native or key_dir is None)
        self.host_spec = HOST_SPECS[host_key]
        self.auto_page = len(cart_dirs) > 0
        self.active_manual: list[str] = []
        self.budget_k = int(budget_k)

        self.index = _build_index_or_empty(cart_dirs, spec, base_glue_dir)
        self.pager = CartridgePager(
            self.index, max_active=max_active, idf_alpha=0.90, mount_threshold=0.060, evict_threshold=0.025,
            swap_margin=0.015, min_hold_steps=1, secondary_ratio=0.72,
        )

        print(f"[loom serve] Loading Qwen3.5-397B LoomCore: {core_dir.name} ...", flush=True)
        self.rt = Qwen35LoomRuntime(core_dir, routing_policy=spec.routing_policy)
        self.scry_edges = load_sparse_scry_edges(scry_graph)
        self.ctrl = AutoPagingController(self.rt, self.pager, scry_edges=self.scry_edges, lookahead_gamma=lookahead_gamma)
        self.nvme_store = RawSafetensorsExpertStore(Path(donor_dir).expanduser()) if donor_dir else None
        pin_mask = self.index.base_mask.reshape(spec.num_moe_layers, spec.num_experts) if (self.index.base_glue is not None) else None
        self.nvme_pager = PromptCompiledExpertPager(
            self.nvme_store, layer_start=spec.layer_start, num_layers=spec.num_moe_layers, num_experts=spec.num_experts,
            pinned_mask=pin_mask, scry_edges=self.scry_edges, lookahead_gamma=lookahead_gamma,
        ) if self.nvme_store else None

        if self.native:
            self.streamer: Any = Native397BStreamer(self.rt)
        else:
            host_m, host_tok = mlx_load(resolve_local_hf_snapshot(self.host_spec.repo) or self.host_spec.repo)
            if not bf16_host and self.host_spec.default_q4:
                quantize_host_in_memory(host_m, bits=4, group_size=64)
            km, karr = load_loomkey(Path(key_dir), verify_sha=False)
            w_key = karr.get("W_key") if "W_key" in karr else karr["W_delta"]
            taps = tuple(int(t) for t in km.get("host", {}).get("tap_layers", (0, 4, 8, 12)))
            self.streamer = CrossFamily397BStreamer(
                self.rt, host_m, host_tok, W_key=w_key, tap_layers=taps,
                cut_layer=int(km.get("donor", {}).get("cut_layer", 4)), svd_rank=svd_rank,
            )
        self.ctrl.ensure_base_mounted()
        print(f"[loom serve] Ready ({self.model_id} | arch=qwen35 | nvme_paging={bool(self.nvme_pager)} | RAM={mx.get_active_memory()/1e9:.2f} GB)", flush=True)

    def status(self) -> dict[str, Any]:
        return {
            "mode": "live_mlx", "arch": self.spec.arch, "model_id": self.model_id,
            "host": "native" if self.native else self.host_spec.key,
            "auto_page": self.auto_page, "nvme_dynamic_paging": bool(self.nvme_pager),
            "max_active": self.pager.max_active,
            "pinned_base_glue": self.index.base_glue.domain_id if self.index.base_glue else None,
            "active_cartridges": self._active_domains(), "library_size": len(self.index.entries),
            "memory_gb": round(self._mx.get_active_memory() / 1e9, 3),
            "peak_memory_gb": round(self._mx.get_peak_memory() / 1e9, 3),
            "recent_events": [serialize_page_event(e) for e in self.ctrl.events[-8:]],
        }

    def _format_prompt(self, messages: Sequence[dict[str, str]]) -> str:
        apply_tpl = getattr(self.rt.tokenizer, "apply_chat_template", None)
        if callable(apply_tpl) and getattr(self.rt.tokenizer, "chat_template", None):
            try:
                return str(apply_tpl(list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False))
            except TypeError:
                return str(apply_tpl(list(messages), tokenize=False, add_generation_prompt=True))
        return format_chat_prompt(messages)

    def stream_chat(self, req: ChatRequest) -> tuple[Iterator[str], dict[str, Any]]:
        prompt = self._format_prompt(req.messages)
        meta: dict[str, Any] = {
            "active_cartridges": [], "page_events": [],
            "prompt_tokens": len(self.rt.tokenizer.encode(prompt, add_special_tokens=False)),
            "completion_tokens": 0, "decode_tok_s": 0.0, "ttft_ms": 0.0,
        }

        def _gen() -> Iterator[str]:
            with self._lock:
                if self.nvme_pager is not None:
                    has_l1 = self.index.base_glue is not None
                    if has_l1:
                        self.rt.core.unmount_dynamic()
                    ids = list(self.rt.tokenizer.encode(prompt, add_special_tokens=False))
                    self.ctrl.enable_telemetry(True)
                    _ = self.rt.forward_native(ids, cache=None)
                    mass = self.ctrl.drain_flat_mass()
                    self.ctrl.enable_telemetry(False)
                    comp = self.nvme_pager.compile_for_mass(mass, budget_k=self.budget_k, per_layer_min=4, fetch_weights=True)
                    m_info = self.rt.mount_raw_tensors(comp["expert_map"], comp["tensors"], overlay=has_l1)
                    meta["nvme_compiled"] = {
                        "n_experts": comp["n_compiled_experts"], "base_mass": comp["base_kept_mass"],
                        "kept_mass": comp["compiled_kept_mass"], "pread_ms": comp["io_stats"]["elapsed_ms"], "mount_ms": m_info["mount_ms"],
                    }
                    print(f"  [NVMe PAGER] +{comp['n_compiled_experts']}E mass={comp['base_kept_mass']:.2f}->{comp['compiled_kept_mass']:.2f} ({comp['io_stats']['elapsed_ms']:.0f}ms io, {m_info['mount_ms']:.0f}ms mount)", flush=True)
                elif self.auto_page and len(self.index.entries) > 0:
                    ids = list(self.rt.tokenizer.encode(prompt, add_special_tokens=False))
                    self.ctrl.enable_telemetry(True)
                    _ = self.rt.forward_native(ids, cache=None)
                    ev = self.ctrl.step_from_telemetry(token_step=0, is_prefill=True, apply_mount=True)
                    self.ctrl.enable_telemetry(False)
                    if ev.decision.changed:
                        meta["page_events"].append(serialize_page_event(ev))

                stats: dict[str, Any] = {}
                stops = req.stop or ("<|im_end|>", "<|endoftext|>")
                try:
                    for _tok, piece in self.streamer.stream(prompt, max_tokens=req.max_tokens, stop_strings=stops, stats_out=stats):
                        yield piece
                finally:
                    meta["active_cartridges"] = ["nvme_prompt_compiled"] if self.nvme_pager else self._active_domains()
                    meta["completion_tokens"] = int(stats.get("n_tokens", 0))
                    meta["decode_tok_s"] = float(stats.get("decode_tok_s", 0.0))
                    meta["ttft_ms"] = float(stats.get("ttft_ms", 0.0))

        return _gen(), meta


def create_live_backend(
    *, models_dir: Path | None = None, core_dir: Path | None = None, host_key: str = "olmo2_1b",
    key_dir: Path | None = None, base_glue_dir: Path | None = None, scry_graph: Path | None = None,
    donor_dir: Path | None = None, budget_k: int = 1024, svd_rank: int | None = None,
    max_active: int = 3, page_every: int = 16, bf16_host: bool = False,
    verify_sha: bool = False, native: bool = False, coprocessor: bool = False,
) -> Any:
    """Auto-detect donor architecture from `core_dir/config.json` and instantiate the right backend."""
    assets = discover_loom_assets(models_dir, host_key=host_key, core_override=core_dir)
    c_dir = Path(core_dir).expanduser() if core_dir else assets["core_dir"]
    if c_dir is None:
        raise FileNotFoundError(f"Missing LoomCore under {assets['loom_dir']}; pass --core or --models-dir.")
    spec = detect_core_arch(c_dir)
    k_dir = Path(key_dir).expanduser() if key_dir else assets["key_dir"]
    cart_dirs = [Path(c["path"]) for c in assets["all_cartridges"] if (Path(c["path"]) / "experts.safetensors").is_file()]
    bg = Path(base_glue_dir).expanduser() if base_glue_dir else None

    if coprocessor:
        if host_key == "dory2_4b":
            from loom.runtime.dory2_coprocessor import LiveDory2CoProcessorBackend
            return LiveDory2CoProcessorBackend(
                core_dir=c_dir, spec=spec, cart_dirs=cart_dirs, host_key=host_key, key_dir=k_dir,
                base_glue_dir=bg, max_active=max_active, bf16_host=bf16_host, verify_sha=verify_sha,
            )
        from loom.runtime.coprocessor import LiveCoProcessorBackend
        return LiveCoProcessorBackend(
            core_dir=c_dir, spec=spec, cart_dirs=cart_dirs, host_key=host_key, key_dir=k_dir,
            base_glue_dir=bg, max_active=max_active, bf16_host=bf16_host, verify_sha=verify_sha,
        )

    if spec.arch in ("deepseek_v41", "qwen3_moe"):
        from loom.runtime.native_backend import LiveNativeCoreBackend
        return LiveNativeCoreBackend(core_dir=c_dir, spec=spec, cart_dirs=[], base_glue_dir=bg, max_active=max_active)
    if spec.arch == "qwen35":
        k_397 = Path(key_dir).expanduser() if key_dir else None
        return LiveQwen35Backend(
            core_dir=c_dir, spec=spec, cart_dirs=[], host_key=host_key, key_dir=k_397,
            base_glue_dir=bg, scry_graph=scry_graph, donor_dir=donor_dir, budget_k=budget_k,
            svd_rank=svd_rank, max_active=max_active, bf16_host=bf16_host, native=(native or k_397 is None),
        )
    return LiveLoomBackend(core_dir=c_dir, spec=spec, cart_dirs=cart_dirs, host_key=host_key, key_dir=k_dir, base_glue_dir=bg, scry_graph=scry_graph, max_active=max_active, page_every=page_every, bf16_host=bf16_host, verify_sha=verify_sha, native=native)
