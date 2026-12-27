# Depends on: __future__, pathlib, threading, typing, loom.runtime.{arch,pager,server_protocol} (lazy mlx.core & donor engines on live GPU use).
# Provides: Live OpenAI-compatible `loom serve` backend (`LiveNativeCoreBackend`) for standalone `deepseek_v41` (12.32 GB DeepSeek-V4.1-Flash) and `qwen3_moe` (1.64 GB SU-01) LoomCore engines with dynamic `.loomcart/` mounting.
"""Live `loom serve` backend for standalone DeepSeek-V4.1-Flash and Qwen3-MoE LoomCores."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, Iterator, Sequence

from loom.runtime.arch import CoreArchSpec
from loom.runtime.pager import CartridgeLibraryIndex, CartridgePager
from loom.runtime.server_protocol import ChatRequest, format_chat_prompt


class LiveNativeCoreBackend:
    """Standalone `loom serve` backend for DeepSeek-V4.1-Flash (`deepseek_v41`) & SU-01 (`qwen3_moe`)."""

    def __init__(
        self,
        *,
        core_dir: Path,
        spec: CoreArchSpec,
        cart_dirs: Sequence[Path] = (),
        base_glue_dir: Path | None = None,
        max_active: int = 3,
    ) -> None:
        import mlx.core as mx

        self._mx = mx
        self._lock = threading.Lock()
        self.spec = spec
        self.model_id = f"loom-{core_dir.name}"
        self.auto_page = False
        self.active_manual: list[str] = []

        self.index = (
            CartridgeLibraryIndex.from_cartridge_dirs(
                cart_dirs, base_glue_dir=base_glue_dir,
                layer_start=spec.layer_start, num_layers=spec.num_moe_layers, num_experts=spec.num_experts,
            )
            if (cart_dirs or base_glue_dir is not None)
            else CartridgeLibraryIndex([], layer_start=spec.layer_start, num_layers=spec.num_moe_layers, num_experts=spec.num_experts)
        )
        self.pager = CartridgePager(self.index, max_active=max_active)

        print(f"[loom serve] Loading {spec.arch} LoomCore: {core_dir.name} ...", flush=True)
        if spec.arch == "deepseek_v41":
            from loom.runtime.deepseek_v41_engine import DeepSeekV41LoomRuntime
            self.rt: Any = DeepSeekV41LoomRuntime(core_dir, routing_policy=spec.routing_policy)
        elif spec.arch == "qwen3_moe":
            from loom.runtime.qwen3_moe_engine import Qwen3MoeLoomRuntime
            self.rt = Qwen3MoeLoomRuntime(core_dir, routing_policy=spec.routing_policy)
        else:
            raise ValueError(f"Unsupported native core arch: {spec.arch!r}")

        if base_glue_dir is not None:
            self.rt.mount(Path(base_glue_dir).expanduser())
        print(f"[loom serve] Ready ({self.model_id} | arch={spec.arch} | RAM={mx.get_active_memory()/1e9:.2f} GB)", flush=True)

    def status(self) -> dict[str, Any]:
        return {
            "mode": "live_mlx", "arch": self.spec.arch, "model_id": self.model_id, "host": "native",
            "auto_page": self.auto_page, "max_active": self.pager.max_active,
            "pinned_base_glue": self.index.base_glue.domain_id if self.index.base_glue else None,
            "active_cartridges": list(self.active_manual), "library_size": len(self.index.entries),
            "memory_gb": round(self._mx.get_active_memory() / 1e9, 3),
            "peak_memory_gb": round(self._mx.get_peak_memory() / 1e9, 3),
            "recent_events": [],
        }

    def list_cartridges(self) -> list[dict[str, Any]]:
        act = set(self.active_manual)
        return [{"domain_id": e.domain_id, "discovery_mechanism": e.discovery_mechanism, "active": e.domain_id in act} for e in self.index.entries]

    def mount_domains(self, domains: Sequence[str]) -> dict[str, Any]:
        with self._lock:
            unknown = [d for d in domains if d not in self.index.domain_to_idx]
            if unknown:
                raise ValueError(f"Unknown cartridge domain(s): {unknown}")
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
            if max_active is not None:
                self.pager.max_active = max(1, int(max_active))
            return {"auto_page": False, "max_active": self.pager.max_active, "active_cartridges": list(self.active_manual)}

    def stream_chat(self, req: ChatRequest) -> tuple[Iterator[str], dict[str, Any]]:
        prompt = format_chat_prompt(req.messages, tokenizer=self.rt.tokenizer)
        meta: dict[str, Any] = {
            "active_cartridges": list(self.active_manual), "page_events": [],
            "prompt_tokens": len(self.rt.tokenizer.encode(prompt, add_special_tokens=False)),
            "completion_tokens": 0, "decode_tok_s": 0.0, "ttft_ms": 0.0,
        }

        def _gen() -> Iterator[str]:
            with self._lock:
                stats: dict[str, Any] = {}
                stops = req.stop or ("<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>")
                try:
                    for piece in self.rt.stream_generate(prompt, max_tokens=req.max_tokens, stop_strings=stops, stats_out=stats):
                        yield piece
                finally:
                    meta["completion_tokens"] = int(stats.get("n_tokens", 0))
                    meta["decode_tok_s"] = float(stats.get("decode_tok_s", 0.0))
                    meta["ttft_ms"] = float(stats.get("ttft_ms", 0.0))

        return _gen(), meta
