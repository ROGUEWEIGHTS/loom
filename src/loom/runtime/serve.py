# Depends on: __future__, argparse, http.server, json, pathlib, threading, typing, numpy, loom.runtime.{auto_pager,catalog,chat_client,pager,server_protocol} (lazy MLX only in LiveLoomBackend).
# Provides: OpenAI-compatible local HTTP/SSE server (`loom serve`) with real-time Automatic Cartridge Paging, Cartridge Bay control APIs, `LiveLoomBackend`, and `add_serve_subcommands` CLI hook.
"""OpenAI-compatible local HTTP/SSE server (`loom serve`) with real-time Automatic Cartridge Paging."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Iterator, Sequence

import numpy as np

from loom.runtime.auto_pager import AutoPagingController, AutoPagingStreamer
from loom.runtime.catalog import HOST_SPECS, discover_loom_assets
from loom.runtime.chat_client import run_chat_client
from loom.runtime.pager import CartridgeLibraryIndex, CartridgePager
from loom.runtime.server_protocol import (
    ChatRequest,
    MockLoomBackend,
    SSE_DONE,
    build_completion_response,
    build_models_response,
    format_chat_prompt,
    format_sse_chunk,
    new_completion_id,
    parse_chat_request,
    serialize_page_event,
)


def load_sparse_scry_edges(npz_path: Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load sparse static `scry` cross-layer edges `(src, dst, weight)` if present."""
    if npz_path is None or not Path(npz_path).is_file():
        return None
    z = np.load(npz_path, allow_pickle=False)
    for ks in (("fwd_src", "fwd_dst", "fwd_w"), ("edge_src", "edge_dst", "edge_weight")):
        if all(k in z.files for k in ks):
            return z[ks[0]].astype(np.int64), z[ks[1]].astype(np.int64), z[ks[2]].astype(np.float32)
    return None


class LiveLoomBackend:
    """Pure-MLX standalone LoomCore + Host + AutoPagingStreamer backend behind a GPU mutex."""

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        core_dir: Path | None = None,
        host_key: str = "olmo2_1b",
        key_dir: Path | None = None,
        base_glue_dir: Path | None = None,
        scry_graph: Path | None = None,
        lookahead_gamma: float = 0.15,
        max_active: int = 3,
        page_every: int = 16,
        bf16_host: bool = False,
        verify_sha: bool = False,
    ) -> None:
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from loom.pack.quantize import quantize_host_in_memory
        from loom.runtime.engine import LoomCoreRuntime
        from loom.runtime.streamer import CrossFamilyStreamer

        self._mx = mx
        self._lock = threading.Lock()
        assets = discover_loom_assets(models_dir, host_key=host_key)
        c_dir = Path(core_dir).expanduser() if core_dir else assets["core_dir"]
        k_dir = Path(key_dir).expanduser() if key_dir else assets["key_dir"]
        if c_dir is None or k_dir is None:
            raise FileNotFoundError(f"Missing LoomCore ({c_dir}) or .loomkey ({k_dir}) under {assets['loom_dir']}")

        self.model_id = f"loom-{c_dir.name}"
        self.host_spec = HOST_SPECS[host_key]
        self.auto_page = True
        self.page_every = max(1, int(page_every))

        cart_dirs = [Path(c["path"]) for c in assets["all_cartridges"] if (Path(c["path"]) / "experts.safetensors").is_file()]
        self.index = CartridgeLibraryIndex.from_cartridge_dirs(
            cart_dirs,
            base_glue_dir=Path(base_glue_dir).expanduser() if base_glue_dir else None,
            layer_start=4,
            num_layers=36,
            num_experts=256,
        )
        self.pager = CartridgePager(
            self.index,
            max_active=max_active,
            mount_threshold=0.020,
            evict_threshold=0.006,
            swap_margin=0.012,
            min_hold_steps=1,
        )

        print(f"[loom serve] Loading LoomCore: {c_dir.name} ...", flush=True)
        self.rt = LoomCoreRuntime(c_dir, load_l00_forge=True, verify_sha=verify_sha)
        print(f"[loom serve] Loading Host: {self.host_spec.repo} ...", flush=True)
        host_m, host_tok = mlx_load(self.host_spec.repo)
        if not bf16_host and self.host_spec.default_q4:
            quantize_host_in_memory(host_m, bits=4, group_size=64)
        self.streamer = CrossFamilyStreamer(self.rt, host_m, host_tok, k_dir, use_compact_key=True)
        self.ctrl = AutoPagingController(
            self.rt,
            self.pager,
            scry_edges=load_sparse_scry_edges(scry_graph),
            lookahead_gamma=lookahead_gamma,
        )
        self.auto_streamer = AutoPagingStreamer(self.streamer, self.ctrl, page_every=self.page_every, reprefill_on_mount=True)
        self.active_manual: list[str] = []
        self.ctrl.ensure_base_mounted()
        print(
            f"[loom serve] Ready: {self.model_id} | host={self.host_spec.key} | "
            f"library={len(self.index.entries)} carts | RAM={mx.get_active_memory()/1e9:.2f} GB",
            flush=True,
        )

    def _active_domains(self) -> list[str]:
        return list(self.pager.active_domains) if self.auto_page else list(self.active_manual)

    def status(self) -> dict[str, Any]:
        return {
            "mode": "live_mlx",
            "model_id": self.model_id,
            "host": self.host_spec.key,
            "auto_page": self.auto_page,
            "max_active": self.pager.max_active,
            "pinned_base_glue": self.index.base_glue.domain_id if self.index.base_glue else None,
            "active_cartridges": self._active_domains(),
            "library_size": len(self.index.entries),
            "memory_gb": round(self._mx.get_active_memory() / 1e9, 3),
            "peak_memory_gb": round(self._mx.get_peak_memory() / 1e9, 3),
            "recent_events": [serialize_page_event(e) for e in self.ctrl.events[-8:]],
        }

    def list_cartridges(self) -> list[dict[str, Any]]:
        act = set(self._active_domains())
        return [
            {
                "domain_id": e.domain_id,
                "discovery_mechanism": e.discovery_mechanism,
                "active": e.domain_id in act,
                "n_distinctive_experts": int(self.index.distinctive_counts[i]),
            }
            for i, e in enumerate(self.index.entries)
        ]

    def mount_domains(self, domains: Sequence[str]) -> dict[str, Any]:
        with self._lock:
            unknown = [d for d in domains if d not in self.index.domain_to_idx]
            if unknown:
                raise ValueError(f"Unknown cartridge domain(s): {unknown}")
            self.auto_page = False
            self.active_manual = list(dict.fromkeys(domains))
            paths: list[Path] = []
            if self.index.base_glue and self.index.base_glue.path:
                paths.append(self.index.base_glue.path)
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

    def stream_chat(self, req: ChatRequest) -> tuple[Iterator[str], dict[str, Any]]:
        prompt = format_chat_prompt(req.messages)
        meta: dict[str, Any] = {
            "active_cartridges": [],
            "page_events": [],
            "prompt_tokens": len(self.rt.tokenizer.encode(prompt, add_special_tokens=False)),
            "completion_tokens": 0,
            "decode_tok_s": 0.0,
            "ttft_ms": 0.0,
        }

        def _gen() -> Iterator[str]:
            with self._lock:
                use_auto = self.auto_page if req.auto_page is None else req.auto_page
                if req.mount_domains is not None:
                    paths = [self.index.base_glue.path] if (self.index.base_glue and self.index.base_glue.path) else []
                    for d in req.mount_domains:
                        if d in self.index.domain_to_idx:
                            p = self.index.entries[self.index.domain_to_idx[d]].path
                            if p is not None:
                                paths.append(p)
                    self.rt.mount(*paths)
                    use_auto = False

                stats: dict[str, Any] = {}
                stops = req.stop or ("\nUser:", "\n\n\n")
                if use_auto:
                    def _on_page(ev: Any) -> None:
                        ser = serialize_page_event(ev)
                        meta["page_events"].append(ser)
                        print(f"  [PAGE step={ser['step']}] +{ser['mounted']} -{ser['evicted']} ({ser['mount_ms']} ms)", flush=True)

                    for _tok, piece in self.auto_streamer.stream_turn(
                        prompt,
                        max_tokens=req.max_tokens,
                        stop_strings=stops,
                        on_page=_on_page,
                        stats_out=stats,
                    ):
                        yield piece
                    meta["active_cartridges"] = stats.get("final_active_domains", self._active_domains())
                else:
                    for _tok, piece in self.streamer.stream(
                        prompt,
                        max_tokens=req.max_tokens,
                        stop_strings=stops,
                        stats_out=stats,
                    ):
                        yield piece
                    meta["active_cartridges"] = list(req.mount_domains) if req.mount_domains is not None else self._active_domains()

                meta["completion_tokens"] = int(stats.get("n_tokens", 0))
                meta["decode_tok_s"] = float(stats.get("decode_tok_s", 0.0))
                meta["ttft_ms"] = float(stats.get("ttft_ms", 0.0))
                print(
                    f"[loom serve] done | bay={meta['active_cartridges']} | "
                    f"{meta['completion_tokens']} tok @ {meta['decode_tok_s']:.1f} tok/s (ttft {meta['ttft_ms']:.0f} ms)",
                    flush=True,
                )

        return _gen(), meta


def create_server(backend: Any, *, host: str = "127.0.0.1", port: int = 8790) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer exposing OpenAI-compatible + Loom Bay APIs."""

    class _LoomHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            n = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(n) if n > 0 else b"{}"

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"ok": True, **backend.status()})
            elif path == "/v1/models":
                st = backend.status()
                self._send_json(200, build_models_response(st["model_id"], st["active_cartridges"], st["library_size"]))
            elif path == "/v1/loom/status":
                self._send_json(200, backend.status())
            elif path == "/v1/loom/cartridges":
                self._send_json(200, {"cartridges": backend.list_cartridges()})
            else:
                self._send_json(404, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_body()
                if path == "/v1/loom/mount":
                    payload = json.loads(body.decode("utf-8"))
                    self._send_json(200, backend.mount_domains(payload.get("domains", [])))
                elif path == "/v1/loom/autopage":
                    payload = json.loads(body.decode("utf-8"))
                    self._send_json(200, backend.set_autopage(bool(payload.get("enabled", True)), payload.get("max_active")))
                elif path == "/v1/chat/completions":
                    self._handle_chat(body)
                else:
                    self._send_json(404, {"error": f"Unknown route: {path}"})
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})

        def _handle_chat(self, body: bytes) -> None:
            req = parse_chat_request(body, default_model=backend.model_id)
            req_id = new_completion_id()
            tok_iter, meta = backend.stream_chat(req)
            if not req.stream:
                text = "".join(tok_iter)
                resp = build_completion_response(
                    req_id,
                    req.model,
                    text,
                    prompt_tokens=meta["prompt_tokens"],
                    completion_tokens=meta["completion_tokens"],
                    loom_meta=meta,
                )
                self._send_json(200, resp)
                return

            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(format_sse_chunk(req_id, req.model, "", role="assistant"))
            self.wfile.flush()
            for piece in tok_iter:
                self.wfile.write(format_sse_chunk(req_id, req.model, piece))
                self.wfile.flush()
            self.wfile.write(format_sse_chunk(req_id, req.model, None, finish_reason="stop", loom_meta=meta))
            self.wfile.write(SSE_DONE)
            self.wfile.flush()

    return ThreadingHTTPServer((host, int(port)), _LoomHandler)


def run_server_cli(args: argparse.Namespace) -> None:
    backend: Any = MockLoomBackend() if args.mock else LiveLoomBackend(
        models_dir=args.models_dir,
        core_dir=args.core,
        host_key=args.host_model,
        key_dir=args.key,
        base_glue_dir=args.base_glue,
        scry_graph=args.scry_graph,
        max_active=args.max_active,
        page_every=args.page_every,
        bf16_host=args.bf16_host,
        verify_sha=args.verify_sha,
    )
    srv = create_server(backend, host=args.bind, port=args.port)
    print(f"[loom serve] Listening on http://{args.bind}:{args.port} (OpenAI API at /v1/chat/completions)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[loom serve] Shutting down.", flush=True)
    finally:
        srv.server_close()


def add_serve_subcommands(sub: argparse._SubParsersAction) -> None:
    """Register `loom serve` and `loom chat` subcommands on the root CLI parser."""
    p_sv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP/SSE server with Automatic Cartridge Paging")
    p_sv.add_argument("--bind", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8790)
    p_sv.add_argument("--models-dir", type=Path, default=None)
    p_sv.add_argument("--core", type=Path, default=None)
    p_sv.add_argument("--host-model", default="olmo2_1b", choices=sorted(HOST_SPECS))
    p_sv.add_argument("--key", type=Path, default=None)
    p_sv.add_argument("--base-glue", type=Path, default=None)
    p_sv.add_argument("--scry-graph", type=Path, default=None)
    p_sv.add_argument("--max-active", type=int, default=3)
    p_sv.add_argument("--page-every", type=int, default=16)
    p_sv.add_argument("--bf16-host", action="store_true")
    p_sv.add_argument("--verify-sha", action="store_true")
    p_sv.add_argument("--mock", action="store_true", help="Zero-GPU mock backend wired to real CartridgePager")
    p_sv.set_defaults(func=run_server_cli)

    p_ch = sub.add_parser("chat", help="Interactive terminal chat client connected to `loom serve`")
    p_ch.add_argument("--url", default="http://127.0.0.1:8790")
    p_ch.add_argument("--max-tokens", type=int, default=192)
    p_ch.set_defaults(func=lambda a: run_chat_client(a.url, max_tokens=a.max_tokens))
