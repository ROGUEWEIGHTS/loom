# Depends on: __future__, argparse, http.server, json, pathlib, typing, loom.runtime.{catalog,chat_client,serve_backends,server_protocol}.
# Provides: Zero-dependency OpenAI-compatible HTTP/SSE server (`create_server`, `run_server_cli`, `add_serve_subcommands`) dispatching Qwen4 & Qwen3.5-397B live backends or zero-GPU `--mock` backend.
"""OpenAI-compatible local HTTP/SSE server (`loom serve`) with real-time Automatic Cartridge Paging."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from typing import Any

from loom.runtime.catalog import HOST_SPECS
from loom.runtime.chat_client import run_chat_client
from loom.runtime.serve_backends import LiveLoomBackend, LiveQwen35Backend, create_live_backend, load_sparse_scry_edges
from loom.runtime.server_protocol import (
    MockLoomBackend,
    SSE_DONE,
    build_completion_response,
    build_models_response,
    format_sse_chunk,
    new_completion_id,
    parse_chat_request,
)

__all__ = [
    "LiveLoomBackend",
    "LiveQwen35Backend",
    "add_serve_subcommands",
    "create_live_backend",
    "create_server",
    "load_sparse_scry_edges",
    "run_server_cli",
]


def _repeating_tail_span(text: str, *, min_span: int = 24, repeat_window: int = 48) -> int:
    """Return repeated trailing span length on greedy base-model echo loops, else 0."""
    n = len(text)
    if n >= 2 * min_span:
        max_span = min(n // 2, 320)
        for span in range(min_span, max_span + 1):
            if text[-span:] == text[-2 * span : -span]:
                return span
    if n >= 2 * repeat_window:
        tail = text[-repeat_window:]
        if text.rfind(tail, 0, n - repeat_window) != -1:
            return repeat_window
    return 0


def _close_iter(it: Any) -> None:
    close_fn = getattr(it, "close", None)
    if callable(close_fn):
        close_fn()


class _ReuseHTTPServer(HTTPServer):
    allow_reuse_address = True


def create_server(backend: Any, *, host: str = "127.0.0.1", port: int = 8790) -> HTTPServer:
    """Create a stdlib single-thread HTTPServer (keeps MLX Metal GPU stream on one OS thread)."""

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
                acc = ""
                for piece in tok_iter:
                    acc += piece
                    span = _repeating_tail_span(acc)
                    if span:
                        acc = acc[:-span]
                        _close_iter(tok_iter)
                        break
                resp = build_completion_response(
                    req_id,
                    req.model,
                    acc,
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
            acc = ""
            for piece in tok_iter:
                acc += piece
                if _repeating_tail_span(acc):
                    _close_iter(tok_iter)
                    break
                self.wfile.write(format_sse_chunk(req_id, req.model, piece))
                self.wfile.flush()
            self.wfile.write(format_sse_chunk(req_id, req.model, None, finish_reason="stop", loom_meta=meta))
            self.wfile.write(SSE_DONE)
            self.wfile.flush()

    return _ReuseHTTPServer((host, int(port)), _LoomHandler)


def run_server_cli(args: argparse.Namespace) -> None:
    host_key = args.host_model or ("qwen35_4b" if args.coprocessor else "olmo2_1b")
    max_active = args.max_active if args.max_active is not None else (1 if args.coprocessor else 2)
    backend: Any = MockLoomBackend() if args.mock else create_live_backend(
        models_dir=args.models_dir,
        core_dir=args.core,
        host_key=host_key,
        key_dir=args.key,
        base_glue_dir=args.base_glue,
        scry_graph=args.scry_graph,
        donor_dir=args.donor_dir,
        budget_k=args.budget_k,
        svd_rank=args.svd_rank,
        max_active=max_active,
        page_every=args.page_every,
        bf16_host=args.bf16_host,
        verify_sha=args.verify_sha,
        native=args.native,
        coprocessor=args.coprocessor,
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
    p_sv = sub.add_parser("serve", help="Start OpenAI-compatible HTTP/SSE server (Qwen4 & Qwen3.5-397B + Auto-Paging)")
    p_sv.add_argument("--bind", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8790)
    p_sv.add_argument("--models-dir", type=Path, default=None)
    p_sv.add_argument("--core", type=Path, default=None)
    p_sv.add_argument("--host-model", default=None, choices=sorted(HOST_SPECS), help="Host model (default: qwen35_4b with --coprocessor, else olmo2_1b)")
    p_sv.add_argument("--key", type=Path, default=None)
    p_sv.add_argument("--base-glue", type=Path, default=None)
    p_sv.add_argument("--scry-graph", type=Path, default=None)
    p_sv.add_argument("--donor-dir", type=Path, default=None, help="Full safetensors snapshot for live os.pread NVMe dynamic paging")
    p_sv.add_argument("--budget-k", type=int, default=1024, help="Dynamic expert budget per prompt when --donor-dir is set")
    p_sv.add_argument("--svd-rank", type=int, default=None, help="Optional SVD low-rank compression for 397B Plato's Key (e.g. 600)")
    p_sv.add_argument("--native", action="store_true", help="Run standalone LoomCore natively without a 1B host")
    p_sv.add_argument("--coprocessor", action="store_true", help="Round-Trip Co-Processor: intact Instruct host + auto-paged LoomCore specialist cartridges")
    p_sv.add_argument("--max-active", type=int, default=None, help="Max simultaneous auto-paged cartridges (default: 1 with --coprocessor, else 2)")
    p_sv.add_argument("--page-every", type=int, default=16)
    p_sv.add_argument("--bf16-host", action="store_true")
    p_sv.add_argument("--verify-sha", action="store_true")
    p_sv.add_argument("--mock", action="store_true", help="Zero-GPU mock backend wired to real CartridgePager")
    p_sv.set_defaults(func=run_server_cli)

    p_ch = sub.add_parser("chat", help="Interactive terminal chat client connected to `loom serve`")
    p_ch.add_argument("--url", default="http://127.0.0.1:8790")
    p_ch.add_argument("--max-tokens", type=int, default=512)
    p_ch.set_defaults(func=lambda a: run_chat_client(a.url, max_tokens=a.max_tokens))
