# Depends on: __future__, http.server, json, threading, time, typing, uuid.
# Provides: Pure-stdlib OpenAI-compatible HTTP server (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/ergo/mount`, `POST /v1/ergo/unmount`) for standalone `ErgoEngine` (zero mlx imports).
"""OpenAI-compatible HTTP server for LoomCore-Ergo-1.1T."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any
import uuid


def format_ergo_chat_prompt(messages: list[dict[str, Any]]) -> str:
    """Format OpenAI-style chat messages into Hermit Crab v4's `### user / ### assistant` chat format."""
    parts: list[str] = []
    for m in messages:
        role = str(m.get("role", "user")).strip().lower()
        content = str(m.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"### system\n{content}\n")
        elif role == "assistant":
            parts.append(f"### assistant\n{content}\n")
        else:
            parts.append(f"### user\n{content}\n")
    parts.append("### assistant\n")
    return "".join(parts)


def make_openai_completion_response(
    model: str,
    text: str,
    *,
    completion_tokens: int,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standard OpenAI `/v1/chat/completions` JSON response with optional `loom_ergo` telemetry."""
    resp: dict[str, Any] = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": int(completion_tokens), "total_tokens": int(completion_tokens)},
    }
    if meta:
        resp["loom_ergo"] = meta
    return resp


MAX_REQUEST_BYTES = 1_048_576
MAX_COMPLETION_TOKENS = 2048
MAX_PROMPT_CHARS = 32_768


def serve_ergo_http(
    engine: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 8088,
    model_id: str = "loomcore-ergo-1.1t",
    allow_local_paths: bool = False,
) -> None:
    """Serve `ErgoEngine` over an OpenAI-compatible HTTP API with serialized Metal GPU locking."""
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[loom ergo serve] {fmt % args}")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> tuple[int, dict[str, Any] | str]:
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return 400, "Invalid Content-Length header"
            if n < 0:
                return 400, "Negative Content-Length header"
            if n > MAX_REQUEST_BYTES:
                return 413, f"Request body exceeds {MAX_REQUEST_BYTES} bytes"
            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                return 400, f"Invalid JSON: {exc}"
            if not isinstance(obj, dict):
                return 400, "JSON body must be an object"
            return 200, obj

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": model_id, "mounted_carts": list(engine.mounted_specs), "active_gb": engine.active_ram_gb()})
                return
            if self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "rogueweights"}]})
                return
            if self.path == "/v1/ergo/carts":
                self._send_json(200, {"mounted": list(engine.mounted_specs), "available": engine.available_cartridges()})
                return
            self._send_json(404, {"error": f"Unknown route: {self.path}"})

        def do_POST(self) -> None:
            st, req_or_err = self._read_json()
            if st != 200 or not isinstance(req_or_err, dict):
                self._send_json(st, {"error": str(req_or_err)})
                return
            req = req_or_err

            if self.path == "/v1/ergo/mount":
                specs = req.get("carts") or ([req["cart"]] if "cart" in req else [])
                if not isinstance(specs, list) or not all(isinstance(s, str) for s in specs):
                    self._send_json(400, {"error": "'carts' must be a list of strings"})
                    return
                replace = bool(req.get("replace", False))
                with lock:
                    try:
                        info = engine.mount(specs, replace=replace, allow_local_paths=allow_local_paths)
                        self._send_json(200, info)
                    except Exception as exc:
                        self._send_json(400, {"error": str(exc)})
                return

            if self.path == "/v1/ergo/unmount":
                with lock:
                    self._send_json(200, engine.unmount())
                return

            if self.path == "/v1/chat/completions":
                msgs = req.get("messages") or []
                prompt = format_ergo_chat_prompt(msgs) if msgs else str(req.get("prompt", ""))
                if len(prompt) > MAX_PROMPT_CHARS:
                    self._send_json(413, {"error": f"Prompt exceeds {MAX_PROMPT_CHARS} chars"})
                    return
                try:
                    max_new = max(1, min(MAX_COMPLETION_TOKENS, int(req.get("max_tokens", 256))))
                    temp = float(req.get("temperature", 0.0))
                except (TypeError, ValueError) as exc:
                    self._send_json(400, {"error": f"Invalid generation parameter: {exc}"})
                    return
                if not (0.0 <= temp <= 2.0):
                    self._send_json(400, {"error": "temperature must be in [0.0, 2.0]"})
                    return
                use_alu = req.get("enable_alu", None)
                with lock:
                    res = engine.generate(prompt, max_new=max_new, temperature=temp, enable_alu=use_alu)
                payload = make_openai_completion_response(
                    str(req.get("model", model_id)),
                    res["text"].strip(),
                    completion_tokens=int(res["tokens"]),
                    meta={"tok_s": res["tok_s"], "alu_triggers": res["n_triggers"], "mounted_carts": res["mounted_carts"]},
                )
                self._send_json(200, payload)
                return

            self._send_json(404, {"error": f"Unknown route: {self.path}"})

    srv = ThreadingHTTPServer((host, int(port)), Handler)
    print(f"Serving LoomCore-Ergo-1.1T on http://{host}:{port}/v1 (model={model_id}, carts={engine.mounted_specs or 'none'})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
