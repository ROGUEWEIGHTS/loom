# Depends on: __future__, http.server, json, math, pathlib, threading, time, typing, loom.native.{packs,stream}.
# Provides: OpenAI-compatible pure-MLX threaded HTTP server (`NativeServerState`, `format_messages_prompt`, `make_native_handler`, `run_native_server`) with SSE streaming, transactional per-request cartridge/pack overrides, catalog-safe `/v1/cartridges` & `/v1/packs` hot-swap, short-alias resolution, structured OpenAI error responses, and zero-donor-RAM telemetry.
"""OpenAI-compatible pure-MLX threaded HTTP server for Loom-Core (`loom native serve`)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

from loom import __version__
from loom.native.packs import apply_cartridge_pack, discover_packs, resolve_cartridge_alias
from loom.native.stream import StreamResult, stream_generate_native

_MAX_BODY_BYTES = 2 * 1024 * 1024


def _mount_server_cartridge(model: Any, name: str, path: Path, *, alpha: float = 1.0) -> None:
    if path.is_file() and path.with_suffix(".json").is_file():
        from loom.native.atlas_mount import mount_bundle_cartridge

        rc_path, explicit_rc = getattr(model, "_bundle_router_cache_spec", (None, False))
        mount_bundle_cartridge(model, name, path, alpha=alpha, router_cache=rc_path, explicit_router_cache=explicit_rc)
    else:
        model.mount_cartridge(name, path, alpha=alpha)


def _current_turn_query(messages: list[dict[str, Any]], *, use_chat: bool) -> tuple[str | None, str | None]:
    non_empty = [m for m in messages if isinstance(m, dict) and str(m.get("content", "")).strip()]
    if not non_empty: return None, None
    last_m = non_empty[-1]
    txt = str(last_m.get("content", "")).strip()
    if not use_chat: return None, txt
    role = str(last_m.get("role", "user")).strip().lower() or "user"
    return (txt, txt) if role == "user" else (None, "")


def format_messages_prompt(messages: list[dict[str, Any]], *, use_chat: bool = True, max_turns: int = 6) -> str:
    """Convert OpenAI `messages` array into Loom native chat format, preserving system instructions across turns."""
    if not isinstance(messages, list):
        raise ValueError("'messages' must be a list of role/content objects")
    if not use_chat:
        return "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
    history: list[tuple[str, str]] = []
    pending_user: str | None = None
    sys_parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each item in 'messages' must be an object")
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "system":
            sys_parts.append(content)
        elif role == "user":
            if pending_user is not None:
                history.append((pending_user, ""))
            pending_user = content
        elif role == "assistant":
            if pending_user is not None:
                history.append((pending_user, content))
                pending_user = None
    kept = history[-max_turns:]
    sys_prefix = "\n".join(sys_parts).strip()
    parts: list[str] = []
    if kept:
        u0, a0 = kept[0]
        u0_full = f"{sys_prefix}\n{u0}".strip() if sys_prefix else u0.strip()
        parts.append(f"User: {u0_full}\nAssistant: {a0}")
        parts.extend(f"User: {u}\nAssistant: {a}" for u, a in kept[1:])
        parts.append(f"User: {(pending_user or 'Hello').strip()}\nAssistant:")
    else:
        u_final = pending_user or "Hello"
        u_final_full = f"{sys_prefix}\n{u_final}".strip() if sys_prefix else u_final.strip()
        parts.append(f"User: {u_final_full}\nAssistant:")
    return "\n".join(parts) + " "


class NativeServerState:
    """Thread-safe container for loaded `LoomVResLoopMLX`, tokenizer, and hot-swappable cartridge catalog."""

    def __init__(
        self, model: Any, tok: Any, catalog: dict[str, Path], *,
        model_id: str, default_k: int = 4, default_chat: bool = True, allow_local_paths: bool = False,
        manifest_packs: dict[str, Any] | None = None,
    ) -> None:
        self.model, self.tok, self.catalog = model, tok, dict(catalog)
        self.model_id, self.default_k, self.default_chat = str(model_id), int(default_k), bool(default_chat)
        self.allow_local_paths, self.manifest_packs = bool(allow_local_paths), manifest_packs
        self.lock = threading.Lock()

    def available_packs(self) -> dict[str, dict[str, Any]]:
        return discover_packs(self.catalog, self.manifest_packs)

    def resolve_cartridge_ref(self, ref: str) -> tuple[str, Path]:
        """Resolve a catalog name, short alias (`sql`, `rust`), or local path (when `allow_local_paths=True`)."""
        key = str(ref).strip()
        res_nm = resolve_cartridge_alias(key, self.catalog)
        if res_nm is not None:
            return res_nm, self.catalog[res_nm]
        if self.allow_local_paths:
            p = Path(key).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"Cartridge file not found: {p}")
            return p.stem.removeprefix("cart_").removesuffix("_folded"), p
        raise KeyError(f"Unknown cartridge {key!r} (available: {sorted(self.catalog.keys())})")

    def status_dict(self) -> dict[str, Any]:
        return {
            "status": "ok", "loom_version": __version__, "model": self.model_id, "default_k": self.default_k,
            "mounted_cartridges": self.model.list_cartridges(), "available_cartridges": sorted(self.catalog.keys()),
            "available_packs": sorted(self.available_packs().keys()),
            "fact_bank_facts": 0 if getattr(self.model, "_fact_bank", None) is None else int(self.model._fact_bank.keys.shape[-2]),
            "donor_ram_bytes": 0,
        }


def _openai_finish_reason(stopped_reason: str) -> str: return "length" if stopped_reason == "length" else "stop"


def _snap_model(model: Any) -> dict[str, Any]:
    rt = getattr(model, "_cart_router", None)
    return {
        "carts": dict(getattr(model, "_cartridges", {})), "alphas": dict(getattr(model, "_cart_alphas", {})),
        "baselines": dict(rt.baselines) if rt is not None else None,
        "pinned": set(rt.pinned) if (rt is not None and hasattr(rt, "pinned")) else None,
        "routed": getattr(model, "_routed_names", None),
        "auto_pins": set(getattr(model, "_auto_pinned_carts", ())) if hasattr(model, "_auto_pinned_carts") else None,
        "mask": getattr(model, "_cart_pass_mask", None), "fb": getattr(model, "_fact_bank", None),
    }


def _restore_model(model: Any, snap: dict[str, Any], *, include_fb_mask: bool = False) -> None:
    router = getattr(model, "_cart_router", None)
    if hasattr(model, "_cartridges"): model._cartridges = snap["carts"]
    if hasattr(model, "_cart_alphas"): model._cart_alphas = snap["alphas"]
    if router is not None and snap["baselines"] is not None: router.baselines = snap["baselines"]
    if router is not None and snap["pinned"] is not None: router.pinned = snap["pinned"]
    if hasattr(model, "_routed_names"): model._routed_names = snap["routed"]
    if snap["auto_pins"] is not None: model._auto_pinned_carts = snap["auto_pins"]
    if include_fb_mask and hasattr(model, "_cart_pass_mask"): model._cart_pass_mask = snap["mask"]
    if include_fb_mask and hasattr(model, "_fact_bank"): model._fact_bank = snap["fb"]


def make_native_handler(state: NativeServerState):
    """Build an OpenAI-compatible HTTP request handler bound to `state`."""

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def _send_error_json(self, code: int, msg: str, err_type: str = "invalid_request_error") -> None:
            self._send_json(code, {"error": {"message": msg, "type": err_type, "code": code}})

        def log_message(self, fmt: str, *args: Any) -> None: return

        def do_GET(self) -> None:
            if self.path == "/health":
                with state.lock: payload = state.status_dict()
                self._send_json(200, payload)
            elif self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": state.model_id, "object": "model", "owned_by": "rogueweights"}]})
            elif self.path == "/v1/cartridges":
                with state.lock: payload = {"mounted": state.model.list_cartridges(), "available": sorted(state.catalog.keys()), "packs": state.available_packs()}
                self._send_json(200, payload)
            elif self.path == "/v1/packs":
                with state.lock: payload = {"mounted": state.model.list_cartridges(), "packs": state.available_packs()}
                self._send_json(200, payload)
            else:
                self._send_error_json(404, f"Unknown GET path: {self.path}", "not_found_error")

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > _MAX_BODY_BYTES:
                    self._send_error_json(413, f"Request body exceeds {_MAX_BODY_BYTES} bytes")
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
                if not isinstance(req, dict):
                    self._send_error_json(400, "JSON request body must be an object")
                    return
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_error_json(400, f"Invalid JSON: {exc}")
                return

            try:
                if self.path == "/v1/cartridges":
                    self._handle_cartridges_post(req)
                    return
                if self.path == "/v1/chat/completions":
                    self._handle_completions_post(req)
                    return
                self._send_error_json(404, f"Unknown POST path: {self.path}", "not_found_error")
            except KeyError as exc:
                self._send_error_json(404, str(exc).strip("'"), "not_found_error")
            except (FileNotFoundError, ValueError, TypeError) as exc:
                self._send_error_json(400, str(exc))
            except Exception as exc:
                self._send_error_json(500, f"Internal server error: {type(exc).__name__}", "server_error")

        def _handle_cartridges_post(self, req: dict[str, Any]) -> None:
            # Validate all mutations before committing any state change (Astra P2-03)
            pack_req: str | None = None
            if "pack" in req and req["pack"] is not None:
                pack_req = str(req["pack"]).strip().lower()
                if pack_req not in state.available_packs():
                    raise KeyError(f"Unknown pack {req['pack']!r} (available: {sorted(state.available_packs())})")
            mount_spec: tuple[str, Path, float] | None = None
            if "mount" in req:
                nm_res, path = state.resolve_cartridge_ref(str(req["mount"]))
                m_alpha = float(req.get("alpha", 1.0))
                if not math.isfinite(m_alpha):
                    raise ValueError("alpha must be finite")
                mount_spec = (str(req.get("name") or nm_res), path, m_alpha)
            alpha_spec: tuple[str | None, float] | None = None
            if "alpha" in req and "mount" not in req:
                a_val = float(req["alpha"])
                if not math.isfinite(a_val):
                    raise ValueError("alpha must be finite")
                alpha_spec = (req.get("name"), a_val)
            fb_spec: tuple[bool, Path | None] | None = None
            if "fact_bank" in req:
                fb = req["fact_bank"]
                if not fb:
                    fb_spec = (True, None)
                elif state.allow_local_paths:
                    fb_spec = (True, Path(str(fb)).expanduser())
                else:
                    raise ValueError("Loading arbitrary fact_bank paths requires --allow-local-paths")
            with state.lock:
                snap = _snap_model(state.model)
                try:
                    if pack_req is not None:
                        apply_cartridge_pack(state.model, state.catalog, pack_req, lambda n, p: _mount_server_cartridge(state.model, n, p), manifest_packs=state.manifest_packs)
                    if mount_spec is not None:
                        _mount_server_cartridge(state.model, mount_spec[0], mount_spec[1], alpha=mount_spec[2])
                    if "unmount" in req:
                        u_ref = str(req["unmount"])
                        if u_ref == "all":
                            for nm in list(state.model.list_cartridges()): state.model.unmount_cartridge(nm)
                        else:
                            state.model.unmount_cartridge(resolve_cartridge_alias(u_ref, {k: True for k in state.model.list_cartridges()}) or u_ref)
                    if alpha_spec is not None:
                        state.model.set_cartridge_alpha(alpha_spec[0], alpha_spec[1])
                    if "pass_mask" in req:
                        state.model.set_cartridge_pass_mask(req["pass_mask"])
                    if fb_spec is not None:
                        state.model.mount_fact_bank(fb_spec[1])
                except Exception:
                    _restore_model(state.model, snap, include_fb_mask=True)
                    raise
                self._send_json(200, state.status_dict())

        def _handle_completions_post(self, req: dict[str, Any]) -> None:
            k_loops = int(req.get("k_loops", state.default_k))
            if not (1 <= k_loops <= 16):
                raise ValueError("k_loops must be between 1 and 16")
            max_tokens = int(req.get("max_tokens", 160))
            if not (1 <= max_tokens <= 1024):
                raise ValueError("max_tokens must be between 1 and 1024")
            temp = float(req.get("temperature", 0.0))
            if not (math.isfinite(temp) and temp >= 0.0):
                raise ValueError("temperature must be a finite number >= 0.0")
            rep_pen = float(req.get("repetition_penalty", 1.12 if state.default_chat else 1.0))
            use_chat = bool(req.get("chat_format", state.default_chat))
            stream = bool(req.get("stream", False))
            pass_mask = req.get("pass_mask")
            req_stops = req.get("stop")
            extra_stops = (req_stops,) if isinstance(req_stops, str) else (tuple(str(s) for s in req_stops) if isinstance(req_stops, list) else ())
            stops = (("\nUser:", "\nUser :") if use_chat else ()) + extra_stops
            messages = req.get("messages") or []
            prompt = format_messages_prompt(messages, use_chat=use_chat)
            uq, trig_pfx = _current_turn_query(messages, use_chat=use_chat)
            deck = getattr(state.model, "_silicon_deck", None)
            p_toks = len(state.tok.encode(prompt).ids)
            cfg_max_len = getattr(getattr(state.model, "cfg", None), "max_len", None)
            if cfg_max_len is not None and (p_toks + max_tokens) > int(cfg_max_len):
                raise ValueError(f"prompt_tokens ({p_toks}) + max_tokens ({max_tokens}) exceeds model max_len ({cfg_max_len})")
            cid = f"chatcmpl-loom-{int(time.time() * 1000)}"
            created = int(time.time())

            req_pack = req.get("pack")
            req_carts = req.get("cartridges")
            if req_pack is not None and req_carts is not None:
                raise ValueError("Specify either 'pack' or 'cartridges', not both")
            if req_pack is not None and str(req_pack).strip().lower() not in state.available_packs():
                raise KeyError(f"Unknown pack {req_pack!r} (available: {sorted(state.available_packs())})")
            resolved_carts: list[tuple[str, Path]] | None = None
            if req_carts is not None:
                if not isinstance(req_carts, list):
                    raise ValueError("'cartridges' must be a list of cartridge names")
                resolved_carts = [state.resolve_cartridge_ref(str(c)) for c in req_carts]
            req_alpha = float(req["cart_alpha"]) if "cart_alpha" in req else None
            if req_alpha is not None and not math.isfinite(req_alpha):
                raise ValueError("cart_alpha must be finite")

            with state.lock:
                snap = _snap_model(state.model)
                try:
                    if req_pack is not None:
                        apply_cartridge_pack(state.model, state.catalog, str(req_pack), lambda n, p: _mount_server_cartridge(state.model, n, p), manifest_packs=state.manifest_packs)
                    if resolved_carts is not None:
                        want = {nm for nm, _ in resolved_carts}
                        for nm in list(state.model.list_cartridges()):
                            if nm not in want:
                                state.model.unmount_cartridge(nm)
                        for nm, p in resolved_carts:
                            if nm not in state.model.list_cartridges():
                                _mount_server_cartridge(state.model, nm, p)
                    if req_alpha is not None:
                        state.model.set_cartridge_alpha(None, req_alpha)
                    mounted = state.model.list_cartridges()

                    if stream:
                        gen = stream_generate_native(
                            state.model, state.tok, prompt,
                            k_loops=k_loops, max_tokens=max_tokens, temp=temp,
                            stop_strings=stops, rep_penalty=rep_pen, pass_mask=pass_mask,
                            coprocessors=deck, user_query=uq, trigger_prefix=trig_pfx,
                        )
                        first_item = next(gen, None)
                        try:
                            self.send_response(200)
                            self.send_header("Content-Type", "text/event-stream")
                            self.send_header("Cache-Control", "no-cache")
                            self.end_headers()
                        except OSError:
                            return
                        try:
                            role_chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": state.model_id, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
                            self.wfile.write(f"data: {json.dumps(role_chunk)}\n\n".encode("utf-8"))
                            final_res: StreamResult | None = None
                            for delta, res in ([] if first_item is None else [first_item]):
                                if delta: self.wfile.write(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': state.model_id, 'choices': [{'index': 0, 'delta': {'content': delta}, 'finish_reason': None}]})}\n\n".encode("utf-8")); self.wfile.flush()
                                if res is not None: final_res = res
                            for delta, res in gen:
                                if delta: self.wfile.write(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': state.model_id, 'choices': [{'index': 0, 'delta': {'content': delta}, 'finish_reason': None}]})}\n\n".encode("utf-8")); self.wfile.flush()
                                if res is not None: final_res = res
                            fin_r = _openai_finish_reason(final_res.stopped_reason) if final_res else "stop"
                            done_chunk = {
                                "id": cid, "object": "chat.completion.chunk", "created": created, "model": state.model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": fin_r}],
                                "loom_meta": {
                                    "k_loops": k_loops, "mounted_cartridges": mounted,
                                    "routed_cartridges": list(final_res.routed_names) if (final_res and final_res.routed_names) else None,
                                    "coproc_events": list(final_res.coproc_events) if final_res else [],
                                    "tok_s": final_res.tok_s if final_res else 0.0, "ttft_ms": final_res.ttft_ms if final_res else 0.0, "donor_ram_bytes": 0,
                                },
                            }
                            self.wfile.write(f"data: {json.dumps(done_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8")); self.wfile.flush()
                        except Exception as exc:
                            try: self.wfile.write(f"data: {json.dumps({'error': {'message': str(exc), 'type': 'stream_error'}})}\n\ndata: [DONE]\n\n".encode("utf-8")); self.wfile.flush()
                            except OSError: pass
                        return

                    final_res = None
                    for _, res in stream_generate_native(
                        state.model, state.tok, prompt, k_loops=k_loops, max_tokens=max_tokens, temp=temp,
                        stop_strings=stops, rep_penalty=rep_pen, pass_mask=pass_mask, coprocessors=deck, user_query=uq, trigger_prefix=trig_pfx,
                    ):
                        if res is not None: final_res = res
                    assert final_res is not None
                    self._send_json(200, {
                        "id": cid, "object": "chat.completion", "created": created, "model": state.model_id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": final_res.text}, "finish_reason": _openai_finish_reason(final_res.stopped_reason)}],
                        "usage": {"prompt_tokens": p_toks, "completion_tokens": final_res.tokens, "total_tokens": p_toks + final_res.tokens},
                        "loom_meta": {
                            "k_loops": k_loops, "mounted_cartridges": mounted,
                            "routed_cartridges": list(final_res.routed_names) if final_res.routed_names else None,
                            "coproc_events": list(final_res.coproc_events),
                            "tok_s": final_res.tok_s, "ttft_ms": final_res.ttft_ms, "donor_ram_bytes": 0,
                        },
                    })
                finally:
                    _restore_model(state.model, snap)

    return Handler


def run_native_server(state: NativeServerState, *, host: str = "127.0.0.1", port: int = 8790) -> None:
    """Start the blocking threaded OpenAI-compatible HTTP server for Loom-Core."""
    srv = ThreadingHTTPServer((host, int(port)), make_native_handler(state))
    print(f"Loom Native Server v{__version__} listening on http://{host}:{port}\n  model={state.model_id} | default_k={state.default_k} | carts={state.model.list_cartridges()} | donor_ram=0 B", flush=True)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally: srv.server_close()
