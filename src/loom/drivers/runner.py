# Depends on: __future__, gc, http.server, json, pathlib, threading, time, typing, loom.drivers.ops (lazy mlx, mlx_lm, huggingface_hub, loom.drivers.{loopres,mtp,speculative}).
# Provides: High-level `GeoDriverRuntime` and minimal OpenAI-compatible HTTP server (`serve_driver_http`) that auto-attach `LoopRes R>=2` (`BlockH128`), auto-enable bundled `mtp_head_geoq4/` or `0.8B` speculative decoding, and enforce budgeted `<think>` handoffs.
"""High-level MLX runtime and OpenAI HTTP server for Triple-Gauge LoopRes GeoQ4Mix drivers."""

from __future__ import annotations

import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any

from loom.drivers.ops import (
    DEFAULT_DRIVER_SYSTEM,
    DEFAULT_HF_ORG,
    THINK_HANDOFF_TEXT,
    build_think_handoff,
    format_openai_chat_response,
    resolve_driver_spec,
    resolve_spec_config,
    split_thinking,
)


def _ensure_local_model_dir(model_spec: str | Path, *, hf_org: str = DEFAULT_HF_ORG) -> tuple[Path, str]:
    is_local, resolved = resolve_driver_spec(model_spec, hf_org=hf_org)
    if is_local:
        p = Path(resolved)
        return p, p.name
    from huggingface_hub import snapshot_download

    local_dir = Path(snapshot_download(repo_id=resolved))
    return local_dir, resolved


class GeoDriverRuntime:
    """Lazy-loaded MLX driver runtime with automatic LoopRes R>=2, MTP/draft spec decode, and `<think>` budgeting."""

    def __init__(
        self,
        model_spec: str | Path,
        *,
        num_loops: int = 2,
        spec_mode: str = "auto",
        spec_k: int | None = None,
        mtp_dir: str | Path | None = None,
        spec_draft: str | None = None,
        hf_org: str = DEFAULT_HF_ORG,
    ) -> None:
        self.model_spec = str(model_spec)
        self.hf_org = hf_org
        self.num_loops = int(num_loops)
        self._req_spec_mode = spec_mode
        self._req_spec_k = spec_k
        self._req_mtp_dir = mtp_dir
        self._req_spec_draft = spec_draft

        self.model_dir: Path | None = None
        self.model_id: str = self.model_spec
        self.spec_mode: str = "none"
        self.spec_k: int = 0
        self.loopres_active: bool = False

        self._model: Any = None
        self._tokenizer: Any = None
        self._mtp_head: Any = None
        self._draft_model: Any = None
        self._lock = threading.Lock()

    def load(self) -> float:
        """Load model weights, attach LoopRes R>=2 if bundled, and load speculative head/draft."""
        if self._model is not None:
            return 0.0
        t0 = time.perf_counter()
        try:
            from mlx_lm import load as mlx_load
        except ImportError as exc:
            raise RuntimeError(
                "MLX runtime not installed. Install with: pip install 'rogueweights-loom[mlx]'"
            ) from exc

        from loom.drivers.loopres import attach_loopres_if_present

        mdir, mid = _ensure_local_model_dir(self.model_spec, hf_org=self.hf_org)
        self.model_dir, self.model_id = mdir, mid

        cfg = resolve_spec_config(
            self._req_spec_mode,
            model_dir=mdir,
            mtp_dir=self._req_mtp_dir,
            spec_draft=self._req_spec_draft,
            spec_k=self._req_spec_k,
        )
        self.spec_mode, self.spec_k = str(cfg["mode"]), int(cfg["k"])

        model, tokenizer = mlx_load(str(mdir))
        router = attach_loopres_if_present(model, mdir, num_loops=self.num_loops)
        self.loopres_active = router is not None

        mtp_head, draft_model = None, None
        if self.spec_mode == "mtp":
            from loom.drivers.mtp import MTPTransplantHead

            mtp_head = MTPTransplantHead.from_pretrained(cfg["mtp_dir"])
        elif self.spec_mode == "draft":
            from loom.drivers.speculative import load_speculative_draft

            draft_model = load_speculative_draft(cfg["draft"], bits=8, group_size=64)

        self._model, self._tokenizer = model, tokenizer
        self._mtp_head, self._draft_model = mtp_head, draft_model
        return round(time.perf_counter() - t0, 2)

    def _gen_one(self, prompt: str, *, max_tokens: int, temp: float, top_p: float) -> dict[str, Any]:
        if temp <= 1e-6 and self._mtp_head is not None:
            from loom.drivers.mtp import generate_mtp_speculative

            return generate_mtp_speculative(
                self._model, self._mtp_head, self._tokenizer, prompt,
                max_tokens=max_tokens, draft_k=self.spec_k,
            )
        if temp <= 1e-6 and self._draft_model is not None:
            from loom.drivers.speculative import speculative_generate_greedy

            return speculative_generate_greedy(
                self._model, self._draft_model, self._tokenizer, prompt,
                max_tokens=max_tokens, num_draft_tokens=self.spec_k,
            )
        from mlx_lm import generate as mlx_generate
        from mlx_lm.sample_utils import make_sampler

        t0 = time.perf_counter()
        text = mlx_generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=float(temp), top_p=float(top_p)),
            verbose=False,
        )
        dt = max(1e-6, time.perf_counter() - t0)
        n_tok = len(self._tokenizer.encode(text, add_special_tokens=False))
        return {"text": text, "n_tokens": n_tok, "tok_s": round(n_tok / dt, 2)}

    def generate_messages(
        self,
        messages: list[dict[str, str]],
        *,
        enable_think: bool = True,
        think_budget: int = 900,
        max_tokens: int = 1024,
        temp: float = 0.0,
        top_p: float = 0.95,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate a response with optional budgeted `<think>` handoff and exact speculative decoding."""
        with self._lock:
            self.load()
            import mlx.core as mx

            if seed is not None:
                mx.random.seed(int(seed))
            t0 = time.perf_counter()
            try:
                prompt = self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=bool(enable_think)
                )
            except TypeError:
                prompt = self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            prompt_toks = len(self._tokenizer.encode(prompt, add_special_tokens=False))

            if not enable_think:
                p_no = prompt if "</think>" in prompt[-16:] else (prompt + "<think>\n\n</think>\n")
                r = self._gen_one(p_no, max_tokens=int(max_tokens), temp=float(temp), top_p=float(top_p))
                gc.collect()
                mx.clear_cache()
                think, ans = split_thinking(r["text"])
                return {
                    "text": ans, "thinking": think, "raw_text": r["text"],
                    "prompt_tokens": prompt_toks, "completion_tokens": int(r.get("n_tokens", 0)),
                    "tok_s": float(r.get("tok_s", 0.0)), "elapsed_s": round(time.perf_counter() - t0, 2),
                    "spec_mode": self.spec_mode if temp <= 1e-6 else "none",
                }

            p_think = prompt if "<think>" in prompt[-16:] else (prompt + "<think>\n")
            budget = max(1, int(think_budget))
            r1 = self._gen_one(p_think, max_tokens=budget, temp=float(temp), top_p=float(top_p))
            out1 = r1["text"]
            gc.collect()
            mx.clear_cache()

            total_toks = int(r1.get("n_tokens", 0))
            if "</think>" in out1:
                if total_toks < budget - 1:
                    raw = out1
                else:
                    r2 = self._gen_one(p_think + out1, max_tokens=int(max_tokens), temp=float(temp), top_p=float(top_p))
                    raw = out1 + r2["text"]
                    total_toks += int(r2.get("n_tokens", 0))
                    gc.collect()
                    mx.clear_cache()
            else:
                p_ans = build_think_handoff(p_think, out1)
                r2 = self._gen_one(p_ans, max_tokens=int(max_tokens), temp=float(temp), top_p=float(top_p))
                raw = out1 + THINK_HANDOFF_TEXT + r2["text"]
                total_toks += int(r2.get("n_tokens", 0))
                gc.collect()
                mx.clear_cache()

            dt = max(1e-6, time.perf_counter() - t0)
            think, ans = split_thinking(raw)
            return {
                "text": ans, "thinking": think, "raw_text": raw,
                "prompt_tokens": prompt_toks, "completion_tokens": total_toks,
                "tok_s": round(total_toks / dt, 2), "elapsed_s": round(dt, 2),
                "spec_mode": self.spec_mode if temp <= 1e-6 else "none",
            }


def serve_driver_http(
    runtime: GeoDriverRuntime,
    *,
    host: str = "127.0.0.1",
    port: int = 8795,
    default_think: bool = True,
    default_think_budget: int = 900,
    default_max_tokens: int = 1024,
    default_system: str = DEFAULT_DRIVER_SYSTEM,
) -> None:
    """Serve a loaded GeoDriverRuntime over an OpenAI-compatible HTTP endpoint."""
    load_s = runtime.load()
    print(
        f"[loom driver serve] model={runtime.model_id} | loopres_R={runtime.num_loops if runtime.loopres_active else 1} "
        f"| spec={runtime.spec_mode}(K={runtime.spec_k}) | load={load_s}s | http://{host}:{port}/v1",
        flush=True,
    )

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {
                    "ok": True, "model": runtime.model_id,
                    "loopres_active": runtime.loopres_active, "num_loops": runtime.num_loops,
                    "spec_mode": runtime.spec_mode, "spec_k": runtime.spec_k,
                })
                return
            if self.path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": runtime.model_id, "object": "model", "owned_by": "rogueweights"}],
                })
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": f"Unknown path: {self.path}"})
                return
            nbytes = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(nbytes).decode("utf-8")) if nbytes > 0 else {}
            msgs = list(req.get("messages") or [])
            if not msgs or msgs[0].get("role") != "system":
                msgs = [{"role": "system", "content": default_system}] + msgs
            res = runtime.generate_messages(
                msgs,
                enable_think=bool(req.get("enable_thinking", default_think)),
                think_budget=int(req.get("think_budget", default_think_budget)),
                max_tokens=int(req.get("max_tokens", default_max_tokens)),
                temp=float(req.get("temperature", 0.0)),
                top_p=float(req.get("top_p", 0.95)),
                seed=req.get("seed"),
            )
            self._send_json(200, format_openai_chat_response(
                model_id=runtime.model_id,
                answer=res["text"],
                thinking=res["thinking"],
                prompt_tokens=res["prompt_tokens"],
                completion_tokens=res["completion_tokens"],
                extra_meta={
                    "tok_s": res["tok_s"], "elapsed_s": res["elapsed_s"],
                    "spec_mode": res["spec_mode"], "loopres_R": runtime.num_loops if runtime.loopres_active else 1,
                },
            ))

    srv = ThreadingHTTPServer((host, int(port)), _Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
