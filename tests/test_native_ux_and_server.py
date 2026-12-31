# Depends on: __future__, argparse, contextlib, io, json, pathlib, tempfile, threading, unittest, urllib.request, http.server, numpy, loom.cli, loom.native.{commands,server,stream}.
# Provides: Pure-CPU and optional-MLX unit tests certifying `loom native` CLI subcommands (`chat`, `serve`, `shrinkwrap`, `pack-atlas`, `compile`), incremental token streaming (`stream_generate_native`), OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/cartridges`, `/v1/chat/completions` both JSON and SSE), and shrinkwrap/pack-atlas CLI `--json` round-trips.
"""Unit tests for loom native streaming, OpenAI HTTP server, and shrinkwrap/pack-atlas CLI UX."""

from __future__ import annotations

import argparse
import contextlib
from http.server import HTTPServer
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from loom.cli import build_parser
from loom.native.server import NativeServerState, format_messages_prompt, make_native_handler
from loom.native.stream import StreamResult, _trim_stop_delta, stream_generate_native

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    HAS_MLX = False
try:
    import scry as _scry_mod  # noqa: F401
    HAS_SCRY = True
except ImportError:
    HAS_SCRY = False


class _ToyTok:
    def __init__(self) -> None:
        self._vocab = {0: "<eos>", 1: "Hello", 2: " world", 3: "!", 4: "\nUser:"}

    def token_to_id(self, s: str) -> int | None:
        return 0 if s == "<eos>" else None

    def encode(self, s: str):
        class _Enc:
            ids = [1, 2]
        return _Enc()

    def decode(self, ids: list[int]) -> str:
        return "".join(self._vocab.get(int(i), "x") for i in ids)


class _ToyModel:
    def __init__(self) -> None:
        self.core = [None, None]
        self._cartridges: dict[str, str] = {}
        self._cart_alphas: dict[str, float] = {}
        self._cart_router = type("_R", (), {"baselines": {"demo": (0.1, 0.2)}})()
        self._fact_bank = None
        self._cart_pass_mask = None
        self.last_halt_trace = None
        self.last_route_decision = None
        self._seq = [1, 2, 3, 0]
        self._pos = 0

    def list_cartridges(self) -> list[str]:
        return sorted(self._cartridges.keys())

    def mount_cartridge(self, name: str, source: Path | str, *, alpha: float = 1.0) -> None:
        self._cartridges[name] = str(source)
        self._cart_alphas[name] = float(alpha)

    def unmount_cartridge(self, name: str) -> bool:
        self._cart_alphas.pop(name, None)
        self._cart_router.baselines.pop(name, None)
        return self._cartridges.pop(name, None) is not None

    def set_cartridge_alpha(self, name: str | None, alpha: float) -> None:
        if name is None:
            for k in self._cartridges:
                self._cart_alphas[k] = float(alpha)
        elif name in self._cartridges:
            self._cart_alphas[name] = float(alpha)

    def set_cartridge_pass_mask(self, mask) -> None:
        self._cart_pass_mask = mask

    def mount_fact_bank(self, source) -> int:
        self._fact_bank = None
        return 0

    def __call__(self, ids, k_loops=4, cache=None, adaptive_halt=None, cartridge_pass_mask=None, prefix_embeds=None):
        import mlx.core as mx

        t = int(ids.shape[1])
        if t > 1:
            self._pos = 0
        tok_id = self._seq[min(self._pos, len(self._seq) - 1)]
        self._pos += 1
        arr = np.full((1, t, 8), -5.0, dtype=np.float32)
        arr[0, -1, tok_id] = 10.0
        return mx.array(arr)


class TestNativeUXAndServerPureCPU(unittest.TestCase):
    def test_cli_registers_all_ergonomic_subcommands(self) -> None:
        parser = build_parser()
        for cmd in (
            ["native", "chat", "--model", "v1.5"],
            ["native", "serve", "--port", "8799", "--facts", "bank.safetensors", "--eos-dial", "dial.safetensors"],
            ["native", "shrinkwrap", "in.safetensors", "-o", "out.safetensors", "--json"],
            ["native", "pack-atlas", "a.safetensors", "b.safetensors", "-o", "atlas.safetensors", "--json"],
            ["native", "compile", "--ir", "ir.json", "-o", "skill.safetensors", "--shrinkwrap"],
        ):
            ns = parser.parse_args(cmd)
            self.assertEqual(ns.cmd, "native")
            self.assertTrue(callable(ns.func))

    def test_format_messages_prompt_handles_system_and_turns(self) -> None:
        p = format_messages_prompt([
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Explain RCU."},
        ])
        self.assertIn("Be concise.\nHi", p)
        self.assertTrue(p.endswith("User: Explain RCU.\nAssistant: "))
        # System-only messages must not be dropped (Astra P2-07)
        p_sys = format_messages_prompt([{"role": "system", "content": "Only system."}])
        self.assertIn("Only system.", p_sys)
        # Earliest stop string wins regardless of tuple order (Astra P1-16)
        emit, hit = _trim_stop_delta("", "abc STOP1 def STOP2", ("STOP2", "STOP1"))
        self.assertEqual(emit, "abc ")
        self.assertTrue(hit)


@unittest.skipUnless(HAS_MLX, "mlx not installed")
class TestNativeStreamServerAndShrinkwrapMLX(unittest.TestCase):
    def test_streaming_and_openai_http_server_sse_and_cartridges(self) -> None:
        model, tok = _ToyModel(), _ToyTok()
        deltas: list[str] = []
        final: StreamResult | None = None
        for d, res in stream_generate_native(model, tok, "hi", k_loops=2, max_tokens=8):
            if d:
                deltas.append(d)
            if res is not None:
                final = res
        self.assertEqual("".join(deltas), "Hello world!")
        self.assertIsNotNone(final)
        assert final is not None
        self.assertEqual(final.stopped_reason, "eos")

        # Live OpenAI HTTP server test on ephemeral localhost port
        state = NativeServerState(model, tok, {"demo": Path("demo.safetensors")}, model_id="loom-test", default_k=2)
        srv = HTTPServer(("127.0.0.1", 0), make_native_handler(state))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/health") as r:
                health = json.loads(r.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["donor_ram_bytes"], 0)

            # Mount via POST /v1/cartridges
            req_m = Request(
                f"http://127.0.0.1:{port}/v1/cartridges",
                data=json.dumps({"mount": "demo", "name": "demo"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_m) as r:
                st = json.loads(r.read().decode("utf-8"))
            self.assertIn("demo", st["mounted_cartridges"])

            # Non-streaming chat completion with transactional override & total_tokens (Astra P1-02, P2-06)
            req_c = Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 8,
                    "cartridges": [],
                    "stop": "!",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_c) as r:
                comp = json.loads(r.read().decode("utf-8"))
            self.assertEqual(comp["choices"][0]["message"]["content"], "Hello world")
            self.assertEqual(comp["usage"]["total_tokens"], comp["usage"]["prompt_tokens"] + comp["usage"]["completion_tokens"])
            self.assertEqual(comp["loom_meta"]["donor_ram_bytes"], 0)
            self.assertIn("demo", model.list_cartridges())  # restored after per-request override
            self.assertIn("demo", model._cart_router.baselines)  # Astra Pass-2 P1-01 router calibration preserved!

            # Unknown cartridge rejected with structured 404 (Astra P1-01, P1-03)
            req_bad = Request(
                f"http://127.0.0.1:{port}/v1/cartridges",
                data=json.dumps({"mount": "/etc/passwd"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(req_bad)
            self.assertEqual(ctx.exception.code, 404)

            # SSE streaming chat completion includes initial role chunk (Astra P2-06)
            req_s = Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 8}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req_s) as r:
                sse = r.read().decode("utf-8")
            self.assertIn("data: [DONE]", sse)
            self.assertIn('"role": "assistant"', sse)
            self.assertIn("Hello", sse)
        finally:
            srv.shutdown()
            srv.server_close()

    @unittest.skipUnless(HAS_SCRY, "rogueweights-scry optional compress extra not installed")
    def test_cli_shrinkwrap_and_pack_atlas_json(self) -> None:
        from safetensors.numpy import save_file
        from loom.native.commands import cmd_native_pack_atlas, cmd_native_shrinkwrap

        rng = np.random.default_rng(31)
        with tempfile.TemporaryDirectory() as td:
            c1, c2 = Path(td) / "cart_a_folded.safetensors", Path(td) / "cart_b_folded.safetensors"
            for p in (c1, c2):
                save_file({
                    "gate_proj.weight": rng.standard_normal((64, 64)).astype(np.float32),
                    "up_proj.weight": rng.standard_normal((64, 64)).astype(np.float32),
                    "down_proj.weight": rng.standard_normal((64, 64)).astype(np.float32),
                    "router.weight": rng.standard_normal((1, 64)).astype(np.float32),
                    "router.bias": np.array([-2.0], dtype=np.float32),
                    "write_s0_s2": np.array([0.8, 0.8], dtype=np.float32),
                }, str(p))
            out_sw = Path(td) / "a_tuck.safetensors"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cmd_native_shrinkwrap(argparse.Namespace(
                    input=c1, out=out_sw, r_in=16, r_out=16, neurons=64, bits=4, group_size=64, dense_only=False, json=True,
                ))
            rep_sw = json.loads(buf.getvalue())
            self.assertGreater(rep_sw["compression_ratio"], 1.0)

            out_at = Path(td) / "atlas.safetensors"
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                cmd_native_pack_atlas(argparse.Namespace(
                    inputs=[c1, c2], out=out_at, r_shared=16, r_priv=16, r_out=16, neurons=64, bits=4, group_size=64, json=True,
                ))
            rep_at = json.loads(buf2.getvalue())
            self.assertEqual(rep_at["n_skills"], 2)
            self.assertGreater(rep_at["compression_ratio"], 1.0)


if __name__ == "__main__":
    unittest.main()
