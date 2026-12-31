# Depends on: __future__, json, pathlib, tempfile, unittest, numpy, loom.cli, loom.ergo.catalog, loom.ergo.server, loom.ergo.silicon_alu.
# Provides: Pure-CPU unit tests for `loom.ergo` covering Router-Triggered Silicon ALU math/calculus/safety, cartridge discovery & path resolution, OpenAI HTTP response formatting, and `loom ergo` CLI wiring.
"""Pure-CPU unit tests for `loom.ergo` (LoomCore-Ergo-1.1T CLI, Silicon ALU, catalog & server)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from loom.cli import build_parser
from loom.ergo.catalog import discover_ergo_cartridges, resolve_ergo_cartridge_path
from loom.ergo.server import format_ergo_chat_prompt, make_openai_completion_response
from loom.ergo.silicon_alu import ALU_ROUTER_CONE, score_alu_router_cone, try_eval_math_trigger


class TestErgoSiliconALU(unittest.TestCase):
    def test_arithmetic_and_large_numbers(self) -> None:
        self.assertEqual(try_eval_math_trigger("47 + 85 ="), ("arithmetic", " 132"))
        self.assertEqual(try_eval_math_trigger("17 * 23 ="), ("arithmetic", " 391"))
        self.assertEqual(try_eval_math_trigger("987 * 654 ="), ("arithmetic", " 645498"))
        self.assertEqual(try_eval_math_trigger("12345 + 67890 ="), ("arithmetic", " 80235"))
        self.assertIsNone(try_eval_math_trigger("3x + 7 - 7 ="))
        self.assertEqual(try_eval_math_trigger("3x + 7 - 7 = 22 - 7 ="), ("arithmetic", " 15"))
        self.assertEqual(try_eval_math_trigger("log_2(64) ="), ("log", " 6"))

    def test_linear_and_calculus(self) -> None:
        self.assertEqual(try_eval_math_trigger("If 3x + 7 = 22, then x ="), ("linear_eq", " 5"))
        self.assertEqual(try_eval_math_trigger("If 6x - 5 = 4x + 9, then x ="), ("linear_eq", " 7"))
        self.assertEqual(
            try_eval_math_trigger("The derivative of f(x) = x^3 + 4x^2 - 5x with respect to x is f'(x) ="),
            ("derivative", " 3x^2 + 8x - 5"),
        )
        self.assertEqual(try_eval_math_trigger("The derivative of sin(x) with respect to x is"), ("derivative", " cos(x)"))
        self.assertEqual(try_eval_math_trigger("The antiderivative of 3x^2 dx is"), ("integral", " x^3"))

    def test_code_and_prose_safety(self) -> None:
        self.assertIsNone(try_eval_math_trigger("def binary_search(nums):\n    left ="))
        self.assertIsNone(try_eval_math_trigger("    if nums[mid] =="))
        self.assertIsNone(try_eval_math_trigger("```python\n3 + 4 ="))
        self.assertIsNone(try_eval_math_trigger('{"name": "Dr. Elena Vasquez", "age": 41}'))

    def test_router_cone_score(self) -> None:
        m = np.zeros((63, 256), dtype=np.float64)
        self.assertEqual(score_alu_router_cone(m), 0.0)
        for li, ei in ALU_ROUTER_CONE:
            m[li - 1, ei] = 0.1
        self.assertAlmostEqual(score_alu_router_cone(m), 0.1 * len(ALU_ROUTER_CONE), places=9)


class TestErgoCatalogServerAndCLI(unittest.TestCase):
    def test_cartridge_discovery_and_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            croot = Path(td)
            c1 = croot / "alu_math_q2"
            c1.mkdir()
            (c1 / "manifest.json").write_text(
                json.dumps({"name": "alu_q2", "quant_mode": "affine", "bits_up": 2, "bits_dn": 2, "n_experts": 256, "layer_to_eids": {"40": [94]}}),
                encoding="utf-8",
            )
            (c1 / "cartridge.safetensors").write_bytes(b"0" * 1024)
            found = discover_ergo_cartridges(croot)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["id"], "alu_math_q2")
            self.assertEqual(found[0]["format"], "affine Q2/2")
            self.assertEqual(resolve_ergo_cartridge_path("alu_math_q2", croot), c1)
            self.assertEqual(resolve_ergo_cartridge_path(str(c1), croot), c1)
            with self.assertRaises(FileNotFoundError):
                resolve_ergo_cartridge_path("nonexistent", croot)

    def test_openai_server_helpers(self) -> None:
        p = format_ergo_chat_prompt([{"role": "user", "content": "Hello"}])
        self.assertEqual(p, "### user\nHello\n### assistant\n")
        resp = make_openai_completion_response("loomcore-ergo-1.1t", "Hi!", completion_tokens=2, meta={"alu_triggers": 0})
        self.assertEqual(resp["choices"][0]["message"]["content"], "Hi!")
        self.assertEqual(resp["loom_ergo"]["alu_triggers"], 0)

    def test_cli_subcommands_parse(self) -> None:
        ap = build_parser()
        a_pull = ap.parse_args(["ergo", "pull", "--cart", "alu_math_k256_balsort_q2_e92"])
        self.assertEqual(a_pull.ergo_cmd, "pull")
        self.assertEqual(a_pull.cart, ["alu_math_k256_balsort_q2_e92"])

        a_gen = ap.parse_args(["ergo", "generate", "--prompt", "17 * 23 =", "--cart", "a", "--cart", "b", "--stream"])
        self.assertEqual(a_gen.ergo_cmd, "generate")
        self.assertEqual(a_gen.cart, ["a", "b"])
        self.assertTrue(a_gen.stream)

        a_srv = ap.parse_args(["ergo", "serve", "--port", "9090", "--no-silicon-alu"])
        self.assertEqual(a_srv.ergo_cmd, "serve")
        self.assertEqual(a_srv.port, 9090)
        self.assertTrue(a_srv.no_silicon_alu)

        a_chat = ap.parse_args(["ergo", "chat"])
        self.assertEqual(a_chat.ergo_cmd, "chat")
        a_carts = ap.parse_args(["ergo", "carts"])
        self.assertEqual(a_carts.ergo_cmd, "carts")


if __name__ == "__main__":
    unittest.main()
