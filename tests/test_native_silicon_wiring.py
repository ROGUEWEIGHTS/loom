# Depends on: __future__, pathlib, tempfile, unittest, numpy, loom.cli, loom.native.{bundle,silicon_alu,silicon_runtime,stream}.
# Provides: Pure-CPU and optional-MLX unit tests verifying Silicon Co-Processor cone discovery in `bundle.py`, `SiliconCoprocessorDeck` dispatch/slash commands, CLI flag parsing, and live `stream_generate_native` co-processor injection.
"""Unit tests for Silicon Co-Processor wiring in `loom native`."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from loom.cli import build_parser
from loom.native.bundle import discover_silicon_cones, resolve_native_bundle
from loom.native.silicon_alu import GeometricConeGate
from loom.native.silicon_runtime import SiliconCoprocessorDeck, handle_silicon_slash_command, load_silicon_cones
from loom.native.stream import StreamResult, stream_generate_native

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    HAS_MLX = False


class _MockGate:
    def __init__(self, active: bool, score: float = 0.85) -> None:
        self._active = active
        self._score = score

    def is_active(self, h_tap: np.ndarray, *, drop_first: bool = True) -> tuple[bool, float]:
        return self._active, self._score


class TestSiliconWiringPureCPU(unittest.TestCase):
    def test_discover_and_load_silicon_cones(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cones_dir = root / "cones"
            cones_dir.mkdir()
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            (root / "weights_fp32.safetensors").write_bytes(b"")
            for kind in ("alu", "logic", "util", "science", "fact"):
                np.savez(
                    cones_dir / f"silicon_{kind}_cone_v15.npz",
                    direction=np.ones(8, dtype=np.float64) / np.sqrt(8.0),
                    neutral_mean=np.zeros(8, dtype=np.float64),
                    threshold=np.array([0.33], dtype=np.float64),
                )
            found = discover_silicon_cones(cones_dir)
            self.assertEqual(sorted(found.keys()), ["alu", "fact", "logic", "science", "util"])
            info = resolve_native_bundle(root)
            self.assertEqual(sorted(info["cones"].keys()), ["alu", "fact", "logic", "science", "util"])
            loaded = load_silicon_cones(found)
            self.assertIsInstance(loaded["alu"], GeometricConeGate)
            self.assertAlmostEqual(loaded["alu"].threshold, 0.33, places=5)

    def test_deck_probe_triggers_and_slash_commands(self) -> None:
        deck = SiliconCoprocessorDeck(
            {"alu": _MockGate(True), "util": _MockGate(True), "science": _MockGate(True), "logic": _MockGate(True)},
        )
        hit_alu = deck.probe_trigger("What is 987 * 654 =", {"alu": True}, is_user_query=True)
        self.assertIsNotNone(hit_alu)
        assert hit_alu is not None
        self.assertEqual(hit_alu[0], "alu")
        self.assertIn("645498", hit_alu[1])

        hit_sci = deck.probe_trigger("What is the molar mass of H2O?", {"science": True}, is_user_query=True)
        self.assertIsNotNone(hit_sci)
        assert hit_sci is not None
        self.assertEqual(hit_sci[0], "science")
        self.assertIn("18.015", hit_sci[1])

        self.assertTrue(handle_silicon_slash_command("/alu off", None, None, deck, []))
        self.assertFalse(deck.enabled["alu"])
        self.assertTrue(handle_silicon_slash_command("/exec print(6*7)", None, None, deck, []))
        self.assertFalse(handle_silicon_slash_command("hello world", None, None, deck, []))

    def test_cli_parses_coproc_and_memory_b_flags(self) -> None:
        parser = build_parser()
        ns = parser.parse_args([
            "native", "generate", "--model", "v1.5", "--mount-all",
            "--fact", "The secret code of Project Zephyr is 9941.",
            "--db", "demo.sqlite", "--code-fn", "add", "--code-test", "assert add(1,2)==3",
            "--prompt", "test",
        ])
        self.assertTrue(ns.mount_all)
        self.assertEqual(ns.fact, ["The secret code of Project Zephyr is 9941."])
        self.assertEqual(ns.db, "demo.sqlite")
        self.assertEqual(ns.code_fn, "add")


@unittest.skipUnless(HAS_MLX, "mlx not installed")
class TestSiliconStreamInjectionMLX(unittest.TestCase):
    def test_stream_generate_native_injects_coproc_hit(self) -> None:
        class _Tok:
            def token_to_id(self, s: str):
                return 0 if s == "<eos>" else None

            def encode(self, s: str):
                class _E:
                    ids = [1] if "645498" not in s else [2]
                return _E()

            def decode(self, ids: list[int]) -> str:
                return "".join("645498" if i == 2 else "x" for i in ids)

        class _Model:
            core = [None]
            _cartridges: dict = {}
            last_halt_trace = None
            last_route_decision = None

            def __call__(self, ids, **kwargs):
                arr = np.full((1, int(ids.shape[1]), 4), -5.0, dtype=np.float32)
                arr[0, -1, 0] = 10.0
                return mx.array(arr)

        class _Deck:
            digit_mask_ids = None

            def has_active_cones(self) -> bool:
                return True

            def score_prompt(self, model, tok, text: str):
                return {"alu": True}, {"alu": 0.91}

            def probe_trigger(self, probe_txt, active_cones, *, is_user_query=False, stop_strings=()):
                return ("alu", "645498") if is_user_query else None

        chunks: list[str] = []
        final: StreamResult | None = None
        for d, r in stream_generate_native(
            _Model(), _Tok(), "User: 987 * 654 =\nAssistant: ",
            k_loops=1, max_tokens=8, stop_strings=("\nUser:",),
            coprocessors=_Deck(), user_query="987 * 654 =",
        ):
            if d:
                chunks.append(d)
            if r is not None:
                final = r
        self.assertEqual("".join(chunks), "645498")
        assert final is not None
        self.assertEqual(final.stopped_reason, "coproc")
        self.assertEqual(final.coproc_events, ("ALU(0.91)",))


if __name__ == "__main__":
    unittest.main()
