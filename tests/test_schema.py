# Depends on: json, tempfile, unittest, pathlib, numpy, loom.align, loom.schema.
# Provides: Fast pure-CPU unit tests for Loom schema validation, SHA-256 tamper detection, scaled FP16 .loomkey precision (including Gemma-3 1e-5 weights), associative union stacking, and char-boundary alignment.
"""Pure-CPU unit tests for loom.schema and loom.align."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from loom.align import align_prompt_tokens_by_char
from loom.schema import (
    convert_loomkey_fp16,
    load_loomkey,
    merge_expert_maps,
    save_loomkey,
    sha256_file,
    validate_loomcore,
    validate_package,
)


class TestSchemaAndAlign(unittest.TestCase):
    def test_scaled_fp16_loomkey_preserves_gemma3_tiny_weights_and_detects_tamper(self):
        rng = np.random.default_rng(123)
        w_tiny = rng.standard_normal((64, 96)).astype(np.float32) * 1e-5
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            k32, k16 = root / "k32.loomkey", root / "k16.loomkey"
            save_loomkey(
                k32, mode="split_bus", host={"key": "gemma3_1b"}, donor={"cut_layer": 4},
                calibration={}, fit_metrics={}, W_key=w_tiny,
                bus_names=["s0", "s1", "s2"], per_bus_lam={"s0": 1.0, "s1": 1.0, "s2": 1.0}, dtype="float32",
            )
            convert_loomkey_fp16(k32, k16)
            self.assertLess((k16 / "bridge.npz").stat().st_size, (k32 / "bridge.npz").stat().st_size * 0.6)
            _, arrs = load_loomkey(k16, preserve_compact=False)
            rel_err = float(np.linalg.norm(arrs["W_key"] - w_tiny) / np.linalg.norm(w_tiny))
            self.assertLess(rel_err, 1e-3)

            # Tamper detection
            (k16 / "bridge.npz").write_bytes((k16 / "bridge.npz").read_bytes()[:-4] + b"XXXX")
            with self.assertRaises(ValueError):
                validate_package(k16)

    def test_loomcore_validation_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as td:
            lc = Path(td) / "core"
            lc.mkdir()
            fp = lc / "loomcore.safetensors"
            fp.write_bytes(b"hello-loom")
            (lc / "manifest.json").write_text(json.dumps({
                "kind": "loomcore",
                "files": {"loomcore.safetensors": {"sha256": sha256_file(fp), "bytes": fp.stat().st_size}},
            }))
            self.assertEqual(validate_loomcore(lc)["kind"], "loomcore")
            fp.write_bytes(b"tampered!!")
            with self.assertRaises(ValueError):
                validate_loomcore(lc)

    def test_associative_expert_union(self):
        a = {"4": [1, 5, 9], "12": [2, 3]}
        b = {"4": [5, 11], "12": [3, 8]}
        c = {"4": [1, 11]}
        self.assertEqual(merge_expert_maps([a, b]), {"4": [1, 5, 9, 11], "12": [2, 3, 8]})
        self.assertEqual(merge_expert_maps([merge_expert_maps([a, b]), c]), merge_expert_maps([a, merge_expert_maps([b, c])]))

    def test_char_boundary_alignment_across_split_subwords(self):
        # Host splits "hospital" into 2 tokens ending at chars 4 and 8; donor has 1 token ending at char 8
        idx = align_prompt_tokens_by_char({4: 0, 8: 1}, 2, {8: 0}, 1)
        self.assertEqual(idx.tolist(), [1])


if __name__ == "__main__":
    unittest.main()
