# Depends on: __future__, json, pathlib, tempfile, unittest, numpy, loom.runtime.{arch,deepseek_v41_engine}.
# Provides: Pure-CPU unit tests verifying architecture detection for DeepSeek-V4.1-Flash (`deepseek_v41`) and SU-01 (`qwen3_moe`) plus DeepSeek-V4.1 LoomCore weight key sanitization and o_a_proj reshaping.
"""Pure-CPU unit tests for DeepSeek-V4.1-Flash and Qwen3-MoE (SU-01) LoomCore wiring."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from loom.runtime.arch import detect_core_arch
from loom.runtime.deepseek_v41_engine import _sanitize_deepseek_loomcore_weights


class TestNewDonorsWiring(unittest.TestCase):
    def test_detect_core_arch_deepseek_and_su01(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ds_dir = Path(td) / "ds"
            ds_dir.mkdir()
            (ds_dir / "config.json").write_text(json.dumps({
                "model_type": "deepseek_v41",
                "text_config": {
                    "model_type": "deepseek_v41_text", "num_hidden_layers": 40,
                    "n_routed_experts": 384, "num_experts_per_tok": 6, "hidden_size": 5120, "hc_mult": 4,
                },
            }))
            spec_ds = detect_core_arch(ds_dir)
            self.assertEqual(spec_ds.arch, "deepseek_v41")
            self.assertEqual(spec_ds.layer_start, 0)
            self.assertEqual(spec_ds.num_experts, 384)
            self.assertEqual(spec_ds.hc_count, 4)

            su_dir = Path(td) / "su"
            su_dir.mkdir()
            (su_dir / "config.json").write_text(json.dumps({
                "model_type": "qwen3_moe", "num_hidden_layers": 48,
                "num_experts": 128, "num_experts_per_tok": 8, "hidden_size": 2048,
            }))
            spec_su = detect_core_arch(su_dir)
            self.assertEqual(spec_su.arch, "qwen3_moe")
            self.assertEqual(spec_su.layer_start, 0)
            self.assertEqual(spec_su.routing_policy, "renorm_if_hit")

    def test_sanitize_deepseek_v41_loomcore_weights(self) -> None:
        raw = {
            "language_model.embed.weight": np.zeros((10, 16), dtype=np.float32),
            "language_model.head.weight": np.zeros((10, 16), dtype=np.float32),
            "language_model.layers.2.attn.wq_a.weight": np.zeros((4, 4), dtype=np.uint32),
            "language_model.layers.2.attn.wq_a.scales": np.zeros((4, 1), dtype=np.uint8),
            "language_model.layers.2.attn.wo_a.weight": np.zeros((16, 8), dtype=np.float32),
            "language_model.layers.2.attn.indexer.wq_b.weight": np.zeros((8, 4), dtype=np.uint32),
            "language_model.layers.2.attn.indexer.wq_b.scales": np.zeros((8, 1), dtype=np.uint8),
            "language_model.layers.2.ffn.shared_experts.w1.weight": np.zeros((8, 4), dtype=np.uint32),
            "language_model.layers.2.ffn.shared_experts.w1.scales": np.zeros((8, 1), dtype=np.uint8),
            "language_model.layers.2.ffn.gate.bias_vl": np.zeros((4,), dtype=np.float32),
            "language_model.layers.1.engram.k_weight": np.zeros((4, 4), dtype=np.float32),
            "vision.blocks.0.attn.wo.weight": np.zeros((4, 4), dtype=np.float32),
        }
        clean, q_pref = _sanitize_deepseek_loomcore_weights(raw, o_groups=8)
        self.assertIn("model.embed_tokens.weight", clean)
        self.assertIn("lm_head.weight", clean)
        self.assertIn("model.layers.2.self_attn.q_a_proj.weight", clean)
        self.assertIn("model.layers.2.self_attn.indexer.q_b_proj.weight", clean)
        self.assertIn("model.layers.2.mlp.shared_experts.gate_proj.weight", clean)
        self.assertEqual(clean["model.layers.2.self_attn.o_a_proj.weight"].shape, (8, 2, 8))
        self.assertNotIn("vision.blocks.0.attn.wo.weight", clean)
        self.assertFalse(any("engram" in k or "bias_vl" in k for k in clean))
        self.assertIn("model.layers.2.mlp.shared_experts.gate_proj", q_pref)


if __name__ == "__main__":
    unittest.main()
