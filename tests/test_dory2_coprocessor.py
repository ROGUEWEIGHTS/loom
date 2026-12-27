# Depends on: __future__, unittest, numpy, loom.runtime.{catalog,static_wu}.
# Provides: Pure-CPU unit tests for `dory2_4b` catalog registration, zero-data static W_U Reverse Plato's Key (`fit_static_wu_key_np`), and cross-tokenizer incremental prefix diffing (`incremental_prefix_diff`).
"""Pure-CPU unit tests for Dory 2.0 4B cross-tokenizer Round-Trip Co-Processor math."""

from __future__ import annotations

import unittest

import numpy as np

from loom.runtime.catalog import HOST_SPECS
from loom.runtime.static_wu import fit_static_wu_key_np, incremental_prefix_diff


class TestDory2CoProcessorMath(unittest.TestCase):
    def test_dory2_registered_in_host_specs(self):
        self.assertIn("dory2_4b", HOST_SPECS)
        spec = HOST_SPECS["dory2_4b"]
        self.assertEqual(spec.repo, "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16")
        self.assertEqual(spec.key_filename, "dory2_4b__to__qwen4__L04.loomkey")
        self.assertTrue(spec.default_q4)

    def test_static_wu_key_recovers_exact_linear_unembedding_map(self):
        rng = np.random.default_rng(7)
        u_host = rng.standard_normal((200, 16)).astype(np.float32)
        a_true = rng.standard_normal((16, 12)).astype(np.float32)
        u_donor = (u_host @ a_true).astype(np.float32)

        m_wu, stats = fit_static_wu_key_np(u_host, u_donor, lams=(1e-6, 1e-4, 1e-2))
        self.assertEqual(m_wu.shape, (12, 16))
        self.assertEqual(stats["n_shared_tokens"], 200)
        self.assertGreater(stats["r2"], 0.999)
        self.assertGreater(stats["cos"], 0.999)

        # Verify logit-space equivalence: U_host @ (Δh_donor @ M_wu)^T ≈ U_donor @ Δh_donor^T
        dh_donor = rng.standard_normal((12,)).astype(np.float32)
        dz_true = u_donor @ dh_donor
        dz_mapped = u_host @ (dh_donor @ m_wu)
        cos = float(np.dot(dz_true, dz_mapped) / (np.linalg.norm(dz_true) * np.linalg.norm(dz_mapped)))
        self.assertGreater(cos, 0.999)

    def test_incremental_prefix_diff_modes(self):
        self.assertEqual(incremental_prefix_diff([1, 2, 3], [1, 2, 3]), ("same", 3))
        self.assertEqual(incremental_prefix_diff([1, 2, 3], [1, 2, 3, 4, 5]), ("append", 3))
        self.assertEqual(incremental_prefix_diff([1, 2, 3], [1, 2, 99]), ("resync", 0))
        self.assertEqual(incremental_prefix_diff([1, 2, 3], [1, 2]), ("resync", 0))

    def test_compatibility_matrix_and_cli(self):
        from loom.cli import build_parser
        from loom.runtime.compat import assess_combo, render_compatibility_table

        self.assertEqual(assess_combo("dory2_4b", "qwen4", "coprocessor", "tarot_arcana")["tier"], "full")
        self.assertEqual(assess_combo("dory2_4b", "qwen4", "coprocessor", "swahili_vocab")["tier"], "term_only")
        self.assertEqual(assess_combo("qwen35_4b", "qwen4", "coprocessor", "swahili_vocab")["tier"], "full")
        self.assertEqual(assess_combo("olmo2_1b", "qwen4", "one_way", "swahili_vocab")["tier"], "full")
        tbl = render_compatibility_table()
        self.assertIn("dory2_4b", tbl)
        self.assertIn("term_only", tbl)
        ns = build_parser().parse_args(["compat", "--host", "dory2_4b", "--domain", "swahili_vocab"])
        self.assertEqual(ns.cmd, "compat")
        self.assertEqual(ns.host, "dory2_4b")


if __name__ == "__main__":
    unittest.main()
