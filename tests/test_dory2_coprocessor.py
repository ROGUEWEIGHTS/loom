# Depends on: __future__, contextlib, io, unittest, numpy, loom.cli, loom.runtime.{catalog,compat,static_wu}.
# Provides: Pure-CPU unit tests for catalog/compat host registry parity, zero-data static W_U Reverse Plato's Key (`fit_static_wu_key_np`), incremental prefix diffing, and `loom compat` execution.
"""Pure-CPU unit tests for Dory 2.0 4B cross-tokenizer Round-Trip Co-Processor math and compat registry."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import unittest

import numpy as np

from loom.runtime.catalog import HOST_SPECS
from loom.runtime.compat import HOST_PROFILES
from loom.runtime.static_wu import fit_static_wu_key_np, incremental_prefix_diff


class TestDory2CoProcessorMath(unittest.TestCase):
    def test_host_specs_and_compat_profiles_stay_in_sync(self):
        self.assertEqual(set(HOST_SPECS.keys()), set(HOST_PROFILES.keys()))
        self.assertIn("dory2_4b", HOST_SPECS)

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
        ns = build_parser().parse_args(["compat", "--host", "dory2_4b", "--domain", "swahili_vocab", "--json"])
        self.assertEqual(ns.cmd, "compat")
        self.assertEqual(ns.host, "dory2_4b")
        buf = io.StringIO()
        with redirect_stdout(buf):
            ns.func(ns)
        self.assertIn('"term_only"', buf.getvalue())

    def test_coprocessor_prefill_captures_l00_once_with_identical_h_in(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest("MLX not installed (pure-CPU environment)")
        from pathlib import Path
        from types import SimpleNamespace
        from loom.runtime.coprocessor import RoundTripCoProcessorStreamer

        l00_calls = 0
        seen_h_in: list[np.ndarray] = []

        class _FakeRT:
            mounted_meta = {"routing_policy": "zero_masked"}
            def make_cache(self): return [{"n": 0}, {"n": 0}]
            def capture_l00_s3_mx(self, ids, *, cache=None):
                nonlocal l00_calls
                l00_calls += 1
                if cache is not None:
                    cache[0]["n"] += len(ids)
                # Return state dependent on cache[0]["n"] so double-capture would visibly diverge!
                return mx.full((1, len(ids), 4), float(cache[0]["n"]), dtype=mx.float32)
            def forward_from_cut(self, cut, h_in, *, cache=None, offset=0):
                seen_h_in.append(np.array(h_in.astype(mx.float32)))
                return mx.zeros((1, h_in.shape[1], 8), dtype=mx.float32)
            def mount(self, *paths): pass
            def set_base_subset_map(self, m): pass
            def set_base_only(self, en): pass

        cp = RoundTripCoProcessorStreamer.__new__(RoundTripCoProcessorStreamer)
        cp.rt = _FakeRT()
        cp.cut_layer = 1
        cp.W_mx = mx.ones((4, 12), dtype=mx.float32)
        cp.eos = {0}
        cp.alpha_delta = 1.0
        cp.quotient_gate = False
        cp.dark_layer_rescuer = None
        cp.tok = SimpleNamespace(encode=lambda s, add_special_tokens=False: [1, 2, 3], decode=lambda ids: "x" * len(ids))
        cp.host_m = SimpleNamespace(make_cache=lambda: [None])
        cp._host_step = lambda ids, cache, capture_taps=True: (mx.array([9.0] + [0.0] * 7), mx.ones((len(ids), 4), dtype=mx.float32))
        cp.ctrl = SimpleNamespace(
            pager=SimpleNamespace(index=SimpleNamespace(base_glue=None, entries=[])),
            ensure_base_mounted=lambda: None,
            enable_telemetry=lambda en: None,
        )
        list(cp.stream_turn("hi", max_tokens=1, auto_page=False, manual_paths=[Path("dummy.loomcart")]))
        self.assertEqual(l00_calls, 1)
        self.assertEqual(len(seen_h_in), 2)
        np.testing.assert_array_equal(seen_h_in[0], seen_h_in[1])


if __name__ == "__main__":
    unittest.main()
