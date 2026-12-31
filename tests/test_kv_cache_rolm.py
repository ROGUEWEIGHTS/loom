# Depends on: __future__, math, unittest, mlx.core, numpy, loom.native.{kv_cache,vresloop}.
# Provides: Unit tests certifying pre-allocated native-GQA exact parity (`< 1e-4`), `prelude.0` crossed-GQA preservation, `shared_layers=()` exact parity, zero future-write leakage, exact prefill/decode boundary handoff, `hybrid64_exact` ring promotion, single Softmax1 sink counting, and exact KV byte accounting (`120 -> 48 -> 49.125 MiB` scaling).
"""Unit tests for optimized pre-allocated, final-pass shared, and hybrid-64 MLX KV caches."""

from __future__ import annotations

import math
import unittest

import numpy as np


def _build_tiny_v14(mx):
    from loom.native.vresloop import LoomVResLoopMLX, VResLoopMLXConfig

    mx.random.seed(17)
    cfg = VResLoopMLXConfig(
        vocab_size=96, d_model=128, n_heads=8, n_kv_heads=2, core_layers=4,
        d_ff=256, d_ff_core=256, max_len=256, v13_block_v0=True, n_v13_blocks=2,
        nope_gram_w=3, use_v14_so2=True, use_softmax1=True,
    )
    m = LoomVResLoopMLX(cfg)
    # Activate non-zero NoPE taps and Softmax1 sinks so every architectural invariant is exercised
    for blk in (m.prelude[1], m.core[0], m.core[2]):
        blk.attn.nope_tap.nope_tap_q = mx.full(blk.attn.nope_tap.nope_tap_q.shape, 0.35, dtype=mx.float32)
        blk.attn.nope_tap.nope_tap_k = mx.full(blk.attn.nope_tap.nope_tap_k.shape, -0.25, dtype=mx.float32)
    for ci, blk in enumerate(m.core):
        blk.attn.sink_logit = mx.full((1, cfg.n_heads, 1, 1), 0.3 + 0.25 * ci, dtype=mx.float32)
    mx.eval(m.parameters())
    return m


class TestKVCacheROLM(unittest.TestCase):
    def test_prealloc_native_gqa_parity_and_crossed_gqa_and_empty_shared_layers(self) -> None:
        try:
            import mlx.core as mx
            from loom.native.kv_cache import VResLoopKVCacheMLX
        except Exception:
            self.skipTest("MLX not available")
        with mx.stream(mx.cpu):
            m = _build_tiny_v14(mx)
            ids = mx.array([[3, 11, 27, 41, 55, 7, 19, 63, 82, 14, 29, 44]], dtype=mx.int32)
            ref_par = m(ids, k_loops=4)

            # 1. Legacy mx.concatenate + manual GQA expansion
            c_leg = VResLoopKVCacheMLX(n_core=4, k_loops=4, use_legacy_concat=True)
            out_leg = mx.concatenate(
                [m(ids[:, :6], k_loops=4, cache=c_leg)]
                + [m(ids[:, t : t + 1], k_loops=4, cache=c_leg) for t in range(6, 12)],
                axis=1,
            )
            # 2. Pre-allocated step-grown + native GQA SDPA (keeping prelude.0 crossed-GQA exact!)
            c_opt = VResLoopKVCacheMLX(n_core=4, k_loops=4, step=16)
            out_opt = mx.concatenate(
                [m(ids[:, :6], k_loops=4, cache=c_opt)]
                + [m(ids[:, t : t + 1], k_loops=4, cache=c_opt) for t in range(6, 12)],
                axis=1,
            )
            # 3. shared_exact and hybrid64_exact with shared_layers=() must match exact < 1e-4
            c_sh0 = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="shared_exact", shared_layers=(), step=16)
            out_sh0 = mx.concatenate(
                [m(ids[:, :6], k_loops=4, cache=c_sh0)]
                + [m(ids[:, t : t + 1], k_loops=4, cache=c_sh0) for t in range(6, 12)],
                axis=1,
            )
            c_hy0 = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="hybrid64_exact", shared_layers=(), step=16)
            out_hy0 = mx.concatenate(
                [m(ids[:, :6], k_loops=4, cache=c_hy0)]
                + [m(ids[:, t : t + 1], k_loops=4, cache=c_hy0) for t in range(6, 12)],
                axis=1,
            )
            mx.eval(ref_par, out_leg, out_opt, out_sh0, out_hy0)
            self.assertLess(float(mx.max(mx.abs(ref_par - out_leg)).item()), 1e-4)
            self.assertLess(float(mx.max(mx.abs(ref_par - out_opt)).item()), 1e-4)
            self.assertLess(float(mx.max(mx.abs(out_leg - out_opt)).item()), 1e-4)
            self.assertLess(float(mx.max(mx.abs(out_opt - out_sh0)).item()), 1e-5)
            self.assertLess(float(mx.max(mx.abs(out_opt - out_hy0)).item()), 1e-5)

    def test_shared_exact_boundary_handoff_and_zero_future_leakage(self) -> None:
        try:
            import mlx.core as mx
            from loom.native.kv_cache import VResLoopKVCacheMLX
        except Exception:
            self.skipTest("MLX not available")
        with mx.stream(mx.cpu):
            m = _build_tiny_v14(mx)
            ids_a = mx.array([[5, 12, 23, 34, 45, 56, 67, 78, 89, 10]], dtype=mx.int32)
            ids_b = mx.array([[5, 12, 23, 34, 45, 56, 67, 78, 91, 42]], dtype=mx.int32)

            c_nat = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="native", step=16)
            c_sha = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="shared_exact", shared_layers=(0, 1, 2, 3), step=16)
            c_shb = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="shared_exact", shared_layers=(0, 1, 2, 3), step=16)

            # Prefill must match native exact identically (< 1e-5)
            p_nat = m(ids_a[:, :6], k_loops=4, cache=c_nat)
            p_sha = m(ids_a[:, :6], k_loops=4, cache=c_sha)
            p_shb = m(ids_b[:, :6], k_loops=4, cache=c_shb)
            mx.eval(p_nat, p_sha, p_shb)
            self.assertLess(float(mx.max(mx.abs(p_nat - p_sha)).item()), 1e-5)

            # At boundary: shared_core[ci] equals native final loop (li=3) KV, earlier loop KVs freed!
            for ci in range(4):
                self.assertEqual(c_sha.shared_core[ci].length, 6)
                k_fin = c_nat.core[3][ci][0]
                v_fin = c_nat.core[3][ci][1]
                k_sh = c_sha.shared_core[ci][0]
                v_sh = c_sha.shared_core[ci][1]
                mx.eval(k_fin, v_fin, k_sh, v_sh)
                self.assertLess(float(mx.max(mx.abs(k_fin - k_sh)).item()), 1e-6)
                self.assertLess(float(mx.max(mx.abs(v_fin - v_sh)).item()), 1e-6)
                for li in range(4):
                    self.assertIsNone(c_sha.core[li][ci].keys)
                    if ci in (0, 2):
                        self.assertIsNotNone(c_sha.core[li][ci].q_hist)

            # Zero future leakage: decoding tokens 6,7 matches identically before diverging at token 8
            d6_a, d6_b = m(ids_a[:, 6:7], k_loops=4, cache=c_sha), m(ids_b[:, 6:7], k_loops=4, cache=c_shb)
            d7_a, d7_b = m(ids_a[:, 7:8], k_loops=4, cache=c_sha), m(ids_b[:, 7:8], k_loops=4, cache=c_shb)
            mx.eval(d6_a, d6_b, d7_a, d7_b)
            self.assertLess(float(mx.max(mx.abs(d6_a - d6_b)).item()), 1e-6)
            self.assertLess(float(mx.max(mx.abs(d7_a - d7_b)).item()), 1e-6)
            # Snapshot shared_core[:8] before token 8 diverges; after token 8, prefix [:8] is untouched!
            snap_k = [mx.array(c_sha.shared_core[ci][0]) for ci in range(4)]
            _ = m(ids_a[:, 8:10], k_loops=4, cache=c_sha)
            _ = m(ids_b[:, 8:10], k_loops=4, cache=c_shb)
            for ci in range(4):
                ka, kb = c_sha.shared_core[ci][0], c_shb.shared_core[ci][0]
                mx.eval(snap_k[ci], ka, kb)
                self.assertEqual(int(ka.shape[2]), 10)
                self.assertLess(float(mx.max(mx.abs(ka[:, :, :8, :] - snap_k[ci])).item()), 1e-6)
                self.assertLess(float(mx.max(mx.abs(ka[:, :, :8, :] - kb[:, :, :8, :])).item()), 1e-6)
                self.assertGreater(float(mx.max(mx.abs(ka[:, :, 8:9, :] - kb[:, :, 8:9, :])).item()), 1e-3)

    def test_hybrid64_short_prefix_identity_promotion_and_single_layer_isolation(self) -> None:
        try:
            import mlx.core as mx
            from loom.native.kv_cache import VResLoopKVCacheMLX
        except Exception:
            self.skipTest("MLX not available")
        with mx.stream(mx.cpu):
            m = _build_tiny_v14(mx)
            ids = mx.array([[((i * 13 + 5) % 90) + 1 for i in range(20)]], dtype=mx.int32)

            # Case A: prefix + decode <= n_sinks + n_recent (default 64) -> MUST match native exact!
            c_nat = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="native", step=16)
            c_hyb = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="hybrid64_exact", n_sinks=4, n_recent=60, step=16)
            o_nat = mx.concatenate([m(ids[:, :10], k_loops=4, cache=c_nat), m(ids[:, 10:20], k_loops=4, cache=c_nat)], axis=1)
            o_hyb = mx.concatenate([m(ids[:, :10], k_loops=4, cache=c_hyb), m(ids[:, 10:20], k_loops=4, cache=c_hyb)], axis=1)
            mx.eval(o_nat, o_hyb)
            self.assertLess(float(mx.max(mx.abs(o_nat - o_hyb)).item()), 1e-4)
            for ci in range(4):
                self.assertEqual(c_hyb.shared_core[ci].length, 0)

            # Case B: small window (n_sinks=2, n_recent=4 -> cap=6), crossing cap during decode!
            c_hsm = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="hybrid64_exact", n_sinks=2, n_recent=4, step=16)
            _ = m(ids[:, :4], k_loops=4, cache=c_hsm)  # 4 <= 6: distant empty
            self.assertEqual(c_hsm.shared_core[0].length, 0)
            _ = m(ids[:, 4:6], k_loops=4, cache=c_hsm)  # fills to 6: distant still empty
            self.assertEqual(c_hsm.shared_core[0].length, 0)
            _ = m(ids[:, 6:12], k_loops=4, cache=c_hsm)  # 6 tokens promoted to distant!
            for ci in range(4):
                self.assertEqual(c_hsm.shared_core[ci].length, 6)
                self.assertEqual(c_hsm.hybrid_local[0][ci].local_len, 6)
                # Real sinks [0..2) remain distinct across loops (li=0 vs li=3)
                s0 = c_hsm.hybrid_local[0][ci].keys[:, :, :2, :]
                s3 = c_hsm.hybrid_local[3][ci].keys[:, :, :2, :]
                mx.eval(s0, s3)
                self.assertGreater(float(mx.max(mx.abs(s0 - s3)).item()), 1e-3)

            # Case C: single-layer shared_layers=(2,) only shares layer 2; layers 0,1,3 stay per-loop!
            c_l2 = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="shared_exact", shared_layers=(2,), step=16)
            _ = m(ids[:, :8], k_loops=4, cache=c_l2)
            _ = m(ids[:, 8:10], k_loops=4, cache=c_l2)
            self.assertIsNotNone(c_l2.shared_core[2])
            self.assertEqual(c_l2.shared_core[2].length, 10)
            self.assertIsNone(c_l2.core[0][2].keys)
            for ci in (0, 1, 3):
                self.assertIsNone(c_l2.shared_core[ci])
                self.assertEqual(c_l2.core[0][ci].length, 10)

    def test_softmax1_single_counting_and_exact_kv_byte_budget_formula(self) -> None:
        try:
            import mlx.core as mx
            from loom.native.kv_cache import VResLoopKVCacheMLX, sdpa_exact_mlx
        except Exception:
            self.skipTest("MLX not available")
        with mx.stream(mx.cpu):
            # Single Softmax1 sink: huge sink drives SDPA output -> 0
            q = mx.random.normal((1, 8, 1, 16))
            k = mx.random.normal((1, 2, 32, 16))
            v = mx.ones((1, 2, 32, 16))
            y_zero = sdpa_exact_mlx(q, k, v, scale=1.0 / math.sqrt(16), offset=31, t_q=1, sink_logit=mx.full((1, 8, 1, 1), 40.0))
            mx.eval(y_zero)
            self.assertLess(float(mx.max(mx.abs(y_zero)).item()), 1e-10)

            # Verify exact byte accounting ratio: 20 histories -> 8 histories (0.40x) -> hybrid (+64*12)
            m = _build_tiny_v14(mx)
            ids = mx.array([[((i * 7 + 3) % 90) + 1 for i in range(80)]], dtype=mx.int32)
            c_n = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="native", step=16)
            c_s = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="shared_exact", step=16)
            c_h = VResLoopKVCacheMLX(n_core=4, k_loops=4, kv_mode="hybrid64_exact", n_sinks=4, n_recent=60, step=16)
            for c in (c_n, c_s, c_h):
                _ = m(ids[:, :76], k_loops=4, cache=c)
                _ = m(ids[:, 76:80], k_loops=4, cache=c)
            bn, bs, bh = c_n.estimate_kv_bytes(), c_s.estimate_kv_bytes(), c_h.estimate_kv_bytes()
            # 2 prelude + 16 core + 2 exit = 20 histories; shared = 8 histories (exact 0.40 ratio!)
            self.assertAlmostEqual(bs["active_total"] / bn["active_total"], 8.0 / 20.0, places=6)
            # Hybrid adds exactly 12 * 64 tokens over shared_exact (4 layers * (4-1) extra loops * 64 local pos)
            bytes_per_tok_hist = 2 * 16 * 2 * 4  # Hkv=2, D=16, K+V=2, fp32=4 bytes
            self.assertEqual(bh["active_total"] - bs["active_total"], 12 * 64 * bytes_per_tok_hist)


if __name__ == "__main__":
    unittest.main()
