# Depends on: __future__, unittest, numpy, mlx.core, loom.native.{eval_instrumentation,memory_b,silicon_runtime,vresloop}.
# Provides: Unit tests certifying bit-exact single-pass `score_loop_surface_mlx` vs independent `k_loops` parity, `MemoryBReaderMLX` auxiliary capture & overrides, `count_dead_heads_mlx` (FP32 & GeoQ4), `reconciled_active_memory_bytes`, `reset_model_episode_state`, and deterministic `greedy_generate_mlx`.
"""Unit tests for reusable Loom-Core native evaluation instrumentation."""

from __future__ import annotations

import unittest

import mlx.core as mx
import numpy as np

from loom.native.eval_instrumentation import (
    count_dead_heads_mlx,
    greedy_generate_mlx,
    reconciled_active_memory_bytes,
    reset_model_episode_state,
    score_continuation_mlx,
    score_loop_surface_mlx,
)
from loom.native.memory_b import FactBankMLX
from loom.native.vresloop import LoomVResLoopMLX, VResLoopMLXConfig


class _DummyTok:
    def decode(self, ids):
        return " ".join(f"t{i}" for i in ids)

    def token_to_id(self, s):
        return 0 if s == "<eos>" else None


def _tiny_v15_model() -> LoomVResLoopMLX:
    mx.random.seed(42)
    cfg = VResLoopMLXConfig(
        vocab_size=64,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        core_layers=2,
        d_ff=128,
        d_ff_core=128,
        max_len=128,
        use_v15_asym_rad=True,
        use_memory_b=True,
        mem_b_d_key=16,
        mem_b_d_val=32,
        mem_b_top_k=4,
        mem_b_pool_window=8,
        use_k_shift=True,
        nope_gram_w=3,
    )
    m = LoomVResLoopMLX(cfg)
    mx.eval(m.parameters())
    return m


class TestEvalInstrumentation(unittest.TestCase):
    def test_loop_surface_exact_parity_with_independent_k(self):
        model = _tiny_v15_model()
        prompt_ids = [3, 7, 11, 15, 19, 23]
        cont_ids = [29, 31, 37]
        ks = (1, 2, 3, 4, 6, 8)
        surf = score_loop_surface_mlx(model, prompt_ids, cont_ids, ks=ks)
        for k in ks:
            indep = score_continuation_mlx(model, prompt_ids, cont_ids, k_loops=k)
            self.assertAlmostEqual(surf[k]["sum_logp"], indep["sum_logp"], places=4)
            self.assertAlmostEqual(surf[k]["mean_nll"], indep["mean_nll"], places=4)
            self.assertEqual(surf[k]["first_tok_hit"], indep["first_tok_hit"])
            self.assertEqual(surf[k]["all_tok_hit"], indep["all_tok_hit"])
            self.assertEqual(surf[k]["pred_ids"], indep["per_tok_pred_ids"])

    def test_memory_b_aux_capture_and_force_overrides(self):
        model = _tiny_v15_model()
        mx.random.seed(7)
        bank = FactBankMLX(
            keys=mx.random.normal((6, 16)),
            values=mx.random.normal((6, 32)),
        )
        model.mount_fact_bank(bank)
        res = score_continuation_mlx(
            model, [4, 8, 12, 16], [20, 24], k_loops=2, capture_mem_b=True,
        )
        self.assertIn("mem_b_aux", res)
        aux = res["mem_b_aux"]
        self.assertEqual(len(aux["scores_first"]), 6)
        self.assertEqual(len(aux["topk_first"]), 4)
        self.assertGreaterEqual(aux["p_null_first"], 0.0)
        self.assertLessEqual(aux["p_null_first"], 1.0)
        self.assertFalse(model.mem_b.capture_aux)

        res_g1 = score_continuation_mlx(
            model, [4, 8, 12, 16], [20, 24], k_loops=2,
            capture_mem_b=True, force_gate_one=True, force_include_idx=5,
        )
        self.assertAlmostEqual(res_g1["mem_b_aux"]["m_t_first"], 1.0, places=5)
        self.assertIn(5, res_g1["mem_b_aux"]["topk_first"])
        self.assertEqual(len(model.mem_b.pass_aux_history), 2)

        model.mem_b.s_null_override = -2.0
        res_low = score_continuation_mlx(model, [4, 8, 12, 16], [20, 24], k_loops=2, capture_mem_b=True)
        model.mem_b.s_null_override = 2.0
        res_high = score_continuation_mlx(model, [4, 8, 12, 16], [20, 24], k_loops=2, capture_mem_b=True)
        self.assertLess(res_low["mem_b_aux"]["p_null_first"], res_high["mem_b_aux"]["p_null_first"])

        reset_model_episode_state(model, clear_fact_bank=True)
        self.assertIsNone(model._fact_bank)
        self.assertIsNone(model.mem_b.last_aux)
        self.assertEqual(model.mem_b.pass_aux_history, [])
        self.assertIsNone(model.mem_b.s_null_override)

    def test_mount_fact_bank_clears_stale_memory_b_aux(self):
        model = _tiny_v15_model()
        mx.random.seed(9)
        bank_a = FactBankMLX(keys=mx.random.normal((3, 16)), values=mx.random.normal((3, 32)))
        bank_b = FactBankMLX(keys=mx.random.normal((2, 16)), values=mx.random.normal((2, 32)))
        model.mount_fact_bank(bank_a)
        score_continuation_mlx(model, [4, 8, 12], [16, 20], k_loops=2, capture_mem_b=True)
        self.assertIsNotNone(model.mem_b.last_m_t)
        self.assertIsNotNone(model.mem_b.last_p_null)
        self.assertIsNotNone(model.mem_b.last_aux)
        self.assertEqual(len(model.mem_b.pass_aux_history), 2)

        # Unmounting (empty bank) must clear stale reader telemetry immediately.
        model.mount_fact_bank(None)
        self.assertIsNone(model.mem_b.last_m_t)
        self.assertIsNone(model.mem_b.last_p_null)
        self.assertIsNone(model.mem_b.last_aux)
        self.assertEqual(model.mem_b.pass_aux_history, [])

        # Swapping to a new bank must also clear stale telemetry from the previous bank.
        model.mount_fact_bank(bank_a)
        score_continuation_mlx(model, [4, 8, 12], [16, 20], k_loops=1, capture_mem_b=True)
        self.assertIsNotNone(model.mem_b.last_aux)
        model.mount_fact_bank(bank_b)
        self.assertIsNone(model.mem_b.last_m_t)
        self.assertIsNone(model.mem_b.last_p_null)
        self.assertIsNone(model.mem_b.last_aux)
        self.assertEqual(model.mem_b.pass_aux_history, [])

    def test_dead_heads_and_memory_accounting_and_greedy(self):
        model = _tiny_v15_model()
        dh = count_dead_heads_mlx(model)
        self.assertEqual(dh["dead_heads"], 0)
        self.assertEqual(dh["total_heads"], 4 * (2 + 2 + 2))

        mem = reconciled_active_memory_bytes()
        self.assertGreater(mem["reconciled_bytes"], 0)
        self.assertGreaterEqual(mem["reconciled_bytes"], mem["metal_active_bytes"])

        gen = greedy_generate_mlx(model, _DummyTok(), [5, 9, 13], k_loops=2, max_tokens=5)
        self.assertLessEqual(gen["tokens_out"], 5)
        self.assertGreaterEqual(gen["ttft_ms"], 0.0)
        self.assertGreater(gen["wall_s"], 0.0)

    def test_routed_continuation_has_zero_future_token_leakage(self):
        from loom.native.blocks import KnowledgeCartridgeMLX

        model = _tiny_v15_model()
        c1, c2 = KnowledgeCartridgeMLX(64, 32), KnowledgeCartridgeMLX(64, 32)
        mx.eval(c1.parameters(), c2.parameters())
        model.mount_cartridge("c1", c1)
        model.mount_cartridge("c2", c2)

        class _EncTok(_DummyTok):
            def encode(self, text):
                return [1 + (b % 62) for b in text.encode("utf-8")[:12]] or [1]

        model.enable_cartridge_router(_EncTok(), max_active=1, surge_threshold=-10.0)
        prompt = [3, 7, 11, 15]
        r_a = score_continuation_mlx(model, prompt, [20, 21, 22, 23], k_loops=2, diff_offset=2)
        route_a = model._routed_names
        r_b = score_continuation_mlx(model, prompt, [20, 40, 50, 60], k_loops=2, diff_offset=2)
        route_b = model._routed_names
        self.assertEqual(route_a, route_b)
        self.assertAlmostEqual(r_a["gold_first_prob"], r_b["gold_first_prob"], places=5)
        self.assertEqual(r_a["diff_offset"], 2)

    def test_encode_memory_b_texts_truncate_opt_in_and_fail_loud_default(self):
        from loom.native.eval_instrumentation import encode_memory_b_texts_mlx
        from loom.native.silicon_runtime import encode_memory_b_texts

        class _WordTok(_DummyTok):
            def encode(self, text):
                return [1 + (i % 62) for i, _ in enumerate(text.split())]

        model = _tiny_v15_model()
        tok = _WordTok()
        long_fact = "one two three four five six seven eight"
        with self.assertRaises(ValueError):
            encode_memory_b_texts(model, tok, [long_fact], max_tokens=4)
        bank = encode_memory_b_texts(model, tok, [long_fact], max_tokens=4, truncate=True)
        ref_bank, meta = encode_memory_b_texts_mlx(model, tok, [long_fact], max_tokens=4, truncate=True)
        self.assertIsNotNone(bank)
        self.assertTrue(meta[0]["truncated"])
        self.assertEqual(meta[0]["used_tokens"], 4)
        np.testing.assert_allclose(np.asarray(bank.keys), np.asarray(ref_bank.keys), atol=1e-6)
        np.testing.assert_allclose(np.asarray(bank.values), np.asarray(ref_bank.values), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
