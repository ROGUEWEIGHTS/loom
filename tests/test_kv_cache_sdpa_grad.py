# Depends on: unittest, mlx.core, loom.native.kv_cache.
# Provides: Forward parity and finite-gradient unit tests (`test_kv_cache_sdpa_grad.py`) for `sdpa_exact_mlx` and `differentiable_sdpa` across Softmax1 sinks, crossed GQA, and cached causal offsets.
"""Forward and VJP parity tests for `loom.native.kv_cache.sdpa_exact_mlx` and `differentiable_sdpa`."""

from __future__ import annotations

import unittest

try:
    import mlx.core as mx
    import loom.native.kv_cache as kv_cache
    HAS_MLX = True
except Exception:
    mx = None  # type: ignore[assignment]
    kv_cache = None  # type: ignore[assignment]
    HAS_MLX = False


@unittest.skipUnless(HAS_MLX, "MLX not installed")
class TestSdpaDifferentiable(unittest.TestCase):
    def test_context_manager_restores_on_exception(self) -> None:
        self.assertFalse(kv_cache.FORCE_MANUAL_SDPA_FOR_GRAD)
        with self.assertRaises(RuntimeError):
            with kv_cache.differentiable_sdpa(True):
                self.assertTrue(kv_cache.FORCE_MANUAL_SDPA_FOR_GRAD)
                raise RuntimeError("boom")
        self.assertFalse(kv_cache.FORCE_MANUAL_SDPA_FOR_GRAD)

    def test_forward_parity_softmax1_crossed_gqa_and_offset(self) -> None:
        mx.random.seed(11)
        b, n_q, n_kv, t_q, t_k, d = 1, 8, 2, 4, 10, 16
        q = mx.random.normal((b, n_q, t_q, d)).astype(mx.float32)
        k = mx.random.normal((b, n_kv, t_k, d)).astype(mx.float32)
        v = mx.random.normal((b, n_kv, t_k, d)).astype(mx.float32)
        sink = mx.zeros((1, n_q, 1, 1), dtype=mx.float32)
        scale = d ** -0.5

        for crossed in (False, True):
            for offset, tq in ((0, t_k), (t_k - 1, 1)):
                q_in = q[:, :, :tq, :] if tq == 1 else mx.random.normal((b, n_q, t_k, d)).astype(mx.float32)
                y_fast = kv_cache.sdpa_exact_mlx(q_in, k, v, scale=scale, offset=offset, t_q=tq, crossed_gqa=crossed, sink_logit=sink, use_legacy_manual=False)
                with kv_cache.differentiable_sdpa(True):
                    y_man = kv_cache.sdpa_exact_mlx(q_in, k, v, scale=scale, offset=offset, t_q=tq, crossed_gqa=crossed, sink_logit=sink, use_legacy_manual=False)
                mx.eval(y_fast, y_man)
                diff = float(mx.max(mx.abs(y_fast - y_man)).item())
                self.assertLess(diff, 1e-5, f"mismatch crossed={crossed} offset={offset}: {diff}")

    def test_softmax1_vjp_finite_gradients(self) -> None:
        mx.random.seed(23)
        q = mx.random.normal((1, 8, 6, 16)).astype(mx.float32)
        k = mx.random.normal((1, 2, 6, 16)).astype(mx.float32)
        v = mx.random.normal((1, 2, 6, 16)).astype(mx.float32)
        sink = mx.zeros((1, 8, 1, 1), dtype=mx.float32)

        def _loss(q_in: mx.array, k_in: mx.array, v_in: mx.array) -> mx.array:
            with kv_cache.differentiable_sdpa(True):
                y = kv_cache.sdpa_exact_mlx(q_in, k_in, v_in, scale=0.25, offset=0, t_q=6, crossed_gqa=True, sink_logit=sink)
            return mx.sum(y * y)

        gq, gk, gv = mx.grad(_loss, argnums=(0, 1, 2))(q, k, v)
        mx.eval(gq, gk, gv)
        for name, g in (("q", gq), ("k", gk), ("v", gv)):
            self.assertTrue(bool(mx.all(mx.isfinite(g)).item()), f"non-finite grad for {name}")
            self.assertGreater(float(mx.sum(mx.abs(g)).item()), 1e-4, f"zero grad for {name}")


if __name__ == "__main__":
    unittest.main()
