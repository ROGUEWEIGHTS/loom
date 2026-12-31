# Depends on: __future__, unittest, mlx.core, numpy, loom.native.{blocks,mlx_hooks,router,vresloop}.
# Provides: Unit tests verifying pass-selective cartridge write masks (`0000` bit-exact unmounted parity, `1111` bit-exact unmodified parity, call-count reduction on `0011`, and delivery-vs-routing separation on pass 0).
"""Unit tests for pass-selective cartridge write scheduling in LoomVResLoopMLX."""

from __future__ import annotations

import unittest

import numpy as np
try:
    import mlx.core as mx
    from loom.native.blocks import KnowledgeCartridgeMLX
    from loom.native.mlx_hooks import parse_cartridge_pass_mask, pass_mask_weight
    from loom.native.router import NativeCartridgeRouter
    from loom.native.vresloop import LoomVResLoopMLX, VResLoopMLXConfig
    HAS_MLX = True
except ImportError:
    HAS_MLX = False
    KnowledgeCartridgeMLX = object  # type: ignore[misc,assignment]


class _CountingCartridge(KnowledgeCartridgeMLX):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__(d_model, d_ff)
        self.calls = 0

    def __call__(self, h):
        self.calls += 1
        return super().__call__(h)


def _tiny_model() -> LoomVResLoopMLX:
    mx.random.seed(123)
    cfg = VResLoopMLXConfig(
        vocab_size=64, d_model=32, n_heads=4, n_kv_heads=2,
        core_layers=2, d_ff=64, d_ff_core=64, max_len=32,
        k_eval_loops=4, v13_block_v0=True, use_v14_so2=True, nope_gram_w=3,
    )
    model = LoomVResLoopMLX(cfg)
    mx.eval(model.parameters())
    return model


def _nonzero_cart(d_model: int, d_ff: int, seed: int) -> _CountingCartridge:
    mx.random.seed(seed)
    c = _CountingCartridge(d_model, d_ff)
    c.down_proj.weight = mx.random.normal((d_model, d_ff)) * 0.25
    c.write_s0_s2 = mx.array([0.9, 0.9], dtype=mx.float32)
    mx.eval(c.parameters())
    return c


@unittest.skipUnless(HAS_MLX, "mlx not installed")
class TestCartridgePassMask(unittest.TestCase):
    def test_parse_and_weight_helpers(self) -> None:
        self.assertIsNone(parse_cartridge_pass_mask(None))
        self.assertEqual(parse_cartridge_pass_mask("0011"), (0.0, 0.0, 1.0, 1.0))
        self.assertEqual(parse_cartridge_pass_mask("0.5,0.5,0.5,0.5"), (0.5, 0.5, 0.5, 0.5))
        self.assertEqual(pass_mask_weight((0.0, 0.0, 1.0, 1.0), 0), 0.0)
        self.assertEqual(pass_mask_weight((0.0, 0.0, 1.0, 1.0), 2), 1.0)
        self.assertEqual(pass_mask_weight((0.0, 0.0, 1.0, 1.0), 5), 1.0)

    def test_forced_mount_0000_and_1111_exact_parity_and_call_skip(self) -> None:
        model = _tiny_model()
        ids = mx.array([[1, 5, 9, 12, 3]], dtype=mx.int32)
        lg_unmounted = model(ids, k_loops=4)
        mx.eval(lg_unmounted)

        cart = _nonzero_cart(32, 16, seed=7)
        model._cartridges["spec_a"] = cart
        lg_default = model(ids, k_loops=4)
        mx.eval(lg_default)
        self.assertEqual(cart.calls, 4)
        self.assertGreater(float(mx.max(mx.abs(lg_default - lg_unmounted)).item()), 1e-3)

        # 0000 must match unmounted logits bit-for-bit and make 0 cartridge calls
        cart.calls = 0
        lg_0000 = model(ids, k_loops=4, cartridge_pass_mask="0000")
        mx.eval(lg_0000)
        self.assertEqual(cart.calls, 0)
        self.assertEqual(float(mx.max(mx.abs(lg_0000 - lg_unmounted)).item()), 0.0)

        # 1111 must match unmodified default forced mount bit-for-bit
        cart.calls = 0
        lg_1111 = model(ids, k_loops=4, cartridge_pass_mask="1111")
        mx.eval(lg_1111)
        self.assertEqual(cart.calls, 4)
        self.assertEqual(float(mx.max(mx.abs(lg_1111 - lg_default)).item()), 0.0)

        # 0011 halves cartridge executions (2 calls instead of 4) and differs from 1100
        cart.calls = 0
        lg_0011 = model(ids, k_loops=4, cartridge_pass_mask="0011")
        mx.eval(lg_0011)
        self.assertEqual(cart.calls, 2)

        cart.calls = 0
        lg_1100 = model(ids, k_loops=4, cartridge_pass_mask="1100")
        mx.eval(lg_1100)
        self.assertEqual(cart.calls, 2)
        self.assertGreater(float(mx.max(mx.abs(lg_0011 - lg_1100)).item()), 1e-4)

    def test_router_separates_loop0_routing_from_write_delivery(self) -> None:
        model = _tiny_model()
        ids = mx.array([[2, 6, 11, 4]], dtype=mx.int32)
        lg_unmounted = model(ids, k_loops=4)
        mx.eval(lg_unmounted)

        c1 = _nonzero_cart(32, 16, seed=21)
        c2 = _nonzero_cart(32, 16, seed=22)
        model._cartridges["c1"] = c1
        model._cartridges["c2"] = c2
        router = NativeCartridgeRouter(max_active=1, surge_threshold=0.0, pinned=("c1",))
        router.set_baseline("c1", [np.array([0.01, 0.01], dtype=np.float32)])
        router.set_baseline("c2", [np.array([0.01, 0.01], dtype=np.float32)])
        model._cart_router = router

        # Under 0000 with router active, pass-0 routing still runs and records decision, but write is zero
        lg_r0000 = model(ids, k_loops=4, cartridge_pass_mask="0000")
        mx.eval(lg_r0000)
        self.assertIn("c1", model._routed_names or ())
        self.assertEqual(float(mx.max(mx.abs(lg_r0000 - lg_unmounted)).item()), 0.0)

        # Under 0011 with router active, routing decision matches 1111 while suppressing early writes
        lg_r0011 = model(ids, k_loops=4, cartridge_pass_mask="0011")
        mx.eval(lg_r0011)
        routed_0011 = model._routed_names
        lg_r1111 = model(ids, k_loops=4, cartridge_pass_mask="1111")
        mx.eval(lg_r1111)
        self.assertEqual(routed_0011, model._routed_names)
        self.assertGreater(float(mx.max(mx.abs(lg_r0011 - lg_unmounted)).item()), 1e-4)
        self.assertGreater(float(mx.max(mx.abs(lg_r0011 - lg_r1111)).item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
