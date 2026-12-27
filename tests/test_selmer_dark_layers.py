# Depends on: __future__, unittest, numpy, loom.scry_moe.{discovery,selmer_dark_layers}.
# Provides: Fast pure-CPU unit tests for positive Laplace depth kernel propagation, Static-vs-Manifold Dark Layer defect maps, and per-layer Selmer admissibility cone filtering.
"""Pure-CPU unit tests for Laplace depth propagation, Dark Layer maps, and Selmer filtering."""

from __future__ import annotations

import unittest
import numpy as np

from loom.scry_moe.discovery import diffuse_manifold_on_scry_graph, propagate_scry_circuit_scores
from loom.scry_moe.selmer_dark_layers import (
    apply_laplace_depth_kernel,
    apply_laplace_depth_kernel_sparse,
    compute_static_vs_manifold_defect_map,
    selmer_admissibility_filter,
)


class TestSelmerAndDarkLayers(unittest.TestCase):
    def test_laplace_depth_kernel_attenuates_long_range_monotonically(self) -> None:
        n_l, n_e = 6, 4
        ones = np.ones((n_l * n_e, n_l * n_e), dtype=np.float32)
        weighted = apply_laplace_depth_kernel(ones, n_layers=n_l, n_experts=n_e)
        # Lag 0 > Lag 1 > Lag 3 > Lag 5 strictly positive (no negative sidelobes)
        self.assertGreater(weighted[0, 0], weighted[0, n_e])
        self.assertGreater(weighted[0, n_e], weighted[0, 3 * n_e])
        self.assertGreater(weighted[0, 3 * n_e], weighted[0, 5 * n_e])
        self.assertGreater(float(np.min(weighted)), 0.0)

        # Sparse helper matches dense kernel exactly
        src = np.array([0, 0, 0], dtype=np.int64)
        dst = np.array([0, n_e, 5 * n_e], dtype=np.int64)
        sp = apply_laplace_depth_kernel_sparse(src, dst, np.ones(3), n_experts=n_e)
        np.testing.assert_allclose(sp, [weighted[0, 0], weighted[0, n_e], weighted[0, 5 * n_e]], atol=1e-6)

    def test_laplace_propagation_prefers_local_sliding_window_over_far_noise(self) -> None:
        n_l, n_e = 8, 4
        n_tot = n_l * n_e
        a_rw = np.zeros((n_tot, n_tot), dtype=np.float32)
        # Layer 0 expert 0 connects equally to L1 e0 (local signal) and L7 e0 (far decoy)
        a_rw[0, 1 * n_e + 0] = 1.0
        a_rw[0, 7 * n_e + 0] = 1.0
        loc = np.zeros(n_tot, dtype=np.float64)
        loc[1 * n_e + 0] = 2.0  # genuine local sliding-window signal
        loc[7 * n_e + 0] = 0.0  # far noise zero
        flat = diffuse_manifold_on_scry_graph(loc, a_rw, a_rw, top_edges=4, n_hops=1, laplace_depth_kernel=False)
        lap = diffuse_manifold_on_scry_graph(
            loc, a_rw, a_rw, top_edges=4, n_hops=1,
            laplace_depth_kernel=True, n_layers=n_l, n_experts=n_e,
        )
        # Under Laplace kernel, row-stochastic mass shifts heavily from L7 decoy onto L1 local signal
        self.assertGreater(lap[0], flat[0])

        sc_flat = propagate_scry_circuit_scores(
            a_rw, a_rw, loc, loc, loc, top_edges=4, n_hops=2,
            laplace_depth_kernel=False,
        )
        sc_lap = propagate_scry_circuit_scores(
            a_rw, a_rw, loc, loc, loc, top_edges=4, n_hops=2,
            laplace_depth_kernel=True, n_layers=n_l, n_experts=n_e,
        )
        self.assertTrue(np.all(np.isfinite(sc_lap)))
        self.assertGreater(sc_lap[0], sc_flat[0])
        self.assertGreater(sc_lap[0], sc_lap[3 * n_e + 1])

    def test_dark_layer_defect_map_separates_transparent_and_dark_layers(self) -> None:
        rng = np.random.default_rng(7)
        n_l, n_e = 6, 32
        static = rng.standard_normal((n_l, n_e))
        manifold = static.copy()
        # Make layers 2 and 4 completely dark (orthogonal/inverted vs static weights)
        manifold[2] = -static[2] + rng.standard_normal(n_e) * 0.1
        manifold[4] = rng.standard_normal(n_e)

        res = compute_static_vs_manifold_defect_map(
            static, manifold, layer_offset=4, top_k=6, dark_defect_threshold=0.55,
        )
        self.assertIn(6, res["dark_layers"])   # 4 + 2
        self.assertIn(8, res["dark_layers"])   # 4 + 4
        self.assertNotIn(4, res["dark_layers"])
        self.assertNotIn(5, res["dark_layers"])
        self.assertGreater(res["io_savings_frac"], 0.4)

    def test_selmer_admissibility_penalizes_unramified_neutral_and_boosts_ramified_ignition(self) -> None:
        n_l, n_e = 6, 16
        scores = np.ones((n_l, n_e), dtype=np.float64)
        neutral = np.zeros((n_l, n_e), dtype=np.float64)
        neutral[:, 0] = 5.0  # Expert 0 is a neutral-English background expert
        dom_cone = np.zeros((n_l, n_e), dtype=np.float64)
        dom_cone[:, 3] = 5.0  # Expert 3 is domain-cone aligned

        filt, meta = selmer_admissibility_filter(
            scores, neutral_scores_2d=neutral, domain_cone_2d=dom_cone,
            layer_offset=10, ramified_layers=[12, 13], unramified_penalty=0.5, ramified_boost=0.4,
        )
        self.assertEqual(meta["ramified_layers"], [12, 13])
        # Unramified layer 10 (idx 0): expert 0 penalized strictly below expert 3
        self.assertLess(filt[0, 0], filt[0, 3])
        # Ramified layer 12 (idx 2): expert 3 strictly boosted above unramified layer 10 expert 3
        self.assertGreater(filt[2, 3], filt[0, 3])


if __name__ == "__main__":
    unittest.main()
