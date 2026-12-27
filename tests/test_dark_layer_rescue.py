# Depends on: __future__, unittest, numpy, loom.runtime.dark_layer_rescue.
# Provides: Fast pure-CPU unit tests verifying dark-layer-only NVMe rescue planning (zero I/O on transparent layers) and Neural-Sha rescue acceptance/fallback safety guards.
"""Pure-CPU unit tests for Neural-Sha dark-layer NVMe rescue planning and safety guards."""

from __future__ import annotations

import unittest
import numpy as np

from loom.runtime.dark_layer_rescue import plan_dark_layer_rescue, should_accept_rescue


class TestDarkLayerRescue(unittest.TestCase):
    def test_plan_targets_only_unmounted_experts_in_dark_layers(self) -> None:
        mass = {
            4: np.array([0.50, 0.30, 0.15, 0.05]),  # transparent -> must be ignored
            12: np.array([0.40, 0.35, 0.20, 0.005]),  # dark -> e0 mounted, e3 below min_prob
            20: np.array([0.10, 0.60, 0.25, 0.05]),  # dark -> pick e1, e2 (top_k=2)
        }
        mounted = {4: [0], 12: [0], 20: [3]}
        plan = plan_dark_layer_rescue(mass, mounted, dark_layers=[12, 20], top_k_per_layer=2, min_prob=0.01)
        self.assertNotIn(4, plan)
        self.assertEqual(plan[12], [1, 2])
        self.assertEqual(plan[20], [1, 2])

    def test_should_accept_rescue_requires_real_sha_drop_or_kl_resolution(self) -> None:
        self.assertTrue(should_accept_rescue({"sha_score": 0.68, "kl_surge": 1.0}, {"sha_score": 0.42, "kl_surge": 1.2}))
        self.assertTrue(should_accept_rescue({"sha_score": 0.60, "kl_surge": 1.0}, {"sha_score": 0.61, "kl_surge": 2.4}))
        self.assertFalse(should_accept_rescue({"sha_score": 0.68, "kl_surge": 1.0}, {"sha_score": 0.72, "kl_surge": 1.05}))
        # Confident Host math guard: do not override when host_p_max >= 0.85 and defect stays >= 0.15
        self.assertFalse(
            should_accept_rescue(
                {"sha_score": 0.34, "kl_surge": 1.29, "host_p_max": 0.94},
                {"sha_score": 0.28, "kl_surge": 3.15, "host_p_max": 0.94},
            )
        )


if __name__ == "__main__":
    unittest.main()
