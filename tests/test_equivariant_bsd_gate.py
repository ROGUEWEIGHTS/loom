# Depends on: unittest, numpy, loom.runtime.equivariant_bsd_gate.
# Provides: Unit tests for positive-cone isotypical cartridge routing, subspace period gain calibration, Strong-BSD alpha, Neural-Sha conflict detection, and PositiveLaplaceGate multi-token dynamics.
"""Unit tests for loom.runtime.equivariant_bsd_gate."""

from __future__ import annotations

import unittest

import numpy as np

from loom.runtime.equivariant_bsd_gate import (
    PositiveLaplaceGate,
    build_isotypical_router,
    neural_sha_defect,
    score_isotypical_router_mass,
    strong_bsd_alpha,
    subspace_period_gain,
)


class TestEquivariantBsdGate(unittest.TestCase):
    def test_isotypical_router_separates_siblings_without_noisy_decoy_blowup(self) -> None:
        # 4 cartridges over 20 slots:
        # - arabic: 10 shared sibling slots (0..9) + 2 unique (10,11)
        # - swahili: 10 shared sibling slots (0..9) + 2 unique (12,13)
        # - finnish: 10 shared sibling slots (0..9) + 2 unique (14,15)
        # - decoy_runes: 2 disjoint slots (18,19)
        s = np.zeros((4, 20), dtype=np.float32)
        s[0, :10] = 1.0; s[0, 10:12] = 1.0
        s[1, :10] = 1.0; s[1, 12:14] = 1.0
        s[2, :10] = 1.0; s[2, 14:16] = 1.0
        s[3, 18:20] = 1.0

        iso, info = build_isotypical_router(s, gamma=0.05, power=0.5, strip_shared_modes=1, positive_cone=True)
        self.assertEqual(info["n_carts"], 4)
        # Positive-cone guarantee: decoy_runes has strictly 0 weight on slots 0..17
        self.assertTrue(np.all(iso[3, :18] == 0.0))
        self.assertTrue(np.all(iso >= 0.0))

        # Swahili query fires shared slots slightly + swahili unique slots strongly
        m = np.zeros(20, dtype=np.float32)
        m[:10] = 0.08
        m[12:14] = 0.25
        scores = score_isotypical_router_mass(iso, m, num_layers=1)
        self.assertEqual(int(np.argmax(scores)), 1)
        self.assertAlmostEqual(float(scores[3]), 0.0, places=6)

    def test_subspace_period_gain_detects_compressed_vs_stretched_subspace(self) -> None:
        # Key stretches dims 0..3 by 3.0 and compresses dims 4..7 by 0.25
        k = np.diag([3.0, 3.0, 3.0, 3.0, 0.25, 0.25, 0.25, 0.25])
        u_hi = np.eye(8)[:, :4]
        u_lo = np.eye(8)[:, 4:]
        p_hi = subspace_period_gain(k, u_hi, side="dst")
        p_lo = subspace_period_gain(k, u_lo, side="dst")
        self.assertAlmostEqual(p_hi["period_omega"], 3.0, places=4)
        self.assertAlmostEqual(p_lo["period_omega"], 0.25, places=4)
        self.assertGreater(p_lo["inv_period_gain"], p_hi["inv_period_gain"])

        a_lo = strong_bsd_alpha(period_ratio=p_lo["period_ratio"], host_torsion_pmax=0.1)
        a_hi = strong_bsd_alpha(period_ratio=p_hi["period_ratio"], host_torsion_pmax=0.95)
        self.assertGreater(a_lo, a_hi)

    def test_neural_sha_and_positive_laplace_gate(self) -> None:
        v = 32
        # Case 1: Neutral English prose (host confident on tok 0, cart == base) -> low sha, low alpha_eff
        lh = np.full(v, -6.0); lh[0] = 4.0
        lb = np.full(v, -5.0); lb[0] = 3.0
        lc = lb.copy()
        sha_neutral = neural_sha_defect(lh, lc, lb)
        self.assertEqual(sha_neutral["action"], "accept")
        self.assertLess(sha_neutral["sha_score"], 0.1)

        # Case 2: Genuine foreign specialist hit (host uncertain, cart surges strongly on tok 7 vs base)
        lh_unc = np.zeros(v)
        lc_hit = lb.copy(); lc_hit[7] = 8.0
        sha_hit = neural_sha_defect(lh_unc, lc_hit, lb)
        self.assertLess(sha_hit["sha_score"], 0.25)

        # Case 3: Off-manifold Chimera shock (host super confident on tok 0, cart contradicts host strongly on tok 9)
        lc_shock = np.full(v, -6.0); lc_shock[9] = 6.0
        sha_shock = neural_sha_defect(lh, lc_shock, lc_shock)  # even if base agreed with cart, host strongly disagrees!
        self.assertGreater(sha_shock["sha_score"], sha_neutral["sha_score"])

        gate = PositiveLaplaceGate(alpha_max=0.70, kl_tau=0.80, kl_width=0.35)
        _, info_n = gate.step_np(lh, lc, lb)
        gate.reset()
        _, info_h = gate.step_np(lh_unc, lc_hit, lb)
        self.assertLess(info_n["alpha_eff"], 0.15)
        self.assertGreater(info_h["alpha_eff"], 0.55)


if __name__ == "__main__":
    unittest.main()
