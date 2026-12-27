# Depends on: unittest, numpy, loom.scry_moe.cartridge_algebra.
# Provides: Pure-CPU unit tests proving exact commutator norm ||[G_A, G_B]||_F matches dense D x D commutator, vanishes on orthogonal/commuting cartridges, fires on oblique interfering cartridges, and verifying orthogonal-complement protection + signed skill arithmetic.
"""Unit tests for zero-data Cartridge Algebra (commutator, orthogonal guard, skill arithmetic)."""

from __future__ import annotations

import unittest
import numpy as np

from loom.scry_moe.cartridge_algebra import (
    cartridge_interference_matrix,
    combine_weighted_expert_maps,
    gram_operator_pair_metrics,
    project_orthogonal_complement_wdown,
)


def _haar_orth(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))[None, :]


class TestCartridgeAlgebra(unittest.TestCase):
    def test_compact_commutator_matches_dense_and_detects_oblique_interference(self):
        rng = np.random.default_rng(20261226)
        d = 48
        q = _haar_orth(d, rng)

        # Case 1: Orthogonal cartridges (disjoint subspaces) => overlap == 0, commutator == 0.
        fa = q[:, :4] * np.array([3.0, 2.0, 1.5, 1.0])
        fb_orth = q[:, 4:8] * np.array([2.5, 2.0, 1.0, 0.5])
        m_orth = gram_operator_pair_metrics(fa, fb_orth)
        self.assertAlmostEqual(m_orth["overlap_cos"], 0.0, places=10)
        self.assertAlmostEqual(m_orth["commutator_frob"], 0.0, places=10)

        # Case 2: Aligned/commuting cartridges (same eigenbasis, reversed weights) => overlap > 0, commutator == 0!
        fb_comm = q[:, :4] * np.array([1.0, 2.0, 3.0, 4.0])
        m_comm = gram_operator_pair_metrics(fa, fb_comm)
        self.assertGreater(m_comm["overlap_cos"], 0.25)
        self.assertAlmostEqual(m_comm["commutator_frob"], 0.0, places=10)

        # Case 3: Oblique interfering cartridges => commutator strictly matches dense ||G_A G_B - G_B G_A||_F > 0!
        fb_oblique = rng.standard_normal((d, 5))
        m_obl = gram_operator_pair_metrics(fa, fb_oblique)
        ga = fa @ fa.T
        ga /= np.linalg.norm(ga)
        gb = fb_oblique @ fb_oblique.T
        gb /= np.linalg.norm(gb)
        dense_comm = float(np.linalg.norm(ga @ gb - gb @ ga))
        dense_ov = float(np.sum(ga * gb))
        self.assertAlmostEqual(m_obl["commutator_frob"], dense_comm, places=5)
        self.assertAlmostEqual(m_obl["overlap_cos"], dense_ov, places=5)
        self.assertGreater(m_obl["commutator_frob"], 0.05)

    def test_cartridge_interference_matrix_and_orthogonal_complement_guard(self):
        rng = np.random.default_rng(20261227)
        d, n_exp, r = 32, 6, 4
        q = _haar_orth(d, rng)
        u_out = np.zeros((n_exp, d, r), dtype=np.float64)
        s_out = np.ones((n_exp, r), dtype=np.float64)
        # Experts 0,1 = subspace A; 2,3 = orthogonal subspace B; 4,5 = oblique mix of A and B!
        u_out[0] = q[:, 0:4]
        u_out[1] = q[:, 0:4]
        u_out[2] = q[:, 4:8]
        u_out[3] = q[:, 4:8]
        mix = np.linalg.qr(q[:, 0:4] + 0.8 * q[:, 4:8] + 0.2 * rng.standard_normal((d, 4)))[0]
        u_out[4] = mix
        u_out[5] = mix

        maps = {"cart_a": {0: [0, 1]}, "cart_b": {0: [2, 3]}, "cart_oblique": {0: [4, 5]}}
        rep = cartridge_interference_matrix(maps, {0: u_out}, {0: s_out})
        # cart_a vs cart_b must be zero commutator; cart_oblique vs cart_a/b must be high!
        by_pair = {(p["cart_a"], p["cart_b"]): p for p in rep["ranked_pairs"]}
        self.assertAlmostEqual(by_pair[("cart_a", "cart_b")]["commutator_frob"], 0.0, places=5)
        self.assertGreater(by_pair[("cart_a", "cart_oblique")]["commutator_frob"], 0.1)

        # Orthogonal-complement collateral guard zeroes projection onto protected core subspace identically.
        w_down = rng.standard_normal((d, 20))
        q_core = q[:, :8]
        w_orth, stats = project_orthogonal_complement_wdown(w_down, q_core)
        self.assertLess(stats["max_residual_proj"], 1e-13)
        self.assertGreater(stats["retained_energy_frac"], 0.4)
        self.assertLess(stats["retained_energy_frac"], 0.95)
        # Forward write onto any hidden vector has 0.0 component along Q_core
        h = rng.standard_normal((20, 10))
        self.assertLess(float(np.max(np.abs(q_core.T @ (w_orth @ h)))), 1e-13)

    def test_signed_skill_arithmetic_cancellation(self):
        a = {4: [1, 2, 3], 5: [10]}
        b = {4: [2, 3, 4], 5: [10]}
        # A - A == empty!
        self.assertEqual(combine_weighted_expert_maps([(a, 1.0), (a, -1.0)]), {})
        # A - 0.5*B keeps 1 at +1.0, 2,3 at +0.5, 4 at -0.5, 10 at +0.5
        res = combine_weighted_expert_maps([(a, 1.0), (b, -0.5)])
        self.assertEqual(res[4][0], [1, 2, 3, 4])
        np.testing.assert_allclose(res[4][1], [1.0, 0.5, 0.5, -0.5])
        self.assertEqual(res[5], ([10], [0.5]))


if __name__ == "__main__":
    unittest.main()
