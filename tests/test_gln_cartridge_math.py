# Depends on: __future__, itertools, unittest, numpy, loom.scry_moe.stack_polynomial, loom.scry_moe.hn_filtration.
# Provides: Pure-CPU FP64 unit tests certifying polynomial tensor-degeneration stack coefficient extraction against exhaustive 2^m ordered products, Harder-Narasimhan collective redundancy chains & nesting, and exact lambda_max=0.5 Boolean Cayley expanders.
"""Pure-CPU FP64 unit tests for loom.scry_moe.{stack_polynomial,hn_filtration}."""

from __future__ import annotations

from itertools import combinations
import unittest

import numpy as np

from loom.scry_moe.hn_filtration import (
    cayley_expander_generators,
    compute_hn_maximizer_chain,
)
from loom.scry_moe.stack_polynomial import extract_ordered_stack_spectrum


class TestGlnCartridgeMath(unittest.TestCase):
    def test_polynomial_stack_matches_exhaustive_32_ordered_products(self) -> None:
        rng = np.random.default_rng(13)
        d, m = 6, 5
        deltas = [rng.normal(0.0, 0.25, (d, d)) for _ in range(m)]
        spec = extract_ordered_stack_spectrum(deltas, return_coeffs=True)
        coeffs = spec["coeffs"]

        # Verify every C_k against exact exhaustive sum over all C(m, k) ordered products
        for k in range(1, m + 1):
            ref = np.zeros((d, d), dtype=np.float64)
            for idxs in combinations(range(m), k):
                prod_m = np.eye(d, dtype=np.float64)
                for idx in idxs:
                    prod_m = deltas[idx] @ prod_m
                ref += prod_m
            self.assertLess(float(np.linalg.norm(coeffs[k] - ref, "fro")), 1e-13)

        self.assertLess(spec["interp_c0_rel_err"], 1e-14)
        self.assertLess(spec["interp_p1_rel_err"], 1e-14)
        self.assertGreater(spec["noncommutativity_fro"], 1e-3)

        # Verify low-rank factorized input matches dense input identically
        u_fac = [rng.normal(0.0, 0.3, (d, 2)) for _ in range(3)]
        v_fac = [rng.normal(0.0, 0.3, (2, d)) for _ in range(3)]
        s_dense = extract_ordered_stack_spectrum([u @ v for u, v in zip(u_fac, v_fac)])
        s_fac = extract_ordered_stack_spectrum(list(zip(u_fac, v_fac)))
        self.assertEqual(s_dense["order_fro_norms"], s_fac["order_fro_norms"])

    def test_hn_chain_detects_collective_3way_redundancy_invisible_to_pairs(self) -> None:
        # Three 1D subspaces in R^2: e1, e2, and e1 + e2.
        # Every PAIR is linearly independent (pairwise redundancy == 0),
        # while the TRIPLE spans R^2 (collective redundancy == 3 - 2 == 1)!
        # Add an orthogonal 4th cartridge e3 in R^3.
        e1 = np.array([[1.0], [0.0], [0.0]])
        e2 = np.array([[0.0], [1.0], [0.0]])
        e12 = np.array([[1.0], [1.0], [0.0]]) / np.sqrt(2.0)
        e3 = np.array([[0.0], [0.0], [1.0]])

        rep = compute_hn_maximizer_chain([e1, e2, e12, e3], names=["c1", "c2", "c12", "orth"])
        self.assertTrue(rep["nesting_holds"])
        self.assertEqual(rep["supermodularity_violations"], 0)
        self.assertTrue(all(v == 0.0 for v in rep["pairwise_degrees"].values()))
        self.assertEqual(len(rep["hn_chain"]), 1)
        self.assertEqual(rep["hn_chain"][0]["subset"], ["c1", "c2", "c12"])
        self.assertAlmostEqual(rep["hn_chain"][0]["degree"], 1.0, places=6)
        self.assertAlmostEqual(rep["hn_chain"][0]["critical_lambda"], 1.0 / 3.0, places=6)
        self.assertEqual(rep["collective_only_subsets"][0]["subset"], ["c1", "c2", "c12"])

    def test_cayley_expander_9bit_exact_eigenvalue_half(self) -> None:
        exp = cayley_expander_generators(3)
        self.assertEqual(exp["n_bits"], 9)
        self.assertEqual(exp["n_generators_with_mult"], 64)
        self.assertEqual(exp["n_unique_masks"], 50)
        self.assertAlmostEqual(exp["max_nonconstant_eigenvalue"], 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
