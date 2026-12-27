# Depends on: unittest, numpy, loom.scry_moe.sheaf_cohomology.
# Provides: Unit tests for sheaf Hodge H1 obstruction, bridge hole-filling, subspace Tamagawa scaling, Cartridge Regulator log-det stackability, and multi-domain isogeny bridge discovery.
"""Unit tests for loom.scry_moe.sheaf_cohomology."""

from __future__ import annotations

import unittest

import numpy as np

from loom.scry_moe.regulator import (
    cartridge_regulator_matrix,
    detect_isogeny_bridges,
    regulator_stackability_score,
)
from loom.scry_moe.sheaf_cohomology import (
    hodge_h1_hole_fill,
    sheaf_hodge_obstruction,
    subspace_tamagawa_scale,
)


class TestSheafCohomology(unittest.TestCase):
    def test_hodge_h1_hole_fill_repairs_broken_bridge(self) -> None:
        # 3 layers x 4 experts = 12 slots.
        # Seed picks slot 0 (L0,E0) and slot 8 (L2,E0); slot 4 (L1,E0) is the unique bridge 0 -> 4 -> 8,
        # while slot 5 (L1,E1) has slightly higher raw seed score but zero connectivity!
        n_l, n_e = 3, 4
        n_tot = n_l * n_e
        k = 2
        fwd_idx = np.zeros((n_tot, k), dtype=np.int32)
        fwd_val = np.zeros((n_tot, k), dtype=np.float32)
        bwd_idx = np.zeros((n_tot, k), dtype=np.int32)
        bwd_val = np.zeros((n_tot, k), dtype=np.float32)

        # Strong bridge 0 -> 4 -> 8
        fwd_idx[0, 0], fwd_val[0, 0] = 4, 10.0
        bwd_idx[4, 0], bwd_val[4, 0] = 0, 10.0
        fwd_idx[4, 0], fwd_val[4, 0] = 8, 10.0
        bwd_idx[8, 0], bwd_val[8, 0] = 4, 10.0

        seeds = np.zeros(n_tot, dtype=np.float64)
        seeds[0] = 5.0
        seeds[8] = 5.0
        seeds[5] = 2.0  # disconnected decoy
        seeds[4] = 1.5  # true gluing bridge

        selected, info = hodge_h1_hole_fill(
            seeds, fwd_idx, fwd_val, bwd_idx, bwd_val,
            n_layers=n_l, n_experts=n_e, budget_k=3, seed_frac=0.67, bridge_weight=0.8,
        )
        self.assertIn(4, selected.tolist())
        self.assertGreater(info["hole_filled"]["riemann_roch_chi"], info["greedy_baseline"]["riemann_roch_chi"])
        self.assertEqual(info["hole_filled"]["betti0_components"], 1)
        self.assertEqual(info["greedy_baseline"]["betti0_components"], 3)

        # Regression: backward-only internal edge in bwd_idx must also glue betti0_components symmetrically
        fwd_empty = np.zeros((n_tot, k), dtype=np.float32)
        bwd_only = np.zeros((n_tot, k), dtype=np.float32)
        bwd_idx_only = np.zeros((n_tot, k), dtype=np.int32)
        bwd_idx_only[4, 0], bwd_only[4, 0] = 0, 5.0
        obs = sheaf_hodge_obstruction(
            [0, 4], fwd_idx, fwd_empty, bwd_idx_only, bwd_only, n_layers=n_l, n_experts=n_e,
        )
        self.assertEqual(obs["betti0_components"], 1)
        self.assertGreater(obs["internal_flow"], 0.0)

        # Edge case: k_fill <= 0 (budget_k=1 / seed_frac=1.0) must still return chi_gain=0.0
        sel_one, info_one = hodge_h1_hole_fill(
            seeds, fwd_idx, fwd_val, bwd_idx, bwd_val,
            n_layers=n_l, n_experts=n_e, budget_k=1, seed_frac=1.0,
        )
        self.assertEqual(len(sel_one), 1)
        self.assertEqual(info_one["chi_gain"], 0.0)

    def test_subspace_tamagawa_scale_distinguishes_aligned_vs_orthogonal_missing(self) -> None:
        # 2 active experts with equal router prob 0.5, only expert 0 kept.
        d, r = 16, 2
        q, _ = np.linalg.qr(np.eye(d, 4))
        s = np.ones((2, r), dtype=np.float64)
        probs = np.array([0.5, 0.5], dtype=np.float64)

        # Case A: expert 1 spans SAME subspace as expert 0 -> high alignment -> strong Tamagawa boost
        u_aligned = np.zeros((2, d, r), dtype=np.float64)
        u_aligned[0] = q[:, :2]
        u_aligned[1] = q[:, :2]
        res_a = subspace_tamagawa_scale(u_aligned, s, kept_ids=[0], router_probs=probs)

        # Case B: expert 1 is strictly ORTHOGONAL to expert 0 -> lower alignment -> conservative scale
        u_orth = np.zeros((2, d, r), dtype=np.float64)
        u_orth[0] = q[:, :2]
        u_orth[1] = q[:, 2:4]
        res_b = subspace_tamagawa_scale(u_orth, s, kept_ids=[0], router_probs=probs)

        self.assertGreater(res_a["subspace_alignment"], res_b["subspace_alignment"])
        self.assertGreater(res_a["tamagawa_scale"], res_b["tamagawa_scale"])
        self.assertGreaterEqual(res_b["tamagawa_scale"], 1.0)

    def test_cartridge_regulator_and_isogeny_bridge_discovery(self) -> None:
        rng = np.random.default_rng(42)
        d, r, n_e = 32, 2, 12
        q, _ = np.linalg.qr(rng.standard_normal((d, n_e * r)))
        u = q.reshape(d, n_e, r).transpose(1, 0, 2)
        s = np.ones((n_e, r), dtype=np.float64)

        # 3 sibling carts (a, b, c) share experts {0, 1} + 1 unique each; cart d is orthogonal {10, 11}
        maps = {
            "sib_a": {0: [0, 1, 2]},
            "sib_b": {0: [0, 1, 3]},
            "sib_c": {0: [0, 1, 4]},
            "orth_d": {0: [10, 11]},
        }
        reg = cartridge_regulator_matrix(maps, {0: u}, {0: s}, rank_per_expert=2)
        sc_sib = regulator_stackability_score(reg, ["sib_a", "sib_b", "sib_c"])
        sc_orth = regulator_stackability_score(reg, ["sib_a", "orth_d"])
        self.assertGreater(sc_orth["stackability_index"], sc_sib["stackability_index"])

        bridges = detect_isogeny_bridges(reg, maps, min_domains=3)
        self.assertGreaterEqual(len(bridges), 1)
        top = bridges[0]
        self.assertEqual(top["members"], ["sib_a", "sib_b", "sib_c"])
        self.assertEqual(top["bridge_expert_map"][0], [0, 1])
        self.assertEqual(top["duplicate_slots_saved"], 4)

        # Regression: 3 cartridges on partially overlapping layer subsets must still yield strictly PSD Gram matrix
        maps_disjoint_layers = {
            "a": {0: [0], 1: [0]},
            "b": {0: [0]},
            "c": {1: [0]},
        }
        reg_psd = cartridge_regulator_matrix(maps_disjoint_layers, {0: u, 1: u}, {0: s, 1: s}, rank_per_expert=2)
        self.assertGreaterEqual(float(np.min(reg_psd["eigenvalues"])), -1e-12)
        self.assertAlmostEqual(float(reg_psd["gram_matrix"][0, 1]), 1.0 / np.sqrt(2.0), places=6)
        self.assertAlmostEqual(float(reg_psd["gram_matrix"][1, 2]), 0.0, places=6)

    def test_grassmann_polar_regulator_is_immune_to_massive_activation_s4_outlier(self) -> None:
        rng = np.random.default_rng(7)
        d, r, n_e = 48, 2, 16
        q, _ = np.linalg.qr(rng.standard_normal((d, n_e * r)))
        u = q.reshape(d, n_e, r).transpose(1, 0, 2)
        s = np.ones((n_e, r), dtype=np.float64)
        # Inject one 50x massive-activation expert (50^4 = 6.25M weight under raw_hs!)
        s[0, :] = 50.0
        maps = {
            "dom_a": {0: [0, 1, 2, 3, 4]},
            "dom_b": {0: [0, 5, 6, 7, 8]},
            "dom_c": {0: [9, 10, 11, 12, 13]},
        }
        reg_raw = cartridge_regulator_matrix(maps, {0: u}, {0: s}, rank_per_expert=2, normalize_mode="raw")
        reg_pol = cartridge_regulator_matrix(maps, {0: u}, {0: s}, rank_per_expert=2, normalize_mode="grassmann_polar")
        # Raw HS collapses dom_a/dom_b to ~1.0 (stackability < 0.10) due to shared outlier expert 0
        self.assertGreater(reg_raw["gram_matrix"][0, 1], 0.99)
        self.assertLess(reg_raw["stackability_index"], 0.10)
        # Grassmannian Polar projector keeps exact 1/5 = 0.20 overlap and healthy stackability!
        self.assertAlmostEqual(float(reg_pol["gram_matrix"][0, 1]), 0.20, places=4)
        self.assertGreater(reg_pol["stackability_index"], 0.95)


if __name__ == "__main__":
    unittest.main()
