# Depends on: __future__, json, pathlib, tempfile, unittest, numpy, loom.cli, loom.pack.schema, loom.scry_moe.{wavefront,wavefront_math}.
# Provides: Pure-CPU unit tests for Wavefront Cascade scry, Quiver Conduits, Bounded Shrinkage-Renorm, 4-Tier Recommendation, Sub-Cone Sharding, Schema v1.0, and CLI parser wiring.
"""Pure-CPU unit tests for Universal Knowledge Extraction modules in rogueweights/loom."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from loom.cli import build_parser
from loom.scry_moe.geometry import _merge_topk
from loom.scry_moe.subcone_cli import shard_manifests_by_subcones
from loom.scry_moe.wavefront_math import (
    quiver_conduit_bonus,
    recommend_extraction_tier,
    resolve_mount_routing_policy,
    select_adaptive_mass_experts,
    select_layer_kept_mass_floor,
    shard_wide_pool_by_subcones,
    shrinkage_renorm_scale,
)


class TestWavefrontUniversalExtraction(unittest.TestCase):
    def test_layer_kept_mass_floor_and_adaptive_starvation(self) -> None:
        picked = select_layer_kept_mass_floor(
            np.array([10.0, 9.0, 8.0, 1.0, 0.5, 0.1]),
            np.array([0.4, 0.3, 0.2, 0.05, 0.03, 0.02]),
            target_mass=0.85, min_k=2, max_k=6,
        )
        self.assertEqual(picked, [0, 1, 2])

        scores = np.ones((4, 16), dtype=np.float64)
        pm = np.zeros((4, 16), dtype=np.float64)
        pm[0, 0] = 0.99
        pm[1, :2] = 0.49
        pm[2, :4] = 0.24
        pm[3, :8] = 0.12
        scores[0, 0] = scores[1, :2] = scores[2, :4] = scores[3, :8] = 5.0
        emap = select_adaptive_mass_experts(scores, pm, layer_offset=4, k_total=16, min_per_layer=1, mass_boost=1.0)
        self.assertEqual(sum(len(v) for v in emap.values()), 16)
        self.assertGreater(len(emap[7]), len(emap[4]))

        # Late-window cut drops layers < layer_start_cut completely
        emap_late = select_adaptive_mass_experts(scores, pm, layer_offset=4, k_total=10, min_per_layer=1, layer_start_cut=6)
        self.assertEqual(sorted(emap_late.keys()), [6, 7])
        self.assertEqual(sum(len(v) for v in emap_late.values()), 10)

        # Regression: excluded Base-Glue slots (-1e9) must NOT collapse score contrast under adaptive_mass
        sc_excl = scores.copy()
        sc_excl[:, 15] = -1e9
        emap_excl = select_adaptive_mass_experts(sc_excl, pm, layer_offset=4, k_total=12, min_per_layer=1, mass_boost=1.0)
        for eids in emap_excl.values():
            self.assertNotIn(15, eids)
        self.assertGreater(len(emap_excl[7]), len(emap_excl[4]))

        # Regression: _merge_topk handles tail vocab chunk smaller than k
        cur_v = np.full((2, 4), -1e9, dtype=np.float32)
        cur_i = np.zeros((2, 4), dtype=np.int32)
        tail = np.array([[5.0, 2.0], [1.0, 9.0]], dtype=np.float32)
        mv, mi = _merge_topk(cur_v, cur_i, tail, v0=100, k=4)
        self.assertIn(100, mi[0])
        self.assertIn(101, mi[1])
        self.assertAlmostEqual(float(np.max(mv[1])), 9.0)

    def test_shrinkage_renorm_boundary_laws(self) -> None:
        vals = shrinkage_renorm_scale(np.array([0.0, 0.05, 0.15, 0.39, 1.0]), lam=0.15, max_gain=1.6)
        self.assertAlmostEqual(float(vals[0]), 0.0, places=12)
        self.assertLess(float(vals[1]), 0.5)
        self.assertAlmostEqual(float(vals[2]), 1.0, places=12)
        self.assertGreater(float(vals[3]), 1.45)
        self.assertAlmostEqual(float(vals[4]), 1.0, places=12)
        # Exercise actual max_gain clamp (at lam=0.05, unconstrained peak is 1.05/(2*sqrt(0.05)) = 2.348 > 1.6)
        clamped = shrinkage_renorm_scale(np.array([0.22]), lam=0.05, max_gain=1.6)
        self.assertAlmostEqual(float(clamped[0]), 1.6, places=12)

    def test_simplex_departure_token_weighting_focuses_on_domain_tokens(self) -> None:
        from loom.scry_moe.discovery import compute_manifold_expert_alignment

        rng = np.random.default_rng(42)
        n_l, n_e, d, r = 2, 8, 16, 4
        u_in = rng.standard_normal((n_l, n_e, d, r)).astype(np.float32)
        s_in = np.ones((n_l, n_e, r), dtype=np.float32)
        r_unit = rng.standard_normal((n_l, n_e, d)).astype(np.float32)
        # Neutral prose hits expert 0; domain prose is 80% filler (expert 0) + 20% domain tokens (expert 3)
        x_neu = [rng.standard_normal((20, d)).astype(np.float32) for _ in range(n_l)]
        x_dom = [rng.standard_normal((20, d)).astype(np.float32) for _ in range(n_l)]
        p_neu = [np.eye(n_e, dtype=np.float32)[np.zeros(20, dtype=int)] for _ in range(n_l)]
        p_dom = [np.eye(n_e, dtype=np.float32)[np.array([0] * 16 + [3] * 4)] for _ in range(n_l)]
        res_u = compute_manifold_expert_alignment(x_dom, x_neu, u_in=u_in, s_in=s_in, r_unit=r_unit, p_dom_tok_by_layer=p_dom, p_neu_tok_by_layer=p_neu, simplex_weight_power=0.0)
        res_s = compute_manifold_expert_alignment(x_dom, x_neu, u_in=u_in, s_in=s_in, r_unit=r_unit, p_dom_tok_by_layer=p_dom, p_neu_tok_by_layer=p_neu, simplex_weight_power=2.0)
        # Under simplex weighting, domain expert 3 dominates filler expert 0
        self.assertGreater(float(res_s["r3d_raw"][3]), float(res_s["r3d_raw"][0]))
        self.assertGreater(float(res_s["r3d_raw"][3]), float(res_u["r3d_raw"][3]))

    def test_quiver_conduit_exact_od_invariance(self) -> None:
        rng = np.random.default_rng(123)
        n_l, n_e, d, r = 3, 8, 32, 4
        u_out = rng.standard_normal((n_l, n_e, d, r))
        u_in = rng.standard_normal((n_l, n_e, d, r))
        s_out = np.abs(rng.standard_normal((n_l, n_e, r))) + 0.5
        s_in = np.abs(rng.standard_normal((n_l, n_e, r))) + 0.5
        seed = rng.standard_normal((n_l, n_e))
        b1 = quiver_conduit_bonus(u_out, s_out, u_in, s_in, seed, top_m=4, rank_use=4)
        self.assertGreater(float(np.max(b1)), 0.0)

        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        b2 = quiver_conduit_bonus(
            np.einsum("ij,lejk->leik", q, u_out), s_out,
            np.einsum("ij,lejk->leik", q, u_in), s_in,
            seed, top_m=4, rank_use=4,
        )
        np.testing.assert_allclose(b1, b2, atol=1e-10)

    def test_subcone_sharding_and_manifest_pipeline(self) -> None:
        rng = np.random.default_rng(7)
        n_l, n_e, d = 4, 20, 48
        r_unit = np.zeros((n_l, n_e, d), dtype=np.float64)
        for l in range(n_l):
            dc, c1, c2 = rng.standard_normal(d), rng.standard_normal(d), rng.standard_normal(d)
            c2 -= (np.dot(c2, c1) / np.dot(c1, c1)) * c1
            for e in range(10):
                v = dc + 0.8 * c1 + 0.1 * rng.standard_normal(d)
                r_unit[l, e] = v / np.linalg.norm(v)
            for e in range(10, 20):
                v = dc + 0.8 * c2 + 0.1 * rng.standard_normal(d)
                r_unit[l, e] = v / np.linalg.norm(v)

        a_rw = np.zeros((n_l * n_e, n_l * n_e), dtype=np.float32)
        for l1 in range(n_l):
            for l2 in range(l1 + 1, n_l):
                a_rw[l1 * n_e : l1 * n_e + 10, l2 * n_e : l2 * n_e + 10] = 0.2
                a_rw[l1 * n_e + 10 : l1 * n_e + 20, l2 * n_e + 10 : l2 * n_e + 20] = 0.2

        shards = shard_wide_pool_by_subcones({l: list(range(n_e)) for l in range(n_l)}, r_unit, layer_offset=0, n_shards=2, a_rw_dc=a_rw)
        self.assertEqual(len(shards), 2)
        s0 = set(shards[0].get(0, []))
        purity = max(len(s0 & set(range(10))), len(s0 & set(range(10, 20)))) / max(len(s0), 1)
        self.assertGreaterEqual(purity, 0.9)
        # Identical router vectors must not crash k-means++ seeding (sum(d2)==0 guard)
        r_ident = np.tile(r_unit[0, 0], (2, 4, 1))
        sh_ident = shard_wide_pool_by_subcones({0: [0, 1, 2, 3], 1: [0, 1, 2, 3]}, r_ident, layer_offset=0, n_shards=2)
        self.assertEqual(sum(len(v) for sh in sh_ident for v in sh.values()), 8)

        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            atlas_p = tpath / "atlas.npz"
            graph_p = tpath / "graph.npz"
            np.savez(atlas_p, r_unit=r_unit.astype(np.float32), layer_indices=np.arange(n_l, dtype=np.int32))
            np.savez(graph_p, a_rw_dc=a_rw, a_cf_dc=a_rw)
            m1, m2 = tpath / "m1.json", tpath / "m2.json"
            m1.write_text(json.dumps({"expert_map": {str(l): list(range(10)) for l in range(n_l)}}))
            m2.write_text(json.dumps({"expert_map": {str(l): list(range(10, 20)) for l in range(n_l)}}))
            rep = shard_manifests_by_subcones(
                atlas_path=atlas_p, manifests=[m1, m2], out_dir=tpath / "out",
                n_shards=2, dc_graph_path=graph_p, shared_hub_min_freq=3,
            )
            self.assertEqual(rep["wide_pool_unique"], n_l * n_e)
            self.assertEqual(len(rep["shards"]), 2)
            self.assertTrue((tpath / "out" / "subcone_shard_00.manifest.json").is_file())

    def test_resolve_mount_routing_policy_specialist_precedence(self) -> None:
        base_m = {"domain_id": "base_glue", "cartridge_role": "base_glue", "routing_policy": "zero_masked"}
        spec_shrink = {"domain_id": "welsh_vocab", "routing_policy": "shrinkage_renorm"}
        spec_zero = {"domain_id": "arabic_vocab", "routing_policy": "zero_masked"}
        self.assertEqual(resolve_mount_routing_policy([base_m, spec_shrink]), "shrinkage_renorm")
        self.assertEqual(resolve_mount_routing_policy([base_m, spec_zero]), "zero_masked")
        self.assertEqual(resolve_mount_routing_policy([base_m]), "zero_masked")
        self.assertEqual(resolve_mount_routing_policy([]), "zero_masked")

    def test_recommend_extraction_tier_four_regimes(self) -> None:
        # Tier 4: Hourglass spray (early wide >> late, total_k > 4 * budget)
        pm4 = np.full((12, 128), 1e-6)
        pm4[:4, :90] = 1.0 / 90
        pm4[4:, :40] = 1.0 / 40
        r4 = recommend_extraction_tier(pm4, layer_offset=4, target_mass=0.80, static_k_budget=100, max_auto_k=1024)
        self.assertEqual(r4["recommended_tier"], "tier4_exact_dynamic_100pct")
        self.assertEqual(r4["recommended_routing_policy"], "shrinkage_renorm")
        self.assertEqual(r4["recommended_k_total"], 512)
        self.assertGreaterEqual(r4["recommended_n_shards"], 2)

        # Tier 1: Tight narrow lookup
        pm1 = np.full((12, 128), 1e-6)
        pm1[:, :4] = 0.25
        r1 = recommend_extraction_tier(pm1, layer_offset=4, target_mass=0.80, static_k_budget=512)
        self.assertEqual(r1["recommended_tier"], "tier1_late_window")
        self.assertEqual(r1["recommended_routing_policy"], "zero_masked")
        self.assertEqual(r1["recommended_k_total"], 256)
        self.assertIsNotNone(r1["recommended_layer_start_cut"])

        # Tier 2: Moderate cohesive domain (late_k=36 > 0.65*(512/12)=27.7, total_k=360 <= 2*512)
        pm2 = np.full((12, 128), 1e-6)
        pm2[:, :44] = 1.0 / 44
        r2 = recommend_extraction_tier(pm2, layer_offset=4, target_mass=0.80, static_k_budget=512)
        self.assertEqual(r2["recommended_tier"], "tier2_wavefront_quiver")
        self.assertEqual(r2["recommended_routing_policy"], "zero_masked")
        self.assertEqual(r2["recommended_n_shards"], 1)

        # Tier 3: Wide Welsh-like regime (total_k ~ 1100 at budget 512 -> auto-k 1024, shrinkage_renorm)
        pm3 = np.full((36, 256), 1e-6)
        pm3[:, :38] = 1.0 / 38
        r3 = recommend_extraction_tier(pm3, layer_offset=4, target_mass=0.80, static_k_budget=512, max_auto_k=1024)
        self.assertEqual(r3["recommended_tier"], "tier3_subcone_sharded")
        self.assertEqual(r3["recommended_routing_policy"], "shrinkage_renorm")
        self.assertIn(r3["recommended_k_total"], (768, 1024))
        self.assertGreaterEqual(r3["recommended_n_shards"], 2)

    def test_cli_wavefront_and_subcone_parsers(self) -> None:
        ap = build_parser()
        a1 = ap.parse_args([
            "discover", "wavefront", "--atlas", "a.npz", "--core", "core",
            "--donor-dir", "donor", "--text-dir", "txt", "--out-manifest", "out.json",
            "--domain-id", "demo", "--layer-start-cut", "12", "--auto-k", "--max-k", "768",
            "--simplex-power", "2.0", "--exclude-base-glue", "glue.json",
        ])
        self.assertEqual(a1.discover_cmd, "wavefront")
        self.assertEqual(a1.layer_start_cut, 12)
        self.assertTrue(a1.auto_k)
        self.assertEqual(a1.max_k, 768)
        self.assertAlmostEqual(a1.simplex_power, 2.0)
        self.assertEqual(a1.exclude_base_glue, Path("glue.json"))

        a2 = ap.parse_args([
            "discover", "shard-subcones", "--atlas", "a.npz",
            "--manifests", "m1.json", "m2.json", "--out-dir", "shards", "--n-shards", "4",
        ])
        self.assertEqual(a2.discover_cmd, "shard-subcones")
        self.assertEqual(a2.n_shards, 4)

        a3 = ap.parse_args([
            "discover", "wavefront", "--atlas-dir", "atlas_397b", "--sparse-graph", "sg.npz",
            "--core", "core_397b", "--base-glue", "hodge.loomcart", "--text-dir", "txt",
            "--out-manifest", "out397.json", "--domain-id", "pharma", "--k-total", "512",
        ])
        self.assertEqual(a3.atlas_dir, Path("atlas_397b"))
        self.assertEqual(a3.sparse_graph, Path("sg.npz"))
        self.assertEqual(a3.base_glue, Path("hodge.loomcart"))

    def test_sparse_wavefront_v2_hourglass_allocation_and_glue_exclusion(self) -> None:
        from loom.scry_moe.wavefront_397b import score_sparse_wavefront_v2

        rng = np.random.default_rng(99)
        n_l, n_e, d, r = 8, 16, 12, 4
        # Diffuse early layers (L0..L3) vs sharp high-gain late factual layers (L4..L7)
        u_in = [rng.standard_normal((n_e, d, r)).astype(np.float32) for _ in range(n_l)]
        s_in = [
            (np.ones((n_e, r), dtype=np.float32) * (0.3 if l < 4 else 2.5))
            for l in range(n_l)
        ]
        p_neu = [np.eye(n_e, dtype=np.float32)[np.zeros(18, dtype=int)] for _ in range(n_l)]
        x_neu = [rng.standard_normal((18, d)).astype(np.float32) for _ in range(n_l)]
        x_dom = [rng.standard_normal((18, d)).astype(np.float32) for _ in range(n_l)]
        p_dom = [np.eye(n_e, dtype=np.float32)[np.array([0] * 12 + [5, 6, 7, 8, 9, 10])] for _ in range(n_l)]
        n_tot = n_l * n_e
        fwd_idx = np.zeros((n_tot, 2), dtype=np.int32)
        fwd_val = np.zeros((n_tot, 2), dtype=np.float32)
        exclude = {4 + l: [0, 1] for l in range(n_l)}
        res = score_sparse_wavefront_v2(
            x_dom, p_dom, x_neu, p_neu, zip(u_in, s_in),
            fwd_idx, fwd_val, fwd_idx, fwd_val,
            layer_offset=4, n_layers=n_l, n_experts=n_e, k_total=32, min_per_layer=2,
            exclude_map=exclude,
        )
        emap = res["expert_map"]
        self.assertEqual(sum(len(v) for v in emap.values()), 32)
        # Zero overlap with excluded Base-Glue slots (0, 1) and strict disjoint control
        for l, eids in emap.items():
            self.assertFalse({0, 1} & set(eids))
            self.assertFalse(set(eids) & set(res["control_map"][l]))
        # Automatically concentrates more experts into sharp late layers than diffuse early layers
        self.assertGreater(res["late_quarter_k"], res["early_quarter_k"])


if __name__ == "__main__":
    unittest.main()
