# Depends on: __future__, unittest, numpy, loom.scry_moe.{geometry,graph,communities,discovery}.
# Provides: Pure-CPU unit tests for SwiGLU/GeGLU 3D gauge invariance (1e-10), DC-cleaned static circuit graphs, zero-prompt Base-Glue, blind communities, and manifold_scry_3d discovery math.
"""Pure-CPU unit tests for `loom.scry_moe` geometry, graph, communities, and discovery math."""

from __future__ import annotations

import unittest

import numpy as np

from loom.scry_moe import (
    auto_label_communities_from_wu,
    build_dc_cleaned_circuit_graph,
    bus_compatibility_matrix,
    compute_content_feed_matrix,
    compute_manifold_expert_alignment,
    compute_router_wake_matrix,
    diffuse_manifold_on_scry_graph,
    discover_blind_communities,
    eval_binary_ranking,
    expert_3d_sketch,
    make_layer_matched_random_control,
    predict_static_base_glue,
    propagate_scry_circuit_scores,
    remove_layer_dc_directions,
    remove_layer_router_dc,
    score_unstructured_router_only_baseline,
    select_budgeted_experts,
    weighted_subspace_cosine,
)


class TestScryMoeMath(unittest.TestCase):
    def test_exact_3d_gauge_invariance(self):
        rng = np.random.default_rng(123)
        d_model, d_ff = 32, 16
        wg = rng.standard_normal((d_ff, d_model))
        wu = rng.standard_normal((d_ff, d_model))
        wd = rng.standard_normal((d_model, d_ff))
        base = expert_3d_sketch(wg, wu, wd, rank=6)

        perm = rng.permutation(d_ff)
        scales = np.exp(rng.uniform(-2.0, 2.0, size=d_ff))
        trans = expert_3d_sketch(wg[perm, :], scales[:, None] * wu[perm, :], wd[:, perm] * (1.0 / scales)[None, :], rank=6)

        self.assertAlmostEqual(base["e_3d"], trans["e_3d"], places=10)
        self.assertAlmostEqual(base["erank_out"], trans["erank_out"], places=10)
        self.assertAlmostEqual(base["erank_in"], trans["erank_in"], places=10)
        self.assertAlmostEqual(base["io_align"], trans["io_align"], places=10)
        np.testing.assert_allclose(base["mu_out"], trans["mu_out"], atol=1e-10)
        np.testing.assert_allclose(base["s_out"], trans["s_out"], atol=1e-10)
        np.testing.assert_allclose(base["s_in"], trans["s_in"], atol=1e-10)
        self.assertAlmostEqual(weighted_subspace_cosine(base["u_out"], base["s_out"], trans["u_out"], trans["s_out"]), 1.0, places=10)
        self.assertAlmostEqual(weighted_subspace_cosine(base["u_in"], base["s_in"], trans["u_in"], trans["s_in"]), 1.0, places=10)

    def test_dc_cleaned_graph_bus_and_base_glue(self):
        rng = np.random.default_rng(7)
        n_l, n_e, d_model, r = 3, 8, 24, 4
        dc_axis = np.eye(d_model)[0]
        u_out = np.zeros((n_l, n_e, d_model, r), dtype=np.float32)
        u_in = np.zeros((n_l, n_e, d_model, r), dtype=np.float32)
        for l in range(n_l):
            for e in range(n_e):
                raw = rng.standard_normal((d_model, r))
                raw[:, 0] = 8.0 * dc_axis + 0.05 * rng.standard_normal(d_model)
                q1, _ = np.linalg.qr(raw)
                q2, _ = np.linalg.qr(rng.standard_normal((d_model, r)))
                u_out[l, e], u_in[l, e] = q1, q2
        s_out = np.tile(np.array([5.0, 2.0, 1.0, 0.5], dtype=np.float32), (n_l, n_e, 1))
        s_in = s_out.copy()
        r_unit = rng.standard_normal((n_l, n_e, d_model)).astype(np.float32)
        r_unit[:, :, 0] += 8.0  # plant strong DC axis along dim 0
        r_unit /= np.linalg.norm(r_unit, axis=-1, keepdims=True)

        uo_dc, so_dc, ret = remove_layer_dc_directions(u_out, s_out, n_dc=1)
        self.assertLess(float(np.max(np.abs(uo_dc[:, :, 0, :] * (so_dc > 1e-6)))), 0.1)
        self.assertLess(float(np.mean(ret)), 0.5)
        r_dc = remove_layer_router_dc(r_unit, n_dc=1)
        self.assertLess(float(np.max(np.abs(r_dc[:, :, 0]))), 0.15)
        np.testing.assert_allclose(np.linalg.norm(r_dc, axis=-1), 1.0, atol=1e-4)

        g = build_dc_cleaned_circuit_graph(u_out, s_out, u_in, s_in, r_unit, n_dc_subspace=1, n_dc_router=1, rank_cf=4)
        self.assertEqual(float(np.max(g["a_rw_dc"][0:n_e, 0:n_e])), 0.0)
        self.assertEqual(float(np.max(g["a_cf_dc"][2 * n_e :, : 2 * n_e])), 0.0)
        # Plant a clear out-degree hub at node 3 and verify predict_static_base_glue ranks it #1
        a_hub = g["a_rw_dc"].copy()
        a_hub[3, n_e:] = 5.0
        glue_scores = predict_static_base_glue(a_hub, g["a_cf_dc"], n_l, n_e)
        self.assertEqual(int(np.argmax(glue_scores)), 3)

        wb = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        rb = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
        bc = bus_compatibility_matrix(wb, rb)
        self.assertAlmostEqual(float(bc[0, 1]), 1.5, places=6)
        self.assertAlmostEqual(float(bc[0, 2]), 1.5, places=6)
        self.assertAlmostEqual(float(bc[1, 2]), 0.0, places=6)
        self.assertEqual(float(np.max(np.tril(bc))), 0.0)

        res = eval_binary_ranking(np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1]), top_k=2)
        self.assertEqual(res["roc_auc"], 1.0)
        self.assertEqual(res["jaccard_at_k"], 1.0)

    def test_orthogonal_peeling_and_blind_communities(self):
        rng = np.random.default_rng(2026)
        n_l, n_e, d_model, r = 3, 18, 48, 4
        u_out = np.zeros((n_l, n_e, d_model, r), dtype=np.float32)
        u_in = np.zeros((n_l, n_e, d_model, r), dtype=np.float32)
        r_unit = np.zeros((n_l, n_e, d_model), dtype=np.float32)
        s_out = np.tile(np.array([5.0, 2.0, 1.0, 0.5], dtype=np.float32), (n_l, n_e, 1))
        e_3d = np.full((n_l, n_e), 10.0, dtype=np.float64)
        base_mask = np.zeros((n_l, n_e), dtype=bool)

        for l in range(n_l):
            for e in range(3):
                base_mask[l, e] = True
                q, _ = np.linalg.qr(np.eye(d_model)[:, 0:4] + 0.02 * rng.standard_normal((d_model, r)))
                u_out[l, e], u_in[l, e], r_unit[l, e] = q, q, q[:, 0]
            for m in range(3):
                d0 = 4 + m * 8
                for k_i in range(5):
                    e = 3 + m * 5 + k_i
                    q, _ = np.linalg.qr(np.eye(d_model)[:, d0 : d0 + r] + 0.3 * np.eye(d_model)[:, 0:r] + 0.05 * rng.standard_normal((d_model, r)))
                    u_out[l, e], u_in[l, e] = q, q
                    rv = np.zeros(d_model)
                    rv[d0] = 1.0
                    rv += 0.05 * rng.standard_normal(d_model)
                    r_unit[l, e] = rv / np.linalg.norm(rv)

        a_rw = compute_router_wake_matrix(u_out, s_out, r_unit)
        a_cf = compute_content_feed_matrix(u_out, s_out, u_in, s_out)
        blind = discover_blind_communities(
            u_out=u_out, s_out=s_out, e_3d=e_3d, r_unit=r_unit,
            a_rw=a_rw, a_cf=a_cf, base_glue_mask=base_mask,
            layer_offset=4, n_clusters=3, top_k_knn=10, seed=42,
        )
        self.assertEqual(blind["discovery_mechanism"], "static_scry_3d_blind")
        self.assertGreater(blind["modularity_q"], 0.55)
        self.assertEqual(sorted(c["size"] for c in blind["communities"]), [15, 15, 15])
        # Verify exact cluster purity against the 3 planted modules (e=3..7, 8..12, 13..17)
        planted = [set(range(3 + m * 5, 3 + (m + 1) * 5)) for m in range(3)]
        found_sets = [{e for li, e in c["expert_pairs"] if li == 4} for c in blind["communities"]]
        for ps in planted:
            self.assertIn(ps, found_sets)

        wu_ids = np.zeros((n_l, n_e, 4), dtype=np.int32)
        for m in range(3):
            wu_ids[:, 3 + m * 5 : 3 + (m + 1) * 5, :] = np.arange(10 * (m + 1), 10 * (m + 1) + 4, dtype=np.int32)
        labeled = auto_label_communities_from_wu(blind["communities"], wu_ids)
        self.assertEqual(len(labeled), 3)
        top_tokens = {c["top_wu_tokens"][0]["id"] for c in labeled}
        self.assertEqual(top_tokens, {10, 20, 30})

    def test_manifold_scry_3d_and_budgeted_controls(self):
        rng = np.random.default_rng(31)
        n_l, n_e, d_model, r = 2, 8, 20, 4
        u_in = np.zeros((n_l, n_e, d_model, r), dtype=np.float32)
        s_in = np.tile(np.array([4.0, 2.0, 1.0, 0.5], dtype=np.float32), (n_l, n_e, 1))
        r_unit = rng.standard_normal((n_l, n_e, d_model)).astype(np.float32)
        r_unit /= np.linalg.norm(r_unit, axis=-1, keepdims=True)
        for l in range(n_l):
            for e in range(n_e):
                u_in[l, e], _ = np.linalg.qr(rng.standard_normal((d_model, r)))
        u_in[0, 2, :, 0] = np.eye(d_model)[0]
        r_unit[0, 2] = np.eye(d_model)[0]

        x_dom = [np.tile(np.eye(d_model)[0], (16, 1)) + 0.05 * rng.standard_normal((16, d_model)) for _ in range(n_l)]
        x_neu = [rng.standard_normal((16, d_model)) for _ in range(n_l)]
        aligned = compute_manifold_expert_alignment(x_dom, x_neu, u_in=u_in, s_in=s_in, r_unit=r_unit)
        self.assertEqual(int(np.argmax(aligned["local_potential"][:n_e])), 2)

        a_rw = compute_router_wake_matrix(u_in, s_in, r_unit)
        a_cf = compute_content_feed_matrix(u_in, s_in, u_in, s_in)
        diffused = diffuse_manifold_on_scry_graph(aligned["local_potential"], a_rw, a_cf)
        self.assertEqual(int(np.argmax(diffused[:n_e])), 2)
        prop = propagate_scry_circuit_scores(a_rw, a_cf, diffused, diffused, diffused)
        self.assertEqual(int(np.argmax(prop[:n_e])), 2)

        p_dom = np.full((n_l, n_e), 0.05)
        p_neu = np.full((n_l, n_e), 0.05)
        p_dom[0, 5] = 0.65
        rtr_base = score_unstructured_router_only_baseline(p_dom, p_neu)
        self.assertEqual(int(np.argmax(rtr_base)), 5)

        emap = select_budgeted_experts(diffused, layer_offset=4, n_layers=n_l, n_experts=n_e, k_total=6, min_per_layer=2)
        self.assertEqual(sorted(emap.keys()), [4, 5])
        self.assertEqual(sum(len(v) for v in emap.values()), 6)
        self.assertGreaterEqual(len(emap[4]), 2)
        self.assertGreaterEqual(len(emap[5]), 2)
        self.assertIn(2, emap[4])
        ctrl = make_layer_matched_random_control(emap, n_experts=n_e, seed=9)
        for li, eids in emap.items():
            self.assertEqual(len(ctrl[li]), len(eids))
            self.assertEqual(set(ctrl[li]) & set(eids), set())


if __name__ == "__main__":
    unittest.main()
