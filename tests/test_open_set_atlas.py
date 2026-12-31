# Depends on: __future__, unittest, mlx.core, numpy, scry.open_set_router_math, loom.native.{open_set_router,open_set_stages,tucker_cartridge}.
# Provides: Unit tests certifying `loom.native` TuckerSwiGLUCartridgeMLX, SharedReadAtlasMLX, OpenSetAtlasRouterMLX, CompactKeyPrefilterMLX, and ThreeSpeciesTieredRouterMLX with zero external model paths.
"""Unit tests for loom.native compressed Tucker cartridges and Open-Set Arbitrary-M Router."""

from __future__ import annotations

import unittest

import numpy as np
try:
    import mlx.core as mx
    from loom.native.open_set_router import ExpertRouteRecord, OpenSetAtlasRouterMLX
    from loom.native.open_set_stages import CompactKeyPrefilterMLX, NoveltyGateConfig, ThreeSpeciesTieredRouterMLX
    from loom.native.tucker_cartridge import SharedReadAtlasMLX, TuckerSwiGLUCartridgeMLX
    from scry.open_set_router_math import (
        build_compact_pca_keys,
        build_covector_whitener,
        build_whitened_peeled_projector,
        fit_neutral_covariance,
        fit_neutral_pca_keyspace,
        peeled_whitened_basis,
    )
    HAS_MLX = True
except ImportError:
    HAS_MLX = False


@unittest.skipUnless(HAS_MLX, "mlx or scry not installed")
class TestOpenSetAtlasNative(unittest.TestCase):
    def test_tucker_and_atlas_forward_shapes(self) -> None:
        h = mx.random.normal((1, 6, 64))
        tuck = TuckerSwiGLUCartridgeMLX(64, 16, 16, 32)
        y0, y2 = tuck(h)
        mx.eval(y0, y2)
        self.assertEqual(y0.shape, (1, 6, 64))
        atlas = SharedReadAtlasMLX(64, 16, {"a": (8, 8, 32), "b": (8, 8, 32)})
        atlas.set_active_skills(["b"])
        ya, _ = atlas(h)
        mx.eval(ya)
        self.assertEqual(ya.shape, (1, 6, 64))

    def test_open_set_router_compact_keys_and_3species(self) -> None:
        rng = np.random.default_rng(2026)
        d, rb, r = 64, 8, 6
        neutral = rng.standard_normal((240, d)) * np.linspace(0.5, 2.5, d)[None, :]
        cov = fit_neutral_covariance(neutral, shrinkage=0.05)
        q_all, _ = np.linalg.qr(rng.standard_normal((d, d)))
        b_core = q_all[:, :rb]
        proj = build_whitened_peeled_projector(b_core, cov["cov"])
        ks = fit_neutral_pca_keyspace(cov["cov"], b_core, d_key=24)

        pref = CompactKeyPrefilterMLX(ks["query_proj"], cov["mean"], r_key=4)
        spec_rt = OpenSetAtlasRouterMLX(d, scoring_mode="covector_whitened_wh", threshold_mode="bonferroni", alpha=0.05)
        broad_rt = OpenSetAtlasRouterMLX(d, scoring_mode="covector_whitened_wh", threshold_mode="bonferroni", alpha=0.05)
        for i in range(4):
            u = q_all[:, rb + i * r : rb + (i + 1) * r]
            wh = build_covector_whitener(u, cov["mean"], cov["cov"])
            qp = peeled_whitened_basis(u, proj["sqrt_cov"], proj["q_b"])["q_peeled"]
            rec = ExpertRouteRecord(
                name=f"sp_{i}", species="specialist", read_basis_np=u,
                inv_chol_np=wh["inv_chol"], proj_mean_np=wh["proj_mean"], q_peeled_np=qp,
                prompt_null_mean=0.0, prompt_null_std=0.4,
            )
            spec_rt.mount_expert(rec, lambda hx, _q=None, _v=float(i + 1): mx.full(hx.shape, _v, dtype=hx.dtype))
            pref.add_expert(rec.name, build_compact_pca_keys(u, ks["u_pca"], ks["lam_pca"], r_key=4), 0.0, 0.4)

        u_br = q_all[:, rb + 4 * r : rb + 5 * r]
        wh_br = build_covector_whitener(u_br, cov["mean"], cov["cov"])
        broad_rt.mount_expert(
            ExpertRouteRecord(name="br_0", species="broad", read_basis_np=u_br, inv_chol_np=wh_br["inv_chol"], proj_mean_np=wh_br["proj_mean"], prompt_null_mean=0.0, prompt_null_std=0.4),
            lambda hx, _q=None: mx.full(hx.shape, 20.0, dtype=hx.dtype),
        )
        tiered = ThreeSpeciesTieredRouterMLX(
            spec_rt, broad_router=broad_rt, chat_executor=lambda h: mx.full(h.shape, 100.0, dtype=h.dtype),
            novelty_cfg=NoveltyGateConfig("s_excl_wh_c05", 0.5, proj["q_b"], proj["inv_sqrt_cov"], cov["mean"], proj["d_peel"]),
            broad_override_margin=2.5,
        )
        h_sp1 = mx.array(((rng.standard_normal((1, 10, r)) * 6.0) @ q_all[:, rb + r : rb + 2 * r].T).astype(np.float32))
        self.assertIn(1, pref.shortlist(h_sp1, k1=2)[0])
        tiered.reset_request()
        y_sp, _ = tiered(h_sp1)
        self.assertEqual(tiered.last_decision.species_verdict, "specialist")
        self.assertAlmostEqual(float(mx.mean(y_sp).item()), 2.0, places=2)
        tiered.reset_request(); tiered.set_chat_mode(True)
        y_ch, _ = tiered(h_sp1)
        self.assertEqual(tiered.last_decision.species_verdict, "chat")
        self.assertAlmostEqual(float(mx.mean(y_ch).item()), 100.0, places=2)
        # Hybrid chat_on_specialist=False lets routed specialist speak without chat overlay
        tiered.reset_request(); tiered.set_chat_mode(True, additive=True, chat_on_specialist=False)
        y_sp_only, _ = tiered(h_sp1)
        self.assertEqual(tiered.last_decision.species_verdict, "specialist")
        self.assertAlmostEqual(float(mx.mean(y_sp_only).item()), 2.0, places=2)
        # 1-token prompt with drop_first=True must abstain (zero post-BOS tokens!)
        h_1tok = h_sp1[:, :1, :]
        _, z_1 = spec_rt.score_states_stage1(h_1tok, drop_first=True)
        self.assertTrue(np.allclose(z_1, 0.0))


if __name__ == "__main__":
    unittest.main()
