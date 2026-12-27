# Depends on: unittest, numpy, loom.pack.key_groupoid.
# Provides: Pure-CPU unit tests for Plato's Key Groupoid (O(r) Procrustes exact free reverse key, O(H+D) universal hub composition, polar distortion audit, and zero-data cocycle consistency).
"""Unit tests for the Plato's Key Groupoid (Procrustes keys, universal hub, and cocycle audit)."""

from __future__ import annotations

import unittest
import numpy as np

from loom.pack.key_groupoid import (
    align_to_canonical_hub,
    audit_cocycle_consistency,
    compose_groupoid_keys,
    fit_procrustes_key,
    polar_factor_key,
)


def _haar_orth(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))[None, :]


class TestKeyGroupoid(unittest.TestCase):
    def test_procrustes_key_exact_forward_and_free_reverse(self):
        rng = np.random.default_rng(20261226)
        n, d_s, d_t, r_true = 256, 48, 64, 16
        z = rng.standard_normal((n, r_true))
        b_s = _haar_orth(d_s, rng)[:, :r_true]
        b_t = _haar_orth(d_t, rng)[:, :r_true]
        x_src = z @ b_s.T
        y_dst = 2.5 * (z @ _haar_orth(r_true, rng) @ b_t.T)

        key, metrics = fit_procrustes_key(x_src, y_dst, rank=r_true)
        self.assertLess(metrics["orthogonality_err"], 1e-13)
        self.assertGreater(metrics["forward"]["mean_cos"], 0.99999)
        self.assertGreater(metrics["free_reverse"]["mean_cos"], 0.99999)
        self.assertAlmostEqual(key.scale, 2.5, places=6)

        # Free reverse via Q^T reconstructs x_src to machine precision!
        np.testing.assert_allclose(key.project_reverse(y_dst), x_src, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(key.inverse().project_forward(y_dst), x_src, rtol=1e-10, atol=1e-10)

    def test_universal_hub_composition_and_cocycle_consistency(self):
        rng = np.random.default_rng(20261227)
        n, r_true = 300, 12
        z = rng.standard_normal((n, r_true))
        models = {}
        for name, dim, scale in (("host_a", 32, 1.0), ("host_b", 40, 1.8), ("donor_c", 48, 0.7)):
            b = _haar_orth(dim, rng)[:, :r_true]
            rot = _haar_orth(r_true, rng)
            models[name] = scale * (z @ rot @ b.T)

        hub_keys, _hub, info = align_to_canonical_hub(models, rank=r_true, n_iters=6)
        for name in models:
            self.assertGreater(info["hub_cos"][name], 0.99999)

        # Compose A->B, B->C, C->A purely through the O(M) hub keys!
        k_ab = compose_groupoid_keys(hub_keys["host_a"], hub_keys["host_b"].inverse())
        k_bc = compose_groupoid_keys(hub_keys["host_b"], hub_keys["donor_c"].inverse())
        k_ca = compose_groupoid_keys(hub_keys["donor_c"], hub_keys["host_a"].inverse())

        np.testing.assert_allclose(k_ab.project_forward(models["host_a"]), models["host_b"], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(k_bc.project_forward(models["host_b"]), models["donor_c"], rtol=1e-9, atol=1e-9)

        # Cocycle audit A -> B -> C -> A must equal I_r!
        audit = audit_cocycle_consistency(k_ab, k_bc, k_ca)
        self.assertTrue(audit["consistent"])
        self.assertLess(audit["cocycle_frob_err"], 1e-5)
        self.assertAlmostEqual(audit["cocycle_mean_cos"], 1.0, places=5)
        self.assertAlmostEqual(audit["scale_loop_product"], 1.0, places=5)

        # Negative control: perturbing one key breaks cocycle consistency cleanly.
        k_ca_bad, _ = fit_procrustes_key(
            models["donor_c"], rng.standard_normal(models["host_a"].shape), rank=r_true
        )
        bad_audit = audit_cocycle_consistency(k_ab, k_bc, k_ca_bad)
        self.assertFalse(bad_audit["consistent"])
        self.assertGreater(bad_audit["cocycle_frob_err"], 0.5)

    def test_polar_factor_key_audits_conditioning_and_restores_orthogonality(self):
        rng = np.random.default_rng(20261228)
        u = _haar_orth(32, rng)[:, :16]
        v = _haar_orth(48, rng)[:, :16]
        svs = np.geomspace(10.0, 0.05, 16)  # condition number 200
        w_ill = u @ np.diag(svs) @ v.T

        pk, stats = polar_factor_key(w_ill, rank=16)
        self.assertAlmostEqual(stats["rank_condition_number"], 200.0, places=2)
        self.assertAlmostEqual(stats["energy_retained"], 1.0, places=5)
        # Polar projection has exact unit singular values (condition number == 1.0)
        svs_polar = np.linalg.svd(pk.forward_matrix, compute_uv=False)[:16]
        self.assertAlmostEqual(float(svs_polar[0] / svs_polar[-1]), 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
