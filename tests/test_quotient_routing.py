# Depends on: unittest, numpy, loom.runtime.{pager_index,quotient_routing}.
# Provides: Pure-CPU unit tests proving Quotient-Space biorthogonal dual routing eliminates sibling loanword collisions (df=2 overlap) and Aitchison quotient gating suppresses neutral-prose drift while keeping strong specialist surges.
"""Unit tests for Quotient-Space routing and Aitchison Contrastive Logit-Delta gating."""

from __future__ import annotations

import unittest
import numpy as np

from loom.runtime.pager import CartridgePager
from loom.runtime.pager_index import CartridgeEntry, CartridgeLibraryIndex
from loom.runtime.quotient_routing import (
    aitchison_center_np,
    build_quotient_dual_matrix,
    quotient_gate_logit_delta_np,
    subtract_neutral_coset,
)


class TestQuotientRouting(unittest.TestCase):
    def test_biorthogonal_dual_cancels_sibling_df2_overlap(self):
        # Construct 4 cartridges across 1 layer of 100 experts:
        # - base_glue: 0..9
        # - swahili: 10..29 (10..19 unique, 20..29 shared with arabic!)
        # - arabic:  20..34 (20..29 shared with swahili, 30..34 unique — SMALLER unique set!)
        # - finnish: 40..54 (disjoint)
        # - python:  60..79 (disjoint)
        entries = [
            CartridgeEntry("swahili_vocab", None, {0: tuple(range(10, 30))}),
            CartridgeEntry("arabic_vocab", None, {0: tuple(range(20, 35))}),
            CartridgeEntry("finnish_vocab", None, {0: tuple(range(40, 55))}),
            CartridgeEntry("python_code", None, {0: tuple(range(60, 80))}),
        ]
        bg = CartridgeEntry("base_glue", None, {0: tuple(range(0, 10))}, is_base_glue=True)
        idx = CartridgeLibraryIndex(entries, layer_start=0, num_layers=1, num_experts=100, base_glue=bg)

        # Verify approximate biorthogonality D @ S_hat^T ~ I on true incidence matrix spec_mat
        norms = np.linalg.norm(idx.spec_mat, axis=1, keepdims=True)
        s_hat = idx.spec_mat / np.maximum(norms, 1e-12)
        prod = idx.quotient_dual_mat @ s_hat.T
        np.testing.assert_allclose(np.diag(prod), np.ones(4), atol=1e-5)
        # Off-diagonal (swahili vs arabic) suppressed cleanly near 0 despite heavy shared overlap!
        self.assertLess(abs(float(prod[0, 1])), 0.05)
        self.assertLess(abs(float(prod[1, 0])), 0.05)

        # Simulate a Swahili prompt activating its shared Arabic-loanword experts (20..29) +
        # Swahili-unique experts (10..19), ZERO Arabic-unique experts (30..34).
        mass = np.zeros(100, dtype=np.float32)
        mass[20:30] = 0.05  # shared loanword experts (df=2!)
        mass[10:20] = 0.04  # true Swahili-unique signal

        cands_idf = idx.score_router_mass(mass, idf_alpha=0.90, quotient_beta=0.0)
        cands_quot = idx.score_router_mass(mass, idf_alpha=0.90, quotient_beta=1.0)

        # Under pure IDF, arabic rides high on shared loanwords; quotient dual cancels it almost to 0!
        idf_map = {c.domain_id: c.combined_score for c in cands_idf}
        q_map = {c.domain_id: c.combined_score for c in cands_quot}
        idf_ratio = idf_map["swahili_vocab"] / max(idf_map["arabic_vocab"], 1e-9)
        q_ratio = q_map["swahili_vocab"] / max(q_map["arabic_vocab"], 1e-9)
        self.assertEqual(cands_quot[0].domain_id, "swahili_vocab")
        self.assertGreater(q_ratio, 3.0 * idf_ratio)

    def test_aitchison_quotient_gate_preserves_specialist_and_silences_neutral_prose(self):
        v = 100
        # Case 1: Neutral English prose — host is 96% confident on token 0; cartridge agrees on top token
        # and only has rare-tail noise (+5.0 nats on a low-prob tail token -> KL ~ 0.02!).
        lp_host = np.full(v, -9.0)
        lp_host[0] = -0.04
        lp_base = np.full(v, -9.0)
        lp_base[0] = -0.05
        lp_cart_noise = lp_base.copy()
        lp_cart_noise[7] = -4.0  # +5 nats tail noise, but prob ~ 0.018 => tiny KL!

        comb_n, info_n = quotient_gate_logit_delta_np(lp_host, lp_cart_noise, lp_base, alpha_max=0.70)
        self.assertEqual(int(np.argmax(comb_n)), 0)
        self.assertLess(info_n["alpha_eff"], 0.12)  # strongly damped despite +5 nat tail noise!

        # Case 2: Specialist token surge — host is uncertain (p_max ~ 0.35), cartridge surges +8 nats on token 42.
        lp_host_unc = np.full(v, -6.0)
        lp_host_unc[0] = -1.05
        lp_host_unc[1] = -1.20
        lp_host_unc[42] = -3.00
        lp_cart_spec = lp_base.copy()
        lp_cart_spec[42] += 8.0

        comb_s, info_s = quotient_gate_logit_delta_np(lp_host_unc, lp_cart_spec, lp_base, alpha_max=0.70)
        self.assertEqual(int(np.argmax(comb_s)), 42)
        self.assertGreater(info_s["alpha_eff"], 0.65)  # opens to near-full alpha_max!

        # Aitchison centering is invariant to constant logit shifts (quotient R^V / R*1).
        c1 = aitchison_center_np(lp_host)
        c2 = aitchison_center_np(lp_host + 123.456)
        np.testing.assert_allclose(c1, c2, atol=1e-12)

    def test_neutral_coset_subtraction_in_pager_recovers_domain_under_english_bias(self):
        # Cartridge A (arabic) has heavy overlap with neutral-English router background (slots 0..9);
        # Cartridge B (swahili) has clean unique slots (10..14) and zero neutral background.
        entries = [
            CartridgeEntry("arabic_vocab", None, {0: tuple(range(0, 10)) + tuple(range(20, 25))}),
            CartridgeEntry("swahili_vocab", None, {0: tuple(range(10, 15))}),
        ]
        idx = CartridgeLibraryIndex(entries, layer_start=0, num_layers=1, num_experts=40)
        m_neutral = np.zeros(40, dtype=np.float32)
        m_neutral[0:10] = 0.08  # heavy neutral-English background firing on arabic slots
        m_query = m_neutral.copy()
        m_query[10:15] = 0.05   # true Swahili signal

        # Without coset subtraction, arabic wins due to neutral English background!
        p_raw = CartridgePager(idx, max_active=1, idf_alpha=0.90, mount_threshold=0.01)
        d_raw = p_raw.observe(m_query, is_prefill=True)
        self.assertEqual(d_raw.active_domains, ("arabic_vocab",))

        # With neutral coset subtraction, neutral background cancels identically and swahili wins!
        p_coset = CartridgePager(idx, max_active=1, idf_alpha=0.90, mount_threshold=0.01)
        p_coset.set_neutral_baseline(m_neutral, strength=1.0)
        d_coset = p_coset.observe(m_query, is_prefill=True)
        self.assertEqual(d_coset.active_domains, ("swahili_vocab",))
        self.assertEqual(float(np.sum(subtract_neutral_coset(m_neutral, m_neutral))), 0.0)


if __name__ == "__main__":
    unittest.main()
