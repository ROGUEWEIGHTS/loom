# Depends on: unittest, numpy, loom.runtime.monoid_wu.
# Provides: Pure-CPU unit tests verifying Free-Monoid Prefix-Homomorphism anchor extraction and improved recovery of unshared multi-subword foreign vocabulary subspaces without regressing exact tokens.
"""Unit tests for Free-Monoid Prefix-Homomorphism static W_U alignment."""

from __future__ import annotations

import unittest
import numpy as np

from loom.runtime.monoid_wu import (
    build_monoid_anchors,
    fit_monoid_static_wu_key_np,
    materialize_monoid_pairs,
)


class _ToyTok:
    def __init__(self, vocab: list[str]):
        self.vocab = list(vocab)
        self.s2i = {s: i for i, s in enumerate(vocab)}

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[int(i)] for i in ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        pos = 0
        while pos < len(text):
            matched = None
            for end in range(len(text), pos, -1):
                sub = text[pos:end]
                if sub in self.s2i:
                    matched = self.s2i[sub]
                    pos = end
                    break
            if matched is None:
                return []
            out.append(matched)
        return out


class TestMonoidStaticWU(unittest.TestCase):
    def test_monoid_prefix_recovers_orthogonal_foreign_subspace(self):
        rng = np.random.default_rng(20261226)
        # Host splits foreign words into 2 subwords; Donor has single whole-word tokens.
        shared = [f"en{i}" for i in range(40)]
        foreign_parts = [f"fi{i}" for i in range(30)] + [f"su{i}" for i in range(30)]
        foreign_words = [f"fi{i}su{i}" for i in range(30)]

        host_tok = _ToyTok(shared + foreign_parts)
        donor_tok = _ToyTok(shared + foreign_words)
        anchors = build_monoid_anchors(
            host_tok, donor_tok, host_vocab_size=len(host_tok.vocab), donor_vocab_size=len(donor_tok.vocab)
        )
        self.assertEqual(anchors.n_exact, 40)
        self.assertEqual(anchors.n_prefix, 30)

        # Plant two orthogonal semantic subspaces: English in dims 0..7, Foreign in dims 8..15.
        d = 16
        q_rot, _ = np.linalg.qr(rng.standard_normal((d, d)))
        u_host = np.zeros((len(host_tok.vocab), d), dtype=np.float32)
        u_donor = np.zeros((len(donor_tok.vocab), d), dtype=np.float32)

        # Exact English anchors live only in dims 0..7 (exact-only regression is blind to dims 8..15!).
        for i in range(40):
            v = np.zeros(d, dtype=np.float64)
            v[:8] = rng.standard_normal(8)
            u_host[i] = v
            u_donor[i] = v @ q_rot

        # Foreign subwords live in dims 8..15; donor whole word aligns to host prefix+suffix homomorphism.
        w_true = np.exp(-1.5 * np.arange(2))
        w_true /= w_true.sum()
        for j in range(30):
            v1 = np.zeros(d, dtype=np.float64)
            v2 = np.zeros(d, dtype=np.float64)
            v1[8:] = rng.standard_normal(8)
            v2[8:] = rng.standard_normal(8)
            u_host[40 + j] = v1
            u_host[70 + j] = v2
            u_donor[40 + j] = (w_true[0] * v1 + w_true[1] * v2) @ q_rot

        # Exact-only key cannot recover foreign subspace (cos ~ 0 on held-out foreign words).
        uh_e, ud_e, we = materialize_monoid_pairs(u_host, u_donor, anchors, prefix_weight=0.0)
        m_exact, st_e = fit_monoid_static_wu_key_np(uh_e, ud_e, we, n_exact=anchors.n_exact)

        # Monoid prefix-homomorphism key recovers BOTH English AND foreign subspaces!
        uh_m, ud_m, wm = materialize_monoid_pairs(u_host, u_donor, anchors, prefix_weight=0.5, prefix_decay=1.5)
        m_monoid, st_m = fit_monoid_static_wu_key_np(uh_m, ud_m, wm, n_exact=anchors.n_exact)

        self.assertGreater(st_m["cos"], 0.99)
        self.assertGreater(st_m["prefix_cos"], 0.99)

        # Compare foreign-subspace reverse reconstruction U_donor[foreign] @ M_wu vs true host prefix vector.
        uh_f = uh_m[40:]
        ud_f = ud_m[40:]
        pred_e = ud_f @ m_exact
        pred_m = ud_f @ m_monoid
        cos_e = float(np.mean(np.sum(pred_e * uh_f, axis=-1) / (np.linalg.norm(pred_e, axis=-1) * np.linalg.norm(uh_f, axis=-1) + 1e-12)))
        cos_m = float(np.mean(np.sum(pred_m * uh_f, axis=-1) / (np.linalg.norm(pred_m, axis=-1) * np.linalg.norm(uh_f, axis=-1) + 1e-12)))
        self.assertLess(abs(cos_e), 0.15)
        self.assertGreater(cos_m, 0.98)


if __name__ == "__main__":
    unittest.main()
