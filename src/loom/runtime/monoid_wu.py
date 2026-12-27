# Depends on: __future__, dataclasses, math, typing, numpy.
# Provides: Pure-CPU Free-Monoid Prefix-Homomorphism anchor builder (`MonoidAnchorSet`, `build_monoid_anchors`) and weighted ridge/Procrustes static W_U Reverse Plato's Key solver (`fit_monoid_static_wu_key_np`) extending cross-tokenizer write-back beyond exact shared strings.
"""Free-Monoid Prefix-Homomorphism static W_U alignment for cross-tokenizer write-back."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class MonoidAnchorSet:
    """Exact-string + Free-Monoid prefix-homomorphism anchor pairs between two tokenizers."""

    exact_host_ids: np.ndarray  # (N_exact,)
    exact_donor_ids: np.ndarray  # (N_exact,)
    prefix_host_seqs: tuple[tuple[int, ...], ...]  # len N_prefix, each len >= 2
    prefix_donor_ids: np.ndarray  # (N_prefix,)

    @property
    def n_exact(self) -> int:
        return int(self.exact_host_ids.size)

    @property
    def n_prefix(self) -> int:
        return int(self.prefix_donor_ids.size)


def build_monoid_anchors(
    host_tok: Any,
    donor_tok: Any,
    *,
    host_vocab_size: int,
    donor_vocab_size: int,
    max_subwords: int = 4,
    include_prefix: bool = True,
) -> MonoidAnchorSet:
    """Build exact-match + Free-Monoid prefix-homomorphism anchors (`phi_host(s) = (h_1..h_m)`).

    For every donor token string `s` not in host vocab, encodes `s` with `host_tok` (no special
    tokens) and retains clean round-trip multi-subword factorizations `2 <= len(h_seq) <= max_subwords`.
    """
    h_str_to_id: dict[str, int] = {}
    for tid in range(int(host_vocab_size)):
        try:
            s = host_tok.decode([tid])
        except Exception:
            continue
        if s and "\ufffd" not in s and s not in h_str_to_id:
            h_str_to_id[s] = tid

    exact_h: list[int] = []
    exact_d: list[int] = []
    pref_seqs: list[tuple[int, ...]] = []
    pref_d: list[int] = []

    for qid in range(int(donor_vocab_size)):
        try:
            s = donor_tok.decode([qid])
        except Exception:
            continue
        if not s or "\ufffd" in s:
            continue
        hid = h_str_to_id.get(s)
        if hid is not None:
            exact_h.append(hid)
            exact_d.append(qid)
            continue
        if not include_prefix or len(s) < 2:
            continue
        try:
            h_seq = [int(t) for t in host_tok.encode(s, add_special_tokens=False)]
        except Exception:
            continue
        if not (2 <= len(h_seq) <= int(max_subwords)):
            continue
        if any(t < 0 or t >= int(host_vocab_size) for t in h_seq):
            continue
        try:
            rt_s = host_tok.decode(h_seq)
        except Exception:
            continue
        if rt_s == s:
            pref_seqs.append(tuple(h_seq))
            pref_d.append(qid)

    return MonoidAnchorSet(
        exact_host_ids=np.asarray(exact_h, dtype=np.int32),
        exact_donor_ids=np.asarray(exact_d, dtype=np.int32),
        prefix_host_seqs=tuple(pref_seqs),
        prefix_donor_ids=np.asarray(pref_d, dtype=np.int32),
    )


def materialize_monoid_pairs(
    U_host_full: np.ndarray,
    U_donor_full: np.ndarray,
    anchors: MonoidAnchorSet,
    *,
    prefix_weight: float = 0.25,
    prefix_decay: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build weighted `(U_h_pairs, U_d_pairs, sample_weights)` combining exact + prefix anchors.

    For a multi-subword host sequence `(h_1, ..., h_m)`, forms the exponentially prefix-weighted
    homomorphism image `sum_j w_j U_host[h_j]` (`prefix_decay -> inf` approaches pure first-subword
    `U_host[h_1]`; `prefix_decay = 0.0` is the abelianized bag-of-subwords mean).
    """
    uh_all = np.asarray(U_host_full, dtype=np.float32)
    ud_all = np.asarray(U_donor_full, dtype=np.float32)
    d_h = uh_all.shape[1]

    uh_exact = uh_all[anchors.exact_host_ids]
    ud_exact = ud_all[anchors.exact_donor_ids]
    w_exact = np.ones(anchors.n_exact, dtype=np.float64)

    if anchors.n_prefix == 0 or prefix_weight <= 0.0:
        return uh_exact, ud_exact, w_exact

    n_p = anchors.n_prefix
    uh_pref = np.empty((n_p, d_h), dtype=np.float32)
    w_pref = np.empty(n_p, dtype=np.float64)
    decay = float(prefix_decay)
    base_pw = float(prefix_weight)

    # Precompute small normalized exponential weight vectors by split length m.
    decay_lut: dict[int, np.ndarray] = {}
    for i, seq in enumerate(anchors.prefix_host_seqs):
        m = len(seq)
        wt = decay_lut.get(m)
        if wt is None:
            raw = np.exp(-decay * np.arange(m, dtype=np.float64)) if decay < 50.0 else np.eye(1, m, dtype=np.float64)[0]
            wt = (raw / np.sum(raw)).astype(np.float32)
            decay_lut[m] = wt
        uh_pref[i] = wt @ uh_all[list(seq)]
        # Shorter splits (m=2) carry sharper correspondence than long splits (m=4)
        w_pref[i] = base_pw * (2.0 / float(m))

    ud_pref = ud_all[anchors.prefix_donor_ids]
    return (
        np.concatenate([uh_exact, uh_pref], axis=0),
        np.concatenate([ud_exact, ud_pref], axis=0),
        np.concatenate([w_exact, w_pref], axis=0),
    )


def fit_monoid_static_wu_key_np(
    U_host_pairs: np.ndarray,
    U_donor_pairs: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    n_exact: int | None = None,
    lams: Sequence[float] = (0.005, 0.02, 0.1, 0.5),
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Weighted ridge solver for `U_host @ A ≈ U_donor` -> `M_wu = A.T` with held-out exact & prefix eval."""
    uh = np.asarray(U_host_pairs, dtype=np.float64)
    ud = np.asarray(U_donor_pairs, dtype=np.float64)
    n, d_h = uh.shape
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).reshape(n)
    ne = n if n_exact is None else min(int(n_exact), n)

    rng = np.random.default_rng(seed)
    perm_e = rng.permutation(ne)
    ntr_e = max(1, int(0.9 * ne))
    tr_idx = [perm_e[:ntr_e]]
    va_exact = perm_e[ntr_e:] if ne > 1 else perm_e[:1]

    va_prefix = np.empty(0, dtype=np.int64)
    if n > ne:
        perm_p = ne + rng.permutation(n - ne)
        ntr_p = max(1, int(0.9 * (n - ne)))
        tr_idx.append(perm_p[:ntr_p])
        va_prefix = perm_p[ntr_p:] if (n - ne) > 1 else perm_p[:1]
    tr = np.concatenate(tr_idx)

    uh_tr_w = uh[tr] * w[tr, None]
    g_tr = uh_tr_w.T @ uh[tr]
    tr_s = float(np.trace(g_tr)) / max(d_h, 1)
    rhs_tr = uh_tr_w.T @ ud[tr]
    eye = np.eye(d_h, dtype=np.float64)

    def _eval_split(idx: np.ndarray, a_mat: np.ndarray) -> tuple[float, float]:
        if idx.size == 0:
            return 0.0, 0.0
        pred = uh[idx] @ a_mat
        tgt = ud[idx]
        denom = max(float(np.sum((tgt - tgt.mean(0, keepdims=True)) ** 2)), 1e-30)
        r2 = 1.0 - float(np.sum((tgt - pred) ** 2)) / denom
        cos = float(np.mean(np.sum(pred * tgt, axis=-1) / (np.linalg.norm(pred, axis=-1) * np.linalg.norm(tgt, axis=-1) + 1e-30)))
        return r2, cos

    best = {"r2": -1e9, "cos": 0.0, "prefix_r2": 0.0, "prefix_cos": 0.0, "lam": float(lams[0])}
    for lam in lams:
        a = np.linalg.solve(g_tr + (float(lam) * tr_s) * eye, rhs_tr)
        r2_e, cos_e = _eval_split(va_exact, a)
        r2_p, cos_p = _eval_split(va_prefix, a)
        # Select lambda on exact-validation R^2 (tie-broken by prefix cosine) so exact fidelity never regresses.
        if r2_e > best["r2"] + 1e-6 or (abs(r2_e - best["r2"]) <= 1e-6 and cos_p > best["prefix_cos"]):
            best = {
                "r2": round(r2_e, 4),
                "cos": round(cos_e, 4),
                "prefix_r2": round(r2_p, 4),
                "prefix_cos": round(cos_p, 4),
                "lam": float(lam),
            }

    uh_all_w = uh * w[:, None]
    g_all = uh_all_w.T @ uh
    tr_all = float(np.trace(g_all)) / max(d_h, 1)
    a_all = np.linalg.solve(g_all + (best["lam"] * tr_all) * eye, uh_all_w.T @ ud)
    return a_all.T.astype(np.float32), {
        "n_shared_tokens": int(ne),
        "n_prefix_tokens": int(n - ne),
        "n_total_anchors": int(n),
        **best,
    }
