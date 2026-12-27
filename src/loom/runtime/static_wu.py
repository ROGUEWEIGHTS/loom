# Depends on: __future__, pathlib, time, typing, numpy (lazy mlx.core on live weight dequant).
# Provides: Reusable cross-tokenizer zero-data static W_U Reverse Plato's Key (`fit_static_wu_key_np`, `load_or_build_static_wu_key`) and cross-tokenizer incremental prefix diffing (`incremental_prefix_diff`).
"""Reusable zero-data static W_U Reverse Plato's Key & incremental cross-tokenizer alignment helpers."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np


def fit_static_wu_key_np(
    U_host: np.ndarray,
    U_donor: np.ndarray,
    *,
    lams: Sequence[float] = (0.005, 0.02, 0.1, 0.5),
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Zero-data static W_U Reverse Plato's Key: solve `U_host @ A ≈ U_donor` -> `M_wu = A.T` `(D_donor, D_host)`."""
    uh, ud = np.asarray(U_host, dtype=np.float64), np.asarray(U_donor, dtype=np.float64)
    n, d_h = uh.shape
    perm = np.random.default_rng(seed).permutation(n)
    ntr = max(1, int(0.9 * n))
    tr, va = perm[:ntr], perm[ntr:] if n > 1 else perm[:1]
    g_tr = uh[tr].T @ uh[tr]
    tr_s = float(np.trace(g_tr)) / max(d_h, 1)
    rhs_tr = uh[tr].T @ ud[tr]
    eye = np.eye(d_h, dtype=np.float64)

    best = {"r2": -1e9, "cos": 0.0, "lam": float(lams[0])}
    for lam in lams:
        a = np.linalg.solve(g_tr + (float(lam) * tr_s) * eye, rhs_tr)
        pred = uh[va] @ a
        denom = max(float(np.sum((ud[va] - ud[va].mean(0, keepdims=True)) ** 2)), 1e-30)
        r2 = 1.0 - float(np.sum((ud[va] - pred) ** 2)) / denom
        cos = float(np.mean(np.sum(pred * ud[va], axis=-1) / (np.linalg.norm(pred, axis=-1) * np.linalg.norm(ud[va], axis=-1) + 1e-30)))
        if r2 > best["r2"]:
            best = {"r2": round(r2, 4), "cos": round(cos, 4), "lam": float(lam)}

    g_all = uh.T @ uh
    tr_all = float(np.trace(g_all)) / max(d_h, 1)
    a_all = np.linalg.solve(g_all + (best["lam"] * tr_all) * eye, uh.T @ ud)
    return a_all.T.astype(np.float32), {"n_shared_tokens": int(n), **best}


def incremental_prefix_diff(prev_ids: Sequence[int], new_ids: Sequence[int]) -> tuple[str, int]:
    """Classify cross-tokenizer token update as `'append'` (O(1) step), `'same'`, or `'resync'` (BPE merge)."""
    n_prev, n_new = len(prev_ids), len(new_ids)
    if n_new == n_prev and list(new_ids) == list(prev_ids):
        return "same", n_prev
    if n_new > n_prev and list(new_ids[:n_prev]) == list(prev_ids):
        return "append", n_prev
    return "resync", 0


def _dequant_weight_np(mod: Any) -> np.ndarray:
    import mlx.core as mx

    if hasattr(mod, "scales"):
        w = mx.dequantize(mod.weight, mod.scales, getattr(mod, "biases", None), group_size=mod.group_size, bits=mod.bits)
    else:
        w = mod.weight
    w32 = w.astype(mx.float32)
    mx.eval(w32)
    return np.asarray(w32, dtype=np.float32)


def load_or_build_static_wu_key(
    host_m: Any,
    host_tok: Any,
    rt: Any,
    cache_path: Path | None,
    *,
    use_monoid_prefix: bool = False,
    prefix_weight: float = 0.25,
    prefix_decay: float = 1.5,
) -> tuple[Any, dict[str, Any]]:
    """Load cached FP16 `M_wu` or compute zero-data static W_U Reverse Plato's Key across shared + monoid prefix strings."""
    import mlx.core as mx
    from loom.runtime.monoid_wu import build_monoid_anchors, fit_monoid_static_wu_key_np, materialize_monoid_pairs

    if cache_path is not None and cache_path.is_file():
        z = np.load(cache_path, allow_pickle=False)
        m_wu = mx.array(z["M_wu"], dtype=mx.bfloat16)
        mx.eval(m_wu)
        meta = {"cached": True, "n_shared_tokens": int(z["n_shared_tokens"])}
        if "n_prefix_tokens" in z.files:
            meta["n_prefix_tokens"] = int(z["n_prefix_tokens"])
        return m_wu, meta

    t0 = time.perf_counter()
    anchors = build_monoid_anchors(
        host_tok,
        rt.tokenizer,
        host_vocab_size=int(host_m.args.vocab_size),
        donor_vocab_size=int(rt.model.args.vocab_size),
        include_prefix=bool(use_monoid_prefix),
    )
    h_head = host_m.model.embed_tokens if getattr(host_m.args, "tie_word_embeddings", False) else host_m.lm_head
    u_h_full = _dequant_weight_np(h_head)
    q_head = rt.model.embed_tokens if rt.lm.args.tie_word_embeddings else rt.lm.lm_head
    u_q_full = _dequant_weight_np(q_head)

    if use_monoid_prefix and anchors.n_prefix > 0:
        u_h, u_q, weights = materialize_monoid_pairs(
            u_h_full, u_q_full, anchors, prefix_weight=prefix_weight, prefix_decay=prefix_decay
        )
        m_np, stats = fit_monoid_static_wu_key_np(u_h, u_q, weights, n_exact=anchors.n_exact)
    else:
        u_h = u_h_full[anchors.exact_host_ids]
        u_q = u_q_full[anchors.exact_donor_ids]
        m_np, stats = fit_static_wu_key_np(u_h, u_q)
        stats["n_prefix_tokens"] = 0

    stats["elapsed_s"] = round(time.perf_counter() - t0, 1)
    if cache_path is not None:
        try:
            np.savez(
                cache_path,
                M_wu=m_np.astype(np.float16),
                n_shared_tokens=np.array(stats["n_shared_tokens"], dtype=np.int32),
                n_prefix_tokens=np.array(stats.get("n_prefix_tokens", 0), dtype=np.int32),
            )
        except OSError:
            pass
    m_wu = mx.array(m_np, dtype=mx.bfloat16)
    mx.eval(m_wu)
    print(
        f"[loom serve] Static W_U Reverse Key: {stats['n_shared_tokens']:,} exact + {stats.get('n_prefix_tokens', 0):,} monoid-prefix anchors in {stats['elapsed_s']}s (cos={stats['cos']})",
        flush=True,
    )
    return m_wu, stats
