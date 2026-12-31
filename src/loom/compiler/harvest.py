# Depends on: __future__, time, typing, numpy, loom.compiler.ir (lazy mlx.core).
# Provides: Donor-agnostic complete-span Behavioral Knowledge IR harvester (`score_span_logprob_mlx`, `score_pair_view`, `harvest_behavioral_ir`) extracting portable tokenizer-free `(R_D, B_D)` scores from any donor pair `(D+, D-)`.
"""Donor-agnostic complete-span Behavioral Knowledge IR harvester (any tokenizer, any architecture)."""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from loom.compiler.ir import (
    IR_SCHEMA_VERSION,
    BindingPair,
    compute_2x2_binding,
    compute_intervention_effect,
    ir_sha256,
    verify_prefix_cut_stability,
)


def score_span_logprob_mlx(logits_1t: Any, ctx_len: int, cont_ids: Sequence[int]) -> float:
    """Exact teacher-forced sum of log P(cont_ids | ctx) from logits of shape `(1, T, V)` in MLX."""
    import mlx.core as mx

    n = len(cont_ids)
    pred = logits_1t[0, ctx_len - 1 : ctx_len - 1 + n, :].astype(mx.float32)
    lse = mx.logsumexp(pred, axis=-1)
    tgt = mx.array(list(cont_ids), dtype=mx.int32)
    chosen = mx.take_along_axis(pred, tgt[:, None], axis=-1).squeeze(-1)
    lp = mx.sum(chosen - lse)
    mx.eval(lp)
    return float(lp.item())


def score_span_logprob_np(logits_1t: np.ndarray, ctx_len: int, cont_ids: Sequence[int]) -> float:
    """Pure-CPU FP64 teacher-forced sum of log P(cont_ids | ctx) from logits of shape `(1, T, V)`."""
    n = len(cont_ids)
    pred = np.asarray(logits_1t[0, ctx_len - 1 : ctx_len - 1 + n, :], dtype=np.float64)
    m = np.max(pred, axis=-1, keepdims=True)
    lse = m.squeeze(-1) + np.log(np.sum(np.exp(pred - m), axis=-1))
    tgt = np.asarray(list(cont_ids), dtype=np.int64)
    chosen = pred[np.arange(n), tgt]
    return float(np.sum(chosen - lse))


def score_pair_view(
    encode_fn: Callable[[str], Sequence[int]],
    span_lp_fn: Callable[[list[int], int, list[int]], float],
    x1: str,
    x2: str,
    y1: str,
    y2: str,
    *,
    cache: dict[tuple[str, str], tuple[float, bool]] | None = None,
    allow_unstable_cut: bool = False,
) -> tuple[dict[str, float], int]:
    """Score the 4 cells `(x1/x2 x y1/y2)` with strict prefix-cut verification (fail-closed by default)."""
    cells = (("11", x1, y1), ("12", x1, y2), ("21", x2, y1), ("22", x2, y2))
    out: dict[str, float] = {}
    stable = 0
    for key, ctx, cont in cells:
        ck = (ctx, cont)
        if cache is not None and ck in cache:
            val, was_ok = cache[ck]
            if not was_ok and not allow_unstable_cut:
                raise ValueError(
                    f"Cached unstable tokenizer boundary for context={ctx!r}, continuation={cont!r}; "
                    "pass allow_unstable_cut=True only for explicitly documented fallback baselines"
                )
            out[key] = val
            if was_ok:
                stable += 1
            continue
        ok, ctx_ids, cont_ids = verify_prefix_cut_stability(encode_fn, ctx, cont)
        if ok:
            stable += 1
            full_ids = ctx_ids + cont_ids
            ctx_len = len(ctx_ids)
        else:
            if not allow_unstable_cut:
                raise ValueError(
                    f"Unstable tokenizer boundary for context={ctx!r}, continuation={cont!r}; "
                    "pass allow_unstable_cut=True only for explicitly documented fallback baselines"
                )
            full_ids = list(encode_fn(ctx + cont))
            c0 = list(encode_fn(ctx))
            k = 0
            while k < min(len(c0), len(full_ids)) and c0[k] == full_ids[k]:
                k += 1
            ctx_len = max(1, min(k, len(full_ids) - 1))
            cont_ids = full_ids[ctx_len:]
            if not cont_ids:
                raise ValueError(f"Tokenization of {ctx + cont!r} produced empty continuation span")
        val = round(float(span_lp_fn(full_ids, ctx_len, cont_ids)), 5)
        out[key] = val
        if cache is not None:
            cache[ck] = (val, ok)
    return out, stable


def harvest_behavioral_ir(
    suite: Mapping[str, Sequence[BindingPair]],
    encode_fn: Callable[[str], Sequence[int]],
    span_lp_minus_fn: Callable[[list[int], int, list[int]], float],
    span_lp_plus_by_domain: Mapping[str, Callable[[list[int], int, list[int]], float]],
    *,
    donor_name: str,
    mechanism: str = "complete_span_intervention",
) -> dict[str, Any]:
    """Harvest portable Behavioral Knowledge IR `(R_D, B_D)` sequentially across domains with cached `D-`."""
    t0 = time.perf_counter()
    minus_cache: dict[tuple[str, str], tuple[float, bool]] = {}
    domains_out: dict[str, list[dict[str, Any]]] = {}
    stable_cuts, total_cuts = 0, 0

    for dname, pairs in suite.items():
        if dname not in span_lp_plus_by_domain:
            raise KeyError(f"Missing D+ scorer for domain {dname!r}")
        plus_fn = span_lp_plus_by_domain[dname]
        rows: list[dict[str, Any]] = []
        for pair in pairs:
            views: dict[str, Any] = {}
            n_tr = min(len(pair.train_x1), len(pair.train_x2))
            view_specs = [(f"train_{i}", pair.train_x1[i], pair.train_x2[i]) for i in range(n_tr)]
            view_specs.append(("eval", pair.eval_x1, pair.eval_x2))
            for vname, x1, x2 in view_specs:
                lp_m, st_m = score_pair_view(encode_fn, span_lp_minus_fn, x1, x2, pair.y1, pair.y2, cache=minus_cache)
                lp_p, st_p = score_pair_view(encode_fn, plus_fn, x1, x2, pair.y1, pair.y2)
                stable_cuts += st_m + st_p
                total_cuts += 8
                r_d = {k: round(compute_intervention_effect(lp_p[k], lp_m[k]), 5) for k in ("11", "12", "21", "22")}
                b_d = round(compute_2x2_binding(r_d["11"], r_d["12"], r_d["21"], r_d["22"]), 5)
                b_plus = round(compute_2x2_binding(lp_p["11"], lp_p["12"], lp_p["21"], lp_p["22"]), 5)
                views[vname] = {
                    "x1": x1, "x2": x2, "lp_minus": lp_m, "lp_plus": lp_p,
                    "r_d": r_d, "b_d": b_d, "b_plus": b_plus,
                }
            rows.append({"pair_id": pair.pair_id, "domain": pair.domain, "y1": pair.y1, "y2": pair.y2, "views": views})
        domains_out[dname] = rows

    doc: dict[str, Any] = {
        "schema_version": IR_SCHEMA_VERSION,
        "donor": str(donor_name),
        "mechanism": str(mechanism),
        "stable_cuts": stable_cuts,
        "total_cuts": total_cuts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "domains": domains_out,
    }
    doc["ir_sha256"] = ir_sha256(doc)
    return doc
