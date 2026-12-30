# Depends on: __future__, itertools, math, typing, numpy.
# Provides: Pure-CPU FP64 Harder-Narasimhan subspace redundancy maximizer chains (`subspace_redundancy_degree`, `compute_hn_maximizer_chain`) discovering collective multi-cartridge redundancies beyond pairwise overlap, plus explicit Boolean-cube Cayley expander mask generators (`cayley_expander_generators`).
"""Pure-CPU FP64 Harder-Narasimhan cartridge redundancy filtrations and Boolean Cayley expanders."""

from __future__ import annotations

from itertools import combinations, product
import math
from typing import Any, Sequence

import numpy as np


def _orthonormal_col_basis(mat: np.ndarray, *, sv_tol: float = 1e-2, max_rank: int | None = None) -> np.ndarray:
    """Return thin orthonormal column basis of `mat` (d, k) keeping singular values > sv_tol * s_max."""
    a = np.asarray(mat, dtype=np.float64)
    if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError("Each basis matrix must be finite 2D")
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    if s.size == 0 or float(s[0]) <= 1e-30:
        return np.zeros((a.shape[0], 0), dtype=np.float64)
    keep = int(np.sum(s > float(sv_tol) * float(s[0])))
    if max_rank is not None:
        keep = min(keep, int(max_rank))
    return u[:, :keep]


def _joint_dim(col_bases: Sequence[np.ndarray], *, sv_tol: float = 1e-2, mode: str = "rank") -> float:
    non_empty = [b for b in col_bases if b.shape[1] > 0]
    if not non_empty:
        return 0.0
    cat = np.concatenate(non_empty, axis=1)
    # Gram eigenvalues of orthonormal blocks are in [0, len(non_empty)] and fast when sum_r <= d.
    if cat.shape[1] <= cat.shape[0]:
        gram = cat.T @ cat
        eigs = np.maximum(np.linalg.eigvalsh(0.5 * (gram + gram.T)), 0.0)
        s = np.sqrt(eigs)
    else:
        s = np.linalg.svd(cat, compute_uv=False)
    if s.size == 0 or float(np.max(s)) <= 1e-30:
        return 0.0
    if mode == "rank":
        return float(np.sum(s > float(sv_tol)))
    if mode == "nuclear":
        # Continuous submodular-like proxy: sum of clipped singular values min(s, 1).
        return float(np.sum(np.minimum(s, 1.0)))
    if mode == "erank":
        s2 = s * s
        p = s2 / max(float(np.sum(s2)), 1e-30)
        p = p[p > 1e-30]
        return float(math.exp(-float(np.sum(p * np.log(p)))))
    raise ValueError(f"Unknown mode {mode!r}; expected rank, nuclear, or erank")


def subspace_redundancy_degree(
    col_bases: Sequence[np.ndarray],
    subset: Sequence[int],
    *,
    sv_tol: float = 1e-2,
    mode: str = "rank",
) -> float:
    """Compute redundancy degree d(S) = sum_{i in S} dim(U_i) - dim(sum_{i in S} U_i)."""
    if len(subset) <= 1:
        return 0.0
    chosen = [col_bases[i] for i in subset]
    indiv = sum(_joint_dim([b], sv_tol=sv_tol, mode=mode) for b in chosen)
    joint = _joint_dim(chosen, sv_tol=sv_tol, mode=mode)
    return max(0.0, indiv - joint)


def compute_hn_maximizer_chain(
    matrices: Sequence[np.ndarray],
    names: Sequence[str] | None = None,
    *,
    sv_tol: float = 1e-2,
    mode: str = "rank",
    max_rank: int | None = None,
) -> dict[str, Any]:
    """Compute exact Harder-Narasimhan upper envelope of d(S) - lambda*|S| across all 2^m subsets.

    Returns critical slopes lambda_1 > ... > lambda_q > 0, the maximizer chain S_1 <= ... <= S_q,
    whether exact supermodular nesting holds under numerical truncation, and collective-only
    redundancy (subsets where d(S) exceeds the sum of pairwise redundancies).
    """
    m = len(matrices)
    if m < 2 or m > 12:
        raise ValueError(f"Expected 2 <= n_cartridges <= 12 for exact 2^m envelope, got {m}")
    labels = list(names) if names is not None else [f"cart_{i}" for i in range(m)]
    if len(labels) != m:
        raise ValueError("names length mismatch")

    bases = [_orthonormal_col_basis(mat, sv_tol=sv_tol, max_rank=max_rank) for mat in matrices]
    indiv_dims = [int(b.shape[1]) for b in bases]

    # Evaluate d(S) on every subset of size >= 2.
    deg_by_mask: dict[int, float] = {0: 0.0}
    for i in range(m):
        deg_by_mask[1 << i] = 0.0
    for r in range(2, m + 1):
        for comb in combinations(range(m), r):
            mask = sum(1 << i for i in comb)
            deg_by_mask[mask] = subspace_redundancy_degree(bases, comb, sv_tol=sv_tol, mode=mode)

    # Check supermodularity across all disjoint/overlapping pairs (small m <= 10 check).
    supermod_violations = 0
    if m <= 8:
        masks = list(deg_by_mask.keys())
        for a in masks:
            for b in masks:
                if a < b and (a | b) != a and (a | b) != b:
                    if deg_by_mask[a | b] + deg_by_mask[a & b] + 1e-6 < deg_by_mask[a] + deg_by_mask[b]:
                        supermod_violations += 1

    # Compute exact upper envelope of linear functions f_S(lam) = d(S) - |S|*lam for lam >= 0.
    # For each cardinality r in 0..m, only the subset with maximum d(S) can sit on the upper envelope.
    best_by_size: dict[int, tuple[int, float]] = {}
    for mask, deg in deg_by_mask.items():
        sz = mask.bit_count()
        if sz not in best_by_size or deg > best_by_size[sz][1] + 1e-12:
            best_by_size[sz] = (mask, deg)

    # Walk upper convex hull from largest slope (starting at r=0) to smallest slope (lam=0).
    hull: list[tuple[int, int, float]] = [(0, 0, 0.0)]  # (size, mask, degree)
    cur_sz, cur_mask, cur_deg = 0, 0, 0.0
    breakpoints: list[dict[str, Any]] = []
    while True:
        best_slope = -1.0
        nxt: tuple[int, int, float] | None = None
        for sz in range(cur_sz + 1, m + 1):
            mk, dg = best_by_size[sz]
            slope = (dg - cur_deg) / float(sz - cur_sz)
            if slope > best_slope + 1e-12 or (abs(slope - best_slope) <= 1e-12 and nxt is not None and sz > nxt[0]):
                best_slope = slope
                nxt = (sz, mk, dg)
        if nxt is None or best_slope <= 1e-12:
            break
        cur_sz, cur_mask, cur_deg = nxt
        hull.append(nxt)
        subset_names = [labels[i] for i in range(m) if (cur_mask >> i) & 1]
        breakpoints.append({
            "critical_lambda": round(best_slope, 6),
            "size": cur_sz,
            "degree": round(cur_deg, 6),
            "subset": subset_names,
            "mask": cur_mask,
        })

    # Verify strict nesting S_1 <= S_2 <= ... <= S_q along the chain.
    nesting_holds = all(
        (breakpoints[i]["mask"] & breakpoints[i + 1]["mask"]) == breakpoints[i]["mask"]
        for i in range(len(breakpoints) - 1)
    )

    # Compare pairwise overlaps vs collective (3+-way) redundancy.
    pair_deg: dict[tuple[int, int], float] = {}
    for i, j in combinations(range(m), 2):
        pair_deg[(i, j)] = deg_by_mask[(1 << i) | (1 << j)]
    collective_excess: list[dict[str, Any]] = []
    for r in range(3, m + 1):
        for comb in combinations(range(m), r):
            mask = sum(1 << i for i in comb)
            d_s = deg_by_mask[mask]
            sum_pairs = sum(pair_deg[(a, b)] for a, b in combinations(comb, 2))
            if d_s > sum_pairs + 1e-6:
                collective_excess.append({
                    "subset": [labels[i] for i in comb],
                    "degree": round(d_s, 6),
                    "sum_pairwise_degree": round(sum_pairs, 6),
                    "collective_only_excess": round(d_s - sum_pairs, 6),
                })
    collective_excess.sort(key=lambda x: -x["collective_only_excess"])

    return {
        "n_cartridges": m,
        "mode": mode,
        "sv_tol": sv_tol,
        "indiv_dims": {labels[i]: indiv_dims[i] for i in range(m)},
        "max_full_stack_degree": round(deg_by_mask[(1 << m) - 1], 6),
        "pairwise_degrees": {f"{labels[i]}__{labels[j]}": round(v, 6) for (i, j), v in pair_deg.items()},
        "hn_chain": [{k: v for k, v in bp.items() if k != "mask"} for bp in breakpoints],
        "nesting_holds": nesting_holds,
        "supermodularity_violations": supermod_violations,
        "collective_only_subsets": collective_excess[:8],
    }


def cayley_expander_generators(grid_side: int) -> dict[str, Any]:
    """Build explicit a x a binary outer-product Cayley expander masks on F_2^(a^2) with lambda_max = 0.5."""
    a = int(grid_side)
    if a < 1 or a > 5:
        raise ValueError(f"Expected 1 <= grid_side <= 5, got {a}")
    m = a * a
    masks: list[int] = []
    for u in product((0, 1), repeat=a):
        for v in product((0, 1), repeat=a):
            bits = 0
            for i in range(a):
                for j in range(a):
                    if u[i] & v[j]:
                        bits |= 1 << (i * a + j)
            masks.append(bits)
    out: dict[str, Any] = {
        "grid_side": a,
        "n_bits": m,
        "n_generators_with_mult": len(masks),
        "n_unique_masks": len(set(masks)),
        "masks": masks,
    }
    if m <= 12:
        # Exact nonconstant Walsh character eigenvalue max via popcount parity.
        n_states = 1 << m
        max_eig = 0.0
        for chi in range(1, n_states):
            acc = sum(-1 if ((chi & g).bit_count() & 1) else 1 for g in masks)
            max_eig = max(max_eig, abs(acc) / float(len(masks)))
        out["max_nonconstant_eigenvalue"] = round(max_eig, 6)
    return out
