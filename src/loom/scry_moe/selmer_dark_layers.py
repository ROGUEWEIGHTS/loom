# Depends on: __future__, math, typing, numpy (optional scry.cohomological_spectral).
# Provides: Pure-CPU FP64 Paper 1 & Paper 3 primitives for `loom.scry_moe` (`apply_laplace_depth_kernel`, `apply_laplace_depth_kernel_sparse`, `compute_static_vs_manifold_defect_map`, `selmer_admissibility_filter`) covering positive-definite Laplace depth propagation, Static-vs-Manifold "Dark Layer" defect mapping, and per-layer Selmer admissibility cone filtering.
"""Positive Laplace depth kernel, Static-vs-Manifold Dark Layer maps, and Selmer admissibility filtering."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _laplace_kernel_1d(
    lags: np.ndarray,
    *,
    rates: Sequence[float] = (0.15, 0.45, 1.2),
    weights: Sequence[float] = (0.50, 0.35, 0.15),
) -> np.ndarray:
    """Delegate directly to scry.cohomological_spectral.positive_laplace_depth_kernel when available."""
    try:
        from scry.cohomological_spectral import positive_laplace_depth_kernel

        return positive_laplace_depth_kernel(lags, rates=rates, weights=weights)
    except ImportError:
        r = np.asarray(rates, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        w = w / max(float(np.sum(w)), 1e-12)
        dt = np.abs(np.asarray(lags, dtype=np.float64))
        out = np.zeros_like(dt, dtype=np.float64)
        for wm, rm in zip(w, r):
            out += wm * np.exp(-rm * dt)
        return out


def apply_laplace_depth_kernel(
    a_mat: np.ndarray,
    *,
    n_layers: int,
    n_experts: int,
    rates: Sequence[float] = (0.15, 0.45, 1.2),
    weights: Sequence[float] = (0.50, 0.35, 0.15),
) -> np.ndarray:
    """Weight a dense `(L*E, L*E)` cross-layer affinity matrix by a positive-definite Laplace depth kernel.

    Replaces flat long-range cross-layer decay with completely monotone `K(|l_dst - l_src|)`
    so signal stays sharp across the 3-8L sliding basis window with zero negative sidelobes.
    """
    mat = np.asarray(a_mat, dtype=np.float32)
    n_tot = int(n_layers) * int(n_experts)
    if mat.shape != (n_tot, n_tot):
        raise ValueError(f"Expected ({n_tot}, {n_tot}) matrix, got {mat.shape}")
    k_lags = _laplace_kernel_1d(np.arange(int(n_layers), dtype=np.float64), rates=rates, weights=weights).astype(np.float32)
    out = mat.copy()
    ne = int(n_experts)
    for li in range(int(n_layers)):
        r0, r1 = li * ne, (li + 1) * ne
        for lj in range(int(n_layers)):
            c0, c1 = lj * ne, (lj + 1) * ne
            out[r0:r1, c0:c1] *= k_lags[abs(lj - li)]
    return out


def apply_laplace_depth_kernel_sparse(
    src_slots: np.ndarray,
    dst_slots: np.ndarray,
    vals: np.ndarray,
    *,
    n_experts: int,
    rates: Sequence[float] = (0.15, 0.45, 1.2),
    weights: Sequence[float] = (0.50, 0.35, 0.15),
) -> np.ndarray:
    """Weight sparse cross-layer edges `(src_slots, dst_slots, vals)` by `positive_laplace_depth_kernel`."""
    l_src = np.asarray(src_slots, dtype=np.int64) // int(n_experts)
    l_dst = np.asarray(dst_slots, dtype=np.int64) // int(n_experts)
    w_k = _laplace_kernel_1d(np.abs(l_dst - l_src), rates=rates, weights=weights)
    return np.asarray(vals, dtype=np.float64) * w_k


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def compute_static_vs_manifold_defect_map(
    static_scores_2d: np.ndarray,
    manifold_scores_2d: np.ndarray,
    *,
    layer_offset: int = 4,
    top_k: int = 16,
    dark_defect_threshold: float | None = 0.65,
    dark_top_frac: float | None = None,
) -> dict[str, Any]:
    """Compute layer-by-layer Static-vs-Manifold comparison defect to pinpoint 'dark' layers.

    Compares `static_scry_3d_dc` weight shadows against live `manifold_scry_3d` activations on
    unstructured prose. High `comparison_defect` marks layers where static weights miss live
    routing—telling dynamic NVMe `os.pread` rescue exactly which layers merit I/O bandwidth.
    """
    st = np.asarray(static_scores_2d, dtype=np.float64)
    mf = np.asarray(manifold_scores_2d, dtype=np.float64)
    if st.ndim != 2 or st.shape != mf.shape:
        raise ValueError(f"Shape mismatch: static={st.shape}, manifold={mf.shape}")
    n_l, n_e = st.shape
    k = max(1, min(int(top_k), n_e))
    k2 = max(k, min(2 * k, n_e))

    rows: list[dict[str, Any]] = []
    dark_layers: list[int] = []
    transparent_layers: list[int] = []

    for l in range(n_l):
        abs_l = int(layer_offset) + l
        s_row = st[l]
        m_row = mf[l]
        s_top = set(int(x) for x in np.argsort(-s_row, kind="stable")[:k])
        s_top2 = set(int(x) for x in np.argsort(-s_row, kind="stable")[:k2])
        m_top = set(int(x) for x in np.argsort(-m_row, kind="stable")[:k])
        rec_k = len(s_top & m_top) / float(k)
        rec_2k = len(s_top2 & m_top) / float(k)

        # Positive-cone cosine similarity after z-scoring
        s_sd = float(np.std(s_row)) or 1.0
        m_sd = float(np.std(m_row)) or 1.0
        s_pos = np.maximum((s_row - float(np.mean(s_row))) / s_sd, 0.0)
        m_pos = np.maximum((m_row - float(np.mean(m_row))) / m_sd, 0.0)
        cos_pos = float(np.dot(s_pos, m_pos) / max(float(np.linalg.norm(s_pos) * np.linalg.norm(m_pos)), 1e-12))

        # Spearman rank correlation across layer experts
        rs, rm = _rankdata(s_row), _rankdata(m_row)
        rs -= float(np.mean(rs))
        rm -= float(np.mean(rm))
        spear = float(np.dot(rs, rm) / max(float(np.linalg.norm(rs) * np.linalg.norm(rm)), 1e-12))

        defect = float(np.clip(1.0 - (0.55 * rec_k + 0.45 * max(0.0, cos_pos)), 0.0, 1.0))
        rows.append({
            "layer": abs_l,
            "top_k_recall": round(rec_k, 4),
            "top_2k_recall": round(rec_2k, 4),
            "pos_cosine": round(cos_pos, 4),
            "spearman": round(spear, 4),
            "comparison_defect": round(defect, 4),
            "is_dark": False,
        })

    defects = [r["comparison_defect"] for r in rows]
    eff_thresh = (
        float(np.quantile(defects, max(0.0, 1.0 - float(dark_top_frac))))
        if (dark_top_frac is not None and defects)
        else float(dark_defect_threshold if dark_defect_threshold is not None else 0.65)
    )
    for r in rows:
        is_dark = bool(r["comparison_defect"] >= eff_thresh)
        r["is_dark"] = is_dark
        if is_dark:
            dark_layers.append(r["layer"])
        else:
            transparent_layers.append(r["layer"])

    ranked_dark = sorted(rows, key=lambda r: (-r["comparison_defect"], r["layer"]))
    return {
        "n_layers": int(n_l),
        "n_experts": int(n_e),
        "layer_offset": int(layer_offset),
        "top_k": int(k),
        "dark_defect_threshold": round(eff_thresh, 4),
        "mean_comparison_defect": round(float(np.mean(defects)), 4) if defects else 0.0,
        "min_comparison_defect": round(float(np.min(defects)), 4) if defects else 0.0,
        "max_comparison_defect": round(float(np.max(defects)), 4) if defects else 0.0,
        "dark_layers": dark_layers,
        "transparent_layers": transparent_layers,
        "dark_layer_frac": round(len(dark_layers) / max(float(n_l), 1.0), 4),
        "io_savings_frac": round(1.0 - len(dark_layers) / max(float(n_l), 1.0), 4),
        "top_dark_layers": [r["layer"] for r in ranked_dark[: min(12, len(ranked_dark))]],
        "top_transparent_layers": [r["layer"] for r in ranked_dark[-min(8, len(ranked_dark)) :]],
        "layers": rows,
    }


def selmer_admissibility_filter(
    scores_2d: np.ndarray,
    *,
    neutral_scores_2d: np.ndarray | None = None,
    domain_cone_2d: np.ndarray | None = None,
    layer_offset: int = 4,
    ramified_layers: Sequence[int] | None = None,
    unramified_penalty: float = 0.35,
    ramified_boost: float = 0.30,
    auto_ramify_quantile: float = 0.75,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply per-layer Selmer admissibility cones to candidate expert scores.

    - Unramified (general) layers: penalize neutral-English background alignment (`neutral_scores_2d`)
      to enforce neutral-coset orthogonality.
    - Ramified (ignition) layers (explicit `ramified_layers` such as L12-L15 / L32+ / L00, or
      automatically detected top-divergence layers): boost domain-cone aligned experts (`domain_cone_2d`)
      and relax the unramified penalty so critical routing gates stay open.
    """
    sc = np.asarray(scores_2d, dtype=np.float64)
    if sc.ndim != 2:
        raise ValueError(f"Expected 2D (L, E) scores, got {sc.shape}")
    n_l, n_e = sc.shape

    neu = np.zeros_like(sc) if neutral_scores_2d is None else np.asarray(neutral_scores_2d, dtype=np.float64)
    dom = sc if domain_cone_2d is None else np.asarray(domain_cone_2d, dtype=np.float64)
    if neu.shape != sc.shape or dom.shape != sc.shape:
        raise ValueError("neutral_scores_2d and domain_cone_2d must match scores_2d shape")

    # Determine ramified (ignition) layers explicitly or via top layer-level peak domain excess
    if ramified_layers is not None:
        ram_set = {int(l) for l in ramified_layers}
        ram_source = "explicit"
    else:
        layer_excess = np.array([float(np.mean(np.sort(dom[l] - neu[l])[-max(4, n_e // 32) :])) for l in range(n_l)])
        thresh = float(np.quantile(layer_excess, float(np.clip(auto_ramify_quantile, 0.0, 1.0))))
        ram_set = {int(layer_offset) + l for l in range(n_l) if layer_excess[l] >= thresh}
        ram_source = "auto_excess_quantile"

    out = sc.copy()
    per_layer_weights: list[dict[str, Any]] = []
    for l in range(n_l):
        abs_l = int(layer_offset) + l
        is_ram = abs_l in ram_set

        n_row = np.maximum(neu[l], 0.0)
        n_sd = float(np.std(n_row))
        n_z = np.maximum((n_row - float(np.mean(n_row))) / n_sd, 0.0) if n_sd > 1e-12 else np.zeros(n_e)

        d_row = np.maximum(dom[l], 0.0)
        d_sd = float(np.std(d_row))
        d_z = np.maximum((d_row - float(np.mean(d_row))) / d_sd, 0.0) if d_sd > 1e-12 else np.zeros(n_e)

        if is_ram:
            # Ramified ignition layer: amplify domain-cone alignment, gentle neutral subtraction
            out[l] = sc[l] + float(ramified_boost) * d_z - 0.25 * float(unramified_penalty) * n_z
            regime = "ramified"
        else:
            # Unramified general layer: enforce neutral-coset orthogonality
            out[l] = sc[l] - float(unramified_penalty) * n_z
            regime = "unramified"

        per_layer_weights.append({
            "layer": abs_l,
            "regime": regime,
            "mean_shift": round(float(np.mean(out[l] - sc[l])), 5),
        })

    return out, {
        "mechanism": "selmer_admissibility_cone",
        "ramified_source": ram_source,
        "ramified_layers": sorted(l for l in ram_set if layer_offset <= l < layer_offset + n_l),
        "unramified_penalty": float(unramified_penalty),
        "ramified_boost": float(ramified_boost),
        "layers": per_layer_weights,
    }
