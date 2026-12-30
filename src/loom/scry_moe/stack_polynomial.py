# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU FP64 polynomial tensor-degeneration stack interaction extraction (`chebyshev_nodes`, `lagrange_poly_coeffs`, `extract_ordered_stack_spectrum`) recovering noncommutative k-th order cartridge interaction tensors C_k = sum_{i1<...<ik} Delta_{ik}...Delta_{i1} in m+1 evaluations.
"""Pure-CPU FP64 polynomial interpolation for higher-order noncommutative cartridge stack interference."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def chebyshev_nodes(n_points: int, *, low: float = -1.0, high: float = 1.0) -> np.ndarray:
    """Return `n_points` Chebyshev-Lobatto / Chebyshev first-kind nodes in [low, high]."""
    n = int(n_points)
    if n < 1:
        raise ValueError(f"Expected n_points >= 1, got {n}")
    if n == 1:
        return np.array([0.5 * (low + high)], dtype=np.float64)
    k = np.arange(n, dtype=np.float64)
    u = np.cos(math.pi * (2.0 * k + 1.0) / (2.0 * n))
    return 0.5 * (low + high) + 0.5 * (high - low) * u


def lagrange_poly_coeffs(nodes: np.ndarray | Sequence[float], evals: np.ndarray) -> np.ndarray:
    """Recover monomial coefficients C_0..C_{n-1} of P(t) = sum_k C_k t^k from P(nodes[j]) = evals[j]."""
    t = np.asarray(nodes, dtype=np.float64).reshape(-1)
    y = np.asarray(evals, dtype=np.float64)
    n = int(t.size)
    if y.shape[0] != n:
        raise ValueError(f"evals leading dim {y.shape[0]} != len(nodes) {n}")
    vander = np.vander(t, N=n, increasing=True)
    flat_y = y.reshape(n, -1)
    flat_c = np.linalg.solve(vander, flat_y)
    return flat_c.reshape((n, *y.shape[1:]))


def _materialize_deltas(
    operators: Sequence[np.ndarray | tuple[np.ndarray, np.ndarray]],
) -> list[np.ndarray]:
    if not operators:
        raise ValueError("Expected at least one cartridge operator")
    mats: list[np.ndarray] = []
    d: int | None = None
    for idx, item in enumerate(operators):
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(f"Factor tuple {idx} must have length 2 (down, up)")
            down = np.asarray(item[0], dtype=np.float64)
            up = np.asarray(item[1], dtype=np.float64)
            if down.ndim != 2 or up.ndim != 2 or down.shape[1] != up.shape[0] or down.shape[0] != up.shape[1]:
                raise ValueError(f"Incompatible factor shapes {down.shape} and {up.shape}")
            m = down @ up
        else:
            m = np.asarray(item, dtype=np.float64)
            if m.ndim != 2 or m.shape[0] != m.shape[1]:
                raise ValueError(f"Operator {idx} must be square, got {m.shape}")
        if d is None:
            d = int(m.shape[0])
        elif m.shape != (d, d):
            raise ValueError(f"Operator {idx} shape {m.shape} != ({d}, {d})")
        if not np.all(np.isfinite(m)):
            raise ValueError(f"Operator {idx} contains non-finite values")
        mats.append(m)
    return mats


def _eval_ordered_product(deltas: Sequence[np.ndarray], t: float) -> np.ndarray:
    d = deltas[0].shape[0]
    acc = np.eye(d, dtype=np.float64)
    for delta in deltas:
        # P(t) = (I + t Delta_m) ... (I + t Delta_1)
        acc = acc + float(t) * (delta @ acc)
    return acc


def extract_ordered_stack_spectrum(
    operators: Sequence[np.ndarray | tuple[np.ndarray, np.ndarray]],
    *,
    nodes: np.ndarray | Sequence[float] | None = None,
    return_coeffs: bool = False,
) -> dict[str, Any]:
    """Extract exact order-by-order interaction norms ||C_k||_F for P(t) = prod_{i=m..1} (I + t Delta_i).

    Uses m+1 Chebyshev Lagrange evaluations to recover C_k = sum_{i1<...<ik} Delta_{ik}...Delta_{i1}
    without enumerating all 2^m subsets, separating additive (k=1), pairwise (k=2), and higher-order
    (k>=3) noncommutative stack interference.
    """
    deltas = _materialize_deltas(operators)
    m = len(deltas)
    d = deltas[0].shape[0]
    t_nodes = chebyshev_nodes(m + 1) if nodes is None else np.asarray(nodes, dtype=np.float64).reshape(-1)
    if t_nodes.size != m + 1:
        raise ValueError(f"Expected {m + 1} nodes for {m} operators, got {t_nodes.size}")

    evals = np.stack([_eval_ordered_product(deltas, float(t)) for t in t_nodes], axis=0)
    coeffs = lagrange_poly_coeffs(t_nodes, evals)  # (m+1, d, d)

    # Exact boundary verification: C_0 == I and sum_{k=0..m} C_k == P(1).
    eye = np.eye(d, dtype=np.float64)
    p1_direct = _eval_ordered_product(deltas, 1.0)
    p1_recon = np.sum(coeffs, axis=0)
    recon_err = float(np.linalg.norm(p1_recon - p1_direct, "fro") / max(float(np.linalg.norm(p1_direct, "fro")), 1e-30))
    c0_err = float(np.linalg.norm(coeffs[0] - eye, "fro") / max(float(np.linalg.norm(eye, "fro")), 1e-30))

    p1_rev = _eval_ordered_product(list(reversed(deltas)), 1.0)
    noncomm_gap = float(np.linalg.norm(p1_direct - p1_rev, "fro"))

    total_delta = p1_direct - eye
    total_norm = max(float(np.linalg.norm(total_delta, "fro")), 1e-30)
    order_norms = {f"C{k}": float(np.linalg.norm(coeffs[k], "fro")) for k in range(1, m + 1)}
    c_pair = coeffs[2] if m >= 2 else np.zeros((d, d), dtype=np.float64)
    c_high = np.sum(coeffs[3:], axis=0) if m >= 3 else np.zeros((d, d), dtype=np.float64)
    c_pair_norm = float(np.linalg.norm(c_pair, "fro"))
    c_high_norm = float(np.linalg.norm(c_high, "fro"))
    nonlin_norm = float(np.linalg.norm(total_delta - coeffs[1], "fro"))

    out: dict[str, Any] = {
        "n_cartridges": m,
        "dim": d,
        "n_evals": m + 1,
        "order_fro_norms": {k: round(v, 6) for k, v in order_norms.items()},
        "order_rel_to_c1": {k: round(v / max(order_norms["C1"], 1e-30), 6) for k, v in order_norms.items()},
        "total_delta_fro": round(total_norm, 6),
        "nonlinear_residual_fro": round(nonlin_norm, 6),
        "pairwise_c2_fro": round(c_pair_norm, 6),
        "higher_order_c3plus_fro": round(c_high_norm, 6),
        "higher_order_share_of_nonlinear": round(c_high_norm / max(nonlin_norm, 1e-30), 6) if nonlin_norm > 1e-30 else 0.0,
        "higher_order_over_pairwise": round(c_high_norm / max(c_pair_norm, 1e-30), 6) if c_pair_norm > 1e-30 else 0.0,
        "noncommutativity_fro": round(noncomm_gap, 6),
        "noncommutativity_rel": round(noncomm_gap / total_norm, 6),
        "interp_c0_rel_err": c0_err,
        "interp_p1_rel_err": recon_err,
    }
    if return_coeffs:
        out["coeffs"] = coeffs
    return out
