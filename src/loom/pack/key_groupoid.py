# Depends on: __future__, dataclasses, math, typing, numpy.
# Provides: Pure-FP64 Plato's Key Groupoid (`ProcrustesKey`, `fit_procrustes_key`, `polar_factor_key`, `compose_groupoid_keys`, `align_to_canonical_hub`, `audit_cocycle_consistency`) giving exact O(r) norm-preserving inverse keys, O(H+D) universal hub composition, and zero-data cocycle audits.
"""Pure-CPU FP64 Plato's Key Groupoid: O(r) Procrustes bridges, universal hub, and cocycle audits."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class ProcrustesKey:
    """Factored groupoid Plato's Key `W_fwd = scale * U_src @ Q @ U_dst.T` with free inverse `Q.T`."""

    u_src: np.ndarray  # (d_src, r), orthonormal columns
    q_orth: np.ndarray  # (r, r), orthogonal Q in O(r)
    u_dst: np.ndarray  # (d_dst, r), orthonormal columns
    scale: float
    src_name: str = "src"
    dst_name: str = "dst"

    @property
    def rank(self) -> int:
        return int(self.q_orth.shape[0])

    @property
    def forward_matrix(self) -> np.ndarray:
        """Dense forward map `(d_src, d_dst)` for row vectors: `x_dst ≈ x_src @ W_fwd`."""
        return (self.scale * (self.u_src @ self.q_orth)) @ self.u_dst.T

    @property
    def reverse_matrix(self) -> np.ndarray:
        """Free exact-inverse reverse map `(d_dst, d_src)` via `Q^T` (condition number == 1.0 on span)."""
        inv_s = 1.0 / max(self.scale, 1e-30)
        return (inv_s * (self.u_dst @ self.q_orth.T)) @ self.u_src.T

    def inverse(self) -> "ProcrustesKey":
        """Exact groupoid inverse `dst -> src` using `Q^T` and `1/scale`."""
        return ProcrustesKey(
            u_src=self.u_dst,
            q_orth=self.q_orth.T.copy(),
            u_dst=self.u_src,
            scale=1.0 / max(self.scale, 1e-30),
            src_name=self.dst_name,
            dst_name=self.src_name,
        )

    def project_forward(self, x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        return self.scale * (((x64 @ self.u_src) @ self.q_orth) @ self.u_dst.T)

    def project_reverse(self, y: np.ndarray) -> np.ndarray:
        y64 = np.asarray(y, dtype=np.float64)
        return (1.0 / max(self.scale, 1e-30)) * (((y64 @ self.u_dst) @ self.q_orth.T) @ self.u_src.T)


def _top_orthonormal_basis(x: np.ndarray, rank: int) -> np.ndarray:
    """Return leading `rank` orthonormal right singular directions `(D, r)` of `x (N, D)`."""
    arr = np.asarray(x, dtype=np.float64)
    n, d = arr.shape
    r = min(int(rank), n, d)
    if r == d:
        return np.eye(d, dtype=np.float64)
    _, _, vt = np.linalg.svd(arr, full_matrices=False)
    return np.ascontiguousarray(vt[:r, :].T)


def _eval_cos_r2(x: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    res = float(np.sum((y - y_pred) ** 2))
    tot = float(np.sum((y - y.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - res / max(tot, 1e-30)
    num = np.sum(y_pred * y, axis=-1)
    den = np.linalg.norm(y_pred, axis=-1) * np.linalg.norm(y, axis=-1) + 1e-30
    return {"r2": round(r2, 5), "mean_cos": round(float(np.mean(num / den)), 5)}


def fit_procrustes_key(
    X_src: np.ndarray,
    Y_dst: np.ndarray,
    *,
    rank: int | None = None,
    isotropic_scale: bool = True,
    src_name: str = "src",
    dst_name: str = "dst",
) -> tuple[ProcrustesKey, dict[str, Any]]:
    """Fit an exact `O(r)` orthogonal Procrustes Plato's Key with free norm-preserving reverse key `Q^T`."""
    xs = np.asarray(X_src, dtype=np.float64)
    yd = np.asarray(Y_dst, dtype=np.float64)
    if xs.ndim != 2 or yd.ndim != 2 or xs.shape[0] != yd.shape[0]:
        raise ValueError(f"Shape mismatch: X_src={xs.shape}, Y_dst={yd.shape}")
    n, d_s = xs.shape
    d_t = yd.shape[1]
    r = min(d_s, d_t, n) if rank is None else min(int(rank), d_s, d_t, n)
    if r < 1:
        raise ValueError(f"Rank must be >= 1, got {r}")

    u_src = _top_orthonormal_basis(xs, r)
    u_dst = _top_orthonormal_basis(yd, r)
    xr = xs @ u_src  # (N, r)
    yr = yd @ u_dst  # (N, r)

    # Exact Orthogonal Procrustes: max_{Q in O(r)} <xr Q, yr> = tr(Q^T xr^T yr)
    u_p, svs, vt_p = np.linalg.svd(xr.T @ yr, full_matrices=False)
    q_orth = u_p @ vt_p
    scale = float(np.sum(svs) / max(float(np.sum(xr * xr)), 1e-30)) if isotropic_scale else 1.0
    key = ProcrustesKey(u_src=u_src, q_orth=q_orth, u_dst=u_dst, scale=scale, src_name=src_name, dst_name=dst_name)

    fwd_m = _eval_cos_r2(xs, yd, key.project_forward(xs))
    rev_m = _eval_cos_r2(yd, xs, key.project_reverse(yd))
    orth_err = float(np.linalg.norm(q_orth.T @ q_orth - np.eye(r)))
    metrics = {
        "rank": r,
        "scale": round(scale, 6),
        "orthogonality_err": orth_err,
        "forward": fwd_m,
        "free_reverse": rev_m,
    }
    return key, metrics


def polar_factor_key(
    W: np.ndarray,
    *,
    rank: int | None = None,
    src_name: str = "src",
    dst_name: str = "dst",
) -> tuple[ProcrustesKey, dict[str, Any]]:
    """Project an arbitrary fitted Plato's Key `W (d_src, d_dst)` onto its closest polar/Procrustes key.

    Zero-data operation: audits condition number, spectral distortion, and produces a
    well-conditioned `Q^T` reverse map without needing training activations.
    """
    w64 = np.asarray(W, dtype=np.float64)
    if w64.ndim != 2:
        raise ValueError(f"Expected 2D matrix W, got shape {w64.shape}")
    d_s, d_t = w64.shape
    u, s, vt = np.linalg.svd(w64, full_matrices=False)
    r_max = min(d_s, d_t)
    r = r_max if rank is None else max(1, min(int(rank), r_max))
    s_r = s[:r]
    scale = float(np.mean(s_r)) if s_r.size else 1.0
    # In the SVD basis (u[:, :r], vt[:r, :].T), the orthogonal map is I_r.
    key = ProcrustesKey(
        u_src=np.ascontiguousarray(u[:, :r]),
        q_orth=np.eye(r, dtype=np.float64),
        u_dst=np.ascontiguousarray(vt[:r, :].T),
        scale=max(scale, 1e-12),
        src_name=src_name,
        dst_name=dst_name,
    )
    cond_raw = float(s[0] / max(s[-1], 1e-30)) if s.size else 1.0
    cond_r = float(s_r[0] / max(s_r[-1], 1e-30)) if s_r.size else 1.0
    tot_e = float(np.sum(s * s)) + 1e-30
    e_ret = float(np.sum(s_r * s_r) / tot_e)
    # Cosine similarity between original W and its pure-polar approximation
    polar_cos = float(np.sum(s_r) / (math.sqrt(r) * math.sqrt(tot_e)))
    stats = {
        "shape": [d_s, d_t],
        "rank": r,
        "mean_sv": round(scale, 6),
        "raw_condition_number": round(cond_raw, 3),
        "rank_condition_number": round(cond_r, 3),
        "energy_retained": round(e_ret, 6),
        "polar_cosine_fidelity": round(polar_cos, 6),
    }
    return key, stats


def compose_groupoid_keys(key_ab: ProcrustesKey, key_bc: ProcrustesKey) -> ProcrustesKey:
    """Compose `A -> B` and `B -> C` via their shared intermediate space (`O(r^2 d_B)`)."""
    if key_ab.u_dst.shape[0] != key_bc.u_src.shape[0]:
        raise ValueError(f"Intermediate dim mismatch: {key_ab.u_dst.shape[0]} vs {key_bc.u_src.shape[0]}")
    # Effective inner transition M = Q_ab @ (U_dst_ab^T U_src_bc) @ Q_bc; re-project onto O(r) via polar SVD.
    bridge = key_ab.q_orth @ (key_ab.u_dst.T @ key_bc.u_src) @ key_bc.q_orth
    u_m, _, vt_m = np.linalg.svd(bridge, full_matrices=False)
    r = min(key_ab.rank, key_bc.rank)
    return ProcrustesKey(
        u_src=key_ab.u_src @ u_m[:, :r],
        q_orth=np.eye(r, dtype=np.float64),
        u_dst=key_bc.u_dst @ vt_m[:r, :].T,
        scale=key_ab.scale * key_bc.scale,
        src_name=key_ab.src_name,
        dst_name=key_bc.dst_name,
    )


def align_to_canonical_hub(
    states_by_model: Mapping[str, np.ndarray],
    *,
    rank: int | None = None,
    n_iters: int = 8,
) -> tuple[dict[str, ProcrustesKey], np.ndarray, dict[str, Any]]:
    """Generalized Procrustes Analysis: align M models once to a single O(r) Universal Hub `H`.

    Produces M hub keys (`O(M)` total) so ANY pair `(A, B)` composes via `compose_groupoid_keys(A->H, H->B)`
    without fitting `O(M^2)` pairwise bridges.
    """
    names = sorted(states_by_model.keys())
    if len(names) < 2:
        raise ValueError("Need at least 2 models to construct a canonical Universal Hub")
    xs = {k: np.asarray(states_by_model[k], dtype=np.float64) for k in names}
    n = xs[names[0]].shape[0]
    min_d = min(a.shape[1] for a in xs.values())
    r = min(min_d, n) if rank is None else min(int(rank), min_d, n)

    bases: dict[str, np.ndarray] = {}
    proj_normed: dict[str, np.ndarray] = {}
    rms_scales: dict[str, float] = {}
    for k in names:
        if xs[k].shape[0] != n:
            raise ValueError(f"Sample count mismatch for {k}: {xs[k].shape[0]} vs {n}")
        u_k = _top_orthonormal_basis(xs[k], r)
        xr = xs[k] @ u_k
        rms = max(float(np.linalg.norm(xr)) / math.sqrt(n * r), 1e-12)
        bases[k] = u_k
        rms_scales[k] = rms
        proj_normed[k] = xr / rms

    # Initialize hub as first model's normalized reduced representation, then iterate GPA.
    hub = proj_normed[names[0]].copy()
    q_to_hub: dict[str, np.ndarray] = {}
    for _ in range(max(1, int(n_iters))):
        acc = np.zeros_like(hub)
        for k in names:
            u_p, _, vt_p = np.linalg.svd(proj_normed[k].T @ hub, full_matrices=False)
            q_k = u_p @ vt_p
            q_to_hub[k] = q_k
            acc += proj_normed[k] @ q_k
        hub = acc / float(len(names))
        h_rms = max(float(np.linalg.norm(hub)) / math.sqrt(n * r), 1e-12)
        hub /= h_rms

    eye_r = np.eye(r, dtype=np.float64)
    hub_keys: dict[str, ProcrustesKey] = {}
    per_model_cos: dict[str, float] = {}
    for k in names:
        key = ProcrustesKey(
            u_src=bases[k],
            q_orth=q_to_hub[k],
            u_dst=eye_r,
            scale=1.0 / rms_scales[k],
            src_name=k,
            dst_name="universal_hub",
        )
        hub_keys[k] = key
        pred = key.project_forward(xs[k])
        per_model_cos[k] = _eval_cos_r2(xs[k], hub, pred)["mean_cos"]

    return hub_keys, hub, {"rank": r, "n_models": len(names), "hub_cos": per_model_cos}


def audit_cocycle_consistency(
    key_ab: ProcrustesKey,
    key_bc: ProcrustesKey,
    key_ca: ProcrustesKey,
) -> dict[str, Any]:
    """Zero-data Groupoid Cocycle Audit: measure deviation of `A -> B -> C -> A` from identity `I_r`."""
    # Exact loop operator on A's reduced coordinate frame:
    # x_A -> x_A (U_a Q_ab U_b^T) (U_b' Q_bc U_c^T) (U_c' Q_ca U_a'^T)
    m_ab = key_ab.q_orth
    m_bc = (key_ab.u_dst.T @ key_bc.u_src) @ key_bc.q_orth
    m_ca = (key_bc.u_dst.T @ key_ca.u_src) @ key_ca.q_orth
    m_close = key_ca.u_dst.T @ key_ab.u_src
    loop = m_ab @ m_bc @ m_ca @ m_close  # (r_a, r_a)
    r = loop.shape[0]
    eye = np.eye(r, dtype=np.float64)
    frob_err = float(np.linalg.norm(loop - eye) / math.sqrt(max(r, 1)))
    scale_loop = float(key_ab.scale * key_bc.scale * key_ca.scale)
    mean_cos = float(np.trace(loop) / max(r, 1))
    svs = np.linalg.svd(loop, compute_uv=False)
    # Spectral angle deviation from identity eigenvalues (angle = arccos(clip(Re(eig), -1, 1)))
    eigs = np.linalg.eigvals(loop)
    angles_deg = np.degrees(np.arccos(np.clip(np.real(eigs) / np.maximum(np.abs(eigs), 1e-12), -1.0, 1.0)))
    return {
        "rank": int(r),
        "cocycle_frob_err": round(frob_err, 6),
        "cocycle_mean_cos": round(mean_cos, 6),
        "scale_loop_product": round(scale_loop, 6),
        "min_sv": round(float(svs[-1]), 6) if svs.size else 0.0,
        "max_angle_deg": round(float(np.max(angles_deg)), 4) if angles_deg.size else 0.0,
        "consistent": bool(frob_err < 1e-3),
    }
