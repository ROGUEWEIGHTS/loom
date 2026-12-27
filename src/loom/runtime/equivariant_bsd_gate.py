# Depends on: __future__, dataclasses, math, typing, numpy.
# Provides: Pure-CPU & optional-MLX equivariant isotypical cartridge routing (`build_isotypical_router`, `score_isotypical_router_mass`), subspace period & Strong-BSD gain calibration (`subspace_period_gain`, `strong_bsd_alpha`), positive-interpolation Laplace contrastive gating (`PositiveLaplaceGate`), and locally-normal / globally-inconsistent `neural_sha_defect` drift alarms.
"""Equivariant isotypical routing, subspace period calibration, positive Laplace gating, and Neural-Sha."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


def build_isotypical_router(
    spec_weighted_mat: np.ndarray,
    *,
    gamma: float = 0.08,
    power: float = 0.5,
    peel_common_frac: float = 0.40,
    strip_shared_modes: int = 1,
    positive_cone: bool = True,
    norm_mode: str = "l1",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build character-orthogonal isotypical routing weights across a full cartridge bank.

    Decomposes the cartridge signature Gram matrix `G = S_hat S_hat^T = V Lambda V^T`:
    - Optionally strips the top `strip_shared_modes` global shared-orbit modes (e.g., the
      trivial non-English / multi-domain translation mode across sibling cartridges).
    - Applies symmetric Lowdin spectral whitening `(G + gamma I)^{-power}` (default `power=0.5`,
      avoiding the noise blowup of full `G^{-1}` inversion on tiny cartridges).
    - When `positive_cone=True`, restricts each cartridge's dual vector strictly to its own
      positive expert support `max(0, W_iso) * 1[S > 0]`, preventing noisy off-support cancellation.
    """
    s = np.asarray(spec_weighted_mat, dtype=np.float64)
    n_c, n_slots = s.shape
    if n_c == 0:
        return np.zeros((0, n_slots), dtype=np.float32), {"n_carts": 0, "eigenvalues": []}

    own_support = s > 0.0
    if n_c >= 6 and peel_common_frac > 0.0:
        df = np.sum(own_support, axis=0)
        keep_mask = df < max(3, int(math.ceil(float(peel_common_frac) * n_c)))
        if np.any(keep_mask):
            s = s * keep_mask[None, :]
            own_support = s > 0.0

    norms = np.linalg.norm(s, axis=1, keepdims=True)
    s_hat = np.divide(s, np.maximum(norms, 1e-12))
    gram = 0.5 * (s_hat @ s_hat.T + (s_hat @ s_hat.T).T)
    eigs, evecs = np.linalg.eigh(gram)  # ascending
    eigs_pos = np.maximum(eigs, 0.0)

    # Spectral filter: dampen shared sibling-orbit modes while keeping noise-safe ridge gamma
    inv_pow = np.power(eigs_pos + max(float(gamma), 1e-6), -float(power))
    n_strip = max(0, min(int(strip_shared_modes), max(n_c - 2, 0)))
    if n_strip > 0:
        # Softly attenuate top shared modes only when they truly exceed 1.25 (genuine shared orbit)
        for k in range(n_c - n_strip, n_c):
            if eigs_pos[k] > 1.25:
                inv_pow[k] *= 1.0 / (eigs_pos[k] ** 1.5)

    w_op = (evecs * inv_pow[None, :]) @ evecs.T
    dual = w_op @ s_hat  # (N_c, N_slots)

    if positive_cone:
        # Strictly positive support on each cartridge's own slots (no negative off-support artifacts)
        dual = np.where(own_support, np.maximum(dual, 0.0), 0.0)

    # Normalize rows: 'l1' produces a positive probability measure E_{w_i}[m] (immune to decoy
    # support-size inflation after shared-orbit stripping); 'self' normalizes <dual_i, s_hat_i>=1.
    row_sum = np.sum(np.abs(dual), axis=1, keepdims=True)
    fallback = np.where(row_sum <= 1e-9, s_hat, dual)
    if norm_mode == "l1":
        denom = np.sum(np.abs(fallback), axis=1, keepdims=True)
    elif norm_mode == "self":
        denom = np.sum(fallback * s_hat, axis=1, keepdims=True)
    else:
        raise ValueError(f"Unsupported norm_mode {norm_mode!r}; expected 'l1' or 'self'")
    dual_norm = np.divide(fallback, np.maximum(denom, 1e-12))

    info = {
        "n_carts": int(n_c),
        "gamma": float(gamma),
        "power": float(power),
        "positive_cone": bool(positive_cone),
        "n_stripped_modes": int(n_strip),
        "top_eigenvalues": [round(float(x), 5) for x in eigs_pos[::-1][:6]],
        "min_eigenvalue": round(float(eigs_pos[0]), 5),
    }
    return dual_norm.astype(np.float32), info


def score_isotypical_router_mass(
    iso_mat: np.ndarray,
    uncovered_mass: np.ndarray,
    *,
    num_layers: int,
) -> np.ndarray:
    """Project uncovered coset-subtracted router mass onto isotypical cartridge dual vectors."""
    if iso_mat.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    m = np.maximum(np.asarray(uncovered_mass, dtype=np.float32).reshape(-1), 0.0)
    raw = (iso_mat @ m) / max(float(num_layers), 1.0)
    return np.maximum(raw, 0.0).astype(np.float32)


def subspace_period_gain(
    key_matrix: np.ndarray,
    subspace_basis: np.ndarray,
    *,
    side: str = "dst",
    ridge: float = 1e-10,
) -> dict[str, float]:
    """Compute local Plato's Key volume period Omega(K, U) = det(U^T K^T K U)^{1/(2r)}.

    - `key_matrix`: `(d_src, d_dst)` row-vector Plato's Key (`y ≈ x @ K`).
    - `subspace_basis`: `(d, r)` basis columns (`d == d_dst` if `side='dst'`, `d == d_src` if `side='src'`).
    Returns the subspace geometric-mean singular value (`period_omega`), global RMS singular
    value (`global_rms_sv`), normalized ratio (`period_ratio`), and recommended inverse compensation.
    """
    k = np.asarray(key_matrix, dtype=np.float64)
    u = np.asarray(subspace_basis, dtype=np.float64)
    if k.ndim != 2 or u.ndim != 2 or u.shape[1] == 0:
        raise ValueError(f"Expected 2D key {k.shape} and non-empty 2D basis {u.shape}")
    q, _ = np.linalg.qr(u, mode="reduced")
    r = q.shape[1]

    if side == "dst":
        if q.shape[0] != k.shape[1]:
            raise ValueError(f"dst basis dim {q.shape[0]} != key dst dim {k.shape[1]}")
        proj = k @ q  # (d_src, r)
    elif side == "src":
        if q.shape[0] != k.shape[0]:
            raise ValueError(f"src basis dim {q.shape[0]} != key src dim {k.shape[0]}")
        proj = k.T @ q  # (d_dst, r)
    else:
        raise ValueError(f"Unsupported side {side!r}; expected 'src' or 'dst'")

    gram = proj.T @ proj  # (r, r)
    eigs = np.maximum(np.linalg.eigvalsh(0.5 * (gram + gram.T)), float(ridge))
    log_omega = 0.5 * float(np.mean(np.log(eigs)))
    omega = math.exp(log_omega)
    sub_rms = math.sqrt(float(np.mean(eigs)))
    sub_cond = math.sqrt(float(eigs[-1] / max(eigs[0], ridge)))

    # Global RMS singular value of K: ||K||_F / sqrt(min(d_src, d_dst))
    min_dim = float(min(k.shape[0], k.shape[1]))
    global_rms = math.sqrt(max(float(np.sum(k * k)) / max(min_dim, 1.0), 1e-30))
    ratio = omega / max(global_rms, 1e-12)
    return {
        "rank": int(r),
        "period_omega": round(omega, 6),
        "subspace_rms_sv": round(sub_rms, 6),
        "global_rms_sv": round(global_rms, 6),
        "period_ratio": round(ratio, 6),
        "subspace_condition": round(sub_cond, 4),
        "inv_period_gain": round(float(np.clip(1.0 / max(ratio, 0.25), 0.5, 2.0)), 6),
    }


def strong_bsd_alpha(
    *,
    alpha_base: float = 0.70,
    period_ratio: float = 1.0,
    stack_regulator_idx: float = 1.0,
    tamagawa_factor: float = 1.0,
    host_torsion_pmax: float = 0.0,
    torsion_beta: float = 1.5,
    alpha_max: float = 1.25,
) -> float:
    """Closed-form Strong-BSD-inspired write-back gain calibration across hosts and stacks.

    Balances Plato's Key period distortion (`1 / period_ratio`), stack independence (`sqrt(R)`),
    and local Tamagawa missing-mass factor against Host-prior torsion (`1 + beta * p_max^2`).
    """
    num = float(alpha_base) * (1.0 / max(float(period_ratio), 0.35)) * math.sqrt(max(float(stack_regulator_idx), 0.05)) * max(float(tamagawa_factor), 0.5)
    den = 1.0 + max(float(torsion_beta), 0.0) * (float(np.clip(host_torsion_pmax, 0.0, 1.0)) ** 2)
    return float(np.clip(num / max(den, 1e-6), 0.0, float(alpha_max)))


def _safe_log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    mx = float(np.max(x))
    return x - (mx + math.log(float(np.sum(np.exp(x - mx)))))


def neural_sha_defect(
    lp_host: np.ndarray,
    lp_cart: np.ndarray,
    lp_base: np.ndarray,
    *,
    local_kept_mass: float = 0.5,
    alarm_threshold: float = 0.55,
) -> dict[str, Any]:
    """Detect locally-normal / globally-inconsistent ('Neural-Sha') round-trip logit shock.

    High `D_KL(p_cart || p_base)` WITH high `D_KL(p_cart || p_host)` AND low reciprocal support
    on the host's plausible support signals either a genuine rare foreign-vocab injection (when
    host is uncertain, low `host_p_max`) OR an off-manifold Chimera hallucination / wrong mount
    (when host is already confident AND `p_cart` contradicts both `p_base` and `p_host`).
    """
    lh = _safe_log_softmax(lp_host)
    lc = _safe_log_softmax(lp_cart)
    lb = _safe_log_softmax(lp_base)
    p_h = np.exp(lh)
    p_c = np.exp(lc)

    kl_cb = max(float(np.sum(p_c * (lc - lb))), 0.0)
    kl_ch = max(float(np.sum(p_c * (lc - lh))), 0.0)
    kl_hc = max(float(np.sum(p_h * (lh - lc))), 0.0)
    host_pmax = float(np.max(p_h))
    cart_pmax = float(np.max(p_c))
    # Overlap between cartridge top-1 and host probability mass
    cart_top = int(np.argmax(lc))
    host_prob_on_cart_top = float(p_h[cart_top])

    # Locally-confident cartridge contradicting a confident host with asymmetric JS/KL shock
    local_conf = max(cart_pmax, float(np.clip(local_kept_mass, 0.0, 1.0)))
    asym_shock = max(0.0, kl_ch - kl_cb)  # divergence from host NOT explained by specialist surge
    conflict = host_pmax * local_conf * (1.0 - math.exp(-0.25 * (asym_shock + 0.5 * kl_hc)))
    # Discount if host assigns non-trivial mass (>5%) to cartridge's top token (agreement!)
    agreement_damp = 1.0 - min(1.0, host_prob_on_cart_top / 0.08)
    sha_score = float(np.clip(conflict * agreement_damp, 0.0, 1.0))

    if sha_score >= float(alarm_threshold):
        action = "page_in_or_fallback"
    elif sha_score >= 0.5 * float(alarm_threshold):
        action = "damp"
    else:
        action = "accept"

    return {
        "sha_score": round(sha_score, 5),
        "action": action,
        "kl_cart_base": round(kl_cb, 5),
        "kl_cart_host": round(kl_ch, 5),
        "kl_host_cart": round(kl_hc, 5),
        "host_p_max": round(host_pmax, 5),
        "cart_p_max": round(cart_pmax, 5),
        "host_prob_on_cart_top": round(host_prob_on_cart_top, 5),
    }


@dataclass
class PositiveLaplaceGate:
    """Stateful completely-monotone 2-rate Laplace filter on multi-token Aitchison KL-surge.

    Prevents continuation-token oscillation/Chimera drift by filtering the specialist KL-surge
    through a positive-definite 2-rate Laplace kernel (`fast` captures sharp single-token foreign
    hits; `slow` damps persistent off-target leakage) combined with host-torsion and Neural-Sha
    conflict suppression.
    """

    alpha_max: float = 0.70
    kl_tau: float = 0.80
    kl_width: float = 0.40
    fast_rate: float = 0.85
    slow_rate: float = 0.22
    fast_weight: float = 0.70
    host_conf_damp: float = 0.75
    sha_damp: float = 0.60
    _s_fast: float = 0.0
    _s_slow: float = 0.0
    _step: int = 0

    def reset(self) -> None:
        self._s_fast = 0.0
        self._s_slow = 0.0
        self._step = 0

    def step_np(
        self,
        lp_host: np.ndarray,
        lp_cart: np.ndarray,
        lp_base: np.ndarray,
        *,
        local_kept_mass: float = 0.5,
        period_ratio: float = 1.0,
        stack_regulator_idx: float = 1.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute pole-free positive-Laplace gated contrastive logits for one decode step."""
        lh = _safe_log_softmax(lp_host)
        lc = _safe_log_softmax(lp_cart)
        lb = _safe_log_softmax(lp_base)
        dz = lc - lb
        p_h = np.exp(lh)
        p_c = np.exp(lc)

        kl_now = max(float(np.sum(p_c * dz)), 0.0)
        e_fast = math.exp(-float(self.fast_rate))
        e_slow = math.exp(-float(self.slow_rate))
        if self._step == 0:
            self._s_fast = kl_now
            self._s_slow = kl_now
        else:
            self._s_fast = e_fast * self._s_fast + (1.0 - e_fast) * kl_now
            self._s_slow = e_slow * self._s_slow + (1.0 - e_slow) * kl_now
        self._step += 1

        # Completely monotone convex combination (positive kernel -> zero ringing/negative lobes)
        fw = float(np.clip(self.fast_weight, 0.0, 1.0))
        kl_laplace = fw * self._s_fast + (1.0 - fw) * self._s_slow
        gate_surge = 1.0 / (1.0 + math.exp(-(kl_laplace - float(self.kl_tau)) / max(float(self.kl_width), 1e-6)))

        sha = neural_sha_defect(lh, lc, lb, local_kept_mass=local_kept_mass)
        p_max = float(np.max(p_h))
        conf_factor = 1.0 - float(self.host_conf_damp) * (p_max ** 2) * (1.0 - gate_surge)
        sha_factor = 1.0 - float(self.sha_damp) * float(sha["sha_score"])

        alpha_cap = strong_bsd_alpha(
            alpha_base=self.alpha_max,
            period_ratio=period_ratio,
            stack_regulator_idx=stack_regulator_idx,
            host_torsion_pmax=0.0,
            alpha_max=self.alpha_max * 1.4,
        )
        alpha_eff = alpha_cap * gate_surge * max(0.0, conf_factor) * max(0.0, sha_factor)
        combined = lh + alpha_eff * dz
        return combined, {
            "step": self._step,
            "alpha_eff": round(alpha_eff, 5),
            "kl_now": round(kl_now, 5),
            "kl_laplace": round(kl_laplace, 5),
            "gate_surge": round(gate_surge, 5),
            "sha_score": sha["sha_score"],
            "sha_action": sha["action"],
            "host_p_max": round(p_max, 5),
        }


def quotient_gate_with_sha_mx(
    lp_host: Any,
    lp_cart: Any,
    lp_base: Any,
    *,
    alpha_max: float = 0.70,
    kl_tau: float = 0.80,
    kl_width: float = 0.40,
    host_conf_damp: float = 0.75,
    sha_damp: float = 0.50,
    local_kept_mass: float = 0.5,
    alarm_threshold: float = 0.55,
) -> tuple[Any, dict[str, Any]]:
    """Fast MLX Aitchison KL-surge gate with live Neural-Sha wrong-cartridge damping."""
    import mlx.core as mx

    lh = lp_host.astype(mx.float32)
    lc = lp_cart.astype(mx.float32)
    lb = lp_base.astype(mx.float32)
    dz = lc - lb
    p_h = mx.exp(lh)
    p_c = mx.exp(lc)

    cart_top_mx = mx.argmax(lc)
    p_hmax_mx = mx.max(p_h)
    p_cmax_mx = mx.max(p_c)
    kl_cb_mx = mx.sum(p_c * dz)
    kl_ch_mx = mx.sum(p_c * (lc - lh))
    kl_hc_mx = mx.sum(p_h * (lh - lc))
    h_on_ctop_mx = p_h[cart_top_mx]
    mx.eval(p_hmax_mx, p_cmax_mx, kl_cb_mx, kl_ch_mx, kl_hc_mx, h_on_ctop_mx)

    p_max = float(p_hmax_mx.item())
    c_max = float(p_cmax_mx.item())
    kl_cb = max(float(kl_cb_mx.item()), 0.0)
    kl_ch = max(float(kl_ch_mx.item()), 0.0)
    kl_hc = max(float(kl_hc_mx.item()), 0.0)
    h_on_ctop = float(h_on_ctop_mx.item())

    local_conf = max(c_max, float(np.clip(local_kept_mass, 0.0, 1.0)))
    asym_shock = max(0.0, kl_ch - kl_cb)
    conflict = p_max * local_conf * (1.0 - math.exp(-0.25 * (asym_shock + 0.5 * kl_hc)))
    sha_score = float(np.clip(conflict * (1.0 - min(1.0, h_on_ctop / 0.08)), 0.0, 1.0))
    sha_action = "page_in_or_fallback" if sha_score >= alarm_threshold else ("damp" if sha_score >= 0.5 * alarm_threshold else "accept")

    gate_surge = 1.0 / (1.0 + math.exp(-(kl_cb - float(kl_tau)) / max(float(kl_width), 1e-6)))
    conf_factor = 1.0 - float(host_conf_damp) * (p_max ** 2) * (1.0 - gate_surge)
    # Apply full Neural-Sha damping on low/moderate KL shocks (wrong mounts, neutral prose),
    # while yielding smoothly on unmistakable >3-nat specialist breakthroughs (e.g. Tarot/foreign facts).
    sha_weight = 1.0 / (1.0 + (kl_cb / 3.0) ** 2)
    sha_factor = 1.0 - float(sha_damp) * sha_score * sha_weight
    alpha_eff = float(alpha_max) * gate_surge * max(0.0, conf_factor) * max(0.0, sha_factor)
    info = {
        "alpha_eff": round(alpha_eff, 5),
        "kl_surge": round(kl_cb, 5),
        "sha_score": round(sha_score, 5),
        "sha_action": sha_action,
        "host_p_max": round(p_max, 5),
    }
    return lh + alpha_eff * dz, info
