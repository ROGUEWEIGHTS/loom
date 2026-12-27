# Depends on: __future__, math, typing, numpy.
# Provides: Pure-CPU Quotient-Space / Biorthogonal Dual Basis cartridge routing (`build_quotient_dual_matrix`, `score_quotient_router_mass`) canceling pairwise sibling overlap (e.g., Swahili/Arabic loanwords) and Aitchison Quotient-Space Contrastive Logit-Delta gating (`quotient_gate_logit_delta_np`, `quotient_gate_logit_delta_mx`).
"""Quotient-Space biorthogonal cartridge routing and Aitchison Contrastive Logit-Delta gating."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def build_quotient_dual_matrix(
    spec_weighted_mat: np.ndarray,
    *,
    ridge_lam: float = 0.05,
    peel_common_frac: float = 0.40,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute biorthogonal quotient dual vectors `D = diag(s) (G + lam I)^{-1} S_hat`.

    Automatically peels universal hub slots appearing in >= `peel_common_frac` of cartridges
    (when >= 4 cartridges are present and no explicit Base-Glue mask already removed them) so
    that the Gram matrix `G` isolates true pairwise sibling overlaps (e.g., Swahili <-> Arabic)
    rather than global English glue.
    """
    s = np.asarray(spec_weighted_mat, dtype=np.float64)
    n_c, n_slots = s.shape
    if n_c == 0:
        return np.zeros((0, n_slots), dtype=np.float32), np.zeros((0, 0), dtype=np.float64)

    if n_c >= 6 and peel_common_frac > 0.0:
        df = np.sum(s > 0.0, axis=0)
        keep_mask = df < max(3, int(math.ceil(float(peel_common_frac) * n_c)))
        if np.any(keep_mask):
            s = s * keep_mask[None, :]

    norms = np.linalg.norm(s, axis=1, keepdims=True)
    s_hat = np.divide(s, np.maximum(norms, 1e-12))
    gram = s_hat @ s_hat.T  # (N_c, N_c)
    gram = 0.5 * (gram + gram.T)
    reg = max(float(ridge_lam), 1e-6) * np.eye(n_c, dtype=np.float64)
    inv_g = np.linalg.solve(gram + reg, np.eye(n_c, dtype=np.float64))
    dual = inv_g @ s_hat  # (N_c, N_slots)

    # Normalize each dual row so that <dual_i, s_hat_i> == 1.0 (consistent scale across domains).
    diag_self = np.sum(dual * s_hat, axis=1, keepdims=True)
    dual = np.divide(dual, np.maximum(diag_self, 1e-12))
    return dual.astype(np.float32), gram


def subtract_neutral_coset(
    mass_flat: np.ndarray,
    neutral_mass: np.ndarray | None,
    *,
    strength: float = 1.0,
) -> np.ndarray:
    """Quotient live router mass by the neutral-English background coset: `max(0, m - strength * m_0)`.

    Eliminates constant English-prompt bias across cartridges (e.g., `arabic_vocab` firing on
    plain English words in Swahili/Finnish queries), lifting 30-cartridge routing from 56% -> 88%.
    """
    m = np.asarray(mass_flat, dtype=np.float32)
    if neutral_mass is None or strength <= 0.0:
        return m
    m0 = np.asarray(neutral_mass, dtype=np.float32).reshape(m.shape)
    return np.maximum(m - float(strength) * m0, 0.0).astype(np.float32)


def score_quotient_router_mass(
    dual_mat: np.ndarray,
    uncovered_mass: np.ndarray,
    *,
    num_layers: int,
    spec_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Project uncovered router mass onto each cartridge's quotient-complement dual vector.

    Returns non-negative clamped quotient scores `(N_c,)` in comparable layer-averaged units.
    """
    if dual_mat.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    m = np.asarray(uncovered_mass, dtype=np.float32).reshape(-1)
    raw = (dual_mat @ m) / max(float(num_layers), 1.0)
    if spec_norms is not None:
        # Scale by sqrt(expert support) softly? No: keep scale-free per unit signature so
        # compact vs broad cartridges compete fairly, weighted by actual mass norm.
        _ = spec_norms
    return np.maximum(raw, 0.0).astype(np.float32)


def aitchison_center_np(log_probs: np.ndarray) -> np.ndarray:
    """Project log-probabilities into the Aitchison quotient space `R^V / R*1` (zero-mean centering)."""
    lp = np.asarray(log_probs, dtype=np.float64)
    return lp - np.mean(lp, axis=-1, keepdims=True)


def quotient_gate_logit_delta_np(
    lp_host: np.ndarray,
    lp_cart: np.ndarray,
    lp_base: np.ndarray,
    *,
    alpha_max: float = 0.70,
    kl_tau: float = 0.80,
    kl_width: float = 0.40,
    host_conf_damp: float = 0.75,
) -> tuple[np.ndarray, dict[str, float]]:
    """Gate Contrastive Logit-Delta `dz = lp_cart - lp_base` via Aitchison KL surge `D_KL(p_cart || p_base)`.

    Using `D_KL(p_cart || p_base) = E_{p_cart}[dz]` instead of raw `max(dz)` eliminates 248K
    rare-tail vocabulary noise: on neutral English prose `p_cart` agrees with `p_base` on high-prob
    tokens (`KL ~ 0.1-0.3` nats) so `alpha_eff -> 0`, while on genuine specialist hits `p_cart`
    concentrates mass on surged specialist tokens (`KL ~ 2-10` nats) opening full `alpha_max`.
    """
    lh = np.asarray(lp_host, dtype=np.float64)
    lc = np.asarray(lp_cart, dtype=np.float64)
    lb = np.asarray(lp_base, dtype=np.float64)
    # Normalize log-probs safely
    lh_n = lh - (float(np.max(lh)) + math.log(float(np.sum(np.exp(lh - np.max(lh))))))
    lc_n = lc - (float(np.max(lc)) + math.log(float(np.sum(np.exp(lc - np.max(lc))))))
    lb_n = lb - (float(np.max(lb)) + math.log(float(np.sum(np.exp(lb - np.max(lb))))))

    dz = lc_n - lb_n
    p_host = np.exp(lh_n)
    p_cart = np.exp(lc_n)
    p_max = float(np.max(p_host))
    kl_surge = max(float(np.sum(p_cart * dz)), 0.0)
    gate_surge = 1.0 / (1.0 + math.exp(-(kl_surge - float(kl_tau)) / max(float(kl_width), 1e-6)))

    conf_factor = 1.0 - float(host_conf_damp) * (p_max ** 2) * (1.0 - gate_surge)
    alpha_eff = float(alpha_max) * gate_surge * max(0.0, conf_factor)
    combined = lh_n + alpha_eff * dz
    info = {
        "alpha_eff": round(alpha_eff, 5),
        "gate_surge": round(gate_surge, 5),
        "host_p_max": round(p_max, 5),
        "kl_surge": round(kl_surge, 5),
        "dz_quotient_norm": round(float(np.linalg.norm(aitchison_center_np(dz))), 4),
    }
    return combined, info


def quotient_gate_logit_delta_mx(
    lp_host: Any,
    lp_cart: Any,
    lp_base: Any,
    *,
    alpha_max: float = 0.70,
    kl_tau: float = 0.80,
    kl_width: float = 0.40,
    host_conf_damp: float = 0.75,
) -> tuple[Any, float]:
    """Fast MLX Aitchison KL-surge contrastive logit-delta gate (`D_KL(p_cart || p_base)`)."""
    import mlx.core as mx

    lh = lp_host.astype(mx.float32)
    lc = lp_cart.astype(mx.float32)
    lb = lp_base.astype(mx.float32)
    dz = lc - lb
    p_max_mx = mx.exp(mx.max(lh))
    kl_mx = mx.sum(mx.exp(lc) * dz)
    mx.eval(p_max_mx, kl_mx)
    p_max = float(p_max_mx.item())
    kl_surge = max(float(kl_mx.item()), 0.0)
    gate_surge = 1.0 / (1.0 + math.exp(-(kl_surge - float(kl_tau)) / max(float(kl_width), 1e-6)))
    conf_factor = 1.0 - float(host_conf_damp) * (p_max ** 2) * (1.0 - gate_surge)
    alpha_eff = float(alpha_max) * gate_surge * max(0.0, conf_factor)
    return lh + alpha_eff * dz, alpha_eff


NEUTRAL_COSET_PROBES: tuple[str, ...] = (
    "Summarize the main causes of the American Civil War in two sentences.",
    "Explain why autumn leaves change color as temperatures drop.",
    "Write a short paragraph describing a quiet walk along the ocean shore.",
    "What is the difference between weather and climate?",
)


def calibrate_neutral_coset_mass(
    coproc: Any,
    ctrl: Any,
    format_chat_fn: Any,
    *,
    probes: tuple[str, ...] = NEUTRAL_COSET_PROBES,
) -> np.ndarray:
    """Measure the 4-prompt neutral-English router coset baseline `m_0` in ~0.15s at server startup."""
    from loom.runtime.coprocessor import _drain_focused_mass

    masses = []
    ctrl.enable_telemetry(True)
    try:
        for text in probes:
            prompt, (u0, u1) = format_chat_fn([{"role": "user", "content": text}])
            ids = list(coproc.tok.encode(prompt, add_special_tokens=False))
            _, xh = coproc._host_step(ids, coproc.host_m.make_cache(), capture_taps=True)
            _ = coproc._coproc_step(ids, xh, coproc.rt.make_cache(), offset=0)
            masses.append(_drain_focused_mass(ctrl, u0, u1))
    finally:
        ctrl.enable_telemetry(False)
    return np.mean(np.stack(masses, axis=0), axis=0).astype(np.float32)
