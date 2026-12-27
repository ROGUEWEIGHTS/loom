# Depends on: __future__, dataclasses, typing, numpy.
# Provides: Pure-CPU `canonical_loop_height` per-token adaptive early halting (`AdaptiveHaltConfig`, `AdaptiveHaltTrace`, `check_single_token_halt`, `vectorized_halt_step`) matching `scry.cohomological_spectral.canonical_loop_height` to machine precision without learned gates or external runtime dependencies.
"""Pure-CPU canonical-loop-height adaptive early halting for looped Core OS models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdaptiveHaltConfig:
    """Configuration for canonical-loop-height per-token adaptive halting."""

    k_min: int = 2
    k_max: int = 8
    halt_rel_tol: float = 0.06
    max_gamma: float = 0.95

    def __post_init__(self) -> None:
        if self.k_min < 2:
            raise ValueError(f"k_min must be >= 2 for canonical_loop_height, got {self.k_min}")
        if self.k_max < self.k_min:
            raise ValueError(f"k_max ({self.k_max}) must be >= k_min ({self.k_min})")
        if self.halt_rel_tol <= 0.0:
            raise ValueError(f"halt_rel_tol must be > 0, got {self.halt_rel_tol}")
        if not (0.0 < self.max_gamma < 1.0):
            raise ValueError(f"max_gamma must lie in (0, 1), got {self.max_gamma}")


@dataclass(frozen=True)
class AdaptiveHaltTrace:
    """Per-call telemetry describing where each token halted under canonical_loop_height."""

    mean_loops: float
    min_loops: int
    max_loops: int
    per_token_loops: tuple[int, ...]
    per_token_rel_dist: tuple[float, ...]
    per_token_gamma: tuple[float, ...]


def vectorized_halt_step(
    trajectories: np.ndarray,
    cfg: AdaptiveHaltConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized canonical_loop_height halting over `(K+1, N, D)` token trajectories."""
    traj = np.asarray(trajectories, dtype=np.float64)
    if traj.ndim != 3:
        raise ValueError(f"Expected (K+1, N, D) array, got {traj.shape}")
    k_cur, n_tok = traj.shape[0] - 1, traj.shape[1]
    if k_cur < cfg.k_min:
        return (
            np.zeros(n_tok, dtype=bool),
            np.ones(n_tok, dtype=np.float64),
            np.ones(n_tok, dtype=np.float64),
        )

    diffs = traj[1:] - traj[:-1]  # (K, N, D)
    step_norms = np.linalg.norm(diffs, axis=-1)  # (K, N)

    prev_norms = step_norms[:-1]  # (K-1, N)
    curr_norms = step_norms[1:]  # (K-1, N)
    valid = prev_norms > 1e-15
    ratios = np.where(valid, curr_norms / np.where(valid, prev_norms, 1.0), np.nan)

    has_ratio = np.any(valid, axis=0)
    med_ratios = np.full(n_tok, 0.5, dtype=np.float64)
    if np.any(has_ratio):
        med_ratios[has_ratio] = np.nanmedian(ratios[:, has_ratio], axis=0)
    g_est = np.clip(med_ratios, 1e-4, 0.999)
    contractive = np.where(has_ratio, med_ratios < 1.0, g_est < 1.0)

    extrap_mask = (g_est < 0.98) & (~has_ratio | (med_ratios < 0.98))
    coeff = np.where(extrap_mask, g_est / np.maximum(1.0 - g_est, 1e-12), 0.0)
    h_star = traj[-1] + coeff[:, None] * diffs[-1]

    d0_sq = np.sum((traj[0] - h_star) ** 2, axis=-1)
    dk_sq = np.sum((traj[-1] - h_star) ** 2, axis=-1)
    d0 = np.sqrt(np.maximum(d0_sq, 1e-30))
    rel_now = np.sqrt(np.maximum(dk_sq, 0.0)) / d0

    should_halt = contractive & extrap_mask & (g_est < cfg.max_gamma) & (rel_now <= cfg.halt_rel_tol)
    return should_halt, rel_now, g_est


def check_single_token_halt(
    trajectory: np.ndarray,
    cfg: AdaptiveHaltConfig,
) -> tuple[bool, float, float]:
    """Evaluate canonical_loop_height halting on a single token trajectory `(K+1, D)`."""
    arr = np.asarray(trajectory, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected (K+1, D) array, got {arr.shape}")
    sh, rel, gam = vectorized_halt_step(arr[:, None, :], cfg)
    return bool(sh[0]), float(rel[0]), float(gam[0])
