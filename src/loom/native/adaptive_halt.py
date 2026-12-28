# Depends on: __future__, dataclasses, numpy.
# Provides: Pure-CPU per-token adaptive early halting (`AdaptiveHaltConfig`, `AdaptiveHaltTrace`, `check_single_token_halt`, `vectorized_halt_step`, `check_confidence_halt_step`) supporting canonical-loop-height, self-confidence (`pmax+stable_steps`), and hybrid modes without learned gates or GPU imports.
"""Pure-CPU adaptive early halting for looped Core OS models (canonical, self-confidence, hybrid)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdaptiveHaltConfig:
    """Configuration for canonical-loop-height, self-confidence (pmax+stable2), or hybrid dynamic looping."""

    k_min: int = 2
    k_max: int = 8
    halt_rel_tol: float = 0.06
    max_gamma: float = 0.95
    min_align: float = 0.85
    max_rot_angle: float | None = None
    step_rel_tol: float | None = None
    halt_mode: str = "canonical"
    pmax_thr: float = 0.45
    stable_steps: int = 2

    def __post_init__(self) -> None:
        if self.k_min < 2:
            raise ValueError(f"k_min must be >= 2 for adaptive halting, got {self.k_min}")
        if self.k_max < self.k_min:
            raise ValueError(f"k_max ({self.k_max}) must be >= k_min ({self.k_min})")
        if self.halt_rel_tol <= 0.0:
            raise ValueError(f"halt_rel_tol must be > 0, got {self.halt_rel_tol}")
        if not (0.0 < self.max_gamma < 1.0):
            raise ValueError(f"max_gamma must lie in (0, 1), got {self.max_gamma}")
        if self.max_rot_angle is not None and self.max_rot_angle <= 0.0:
            raise ValueError(f"max_rot_angle must be > 0, got {self.max_rot_angle}")
        if self.step_rel_tol is not None and self.step_rel_tol <= 0.0:
            raise ValueError(f"step_rel_tol must be > 0, got {self.step_rel_tol}")
        if self.halt_mode not in ("canonical", "self_confidence", "hybrid"):
            raise ValueError(f"Invalid halt_mode={self.halt_mode!r}")
        if not (0.0 < self.pmax_thr <= 1.0) or self.stable_steps < 1:
            raise ValueError(f"Invalid pmax_thr={self.pmax_thr} or stable_steps={self.stable_steps}")


@dataclass(frozen=True)
class AdaptiveHaltTrace:
    """Per-call telemetry describing where each token halted (+ optional v1.2 rotation angle)."""

    mean_loops: float
    min_loops: int
    max_loops: int
    per_token_loops: tuple[int, ...]
    per_token_rel_dist: tuple[float, ...]
    per_token_gamma: tuple[float, ...]
    per_token_rot_angle: tuple[float, ...] = ()


def vectorized_halt_step(
    trajectories: np.ndarray,
    cfg: AdaptiveHaltConfig,
    *,
    rot_angles: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized canonical_loop_height halting over `(K+1, N, D)` token trajectories.

    Uses signed contraction with collinearity guard (`align >= min_align`) plus optional
    v1.2 Cartan-Dieudonne rotation-angle (`max_rot_angle`) and step-norm (`step_rel_tol`) guards.
    """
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
    zero_motion = np.max(step_norms, axis=0) <= 1e-15

    prev_norms = step_norms[:-1]  # (K-1, N)
    curr_norms = step_norms[1:]  # (K-1, N)
    valid = prev_norms > 1e-15
    valid_both = valid & (curr_norms > 1e-15)

    ratios = np.where(valid, curr_norms / np.where(valid, prev_norms, 1.0), np.nan)
    dots = np.sum(diffs[1:] * diffs[:-1], axis=-1)
    signed_a = np.where(valid, dots / np.where(valid, prev_norms ** 2, 1.0), np.nan)
    aligns = np.where(valid_both, np.abs(dots) / np.where(valid_both, curr_norms * prev_norms, 1.0), np.nan)

    has_ratio = np.any(valid, axis=0)
    has_align = np.any(valid_both, axis=0)
    raw_g = np.full(n_tok, 0.5, dtype=np.float64)
    a_est = np.full(n_tok, 0.5, dtype=np.float64)
    med_align = np.ones(n_tok, dtype=np.float64)
    if np.any(has_ratio):
        raw_g[has_ratio] = np.nanmedian(ratios[:, has_ratio], axis=0)
        a_est[has_ratio] = np.nanmedian(signed_a[:, has_ratio], axis=0)
    if np.any(has_align):
        med_align[has_align] = np.nanmedian(aligns[:, has_align], axis=0)
    raw_g = np.where(zero_motion, 0.0, raw_g)
    a_est = np.where(zero_motion, 0.0, a_est)

    contractive = raw_g < 1.0
    extrap_ok = contractive & (np.abs(a_est) < 0.98) & (med_align >= cfg.min_align)
    coeff = np.where(extrap_ok, a_est / np.where(extrap_ok, 1.0 - a_est, 1.0), 0.0)
    h_star = traj[-1] + coeff[:, None] * diffs[-1]

    d0_sq = np.sum((traj[0] - h_star) ** 2, axis=-1)
    dk_sq = np.sum((traj[-1] - h_star) ** 2, axis=-1)
    d0 = np.sqrt(np.maximum(d0_sq, 1e-30))
    rel_now = np.where(zero_motion, 0.0, np.where(extrap_ok, np.sqrt(np.maximum(dk_sq, 0.0)) / d0, 1.0))

    should_halt = zero_motion | (extrap_ok & (raw_g < cfg.max_gamma) & (rel_now <= cfg.halt_rel_tol))
    if cfg.step_rel_tol is not None:
        state_norms = np.maximum(np.linalg.norm(traj[-2], axis=-1), 1e-12)
        step_rel = step_norms[-1] / state_norms
        step_hit = step_rel <= cfg.step_rel_tol
        rel_now = np.where(step_hit & (~should_halt), step_rel, rel_now)
        should_halt = should_halt | step_hit
    if cfg.max_rot_angle is not None and rot_angles is not None:
        rot_ok = np.asarray(rot_angles, dtype=np.float64).reshape(n_tok) <= cfg.max_rot_angle
        should_halt = should_halt & rot_ok
    return should_halt, rel_now, raw_g


def check_single_token_halt(
    trajectory: np.ndarray,
    cfg: AdaptiveHaltConfig,
    *,
    rot_angle: float | None = None,
) -> tuple[bool, float, float]:
    """Evaluate canonical_loop_height halting on a single token trajectory `(K+1, D)`."""
    arr = np.asarray(trajectory, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected (K+1, D) array, got {arr.shape}")
    rot_arr = None if rot_angle is None else np.array([float(rot_angle)], dtype=np.float64)
    sh, rel, gam = vectorized_halt_step(arr[:, None, :], cfg, rot_angles=rot_arr)
    return bool(sh[0]), float(rel[0]), float(gam[0])


def check_confidence_halt_step(
    top1_ids: np.ndarray,
    pmax: np.ndarray,
    prev_top1: np.ndarray | None,
    stable_counts: np.ndarray,
    cfg: AdaptiveHaltConfig,
    *,
    k_cur: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-CPU self-confidence halting: halt once top-1 stays unchanged for `stable_steps` with `pmax >= pmax_thr`."""
    t1 = np.asarray(top1_ids, dtype=np.int64).reshape(-1)
    pm = np.asarray(pmax, dtype=np.float64).reshape(-1)
    if prev_top1 is None:
        new_counts = np.ones_like(stable_counts)
    else:
        same = t1 == np.asarray(prev_top1, dtype=np.int64).reshape(-1)
        new_counts = np.where(same, stable_counts + 1, 1)
    should_halt = (k_cur >= cfg.k_min) & (new_counts >= cfg.stable_steps) & (pm >= cfg.pmax_thr)
    return should_halt, new_counts
