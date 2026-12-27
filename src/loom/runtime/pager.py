# Depends on: __future__, dataclasses, pathlib, numpy, loom.runtime.pager_index.
# Provides: Stateful virtual-memory `CartridgePager` and `PageDecision` (EMA router smoothing + LRU anti-thrashing hysteresis) re-exporting `pager_index` primitives.
"""Stateful virtual-memory Cartridge Bay manager with EMA smoothing and anti-thrashing hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from loom.runtime.pager_index import (
    CartridgeEntry,
    CartridgeLibraryIndex,
    PageCandidate,
    apply_scry_lookahead,
    normalize_expert_map,
    router_probs_to_flat_mass,
    select_prompt_compiled_experts,
)
from loom.runtime.quotient_routing import subtract_neutral_coset

__all__ = [
    "CartridgeEntry",
    "CartridgeLibraryIndex",
    "CartridgePager",
    "PageCandidate",
    "PageDecision",
    "apply_scry_lookahead",
    "normalize_expert_map",
    "router_probs_to_flat_mass",
    "select_prompt_compiled_experts",
]


@dataclass(frozen=True)
class PageDecision:
    """Immutable decision returned by `CartridgePager.observe()`."""

    step: int
    active_domains: tuple[str, ...]
    active_paths: tuple[Path, ...]
    mounted: tuple[str, ...]
    evicted: tuple[str, ...]
    changed: bool
    base_kept_mass: float
    total_kept_mass: float
    marginal_gain: float
    top_candidates: tuple[PageCandidate, ...]


class CartridgePager:
    """Stateful virtual-memory Cartridge Bay manager with EMA smoothing and anti-thrashing hysteresis."""

    def __init__(
        self,
        index: CartridgeLibraryIndex,
        *,
        max_active: int = 3,
        ema_decay: float = 0.70,
        idf_alpha: float = 0.65,
        mount_threshold: float = 0.020,
        evict_threshold: float = 0.006,
        swap_margin: float = 0.012,
        min_hold_steps: int = 2,
        secondary_ratio: float = 0.0,
        quotient_beta: float = 0.0,
        isotypical_beta: float = 0.0,
        neutral_mass: np.ndarray | None = None,
        neutral_strength: float = 1.0,
    ):
        self.index = index
        self.max_active = max(1, int(max_active))
        self.ema_decay = float(ema_decay)
        self.idf_alpha = float(idf_alpha)
        self.mount_threshold = float(mount_threshold)
        self.evict_threshold = float(evict_threshold)
        self.swap_margin = float(swap_margin)
        self.min_hold_steps = max(0, int(min_hold_steps))
        self.secondary_ratio = float(secondary_ratio)
        self.quotient_beta = float(quotient_beta)
        self.isotypical_beta = float(isotypical_beta)
        self._neutral_mass: np.ndarray | None = (
            np.asarray(neutral_mass, dtype=np.float32).reshape(index.n_slots) if neutral_mass is not None else None
        )
        self.neutral_strength = float(neutral_strength)

        self._step = 0
        self._ema_mass: np.ndarray | None = None
        self._active: list[str] = []
        self._mounted_at: dict[str, int] = {}

    def set_neutral_baseline(self, neutral_mass: np.ndarray | None, *, strength: float = 1.0) -> None:
        """Install or clear the neutral-English router coset baseline `m_0` for coset-quotient routing."""
        self._neutral_mass = (
            np.asarray(neutral_mass, dtype=np.float32).reshape(self.index.n_slots) if neutral_mass is not None else None
        )
        self.neutral_strength = float(strength)

    @property
    def active_domains(self) -> tuple[str, ...]:
        return tuple(self._active)

    def reset(self) -> None:
        self._step = 0
        self._ema_mass = None
        self._active = []
        self._mounted_at = {}

    def _active_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []
        if self.index.base_glue is not None and self.index.base_glue.path is not None:
            paths.append(self.index.base_glue.path)
        for dom in self._active:
            p = self.index.entries[self.index.domain_to_idx[dom]].path
            if p is not None:
                paths.append(p)
        return tuple(paths)

    def _covered_mask(self, exclude: str | None = None) -> np.ndarray:
        cov = self.index.base_mask.copy()
        for dom in self._active:
            if dom != exclude:
                cov |= self.index.full_mat[self.index.domain_to_idx[dom]] > 0.5
        return cov

    def _total_kept_mass(self, m: np.ndarray) -> tuple[float, float]:
        denom = max(float(self.index.num_layers), 1.0)
        base_mass = float(m[self.index.base_mask].sum()) / denom
        total_mass = float(m[self._covered_mask()].sum()) / denom
        return base_mass, total_mass

    def observe(
        self,
        mass_flat: np.ndarray,
        *,
        is_prefill: bool = False,
        top_n_report: int = 5,
    ) -> PageDecision:
        """Update EMA router telemetry and return an anti-thrashing mount/evict decision."""
        self._step += 1
        cur = np.asarray(mass_flat, dtype=np.float32).reshape(self.index.n_slots)
        if self._ema_mass is None or is_prefill:
            self._ema_mass = cur.copy()
        else:
            self._ema_mass = self.ema_decay * self._ema_mass + (1.0 - self.ema_decay) * cur
        m = self._ema_mass
        m_score = subtract_neutral_coset(m, self._neutral_mass, strength=self.neutral_strength)

        prev_active = list(self._active)
        cands = self.index.score_router_mass(
            m_score, idf_alpha=self.idf_alpha, quotient_beta=self.quotient_beta, isotypical_beta=self.isotypical_beta
        )
        by_dom = {c.domain_id: c for c in cands}
        top_score = cands[0].combined_score if cands else 0.0

        # On a fresh prompt prefill, select cleanly from #1 down (never let a prior-turn #2 block the new #1!)
        if is_prefill and self.secondary_ratio > 0.0:
            self._active = []
            self._mounted_at = {}

        kept: list[str] = []
        for dom in self._active:
            age = self._step - self._mounted_at.get(dom, 0)
            if age >= self.min_hold_steps and by_dom[dom].marginal_kept_mass < self.evict_threshold:
                self._mounted_at.pop(dom, None)
            else:
                kept.append(dom)
        self._active = kept

        while len(self._active) < self.max_active:
            step_cands = self.index.score_router_mass(
                m_score,
                covered_mask=self._covered_mask(),
                idf_alpha=self.idf_alpha,
                quotient_beta=self.quotient_beta,
                isotypical_beta=self.isotypical_beta,
            )
            best = next((c for c in step_cands if c.domain_id not in self._active), None)
            if best is None or best.marginal_kept_mass < self.mount_threshold:
                break
            if self._active and self.secondary_ratio > 0.0 and best.combined_score < self.secondary_ratio * top_score:
                break
            self._active.append(best.domain_id)
            self._mounted_at[best.domain_id] = self._step

        evictable = [d for d in self._active if (self._step - self._mounted_at.get(d, 0)) >= self.min_hold_steps]
        if len(self._active) == self.max_active and evictable:
            weakest = min(evictable, key=lambda d: (by_dom[d].combined_score, by_dom[d].marginal_kept_mass))
            re_cands = self.index.score_router_mass(
                m_score,
                covered_mask=self._covered_mask(exclude=weakest),
                idf_alpha=self.idf_alpha,
                quotient_beta=self.quotient_beta,
                isotypical_beta=self.isotypical_beta,
            )
            re_by_dom = {c.domain_id: c for c in re_cands}
            challenger = next((c for c in re_cands if c.domain_id not in self._active), None)
            if (
                challenger is not None
                and challenger.marginal_kept_mass >= self.mount_threshold
                and challenger.combined_score >= re_by_dom[weakest].combined_score + self.swap_margin
            ):
                self._active.remove(weakest)
                self._mounted_at.pop(weakest, None)
                self._active.append(challenger.domain_id)
                self._mounted_at[challenger.domain_id] = self._step

        mounted = tuple(d for d in self._active if d not in prev_active)
        evicted = tuple(d for d in prev_active if d not in self._active)
        base_mass, total_mass = self._total_kept_mass(m)
        return PageDecision(
            step=self._step,
            active_domains=tuple(self._active),
            active_paths=self._active_paths(),
            mounted=mounted,
            evicted=evicted,
            changed=bool(mounted or evicted),
            base_kept_mass=base_mass,
            total_kept_mass=total_mass,
            marginal_gain=total_mass - base_mass,
            top_candidates=tuple(cands[:top_n_report]),
        )
