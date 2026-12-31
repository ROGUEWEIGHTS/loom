# Depends on: __future__, dataclasses, typing, numpy.
# Provides: Pure-CPU Weber-Fechner log-compressed Neutral-Coset 3D SwiGLU Write-Energy native cartridge router (`CartridgeEnergyBaseline`, `NativeRouteDecision`, `fit_energy_baseline`, `score_energy_surge`, `select_active_cartridges`, `NativeCartridgeRouter`) preventing cross-cartridge crosstalk on LoomVResLoopMLX with zero prompt templates or extra trained weights.
"""Pure-CPU Weber-Fechner Neutral-Coset 3D SwiGLU Write-Energy router for native LoomVResLoopMLX cartridges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

DEFAULT_NEUTRAL_PROBES: tuple[str, ...] = (
    "Summarize the main causes of the American Civil War in two sentences.",
    "Explain why autumn leaves change color as temperatures drop.",
    "Write a short paragraph describing a quiet walk along the ocean shore.",
    "What is the difference between weather and climate?",
)


@dataclass(frozen=True)
class CartridgeEnergyBaseline:
    """Neutral-English resting 3D SwiGLU write-norm statistics for one native cartridge."""

    mean: float
    p95: float


@dataclass(frozen=True)
class NativeRouteDecision:
    """Result of routing mounted native cartridges on a prompt prefill."""

    active_names: tuple[str, ...]
    scores: dict[str, float]


def _drop_bos(token_energies: np.ndarray) -> np.ndarray:
    arr = np.asarray(token_energies, dtype=np.float32).reshape(-1)
    return arr[1:] if arr.size > 1 else arr[:0]


def fit_energy_baseline(energy_sequences: Sequence[np.ndarray]) -> CartridgeEnergyBaseline:
    """Fit neutral-coset `(mean, p95)` write-energy baseline from non-BOS tokens across neutral probes."""
    chunks = [_drop_bos(seq) for seq in energy_sequences if np.asarray(seq).size > 1]
    if not chunks:
        return CartridgeEnergyBaseline(mean=1.0, p95=1.0)
    flat = np.concatenate(chunks, axis=0)
    return CartridgeEnergyBaseline(
        mean=max(float(np.mean(flat)), 1e-5),
        p95=float(np.percentile(flat, 95)),
    )


def score_energy_surge(token_energies: np.ndarray, baseline: CartridgeEnergyBaseline) -> float:
    """Compute Weber-Fechner log-compressed Neutral-Coset 3D SwiGLU Write-Energy Surge.

    Uses `mean(log1p(max(E - p95, 0) / max(p95 - mean, mean, 1e-5)))` over non-BOS tokens so
    broad multi-doc cartridges and sparse distilled cartridges share one bounded scale, preventing
    single-token suffix spikes from hijacking top-1 routing. Prompts with <= 1 token have no
    non-BOS tokens to compare against the neutral baseline and return 0.0.
    """
    vals = _drop_bos(token_energies)
    if vals.size == 0:
        return 0.0
    scale = max(float(baseline.p95) - float(baseline.mean), float(baseline.mean), 1e-5)
    excess = np.maximum(vals - float(baseline.p95), 0.0) / scale
    return float(np.mean(np.log1p(excess)))


def select_active_cartridges(
    scores: Mapping[str, float],
    *,
    max_active: int = 1,
    surge_threshold: float = 0.25,
    secondary_ratio: float = 0.55,
) -> NativeRouteDecision:
    """Select up to `max_active` cartridges clearing `surge_threshold` and `secondary_ratio * top1`."""
    ranked = sorted(((float(v), str(k)) for k, v in scores.items()), key=lambda t: (-t[0], t[1]))
    rounded = {k: round(v, 4) for v, k in ranked}
    if not ranked or max_active <= 0:
        return NativeRouteDecision(active_names=(), scores=rounded)
    top_score, top_name = ranked[0]
    if top_score < float(surge_threshold):
        return NativeRouteDecision(active_names=(), scores=rounded)
    chosen = [top_name]
    min_sec = max(float(surge_threshold), float(secondary_ratio) * top_score)
    for sc, name in ranked[1:]:
        if len(chosen) >= int(max_active):
            break
        if sc >= min_sec:
            chosen.append(name)
    return NativeRouteDecision(active_names=tuple(chosen), scores=rounded)


class NativeCartridgeRouter:
    """Pure-CPU inline router state selecting active native cartridges from loop-0 write energies."""

    def __init__(
        self,
        *,
        max_active: int = 1,
        surge_threshold: float = 0.25,
        secondary_ratio: float = 0.55,
        min_non_bos_tokens: int = 5,
        probes: Sequence[str] = DEFAULT_NEUTRAL_PROBES,
        pinned: Sequence[str] = (),
    ) -> None:
        self.max_active = max(1, int(max_active))
        self.surge_threshold = float(surge_threshold)
        self.secondary_ratio = float(secondary_ratio)
        self.min_non_bos_tokens = max(1, int(min_non_bos_tokens))
        self.probes = tuple(probes)
        self.pinned: set[str] = set(pinned)
        self.baselines: dict[str, CartridgeEnergyBaseline] = {}
        self.last_decision: NativeRouteDecision | None = None

    def set_baseline(self, name: str, energy_sequences: Sequence[np.ndarray]) -> CartridgeEnergyBaseline:
        base = fit_energy_baseline(energy_sequences)
        self.baselines[name] = base
        return base

    def route_from_energies(self, energies_by_name: Mapping[str, np.ndarray]) -> NativeRouteDecision:
        """Score loop-0 write energies against calibrated neutral baselines, preserving pinned drivers."""
        pinned_present = tuple(n for n in sorted(self.pinned) if n in energies_by_name)
        scores: dict[str, float] = {}
        routable: dict[str, float] = {}
        for name, en in energies_by_name.items():
            base = self.baselines.get(name, CartridgeEnergyBaseline(mean=1.0, p95=0.0))
            n_non_bos = int(_drop_bos(en).size)
            sc = score_energy_surge(en, base)
            scores[name] = round(sc, 4)
            if name not in self.pinned and n_non_bos >= self.min_non_bos_tokens:
                routable[name] = sc
        sub = select_active_cartridges(
            routable,
            max_active=self.max_active,
            surge_threshold=self.surge_threshold,
            secondary_ratio=self.secondary_ratio,
        )
        dec = NativeRouteDecision(active_names=pinned_present + sub.active_names, scores=scores)
        self.last_decision = dec
        return dec
