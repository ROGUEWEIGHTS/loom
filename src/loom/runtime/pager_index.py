# Depends on: __future__, dataclasses, json, pathlib, typing, numpy.
# Provides: Pure-CPU vectorized `.loomcart/` library index (`CartridgeEntry`, `PageCandidate`, `CartridgeLibraryIndex`), router telemetry flattener, static `scry` cross-layer lookahead, and prompt-compiled dynamic expert selector.
"""Pure-CPU `.loomcart/` incidence index, scry lookahead, and dynamic expert compiler."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


from loom.runtime.equivariant_bsd_gate import build_isotypical_router, score_isotypical_router_mass
from loom.runtime.quotient_routing import build_quotient_dual_matrix, score_quotient_router_mass


@dataclass(frozen=True)
class CartridgeEntry:
    """Normalized metadata and slot map for one selectable cartridge."""

    domain_id: str
    path: Path | None
    expert_map: dict[int, tuple[int, ...]]
    discovery_mechanism: str = "unknown"
    is_delta: bool = False
    is_base_glue: bool = False
    delta_of: str | None = None


@dataclass(frozen=True)
class PageCandidate:
    """Per-cartridge router-mass diagnostics for one paging decision."""

    domain_id: str
    raw_kept_mass: float
    marginal_kept_mass: float
    idf_marginal: float
    combined_score: float
    n_distinctive_experts: int


def normalize_expert_map(raw: Mapping[Any, Sequence[int]]) -> dict[int, tuple[int, ...]]:
    """Normalize a JSON or int-keyed expert_map to sorted unique int tuples."""
    out: dict[int, tuple[int, ...]] = {}
    for k, v in raw.items():
        ids = tuple(sorted({int(e) for e in v}))
        if ids:
            out[int(k)] = ids
    return dict(sorted(out.items()))


def _merge_expert_maps(
    a: Mapping[int, Sequence[int]],
    b: Mapping[int, Sequence[int]] | None,
) -> dict[int, tuple[int, ...]]:
    merged: dict[int, set[int]] = {int(k): {int(e) for e in v} for k, v in a.items()}
    if b:
        for k, v in b.items():
            merged.setdefault(int(k), set()).update(int(e) for e in v)
    return {k: tuple(sorted(v)) for k, v in sorted(merged.items()) if v}


def router_probs_to_flat_mass(
    probs_by_layer: Mapping[int, np.ndarray] | Sequence[np.ndarray],
    *,
    layer_start: int,
    num_layers: int,
    num_experts: int,
) -> np.ndarray:
    """Convert per-layer top-k router probs `(T, E)` or `(E,)` into flat slot mass `(L * E,)`."""
    flat = np.zeros((num_layers, num_experts), dtype=np.float32)
    if isinstance(probs_by_layer, Mapping):
        for li, arr in probs_by_layer.items():
            idx = int(li) - layer_start
            if 0 <= idx < num_layers:
                a = np.asarray(arr, dtype=np.float32)
                flat[idx] = a.mean(axis=0) if a.ndim == 2 else a.reshape(num_experts)
    else:
        for idx, arr in enumerate(probs_by_layer):
            if 0 <= idx < num_layers:
                a = np.asarray(arr, dtype=np.float32)
                flat[idx] = a.mean(axis=0) if a.ndim == 2 else a.reshape(num_experts)
    return flat.reshape(-1)


def apply_scry_lookahead(
    mass_flat: np.ndarray,
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    edge_weight: np.ndarray,
    *,
    gamma: float = 0.25,
) -> np.ndarray:
    """Propagate live router mass one hop forward along static `scry` `A_rw_dc`/`A_cf_dc` edges."""
    m = np.asarray(mass_flat, dtype=np.float32).reshape(-1)
    if gamma <= 0.0 or len(edge_src) == 0:
        return m.copy()
    n_slots = m.shape[0]
    src = np.asarray(edge_src, dtype=np.int64)
    dst = np.asarray(edge_dst, dtype=np.int64)
    w = np.asarray(edge_weight, dtype=np.float32)

    out_deg = np.zeros(n_slots, dtype=np.float32)
    np.add.at(out_deg, src, w)
    w_norm = w / np.maximum(out_deg[src], 1e-8)

    prop = np.zeros(n_slots, dtype=np.float32)
    np.add.at(prop, dst, m[src] * w_norm)
    tot_in, tot_prop = float(m.sum()), float(prop.sum())
    if tot_prop > 1e-8 and tot_in > 0.0:
        prop *= tot_in / tot_prop
    return ((1.0 - gamma) * m + gamma * prop).astype(np.float32)


def select_prompt_compiled_experts(
    mass_flat: np.ndarray,
    *,
    layer_start: int,
    num_layers: int,
    num_experts: int,
    budget_k: int,
    pinned_mask: np.ndarray | None = None,
    per_layer_min: int = 0,
    per_layer_max: int | None = None,
) -> tuple[dict[int, list[int]], float, float]:
    """Compile a bespoke per-prompt `expert_map` of top-K uncovered experts for dynamic NVMe paging."""
    m = np.asarray(mass_flat, dtype=np.float32).reshape(num_layers, num_experts)
    pin = (
        np.asarray(pinned_mask, dtype=bool).reshape(num_layers, num_experts)
        if pinned_mask is not None
        else np.zeros((num_layers, num_experts), dtype=bool)
    )
    denom = max(float(num_layers), 1.0)
    base_mass = float(m[pin].sum()) / denom

    uncovered = np.where(pin, -1.0, m)
    chosen = np.zeros((num_layers, num_experts), dtype=bool)
    remaining = max(0, int(budget_k))
    cap = num_experts if per_layer_max is None else int(per_layer_max)
    layer_counts = np.zeros(num_layers, dtype=np.int32)

    if per_layer_min > 0 and remaining > 0:
        floor = min(int(per_layer_min), cap)
        for li in range(num_layers):
            for e in np.argsort(-uncovered[li]):
                if layer_counts[li] >= floor or remaining <= 0 or uncovered[li, e] <= 0.0:
                    break
                chosen[li, e] = True
                uncovered[li, e] = -1.0
                layer_counts[li] += 1
                remaining -= 1

    if remaining > 0:
        flat_unc = uncovered.reshape(-1)
        pos_idx = np.flatnonzero(flat_unc > 0.0)
        if pos_idx.size > 0:
            for slot in pos_idx[np.argsort(-flat_unc[pos_idx])]:
                if remaining <= 0:
                    break
                li, e = divmod(int(slot), num_experts)
                if layer_counts[li] >= cap:
                    continue
                chosen[li, e] = True
                layer_counts[li] += 1
                remaining -= 1

    compiled_mass = float(m[pin | chosen].sum()) / denom
    emap = {
        layer_start + li: [int(e) for e in np.flatnonzero(chosen[li]).tolist()]
        for li in range(num_layers)
        if np.any(chosen[li])
    }
    return emap, base_mass, compiled_mass


class CartridgeLibraryIndex:
    """Vectorized pure-CPU incidence index over N `.loomcart/` packages + optional pinned Base-Glue."""

    def __init__(
        self,
        entries: Sequence[CartridgeEntry],
        *,
        layer_start: int,
        num_layers: int,
        num_experts: int,
        base_glue: CartridgeEntry | None = None,
    ):
        self.layer_start = int(layer_start)
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.n_slots = self.num_layers * self.num_experts
        self.base_glue = base_glue
        self.entries = tuple(entries)
        self.domain_to_idx = {e.domain_id: i for i, e in enumerate(self.entries)}

        self.base_mask = np.zeros(self.n_slots, dtype=bool)
        if base_glue is not None:
            self._fill_mask(self.base_mask, base_glue.expert_map)

        n_c = len(self.entries)
        self.full_mat = np.zeros((n_c, self.n_slots), dtype=np.float32)
        for i, ent in enumerate(self.entries):
            row = np.zeros(self.n_slots, dtype=bool)
            self._fill_mask(row, ent.expert_map)
            self.full_mat[i] = row.astype(np.float32)

        non_base = (~self.base_mask).astype(np.float32)
        self.spec_mat = self.full_mat * non_base[None, :]
        df = self.spec_mat.sum(axis=0)
        # Squared IDF sharpens domain-unique experts (df=1..2) sharply above shared glue hubs (df>=5)
        idf = (np.log((n_c + 1.0) / (df + 1.0)) ** 2).astype(np.float32)
        self.idf_weights = np.maximum(idf, 0.01) * non_base
        self.spec_idf_mat = self.spec_mat * self.idf_weights[None, :]
        self.distinctive_counts = self.spec_mat.sum(axis=1).astype(np.int32)
        self.quotient_dual_mat, self.signature_gram = build_quotient_dual_matrix(self.spec_mat, ridge_lam=0.02)
        lin_idf_mat = self.spec_mat * np.sqrt(np.maximum(self.idf_weights, 0.01))[None, :]
        self.isotypical_mat, self.isotypical_info = build_isotypical_router(
            lin_idf_mat, gamma=0.08, power=0.5, strip_shared_modes=1, positive_cone=True, norm_mode="l1"
        )

    def _fill_mask(self, dst: np.ndarray, emap: Mapping[int, Sequence[int]]) -> None:
        for li, eids in emap.items():
            rel = int(li) - self.layer_start
            if 0 <= rel < self.num_layers:
                base = rel * self.num_experts
                for e in eids:
                    ei = int(e)
                    if 0 <= ei < self.num_experts:
                        dst[base + ei] = True

    @classmethod
    def from_cartridge_dirs(
        cls,
        cart_dirs: Sequence[Path],
        *,
        base_glue_dir: Path | None = None,
        layer_start: int | None = None,
        num_layers: int | None = None,
        num_experts: int | None = None,
    ) -> "CartridgeLibraryIndex":
        """Load `.loomcart/` manifest.json files (standalone or `delta_of`) into a fast paging index."""
        loaded: list[CartridgeEntry] = []
        base_entry: CartridgeEntry | None = None
        all_layers: list[int] = []
        max_expert = -1

        def _parse_dir(cd: Path, force_base: bool = False) -> CartridgeEntry:
            m = json.loads((cd / "manifest.json").read_text(encoding="utf-8"))
            dom = str(m.get("domain_id") or cd.name)
            emap = normalize_expert_map(m.get("expert_map", {}))
            bmap = normalize_expert_map(m.get("base_expert_map", {})) if m.get("base_expert_map") else None
            full_map = _merge_expert_maps(emap, bmap)
            for li, eids in full_map.items():
                all_layers.append(li)
                if eids:
                    nonlocal max_expert
                    max_expert = max(max_expert, max(eids))
            role = str(m.get("cartridge_role", "")).lower()
            is_base = force_base or role == "base_glue" or dom.startswith(("base_glue", "static_base_glue"))
            mech = str(m.get("discovery_mechanism") or m.get("pruning", {}).get("discovery_mechanism") or "unknown")
            return CartridgeEntry(
                domain_id=dom,
                path=cd,
                expert_map=full_map,
                discovery_mechanism=mech,
                is_delta=bool(m.get("delta_of")),
                is_base_glue=is_base,
                delta_of=str(m["delta_of"]) if m.get("delta_of") else None,
            )

        if base_glue_dir is not None:
            base_entry = _parse_dir(Path(base_glue_dir), force_base=True)

        seen_doms: set[str] = set()
        for raw_cd in cart_dirs:
            cd = Path(raw_cd)
            if not (cd / "manifest.json").is_file():
                continue
            ent = _parse_dir(cd)
            if ent.is_base_glue and base_entry is None:
                base_entry = ent
                continue
            if ent.domain_id in seen_doms or (base_entry is not None and ent.domain_id == base_entry.domain_id):
                continue
            seen_doms.add(ent.domain_id)
            loaded.append(ent)

        if not all_layers:
            raise ValueError("No valid cartridge manifests with non-empty expert_map found.")
        l0 = min(all_layers) if layer_start is None else int(layer_start)
        nl = (max(all_layers) - l0 + 1) if num_layers is None else int(num_layers)
        ne = (256 if max_expert < 256 else (512 if max_expert < 512 else max_expert + 1)) if num_experts is None else int(num_experts)
        return cls(loaded, layer_start=l0, num_layers=nl, num_experts=ne, base_glue=base_entry)

    def score_router_mass(
        self,
        mass_flat: np.ndarray,
        *,
        covered_mask: np.ndarray | None = None,
        idf_alpha: float = 0.65,
        quotient_beta: float = 0.0,
        isotypical_beta: float = 0.0,
    ) -> list[PageCandidate]:
        """Score every cartridge by kept mass, IDF gain, and optional quotient or isotypical dual."""
        m = np.asarray(mass_flat, dtype=np.float32).reshape(self.n_slots)
        denom = max(float(self.num_layers), 1.0)
        cov = self.base_mask if covered_mask is None else (self.base_mask | np.asarray(covered_mask, dtype=bool))
        unc = np.where(cov, 0.0, m).astype(np.float32)

        raw_scores = (self.full_mat @ m) / denom
        marg_scores = (self.spec_mat @ unc) / denom
        idf_scores = (self.spec_idf_mat @ unc) / denom
        idf_norm = float(self.idf_weights.max()) if self.idf_weights.size else 1.0
        # Size-normalize across variable --auto-k cartridges (e.g. k=384 vs k=640) so larger k
        # does not get an unearned head start over compact cartridges.
        dc = np.maximum(self.distinctive_counts.astype(np.float32), 1.0)
        size_scale = np.sqrt(dc / max(float(np.median(dc)), 1.0)) if dc.size else np.ones_like(dc)
        base_combined = (idf_alpha * (idf_scores / max(idf_norm, 1e-6)) + (1.0 - idf_alpha) * marg_scores) / size_scale

        combined = base_combined
        ib, qb = float(isotypical_beta), float(quotient_beta)
        if ib > 0.0 and len(self.entries) > 0:
            iso_sc = score_isotypical_router_mass(self.isotypical_mat, unc, num_layers=self.num_layers)
            i_max, b_max = (float(np.max(iso_sc)) if iso_sc.size else 0.0), (float(np.max(combined)) if combined.size else 0.0)
            iso_scaled = iso_sc * (b_max / i_max) if (i_max > 1e-9 and b_max > 0.0) else iso_sc
            combined = (1.0 - ib) * combined + ib * iso_scaled
        elif qb > 0.0 and len(self.entries) > 0:
            q_scores = score_quotient_router_mass(self.quotient_dual_mat, unc, num_layers=self.num_layers)
            q_max, b_max = (float(np.max(q_scores)) if q_scores.size else 0.0), (float(np.max(combined)) if combined.size else 0.0)
            q_scaled = q_scores * (b_max / q_max) if (q_max > 1e-9 and b_max > 0.0) else q_scores
            combined = (1.0 - qb) * combined + qb * q_scaled

        cands = [
            PageCandidate(
                domain_id=self.entries[i].domain_id,
                raw_kept_mass=float(raw_scores[i]),
                marginal_kept_mass=float(marg_scores[i]),
                idf_marginal=float(idf_scores[i]),
                combined_score=float(combined[i]),
                n_distinctive_experts=int(self.distinctive_counts[i]),
            )
            for i in range(len(self.entries))
        ]
        cands.sort(key=lambda c: (-c.combined_score, -c.marginal_kept_mass, c.domain_id))
        return cands

    def select_greedy_stack(
        self,
        mass_flat: np.ndarray,
        *,
        max_active: int = 3,
        idf_alpha: float = 0.65,
        min_marginal_mass: float = 0.015,
    ) -> tuple[list[str], float, float, list[PageCandidate]]:
        """Greedy submodular set-cover over live router probability mass (prevents duplicate topics)."""
        m = np.asarray(mass_flat, dtype=np.float32).reshape(self.n_slots)
        denom = max(float(self.num_layers), 1.0)
        covered = self.base_mask.copy()
        base_mass = float(m[covered].sum()) / denom

        initial_cands = self.score_router_mass(m, covered_mask=covered, idf_alpha=idf_alpha)
        selected: list[str] = []
        chosen_set: set[str] = set()
        for _ in range(max(0, int(max_active))):
            cands = self.score_router_mass(m, covered_mask=covered, idf_alpha=idf_alpha)
            best = next((c for c in cands if c.domain_id not in chosen_set), None)
            if best is None or best.marginal_kept_mass < min_marginal_mass:
                break
            selected.append(best.domain_id)
            chosen_set.add(best.domain_id)
            covered |= self.full_mat[self.domain_to_idx[best.domain_id]] > 0.5

        return selected, base_mass, float(m[covered].sum()) / denom, initial_cands
