# Depends on: __future__, dataclasses, hashlib, math, typing, mlx.core, mlx.nn, numpy, scry.open_set_router_math.
# Provides: Pure-MLX Open-Set Arbitrary-M Abstract Knowledge Router (`ExpertRouteRecord`, `OpenSetRouteDecision`, `extract_loop0_prewrite_tap`, `OpenSetAtlasRouterMLX`) with zero M-indexed trainable params, O(1) hot-plug mount/unmount, contiguous batched Stage-1 scoring, Stage-2 pairwise residual reranking, Dual-Gate NULL abstention, and bit-exact loop-0 request latching.
"""Open-Set Arbitrary-M Abstract Knowledge Router in pure MLX (hot-pluggable, zero M-indexed weights)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Callable, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from scry.open_set_router_math import (
    multiplicity_threshold_z,
    pairwise_residual_rerank,
    species_thresholds_z,
    update_library_null_max,
)


@dataclass
class ExpertRouteRecord:
    """Self-contained immutable routing descriptor for one mounted skill (0 retraining)."""

    name: str
    species: str
    read_basis_np: np.ndarray
    inv_chol_np: np.ndarray | None = None
    proj_mean_np: np.ndarray | None = None
    q_peeled_np: np.ndarray | None = None
    compact_keys_np: np.ndarray | None = None
    tok_null_mean: float = 0.0
    tok_null_p95: float = 1.0
    prompt_null_mean: float = 0.0
    prompt_null_std: float = 1.0
    verify_null_mean: float = 0.0
    verify_null_std: float = 1.0
    cal_prompt_scores_np: np.ndarray | None = None
    descriptor_sha256: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.descriptor_sha256:
            h = hashlib.sha256()
            h.update(f"{self.name}:{self.species}".encode("utf-8"))
            h.update(np.ascontiguousarray(self.read_basis_np, dtype=np.float32).tobytes())
            for arr in (self.inv_chol_np, self.proj_mean_np, self.q_peeled_np, self.compact_keys_np, self.cal_prompt_scores_np):
                if arr is not None:
                    h.update(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
            h.update(np.asarray([self.tok_null_mean, self.tok_null_p95, self.prompt_null_mean, self.prompt_null_std], dtype=np.float64).tobytes())
            self.descriptor_sha256 = h.hexdigest()

    def metadata_bytes(self) -> int:
        nb = 40
        if self.inv_chol_np is not None:
            r = int(self.inv_chol_np.shape[0])
            nb += (r * (r + 1) // 2 + r) * 2
        if self.compact_keys_np is not None:
            nb += int(self.compact_keys_np.size) * 2
        return nb


@dataclass(frozen=True)
class OpenSetRouteDecision:
    """Immutable per-request routing verdict latched across all loops & decode steps."""

    selected_names: tuple[str, ...]
    shortlist: tuple[str, ...]
    top1_z: float
    threshold_z: float
    margin_12: float
    abstained: bool
    scores_z: dict[str, float]
    stage2_detail: dict[str, Any] = field(default_factory=dict)


def _trim_bos(arr: np.ndarray, drop_first: bool = True) -> np.ndarray:
    return arr[1:] if (drop_first and arr.shape[0] > 1) else arr


def extract_loop0_prewrite_tap(model: Any, ids: mx.array) -> tuple[mx.array, mx.array]:
    """Extract bit-exact `(x_pre_norm, hc_0)` at the loop-0 pre-cartridge insertion point."""
    x, v0 = model.embed(ids), None
    for layer in model.prelude:
        x, v0, _ = layer(x, model._cos, model._sin, 0, v0, None)
    x_pre = x
    x_pre_n = model.cart_norm(x_pre)
    h = x + model.prelude_mix * (x_pre - x)
    for layer in model.core:
        h, v0, _ = layer(h, model._cos, model._sin, 0, v0, None)
    hc0 = model.cart_norm(h)
    mx.eval(x_pre_n, hc0)
    return x_pre_n, hc0


class OpenSetAtlasRouterMLX(nn.Module):
    """Arbitrary-M open-set abstract router wrapping any collection of native/compressed MLX experts."""

    def __init__(
        self, d_model: int, *, scoring_mode: str = "covector_whitened_wh", threshold_mode: str = "bonferroni",
        alpha: float = 0.05, fixed_threshold: float = 2.5, use_dual_prominence_gate: bool = True,
        prominence_threshold: float | None = None, shortlist_k: int = 3, max_active: int = 1,
        use_pairwise_rerank: bool = False, pairwise_margin_gate: float = 1.5,
        species_alphas: Mapping[str, float] | None = None, neutral_mean_np: np.ndarray | None = None,
        whitener_inv_sqrt_np: np.ndarray | None = None, whitener_sqrt_cov_np: np.ndarray | None = None,
        q_shared_in: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.d_model, self.scoring_mode, self.threshold_mode = int(d_model), str(scoring_mode), str(threshold_mode)
        self.alpha, self.fixed_threshold = float(alpha), float(fixed_threshold)
        self.use_dual_prominence_gate, self.prominence_threshold = bool(use_dual_prominence_gate), prominence_threshold
        self.shortlist_k, self.max_active = max(1, int(shortlist_k)), max(1, int(max_active))
        self.use_pairwise_rerank, self.pairwise_margin_gate = bool(use_pairwise_rerank), float(pairwise_margin_gate)
        self.species_alphas = dict(species_alphas) if species_alphas is not None else None
        self._neutral_mean_np = None if neutral_mean_np is None else np.asarray(neutral_mean_np, dtype=np.float32).reshape(self.d_model)
        self._whitener_inv_sqrt_np = None if whitener_inv_sqrt_np is None else np.asarray(whitener_inv_sqrt_np, dtype=np.float64)
        self._whitener_sqrt_cov_np = None if whitener_sqrt_cov_np is None else np.asarray(whitener_sqrt_cov_np, dtype=np.float64)
        self.q_shared_in = q_shared_in
        self._names: list[str] = []
        self._records: dict[str, ExpertRouteRecord] = {}
        self._executors: dict[str, Callable[[mx.array, mx.array | None], mx.array]] = {}
        self._bank_dirty = True
        self._w_bank_mx = self._m_bank_mx = None
        self._tok_p95_mx = self._tok_sc_mx = self._p_mu_mx = self._p_sd_mx = self._r_eff_mx = None
        self._running_null_max: np.ndarray | None = None
        self._emp_null_threshold = float(fixed_threshold)
        self._latched_names: tuple[str, ...] | None = None
        self.last_decision: OpenSetRouteDecision | None = None
        self.route_history: list[OpenSetRouteDecision] = []

    @property
    def expert_names(self) -> list[str]: return list(self._names)
    def __len__(self) -> int: return len(self._names)
    def reset_request(self) -> None: self._latched_names = None

    def force_latch(self, names: Sequence[str]) -> None:
        self._latched_names = tuple(str(n) for n in names if str(n) in self._executors)

    def mount_expert(self, record: ExpertRouteRecord, executor: Callable[[mx.array, mx.array | None], mx.array]) -> None:
        nm = record.name
        is_replace = nm in self._records
        if not is_replace: self._names.append(nm)
        self._records[nm], self._executors[nm] = record, executor
        if is_replace:
            self._running_null_max = None
            for k_nm in self._names:
                cs = self._records[k_nm].cal_prompt_scores_np
                if cs is not None:
                    self._running_null_max, self._emp_null_threshold = update_library_null_max(self._running_null_max, cs, alpha=self.alpha)
        elif record.cal_prompt_scores_np is not None:
            self._running_null_max, self._emp_null_threshold = update_library_null_max(self._running_null_max, record.cal_prompt_scores_np, alpha=self.alpha)
        self._bank_dirty = True

    def unmount_expert(self, name: str) -> bool:
        if name not in self._records: return False
        self._names.remove(name); del self._records[name], self._executors[name]
        if self._latched_names is not None and name in self._latched_names:
            self._latched_names = None
        self._running_null_max = None
        for nm in self._names:
            cs = self._records[nm].cal_prompt_scores_np
            if cs is not None:
                self._running_null_max, self._emp_null_threshold = update_library_null_max(self._running_null_max, cs, alpha=self.alpha)
        self._bank_dirty = True
        return True

    def _rebuild_bank_if_dirty(self) -> None:
        if not self._bank_dirty:
            return
        m = len(self._names)
        if m == 0:
            self._w_bank_mx = self._m_bank_mx = None
            self._bank_dirty = False
            return
        r_max = max(int(self._records[nm].read_basis_np.shape[1]) for nm in self._names)
        w_stack = np.zeros((m, self.d_model, r_max), dtype=np.float32)
        m_stack = np.zeros((m, r_max), dtype=np.float32)
        t_p95, t_sc, p_mu, p_sd, r_effs = [], [], [], [], []
        for i, nm in enumerate(self._names):
            rec = self._records[nm]
            p = np.asarray(rec.read_basis_np, dtype=np.float64)
            r = int(p.shape[1])
            r_effs.append(float(max(r, 1)))
            if self.scoring_mode.startswith("covector_whitened") and rec.inv_chol_np is not None:
                ic = np.asarray(rec.inv_chol_np, dtype=np.float64)
                w_stack[i, :, :r] = (p @ ic.T).astype(np.float32)
                if rec.proj_mean_np is not None:
                    m_stack[i, :r] = (ic @ np.asarray(rec.proj_mean_np, dtype=np.float64)).astype(np.float32)
            else:
                w_stack[i, :, :r] = p.astype(np.float32)
                if rec.proj_mean_np is not None:
                    m_stack[i, :r] = np.asarray(rec.proj_mean_np, dtype=np.float32)
            t_p95.append(rec.tok_null_p95)
            t_sc.append(max(rec.tok_null_p95 - rec.tok_null_mean, abs(rec.tok_null_mean), 1e-5))
            p_mu.append(rec.prompt_null_mean)
            p_sd.append(max(rec.prompt_null_std, 1e-5))
        self._w_bank_mx, self._m_bank_mx = mx.array(w_stack), mx.array(m_stack)
        self._tok_p95_mx = mx.array(np.asarray(t_p95, dtype=np.float32))
        self._tok_sc_mx = mx.array(np.asarray(t_sc, dtype=np.float32))
        self._p_mu_mx = mx.array(np.asarray(p_mu, dtype=np.float32))
        self._p_sd_mx = mx.array(np.asarray(p_sd, dtype=np.float32))
        self._r_eff_mx = mx.array(np.asarray(r_effs, dtype=np.float32))
        mx.eval(self._w_bank_mx, self._m_bank_mx, self._tok_p95_mx, self._tok_sc_mx, self._p_mu_mx, self._p_sd_mx, self._r_eff_mx)
        self._bank_dirty = False

    def _current_threshold(self, species: str) -> float:
        if self.threshold_mode == "fixed": return self.fixed_threshold
        if self.threshold_mode == "empirical_max": return self._emp_null_threshold
        if self.species_alphas is not None:
            counts: dict[str, int] = {}
            for nm in self._names:
                counts[self._records[nm].species] = counts.get(self._records[nm].species, 0) + 1
            return species_thresholds_z(counts, self.species_alphas, mode=self.threshold_mode).get(species, self.fixed_threshold)
        return multiplicity_threshold_z(len(self._names), alpha=self.alpha, mode=self.threshold_mode)

    def score_states_stage1(self, hc_f32: mx.array, *, drop_first: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Contiguous batched MLX Stage-1 scoring -> `(raw_scores [M], z_scores [M])`."""
        self._rebuild_bank_if_dirty()
        if not self._names:
            return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        h = hc_f32[0] if hc_f32.ndim == 3 else hc_f32
        if drop_first and int(h.shape[0]) > 1:
            h = h[1:]
        if self.scoring_mode == "raw_subspace_wf":
            hn = h / mx.maximum(mx.sqrt(mx.sum(h * h, axis=-1, keepdims=True)), 1e-6)
            proj = mx.einsum("td,mdr->mtr", hn, self._w_bank_mx)
        else:
            proj = mx.einsum("td,mdr->mtr", h, self._w_bank_mx) - self._m_bank_mx[:, None, :]
        en = mx.sum(proj * proj, axis=-1)
        if self.scoring_mode.endswith("_wf"):
            raw_mx = mx.mean(mx.log1p(mx.maximum(en - self._tok_p95_mx[:, None], 0.0) / self._tok_sc_mx[:, None]), axis=1)
        elif self.scoring_mode.endswith("_wh"):
            rf = self._r_eff_mx[:, None]
            c = 2.0 / (9.0 * rf)
            raw_mx = mx.mean((mx.power(mx.maximum(en / rf, 1e-6), 1.0 / 3.0) - (1.0 - c)) / mx.sqrt(c), axis=1)
        else:
            raw_mx = mx.mean(en, axis=1)
        z_mx = (raw_mx - self._p_mu_mx) / self._p_sd_mx
        mx.eval(raw_mx, z_mx)
        return np.asarray(raw_mx, dtype=np.float64), np.asarray(z_mx, dtype=np.float64)

    def decide_from_tap(self, hc_f32: mx.array, *, drop_first: bool = True) -> OpenSetRouteDecision:
        _, z_sc = self.score_states_stage1(hc_f32, drop_first=drop_first)
        m = len(self._names)
        if m == 0:
            dec = OpenSetRouteDecision((), (), -1e9, self.fixed_threshold, 0.0, True, {})
            self.last_decision = dec
            return dec
        order = np.argsort(-z_sc)
        short_idx = [int(i) for i in order[: min(self.shortlist_k, m)]]
        short_names = tuple(self._names[i] for i in short_idx)
        scores_z = {self._names[i]: round(float(z_sc[i]), 4) for i in order}
        stage2_detail: dict[str, Any] = {}
        if self.use_pairwise_rerank and len(short_idx) >= 2:
            i0, i1 = short_idx[0], short_idx[1]
            if float(z_sc[i0] - z_sc[i1]) < self.pairwise_margin_gate:
                h_np = _trim_bos(np.asarray(hc_f32[0] if hc_f32.ndim == 3 else hc_f32, dtype=np.float64), drop_first)
                z_wh = (h_np - self._neutral_mean_np[None, :]) @ self._whitener_inv_sqrt_np.T if (self._neutral_mean_np is not None and self._whitener_inv_sqrt_np is not None) else (h_np / np.maximum(np.linalg.norm(h_np, axis=1, keepdims=True), 1e-12))
                pr = pairwise_residual_rerank(z_wh, self._records[self._names[i0]].read_basis_np, self._records[self._names[i1]].read_basis_np, whitener_sqrt_cov=self._whitener_sqrt_cov_np)
                stage2_detail["pairwise_i0_i1"] = (self._names[i0], self._names[i1], pr["l_ij"])
                if pr["l_ij"] < 0.0:
                    short_idx[0], short_idx[1] = i1, i0
        top1_i = short_idx[0]
        top1_nm, top1_z = self._names[top1_i], float(z_sc[top1_i])
        top2_z = float(z_sc[short_idx[1]]) if len(short_idx) >= 2 else -1e9
        margin_12 = top1_z - top2_z if len(short_idx) >= 2 else top1_z
        thr = self._current_threshold(self._records[top1_nm].species)
        prom_gap = top1_z - float(np.median(z_sc)) if m >= 3 else top1_z
        prom_fail = bool(self.use_dual_prominence_gate and self.prominence_threshold is not None and m >= 3 and prom_gap < float(self.prominence_threshold))
        if top1_z < thr or prom_fail:
            dec = OpenSetRouteDecision((), short_names, round(top1_z, 4), round(thr, 4), round(margin_12, 4), True, scores_z, stage2_detail)
        else:
            dec = OpenSetRouteDecision((top1_nm,), short_names, round(top1_z, 4), round(thr, 4), round(margin_12, 4), False, scores_z, stage2_detail)
        self.last_decision = dec
        self.route_history.append(dec)
        if len(self.route_history) > 256:
            del self.route_history[:-256]
        return dec

    def route_from_prompt(self, model: Any, prompt_ids: mx.array) -> OpenSetRouteDecision:
        _, hc0 = extract_loop0_prewrite_tap(model, prompt_ids)
        dec = self.decide_from_tap(hc0, drop_first=True)
        self.force_latch(() if dec.abstained else dec.selected_names)
        return dec

    def __call__(self, h: mx.array) -> tuple[mx.array, mx.array]:
        if self._latched_names is None:
            self._latched_names = self.decide_from_tap(h.astype(mx.float32), drop_first=True).selected_names
        if not self._latched_names:
            z = mx.zeros_like(h)
            return z, z
        hx = h.astype(mx.float16)
        q_sh = self.q_shared_in(hx) if self.q_shared_in is not None else None
        total = mx.zeros_like(hx)
        for nm in self._latched_names:
            total = total + self._executors[nm](hx, q_sh)
        out = total.astype(h.dtype)
        return out, out
