# Depends on: __future__, dataclasses, math, typing, mlx.core, mlx.nn, numpy, scry.open_set_router_math, loom.native.open_set_router.
# Provides: Stage-1/Stage-2 extensions for `OpenSetAtlasRouterMLX` (`NoveltyGateConfig`, `evaluate_shortlist_novelty`, `CompactKeyPrefilterMLX`, `ThreeSpeciesDecision`, `ThreeSpeciesTieredRouterMLX`) implementing serialized FP16 128D/256D neutral-PCA prefiltering, consistent whitened-peeled shortlist-exclusive novelty gating, and trusted 3-species tiered execution.
"""Stage-1 compact PCA-key prefilter, Stage-2 whitened-peeled novelty gate, and live 3-species tiered router."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from loom.native.open_set_router import extract_loop0_prewrite_tap
from scry.open_set_router_math import (
    multiplicity_threshold_z,
    shortlist_exclusive_novelty,
)


@dataclass(frozen=True)
class NoveltyGateConfig:
    """Consistent whitened-peeled Stage-2 shortlist-exclusive novelty gate (O(1) in M)."""

    metric: str
    threshold: float
    q_b_np: np.ndarray
    inv_sqrt_cov_np: np.ndarray
    neutral_mean_np: np.ndarray
    d_peel: int
    n_peers: int = 2
    mode: str = "soft"
    trace_floor: float = 0.5


def evaluate_shortlist_novelty(
    hc_f32: mx.array, q_winner: np.ndarray, q_peers: Sequence[np.ndarray], cfg: NoveltyGateConfig, *, drop_first: bool = True,
) -> dict[str, Any]:
    """Compute Stage-2 consistent whitened-peeled novelty metrics on loop-0 tap states."""
    h_np = np.asarray(hc_f32[0] if hc_f32.ndim == 3 else hc_f32, dtype=np.float64)
    if drop_first and h_np.shape[0] > 1:
        h_np = h_np[1:]
    z_wh = (h_np - cfg.neutral_mean_np[None, :]) @ cfg.inv_sqrt_cov_np.T
    z_peel = z_wh - (z_wh @ cfg.q_b_np) @ cfg.q_b_np.T
    out = shortlist_exclusive_novelty(z_peel, q_winner, q_peers, d_peel=cfg.d_peel, mode=cfg.mode, trace_floor=cfg.trace_floor)
    score = float(out[cfg.metric])
    return {**out, "novelty_metric": cfg.metric, "novelty_score": round(score, 6), "novelty_passed": bool(score >= cfg.threshold)}


class CompactKeyPrefilterMLX:
    """Serialized FP16 compact neutral-PCA key prefilter (`128D`/`256D` x `r_key`) for arbitrary-M Stage-1."""

    def __init__(self, query_proj_np: np.ndarray, neutral_mean_np: np.ndarray, r_key: int = 8) -> None:
        self.d_model, self.d_key, self.r_key = int(query_proj_np.shape[0]), int(query_proj_np.shape[1]), int(r_key)
        self._query_proj_mx = mx.array(np.asarray(query_proj_np, dtype=np.float32))
        self._mean_mx = mx.array(np.asarray(neutral_mean_np, dtype=np.float32).reshape(self.d_model))
        self._names: list[str] = []
        self._keys_fp16: list[np.ndarray] = []
        self._mu_list: list[float] = []
        self._sd_list: list[float] = []
        self._dirty = True
        self._k_bank_mx = self._mu_mx = self._sd_mx = None

    def add_expert(self, name: str, key_mat_np: np.ndarray, cal_mean: float, cal_std: float) -> None:
        k_fp16 = np.ascontiguousarray(key_mat_np, dtype=np.float16)
        if k_fp16.shape != (self.d_key, self.r_key):
            raise ValueError(f"Expected key shape {(self.d_key, self.r_key)}, got {k_fp16.shape}")
        self._names.append(str(name))
        self._keys_fp16.append(k_fp16)
        self._mu_list.append(float(cal_mean))
        self._sd_list.append(max(float(cal_std), 1e-6))
        self._dirty = True

    def key_bytes_per_expert(self) -> int:
        return int(self.d_key * self.r_key * 2 + 8)

    def _sync(self) -> None:
        if not self._dirty or not self._names:
            return
        self._k_bank_mx = mx.array(np.stack(self._keys_fp16, axis=0), dtype=mx.float16)
        self._mu_mx = mx.array(np.asarray(self._mu_list, dtype=np.float32))
        self._sd_mx = mx.array(np.asarray(self._sd_list, dtype=np.float32))
        mx.eval(self._k_bank_mx, self._mu_mx, self._sd_mx)
        self._dirty = False

    def shortlist(self, hc_f32: mx.array, k1: int = 16, *, drop_first: bool = True) -> tuple[list[int], np.ndarray]:
        self._sync()
        if not self._names or self._k_bank_mx is None:
            return [], np.zeros((0,), dtype=np.float64)
        h = hc_f32[0] if hc_f32.ndim == 3 else hc_f32
        if drop_first and int(h.shape[0]) > 1:
            h = h[1:]
        q = ((h - self._mean_mx[None, :]) @ self._query_proj_mx).astype(mx.float16)
        proj = mx.einsum("td,mdr->mtr", q, self._k_bank_mx).astype(mx.float32)
        en = mx.sum(proj * proj, axis=-1)
        rf = float(self.r_key)
        c = 2.0 / (9.0 * rf)
        wh = mx.mean((mx.power(mx.maximum(en / rf, 1e-6), 1.0 / 3.0) - (1.0 - c)) / math.sqrt(c), axis=1)
        z_mx = (wh - self._mu_mx) / self._sd_mx
        mx.eval(z_mx)
        z_np = np.asarray(z_mx, dtype=np.float64)
        order = np.argsort(-z_np)[: min(int(k1), len(self._names))]
        return [int(i) for i in order], z_np


@dataclass(frozen=True)
class ThreeSpeciesDecision:
    """Explicit 3-species routing verdict separating specialist, broad fallback, chat mode, and final NULL."""

    species_verdict: str
    selected_names: tuple[str, ...]
    specialist_top1: str | None
    specialist_z: float
    specialist_abstain_reason: str | None
    broad_top1: str | None
    broad_z: float
    novelty_detail: dict[str, Any]


class ThreeSpeciesTieredRouterMLX(nn.Module):
    """Live end-to-end 3-species MLX dispatcher (trusted chat_mode + Specialist Novelty + Broad Override/Fallback + NULL)."""

    def __init__(
        self, specialist_router: Any, *, broad_router: Any | None = None, shadow_router: Any | None = None,
        chat_executor: Callable[[mx.array], mx.array] | None = None, chat_name: str = "chat_instruct",
        prominence_threshold: float | None = None, novelty_cfg: NoveltyGateConfig | None = None,
        broad_threshold_z: float | None = None, broad_prominence_threshold: float | None = None,
        broad_override_margin: float | None = None,
    ) -> None:
        super().__init__()
        self.specialist_router, self.broad_router, self.shadow_router = specialist_router, broad_router, shadow_router
        self.chat_executor, self.chat_name = chat_executor, str(chat_name)
        self.prominence_threshold, self.novelty_cfg = prominence_threshold, novelty_cfg
        self.broad_threshold_z, self.broad_prominence_threshold = broad_threshold_z, broad_prominence_threshold
        self.broad_override_margin = broad_override_margin
        self._chat_mode = self._chat_additive = False
        self._chat_on_specialist = True
        self._latched_decision: ThreeSpeciesDecision | None = None
        self.last_decision: ThreeSpeciesDecision | None = None

    def set_chat_mode(self, enabled: bool, *, additive: bool = False, chat_on_specialist: bool = True) -> None:
        self._chat_mode, self._chat_additive, self._chat_on_specialist = bool(enabled), bool(additive), bool(chat_on_specialist)

    def reset_request(self) -> None:
        self._latched_decision = None
        self.specialist_router.reset_request()
        if self.broad_router is not None:
            self.broad_router.reset_request()

    def decide_from_tap(self, hc_f32: mx.array, *, drop_first: bool = True) -> ThreeSpeciesDecision:
        if self._chat_mode and not self._chat_additive and self.chat_executor is not None:
            dec = ThreeSpeciesDecision("chat", (self.chat_name,), None, -1e9, "chat_pinned", None, -1e9, {})
            self.last_decision = dec
            return dec
        _, z_spec = self.specialist_router.score_states_stage1(hc_f32, drop_first=drop_first)
        spec_names = self.specialist_router.expert_names
        z_sh = self.shadow_router.score_states_stage1(hc_f32, drop_first=drop_first)[1] if self.shadow_router is not None else None
        spec_sel = spec_top1 = spec_reason = None
        spec_z = -1e9
        nov_detail: dict[str, Any] = {}
        if len(spec_names) > 0:
            order = np.argsort(-z_spec)
            i1 = int(order[0])
            spec_top1, spec_z = spec_names[i1], float(z_spec[i1])
            abs_thr = multiplicity_threshold_z(len(spec_names), alpha=self.specialist_router.alpha, mode="bonferroni")
            pool = np.concatenate([z_spec, z_sh]) if (z_sh is not None and z_sh.size > 0) else z_spec
            if spec_z < abs_thr:
                spec_reason = "stage1_abs"
            elif self.prominence_threshold is not None and (spec_z - float(np.median(pool))) < float(self.prominence_threshold):
                spec_reason = "stage1_prom"
            elif self.novelty_cfg is not None:
                peers_idx = [int(j) for j in order[1 : 1 + self.novelty_cfg.n_peers]]
                q_win = self.specialist_router._records[spec_top1].q_peeled_np
                q_peers = [self.specialist_router._records[spec_names[j]].q_peeled_np for j in peers_idx]
                if q_win is None or any(p is None for p in q_peers):
                    spec_reason = "stage2_missing_descriptor"
                else:
                    nov_detail = evaluate_shortlist_novelty(hc_f32, q_win, q_peers, self.novelty_cfg, drop_first=drop_first)
                    if not nov_detail["novelty_passed"]:
                        spec_reason = "stage2_novelty"
            if spec_reason is None:
                spec_sel = spec_top1
        broad_sel = broad_top1 = None
        broad_z = -1e9
        if self.broad_router is not None and len(self.broad_router) > 0 and (spec_sel is None or self.broad_override_margin is not None):
            _, z_br = self.broad_router.score_states_stage1(hc_f32, drop_first=drop_first)
            br_names = self.broad_router.expert_names
            bi = int(np.argmax(z_br))
            broad_top1, broad_z = br_names[bi], float(z_br[bi])
            b_thr = self.broad_threshold_z if self.broad_threshold_z is not None else multiplicity_threshold_z(len(br_names), alpha=0.02, mode="bonferroni")
            b_pool = np.concatenate([z_br, z_sh]) if (z_sh is not None and z_sh.size > 0) else z_br
            prom_ok = True if self.broad_prominence_threshold is None else ((broad_z - float(np.median(b_pool))) >= float(self.broad_prominence_threshold))
            if broad_z >= b_thr and prom_ok:
                if spec_sel is None:
                    broad_sel = broad_top1
                elif self.broad_override_margin is not None and broad_z > spec_z + float(self.broad_override_margin):
                    broad_sel, spec_sel, spec_reason = broad_top1, None, "broad_override"
        use_chat = self._chat_mode and self.chat_executor is not None
        if spec_sel is not None:
            stack_chat = use_chat and self._chat_on_specialist
            verdict, sel = ("chat+specialist", (self.chat_name, spec_sel)) if stack_chat else ("specialist", (spec_sel,))
        elif broad_sel is not None:
            verdict, sel = ("chat+broad", (self.chat_name, broad_sel)) if use_chat else ("broad", (broad_sel,))
        elif use_chat:
            verdict, sel = "chat", (self.chat_name,)
        else:
            verdict, sel = "null", ()
        dec = ThreeSpeciesDecision(verdict, sel, spec_top1, round(spec_z, 4), spec_reason, broad_top1, round(broad_z, 4), nov_detail)
        self.last_decision = dec
        return dec

    def route_from_prompt(self, model: Any, prompt_ids: mx.array) -> ThreeSpeciesDecision:
        _, hc0 = extract_loop0_prewrite_tap(model, prompt_ids)
        dec = self.decide_from_tap(hc0, drop_first=True)
        self._latch(dec)
        return dec

    def _latch(self, dec: ThreeSpeciesDecision) -> None:
        self._latched_decision = dec
        self.specialist_router.force_latch(tuple(n for n in dec.selected_names if n in self.specialist_router._executors))
        if self.broad_router is not None:
            self.broad_router.force_latch(tuple(n for n in dec.selected_names if n in self.broad_router._executors))

    def __call__(self, h: mx.array) -> tuple[mx.array, mx.array]:
        if self._latched_decision is None:
            self._latch(self.decide_from_tap(h.astype(mx.float32), drop_first=True))
        dec = self._latched_decision
        assert dec is not None
        if not dec.selected_names:
            z = mx.zeros_like(h)
            return z, z
        total = mx.zeros_like(h)
        if self.chat_executor is not None and self.chat_name in dec.selected_names:
            total = total + self.chat_executor(h).astype(h.dtype)
        if any(n in self.specialist_router._executors for n in dec.selected_names):
            total = total + self.specialist_router(h)[0].astype(h.dtype)
        if self.broad_router is not None and any(n in self.broad_router._executors for n in dec.selected_names):
            total = total + self.broad_router(h)[0].astype(h.dtype)
        return total, total
