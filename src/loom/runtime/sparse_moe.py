# Depends on: __future__, json, pathlib, typing, numpy, mlx.core, mlx.nn, loom.pack.{delta,schema}, loom.scry_moe.wavefront_math.
# Provides: Pure-MLX SparseCartridgeMoeBlock (0 bytes unmounted, bit-exact zero_masked mx.gather_qmm) and associative multi-cartridge union merger with exact delta_of / base_expert_map resolution.
"""Sparse zero_masked MoE Cartridge Slot and associative union weight merger for Loom."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from loom.pack.delta import resolve_delta_dependencies
from loom.pack.schema import validate_discovery_mechanism
from loom.scry_moe.wavefront_math import resolve_mount_routing_policy


def _to_mx_quant(arr: np.ndarray, attr: str) -> mx.array:
    if attr in ("scales", "biases") and arr.dtype == np.uint16:
        return mx.array(arr, dtype=mx.uint16).view(mx.bfloat16)
    return mx.array(arr)


def apply_routing_policy_mx(
    routed: mx.array,
    kept: mx.array,
    routing_policy: str,
    *,
    shrinkage_lam: float = 0.15,
    shrinkage_max_gain: float = 1.6,
) -> mx.array:
    """Apply cross-donor MoE routing policy (`zero_masked`, `renorm_if_hit`, `kept_mass`, `shrinkage_renorm`)."""
    if routing_policy == "renorm_if_hit":
        return mx.where(kept > 0, routed / mx.maximum(kept, 1e-8).astype(routed.dtype), routed)
    if routing_policy == "kept_mass":
        return routed * kept.astype(routed.dtype)
    if routing_policy == "shrinkage_renorm":
        kf = kept.astype(mx.float32)
        lam = max(float(shrinkage_lam), 1e-9)
        mult = mx.minimum((1.0 + lam) * kf / (kf * kf + lam), mx.array(float(shrinkage_max_gain), dtype=mx.float32))
        return routed * mult.astype(routed.dtype)
    return routed


class SparseCartridgeMoeBlock(nn.Module):
    """Drop-in MoE block storing ONLY mounted cartridge experts (0 bytes empty) with zero_masked gating."""

    def __init__(
        self,
        gate: nn.Module,
        shared_expert: nn.Module,
        shared_expert_gate: nn.Module,
        *,
        num_experts: int = 256,
        top_k: int = 8,
        norm_topk_prob: bool = True,
        bits: int = 4,
        group_size: int = 64,
        mode: str = "affine",
        routing_policy: str = "zero_masked",
        shrinkage_lam: float = 0.15,
        shrinkage_max_gain: float = 1.6,
    ):
        super().__init__()
        self.gate = gate
        self.shared_expert = shared_expert
        self.shared_expert_gate = shared_expert_gate
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.mode = str(mode)
        self.routing_policy = str(routing_policy)
        self.shrinkage_lam = float(shrinkage_lam)
        self.shrinkage_max_gain = float(shrinkage_max_gain)
        self._const_shared_scale: mx.array | None = None
        self._telemetry_enabled: bool = False
        self._telemetry_buf: list[tuple[mx.array, mx.array]] = []
        self._mounted_ids: tuple[int, ...] = ()
        self._global_to_local: mx.array | None = None
        self._base_global_to_local: mx.array | None = None
        self._base_only: bool = False
        self._expert_scales: mx.array | None = None
        self._projs: dict[str, tuple[mx.array, mx.array, mx.array | None]] | None = None

    @property
    def n_mounted(self) -> int:
        return len(self._mounted_ids)

    @property
    def mounted_bytes(self) -> int:
        if self._projs is None:
            return 0
        return sum(int(w.nbytes) + (int(sc.nbytes) if sc is not None else 0) + (int(bi.nbytes) if bi is not None else 0) for w, sc, bi in self._projs.values())

    def set_const_shared_scale(self, scalar: float | None) -> None:
        self._const_shared_scale = None if scalar is None else mx.array(float(scalar), dtype=mx.bfloat16)

    def set_telemetry(self, enabled: bool) -> None:
        """Enable or disable lazy top-k router telemetry capture (zero GPU/CPU sync inside forward)."""
        self._telemetry_enabled = bool(enabled)
        if not self._telemetry_enabled:
            self._telemetry_buf.clear()

    def drain_telemetry(self) -> list[tuple[mx.array, mx.array]]:
        """Return and clear accumulated `(inds, scores)` lazy MLX arrays from recent forward steps."""
        out = list(self._telemetry_buf)
        self._telemetry_buf.clear()
        return out

    def _shared_expert_scale(self, x: mx.array) -> mx.array:
        return self._const_shared_scale if self._const_shared_scale is not None else mx.sigmoid(self.shared_expert_gate(x))

    def unmount_experts(self) -> None:
        self._mounted_ids = ()
        self._global_to_local = None
        self._base_global_to_local = None
        self._base_only = False
        self._expert_scales = None
        self._projs = None

    def set_base_subset(self, base_expert_ids: Sequence[int] | None) -> None:
        """Register a zero-copy Base-Glue LUT subset within the currently mounted experts."""
        if not base_expert_ids or not self._mounted_ids:
            self._base_global_to_local = None
            return
        bset = {int(e) for e in base_expert_ids}
        lut = np.full((self.num_experts,), -1, dtype=np.int32)
        for local_i, global_e in enumerate(self._mounted_ids):
            if global_e in bset:
                lut[global_e] = local_i
        self._base_global_to_local = mx.array(lut, dtype=mx.int32)

    def set_base_only(self, enabled: bool) -> None:
        """Toggle zero-copy Base-Glue-only evaluation without remounting cartridge weights."""
        self._base_only = bool(enabled)

    def mount_experts(
        self,
        expert_ids: Sequence[int],
        projs: Mapping[str, tuple[mx.array, mx.array, mx.array | None]],
        *,
        bits: int | None = None,
        group_size: int | None = None,
        expert_scales: Sequence[float] | None = None,
    ) -> None:
        ids = tuple(int(e) for e in expert_ids)
        if not ids:
            self.unmount_experts()
            return
        if bits is not None:
            self.bits = int(bits)
        if group_size is not None:
            self.group_size = int(group_size)
        lut = np.full((self.num_experts,), -1, dtype=np.int32)
        for local_i, global_e in enumerate(ids):
            lut[global_e] = local_i
        self._mounted_ids = ids
        self._global_to_local = mx.array(lut, dtype=mx.int32)
        if expert_scales is not None:
            sc_arr = np.asarray(expert_scales, dtype=np.float32)
            if sc_arr.shape != (len(ids),):
                raise ValueError(f"expert_scales length {sc_arr.shape} != n_experts {len(ids)}")
            self._expert_scales = None if np.allclose(sc_arr, 1.0) else mx.array(sc_arr, dtype=mx.float32)
        else:
            self._expert_scales = None
        self._projs = {name: (projs[name][0], projs[name][1], projs[name][2]) for name in ("gate_proj", "up_proj", "down_proj")}

    def _qmm(self, x: mx.array, proj_name: str, local_inds: mx.array) -> mx.array:
        w, sc, bi = self._projs[proj_name]
        if sc is None:
            return mx.gather_mm(x.astype(w.dtype), w.swapaxes(-1, -2), rhs_indices=local_inds, sorted_indices=False)
        return mx.gather_qmm(
            x, w, sc, bi, rhs_indices=local_inds, transpose=True,
            group_size=self.group_size, bits=self.bits, mode=self.mode, sorted_indices=False,
        )

    def __call__(self, x: mx.array) -> mx.array:
        shared_y = self._shared_expert_scale(x) * self.shared_expert(x)
        active_lut = self._base_global_to_local if self._base_only else self._global_to_local
        has_experts = self._projs is not None and active_lut is not None
        if not has_experts and not self._telemetry_enabled:
            return shared_y

        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        if self._telemetry_enabled:
            self._telemetry_buf.append((inds, scores))
        if not has_experts:
            return shared_y

        local = active_lut[inds]
        present = local >= 0
        safe_local = mx.where(present, local, mx.zeros_like(local))
        masked_scores = mx.where(present, scores, mx.zeros_like(scores))
        kept = masked_scores.sum(axis=-1, keepdims=True)
        if self._expert_scales is not None and not self._base_only:
            masked_scores = masked_scores * self._expert_scales[safe_local].astype(masked_scores.dtype)

        x_in = mx.expand_dims(x, (-2, -3))
        x_up = self._qmm(x_in, "up_proj", safe_local)
        x_gate = self._qmm(x_in, "gate_proj", safe_local)
        routed = self._qmm(nn.silu(x_gate) * x_up, "down_proj", safe_local).squeeze(-2)
        out = (routed * masked_scores[..., None].astype(routed.dtype)).sum(axis=-2)
        eff_policy = (
            "shrinkage_renorm"
            if (self._base_only and self.routing_policy == "shrinkage_renorm")
            else ("zero_masked" if self._base_only else self.routing_policy)
        )
        out = apply_routing_policy_mx(
            out, kept, eff_policy,
            shrinkage_lam=self.shrinkage_lam, shrinkage_max_gain=self.shrinkage_max_gain,
        )
        return out + shared_y


def _open_cartridge_tensors(cd: Path) -> tuple[dict[str, mx.array] | None, Any | None]:
    sf = cd / "experts.safetensors"
    if sf.is_file():
        return mx.load(str(sf)), None
    npz = cd / "experts.npz"
    if npz.is_file():
        return None, np.load(npz, allow_pickle=False)
    raise ValueError(f"Cartridge {cd} has no experts.safetensors or experts.npz")


def load_and_merge_cartridges(
    cart_dirs: Sequence[Path],
    *,
    use_control_map: bool = False,
) -> tuple[dict[int, list[int]], dict[int, dict[str, tuple[mx.array, mx.array, mx.array | None]]], dict[str, Any]]:
    """Load one or more .loomcart/ packages (.safetensors or .npz) and merge by exact expert union.

    When `use_control_map=True`, asserts that every loaded cartridge is a physical `random_ctrl`
    package (packed with `loom pack-cart --control`) and refuses to mount specialist weights under
    control IDs.
    """
    resolved_plan, resolved_bases = resolve_delta_dependencies(cart_dirs)
    by_layer_experts: dict[int, dict[int, dict[str, tuple[mx.array, mx.array, mx.array | None]]]] = {}
    sum_k = 0
    cart_names: list[str] = []
    mechanisms: list[str] = []
    loaded_manifests: list[dict[str, Any]] = []
    q_spec: dict[str, Any] | None = None

    for cd, allowed_by_layer in resolved_plan:
        cd = Path(cd)
        m = json.loads((cd / "manifest.json").read_text())
        loaded_manifests.append(m)
        if not m.get("weights_included", False):
            raise ValueError(f"Cartridge {cd} has weights_included=False")
        mech = validate_discovery_mechanism(m)
        if use_control_map and mech != "random_ctrl":
            raise ValueError(
                f"--control requires a physical random_ctrl cartridge packed with `loom pack-cart --control`; "
                f"got {cd.name!r} (discovery_mechanism={mech!r})"
            )
        cur_q = m.get("expert_quantization")
        if cur_q is not None:
            cur_q = {"bits": int(cur_q["bits"]), "group_size": int(cur_q["group_size"]), "mode": str(cur_q.get("mode", "affine"))}
            if q_spec is None:
                q_spec = cur_q
            elif q_spec != cur_q:
                raise ValueError(f"Cannot union-stack mixed quantization {q_spec} vs {cur_q} ({cd.name})")

        emap: dict[str, list[int]] = m["expert_map"]
        cart_names.append(cd.name)
        mechanisms.append(mech)
        sf_dict, npz_obj = _open_cartridge_tensors(cd)
        try:
            for l_str, eids in emap.items():
                li = int(l_str)
                allowed_ids = None if allowed_by_layer is None else allowed_by_layer.get(li, set())
                if allowed_ids is not None and not allowed_ids:
                    continue
                ldict = by_layer_experts.setdefault(li, {})
                selected = [(pos, int(eid)) for pos, eid in enumerate(eids) if allowed_ids is None or int(eid) in allowed_ids]
                sum_k += len(selected)
                new_positions = [(pos, eid_i) for pos, eid_i in selected if eid_i not in ldict]
                if not new_positions:
                    continue
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    wk, sck, bk = f"L{li}_{proj}_weight", f"L{li}_{proj}_scales", f"L{li}_{proj}_biases"
                    if sf_dict is not None:
                        w_all, sc_all, bi_all = sf_dict[wk], sf_dict.get(sck), sf_dict.get(bk)
                    else:
                        w_all = _to_mx_quant(npz_obj[wk], "weight")
                        sc_all = _to_mx_quant(npz_obj[sck], "scales") if sck in npz_obj.files else None
                        bi_all = _to_mx_quant(npz_obj[bk], "biases") if bk in npz_obj.files else None
                    for pos, eid_i in new_positions:
                        ldict.setdefault(eid_i, {})[proj] = (
                            w_all[pos],
                            sc_all[pos] if sc_all is not None else None,
                            bi_all[pos] if bi_all is not None else None,
                        )
        finally:
            if npz_obj is not None:
                npz_obj.close()
            del sf_dict
            mx.clear_cache()

    merged_ids: dict[int, list[int]] = {}
    merged_projs: dict[int, dict[str, tuple[mx.array, mx.array, mx.array | None]]] = {}
    union_k = 0
    for li, ldict in sorted(by_layer_experts.items()):
        sorted_eids = sorted(ldict.keys())
        merged_ids[li] = sorted_eids
        union_k += len(sorted_eids)
        pdict: dict[str, tuple[mx.array, mx.array, mx.array | None]] = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            ws = mx.stack([ldict[e][proj][0] for e in sorted_eids], axis=0)
            scs = mx.stack([ldict[e][proj][1] for e in sorted_eids], axis=0) if ldict[sorted_eids[0]][proj][1] is not None else None
            bis = mx.stack([ldict[e][proj][2] for e in sorted_eids], axis=0) if ldict[sorted_eids[0]][proj][2] is not None else None
            pdict[proj] = (ws, scs, bis)
        merged_projs[li] = pdict

    meta = {
        "cartridges": cart_names,
        "mechanisms": mechanisms,
        "resolved_base_glues": [b.name for b in resolved_bases],
        "n_cartridges": len(cart_names),
        "sum_k": sum_k,
        "union_k": union_k,
        "overlap_k": sum_k - union_k,
        "n_layers_active": len(merged_ids),
        "expert_quantization": q_spec,
        "routing_policy": resolve_mount_routing_policy(loaded_manifests),
    }
    return merged_ids, merged_projs, meta
