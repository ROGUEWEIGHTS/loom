# Depends on: __future__, time, typing, pathlib, numpy (lazy mlx.core inside DarkLayerNVMeRescuer).
# Provides: Pure-CPU `plan_dark_layer_rescue` and live MLX `DarkLayerNVMeRescuer` upgrading `Neural-Sha` in `RoundTripCoProcessorStreamer` so local-confidence / global-cocycle alarms trigger targeted dark-layer `os.pread` NVMe expert pulls before yielding to the Host.
"""Targeted dark-layer NVMe os.pread expert rescue triggered by live Neural-Sha alarms."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


def plan_dark_layer_rescue(
    router_mass_by_layer: Mapping[int, np.ndarray],
    mounted_by_layer: Mapping[int, Sequence[int]],
    dark_layers: Sequence[int],
    *,
    top_k_per_layer: int = 8,
    min_prob: float = 0.01,
) -> dict[int, list[int]]:
    """Select missing high-mass experts strictly inside `dark_layers` for targeted NVMe `os.pread`.

    Never spends I/O bandwidth on transparent layers where static weights already match live routing.
    """
    dark_set = {int(l) for l in dark_layers}
    plan: dict[int, list[int]] = {}
    for li in sorted(dark_set):
        probs = router_mass_by_layer.get(li)
        if probs is None:
            continue
        p = np.asarray(probs, dtype=np.float64).reshape(-1)
        mounted = {int(e) for e in mounted_by_layer.get(li, ())}
        order = np.argsort(-p, kind="stable")
        missing: list[int] = []
        for idx in order:
            ei = int(idx)
            if p[ei] < float(min_prob):
                break
            if ei not in mounted:
                missing.append(ei)
                if len(missing) >= int(top_k_per_layer):
                    break
        if missing:
            plan[li] = sorted(missing)
    return plan


def should_accept_rescue(
    sha_before: Mapping[str, Any],
    sha_after: Mapping[str, Any],
    *,
    min_sha_drop: float = 0.02,
    min_kl_gain: float = 0.25,
    host_lock_pmax: float = 0.85,
) -> bool:
    """Accept a dark-layer NVMe rescue only when it reduces Neural-Sha conflict or resolves specialist KL.

    Never overrides a highly confident Host (`host_p_max >= host_lock_pmax`) unless the rescued
    state clears the cocycle defect (`sha_after < 0.15`), protecting Host math/code IQ.
    """
    sb = float(sha_before.get("sha_score", 1.0))
    sa = float(sha_after.get("sha_score", 1.0))
    kb = float(sha_before.get("kl_surge", sha_before.get("kl_cart_base", 0.0)))
    ka = float(sha_after.get("kl_surge", sha_after.get("kl_cart_base", 0.0)))
    h_pmax = float(sha_before.get("host_p_max", sha_after.get("host_p_max", 0.0)))
    if h_pmax >= float(host_lock_pmax) and sa >= 0.15:
        return False
    if (sb - sa) >= float(min_sha_drop):
        return True
    return (ka - kb) >= float(min_kl_gain) and sa <= sb + 0.05


class DarkLayerNVMeRescuer:
    """Live targeted dark-layer `os.pread` rescuer invoked on `Neural-Sha` alarm spikes."""

    def __init__(
        self,
        donor_dir: Path,
        dark_layers: Sequence[int],
        *,
        top_k_per_layer: int = 8,
        min_prob: float = 0.01,
        bits: int = 16,
        group_size: int = 0,
    ) -> None:
        from loom.runtime.nvme_store import RawSafetensorsExpertStore
        from loom.scry_moe.wavefront import _detect_donor_expert_quant

        self.donor_dir = Path(donor_dir).expanduser()
        self.dark_layers = tuple(sorted({int(l) for l in dark_layers}))
        self.top_k_per_layer = int(top_k_per_layer)
        self.min_prob = float(min_prob)
        det_b, det_gs = _detect_donor_expert_quant(self.donor_dir)
        self.bits = int(det_b if bits == 16 else bits)
        self.group_size = int(det_gs if group_size == 0 else group_size)
        self.store = RawSafetensorsExpertStore(self.donor_dir)

    def close(self) -> None:
        self.store.close()

    def _merge_layer_overlay(
        self,
        mlp: Any,
        extra_ids: Sequence[int],
        pdict: Mapping[str, Any],
    ) -> tuple[tuple[int, ...], Any]:
        """Temporarily overlay rescued experts onto one SparseCartridgeMoeBlock and return restore state."""
        import mlx.core as mx
        from loom.scry_moe.wavefront import _np_to_mx

        orig_ids = tuple(mlp._mounted_ids)
        orig_projs = mlp._projs
        orig_scales = mlp._expert_scales
        orig_base_lut = mlp._base_global_to_local

        new_projs: dict[str, tuple[Any, Any, Any | None]] = {}
        for pname in ("gate_proj", "up_proj", "down_proj"):
            w_np, wdt = pdict[pname]["weight"]
            sc_pair = pdict[pname].get("scales")
            bi_pair = pdict[pname].get("biases")
            w_mx = _np_to_mx(w_np, wdt)
            sc_mx = _np_to_mx(sc_pair[0], sc_pair[1]) if sc_pair is not None else None
            bi_mx = _np_to_mx(bi_pair[0], bi_pair[1]) if bi_pair is not None else None
            if orig_projs is not None:
                ow, osc, obi = orig_projs[pname]
                w_mx = mx.concatenate([ow, w_mx.astype(ow.dtype)], axis=0)
                sc_mx = mx.concatenate([osc, sc_mx], axis=0) if (osc is not None and sc_mx is not None) else None
                bi_mx = mx.concatenate([obi, bi_mx], axis=0) if (obi is not None and bi_mx is not None) else None
            new_projs[pname] = (w_mx, sc_mx, bi_mx)

        merged_ids = orig_ids + tuple(int(e) for e in extra_ids)
        mlp.mount_experts(merged_ids, new_projs, bits=self.bits, group_size=self.group_size)
        if orig_scales is not None:
            ext_scales = mx.concatenate([orig_scales, mx.ones((len(extra_ids),), dtype=orig_scales.dtype)], axis=0)
            mlp._expert_scales = ext_scales
        if orig_base_lut is not None:
            mlp._base_global_to_local = orig_base_lut
        return orig_ids, (orig_projs, orig_scales, orig_base_lut)

    def _restore_layer(self, mlp: Any, orig_ids: tuple[int, ...], saved: Any) -> None:
        orig_projs, orig_scales, orig_base_lut = saved
        if orig_projs is None or not orig_ids:
            mlp.unmount_experts()
            return
        mlp.mount_experts(orig_ids, orig_projs, bits=self.bits, group_size=self.group_size)
        mlp._expert_scales = orig_scales
        mlp._base_global_to_local = orig_base_lut

    def try_rescue(
        self,
        streamer: Any,
        ids: Sequence[int],
        xh0: Any,
        lp_h0: Any,
        lp_b0: Any,
        comb0: Any,
        sha0: Mapping[str, Any],
        router_mass_flat: np.ndarray,
    ) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        """Execute targeted dark-layer `os.pread` pull on Neural-Sha spike; fallback safely if unimproved."""
        import mlx.core as mx
        from loom.runtime.equivariant_bsd_gate import quotient_gate_with_sha_mx

        idx = streamer.ctrl.pager.index
        mass_2d = np.asarray(router_mass_flat, dtype=np.float64).reshape(idx.num_layers, idx.num_experts)
        mass_by_l = {idx.layer_start + r: mass_2d[r] for r in range(idx.num_layers)}
        mounted_by_l = {
            li: tuple(streamer.rt.layers[li].mlp._mounted_ids)
            for li in self.dark_layers
            if 0 <= li < len(streamer.rt.layers) and hasattr(streamer.rt.layers[li].mlp, "_mounted_ids")
        }
        plan = plan_dark_layer_rescue(
            mass_by_l, mounted_by_l, self.dark_layers,
            top_k_per_layer=self.top_k_per_layer, min_prob=self.min_prob,
        )
        if not plan:
            return comb0, dict(sha0), {"triggered": True, "n_experts_paged": 0, "accepted": False}

        t0 = time.perf_counter()
        raw_data, read_stats = self.store.read_expert_map(plan)
        pread_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        bytes_mb = float(read_stats.get("read_mb", 0.0)) if isinstance(read_stats, Mapping) else round(float(read_stats) / 1e6, 2)

        saved_layers: dict[int, tuple[tuple[int, ...], Any]] = {}
        try:
            for li, eids in plan.items():
                mlp = streamer.rt.layers[li].mlp
                saved_layers[li] = self._merge_layer_overlay(mlp, eids, raw_data[li])
            r_cache = streamer.rt.make_cache()
            lg_r = streamer._coproc_step(ids, xh0, r_cache, offset=0)
            lp_r = streamer._log_softmax(lg_r)
            comb_r, sha_r = quotient_gate_with_sha_mx(lp_h0, lp_r, lp_b0, alpha_max=streamer.alpha_delta)
            mx.eval(comb_r)
            accepted = should_accept_rescue(sha0, sha_r)
        finally:
            for li, (oids, st) in saved_layers.items():
                self._restore_layer(streamer.rt.layers[li].mlp, oids, st)

        meta = {
            "triggered": True,
            "n_dark_layers_targeted": len(plan),
            "n_total_moe_layers": idx.num_layers,
            "n_experts_paged": sum(len(v) for v in plan.values()),
            "bytes_mb": round(bytes_mb, 2),
            "pread_ms": pread_ms,
            "sha_before": float(sha0.get("sha_score", 0.0)),
            "sha_after": float(sha_r.get("sha_score", 0.0)),
            "kl_before": float(sha0.get("kl_surge", 0.0)),
            "kl_after": float(sha_r.get("kl_surge", 0.0)),
            "accepted": bool(accepted),
        }
        return (comb_r, sha_r, meta) if accepted else (lp_h0, dict(sha0), meta)
