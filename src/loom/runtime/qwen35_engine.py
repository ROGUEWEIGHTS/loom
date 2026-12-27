# Depends on: __future__, gc, json, math, pathlib, time, typing, numpy (lazy mlx.core, mlx.nn, mlx_lm, transformers on live GPU use).
# Provides: Standalone `LoomCore-Qwen3.5-397B` runtime (`SparseQwen35Moe`, `StandaloneQwen35Core`, `Qwen35LoomRuntime`) with KV+SSM caching, zero-sync router telemetry, cross-donor routing policies (`zero_masked`/`renorm_if_hit`/`kept_mass`), memory-lean `delta_of` mount, and zero-temp-file `mount_raw_tensors()` for `os.pread` NVMe dynamic paging.
"""Standalone 5.52 GB LoomCore-Qwen3.5-397B runtime with NVMe raw-tensor mount & provenance."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


def collect_cartridge_provenance(cart_dirs: Sequence[Path], *, use_ctrl: bool = False) -> list[dict[str, Any]]:
    """Read manifest provenance from each `.loomcart/` for honest Charter reporting."""
    records: list[dict[str, Any]] = []
    for cd in cart_dirs:
        mp = Path(cd) / "manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        mech = m.get("discovery_mechanism") or m.get("mechanism") or "unlabeled"
        records.append({
            "path": str(cd), "domain": m.get("domain_id") or m.get("domain") or Path(cd).name,
            "mechanism": "random_ctrl" if use_ctrl else str(mech), "delta_of": m.get("delta_of"), "use_ctrl": bool(use_ctrl),
        })
    return records


def resolve_cartridge_chain(cart_dirs: Sequence[Path]) -> list[Path]:
    """Expand `delta_of` dependencies into an ordered unique list `[base..., cart...]`."""
    resolved, seen = [], set()

    def _visit(cd: Path) -> None:
        p = Path(cd).resolve()
        if p in seen:
            return
        mp = p / "manifest.json"
        if mp.is_file():
            base_ref = json.loads(mp.read_text(encoding="utf-8")).get("delta_of")
            if base_ref:
                bp = Path(base_ref)
                _visit(bp if bp.is_absolute() else (p.parent / bp).resolve())
        seen.add(p)
        resolved.append(p)

    for cd in cart_dirs:
        _visit(Path(cd))
    return resolved


def make_sparse_qwen35_moe(
    orig_mlp: Any,
    *,
    num_experts: int = 512,
    top_k: int = 10,
    norm_topk_prob: bool = True,
    bits: int = 4,
    group_size: int = 64,
    routing_policy: str = "zero_masked",
) -> Any:
    """Create a 0-byte-unmounted `SparseQwen35Moe` MLX module with lazy router telemetry."""
    import mlx.core as mx
    import mlx.nn as nn
    from loom.runtime.sparse_moe import apply_routing_policy_mx

    class SparseQwen35Moe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = orig_mlp.gate
            self.shared_expert = orig_mlp.shared_expert
            self.shared_expert_gate = orig_mlp.shared_expert_gate
            self.num_experts = int(num_experts)
            self.top_k = int(top_k)
            self.norm_topk_prob = bool(norm_topk_prob)
            self.bits = int(bits)
            self.group_size = int(group_size)
            self.routing_policy = str(routing_policy)
            self.shrinkage_lam, self.shrinkage_max_gain = 0.15, 1.6
            self._lut: mx.array | None = None
            self._projs: dict[str, tuple[mx.array, mx.array, mx.array | None]] | None = None
            self._dyn_lut: mx.array | None = None
            self._dyn_projs: dict[str, tuple[mx.array, mx.array, mx.array | None]] | None = None
            self._telemetry_enabled: bool = False
            self._telemetry_buf: list[tuple[mx.array, mx.array]] = []

        def set_telemetry(self, enabled: bool) -> None:
            self._telemetry_enabled = bool(enabled)
            if not self._telemetry_enabled:
                self._telemetry_buf.clear()

        def drain_telemetry(self) -> list[tuple[mx.array, mx.array]]:
            out = list(self._telemetry_buf)
            self._telemetry_buf.clear()
            return out

        def _build_lut(self, expert_ids: Sequence[int]) -> mx.array:
            lut = np.full((self.num_experts,), -1, dtype=np.int32)
            for li, ge in enumerate(expert_ids):
                lut[int(ge)] = li
            return mx.array(lut, dtype=mx.int32)

        def mount(self, expert_ids: Sequence[int], projs: Mapping[str, tuple[mx.array, mx.array, mx.array | None]]) -> None:
            if not expert_ids:
                self._lut, self._projs = None, None
                return
            self._lut, self._projs = self._build_lut(expert_ids), dict(projs)

        def mount_dynamic(self, expert_ids: Sequence[int], projs: Mapping[str, tuple[mx.array, mx.array, mx.array | None]]) -> None:
            if not expert_ids:
                self._dyn_lut, self._dyn_projs = None, None
                return
            self._dyn_lut, self._dyn_projs = self._build_lut(expert_ids), dict(projs)

        def _qmm(self, x: mx.array, projs: Mapping[str, Any], name: str, local_i: mx.array) -> mx.array:
            w, sc, bi = projs[name]
            return mx.gather_qmm(
                x, w, sc, bi, rhs_indices=local_i, transpose=True,
                group_size=self.group_size, bits=self.bits, mode="affine", sorted_indices=False,
            )

        def _eval_bank(self, x_in: mx.array, projs: Mapping[str, Any], local: mx.array, mask: mx.array, scores: mx.array) -> tuple[mx.array, mx.array]:
            safe_l = mx.where(mask, local, mx.zeros_like(local))
            w_m = mx.where(mask, scores, mx.zeros_like(scores))
            x_g = self._qmm(x_in, projs, "gate_proj", safe_l)
            x_u = self._qmm(x_in, projs, "up_proj", safe_l)
            y = self._qmm(nn.silu(x_g) * x_u, projs, "down_proj", safe_l).squeeze(-2)
            return (y * w_m[..., None].astype(y.dtype)).sum(axis=-2), w_m.sum(axis=-1, keepdims=True)

        def __call__(self, x: mx.array) -> mx.array:
            shared_y = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
            has_base = self._projs is not None and self._lut is not None
            has_dyn = self._dyn_projs is not None and self._dyn_lut is not None
            if not (has_base or has_dyn) and not self._telemetry_enabled:
                return shared_y

            gates = mx.softmax(self.gate(x), axis=-1, precise=True)
            inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if self.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            if self._telemetry_enabled:
                self._telemetry_buf.append((inds, scores))
            if not (has_base or has_dyn):
                return shared_y

            x_in = mx.expand_dims(x, (-2, -3))
            routed: mx.array | None = None
            kept: mx.array | None = None
            base_hit: mx.array | None = None
            if has_base:
                b_loc = self._lut[inds]
                base_hit = b_loc >= 0
                routed, kept = self._eval_bank(x_in, self._projs, b_loc, base_hit, scores)
            if has_dyn:
                d_loc = self._dyn_lut[inds]
                d_hit = (d_loc >= 0) if base_hit is None else ((d_loc >= 0) & (~base_hit))
                r_d, k_d = self._eval_bank(x_in, self._dyn_projs, d_loc, d_hit, scores)
                routed = r_d if routed is None else (routed + r_d)
                kept = k_d if kept is None else (kept + k_d)
            routed = apply_routing_policy_mx(routed, kept, self.routing_policy, shrinkage_lam=self.shrinkage_lam, shrinkage_max_gain=self.shrinkage_max_gain)
            return routed + shared_y

    return SparseQwen35Moe()


class StandaloneQwen35Core:
    """Loads ONLY the ~5.5 GB structural OS of Qwen3.5-397B-A17B with 0-byte sparse MoE slots."""

    def __init__(self, core_dir: Path, *, routing_policy: str = "zero_masked"):
        import mlx.core as mx
        import mlx.nn as nn
        from transformers import AutoTokenizer

        try:
            from mlx_lm.models.qwen3_5 import TextModel as _TM, TextModelArgs
            _new_api = False
        except ImportError:
            from mlx_lm.models.cache import ArraysCache, KVCache
            from mlx_lm.models.qwen3_5.config import TextModelArgs
            from mlx_lm.models.qwen3_5.model import Qwen3_5TextModel as _TM
            _new_api = True

        t0 = time.perf_counter()
        self.core_dir, self.routing_policy = Path(core_dir), str(routing_policy)
        cfg = json.loads((self.core_dir / "config.json").read_text(encoding="utf-8"))
        tc = cfg.get("text_config", cfg)
        self.targs = TextModelArgs.from_dict(tc)
        self.tok = AutoTokenizer.from_pretrained(str(self.core_dir))

        if _new_api:
            class _Wrap(nn.Module):
                def __init__(self, a: Any) -> None:
                    super().__init__()
                    self.model = _TM(a)
                    if not a.tie_word_embeddings:
                        self.lm_head = nn.Linear(a.hidden_size, a.vocab_size, bias=False)

                def make_cache(self) -> list[Any]:
                    return [ArraysCache(size=2) if l.is_linear else KVCache() for l in self.model.layers]

            model: Any = _Wrap(self.targs)
        else:
            model = _TM(self.targs)
        for lyr in model.model.layers:
            lyr.mlp = make_sparse_qwen35_moe(
                lyr.mlp, num_experts=self.targs.num_experts, top_k=self.targs.num_experts_per_tok,
                norm_topk_prob=self.targs.norm_topk_prob, bits=4, group_size=64, routing_policy=routing_policy,
            )

        raw = mx.load(str(self.core_dir / "loomcore.safetensors"))
        w = {(k[15:] if k.startswith("language_model.") else k): v for k, v in raw.items()}
        del raw
        wkeys = set(w.keys())
        q_cfg = cfg.get("quantization", {"bits": 4, "group_size": 64, "mode": "affine"})
        def_b, def_gs, def_m = int(q_cfg.get("bits", 4)), int(q_cfg.get("group_size", 64)), str(q_cfg.get("mode", "affine"))

        def _pred(path: str, _submod: nn.Module):
            if f"{path}.scales" not in wkeys:
                return False
            ov = q_cfg.get(f"language_model.{path}") or q_cfg.get(path)
            if isinstance(ov, dict):
                return {"bits": int(ov.get("bits", def_b)), "group_size": int(ov.get("group_size", def_gs)), "mode": str(ov.get("mode", def_m))}
            return {"bits": def_b, "group_size": def_gs, "mode": def_m}

        nn.quantize(model, group_size=def_gs, bits=def_b, mode=def_m, class_predicate=_pred)
        model.load_weights(list(w.items()), strict=True)
        mx.eval(model.parameters())
        del w; gc.collect(); mx.clear_cache()
        self.model, self.load_s = model, round(time.perf_counter() - t0, 2)

    def unmount(self) -> None:
        import mlx.core as mx
        pol = getattr(self, "routing_policy", "zero_masked")
        for lyr in self.model.model.layers:
            lyr.mlp.mount([], {}); lyr.mlp.mount_dynamic([], {}); lyr.mlp.routing_policy = pol
        gc.collect(); mx.clear_cache()

    def unmount_dynamic(self) -> None:
        import mlx.core as mx
        for lyr in self.model.model.layers:
            lyr.mlp.mount_dynamic([], {})
        gc.collect(); mx.clear_cache()


class Qwen35LoomRuntime:
    """Standalone 5.52 GB LoomCore-Qwen3.5-397B runtime with KV+SSM cache & dynamic NVMe mounts."""

    def __init__(self, core_dir: Path | None = None, *, core: Any | None = None, routing_policy: str = "zero_masked"):
        if core is None:
            if core_dir is None:
                raise ValueError("Provide either core_dir or an injected core object.")
            core = StandaloneQwen35Core(Path(core_dir), routing_policy=routing_policy)
        self.core, self.model, self.tokenizer, self.targs = core, core.model, core.tok, core.targs
        self.load_s, self.mounted_provenance = getattr(core, "load_s", 0.0), []

    def make_cache(self) -> list[Any]:
        if hasattr(self.model, "make_cache"):
            return self.model.make_cache()
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(self.model)

    def unmount(self) -> None:
        self.core.unmount()
        self.mounted_provenance = []

    def mount(self, *cart_dirs: Path, use_ctrl: bool = False, auto_routing_policy: bool = True) -> dict[str, Any]:
        import mlx.core as mx
        from loom.scry_moe.wavefront_math import resolve_mount_routing_policy

        if not cart_dirs:
            self.unmount()
            return {"union_k": 0, "mount_ms": 0.0, "provenance": []}
        t0 = time.perf_counter()
        chain = resolve_cartridge_chain(cart_dirs)
        self.unmount()
        by_l: dict[int, dict[int, dict[str, tuple[mx.array, mx.array, mx.array | None]]]] = {}
        loaded_m: list[dict[str, Any]] = []
        for cd in chain:
            m = json.loads((Path(cd) / "manifest.json").read_text(encoding="utf-8"))
            loaded_m.append(m)
            emap, sf = (m["control_map"] if use_ctrl else m["expert_map"]), mx.load(str(Path(cd) / "experts.safetensors"))
            for l_str, eids in emap.items():
                ld = by_l.setdefault(int(l_str), {})
                for pos, eid in enumerate(eids):
                    ei = int(eid)
                    if ei in ld:
                        continue
                    ld[ei] = {p: (sf[f"L{int(l_str)}_{p}_weight"][pos], sf[f"L{int(l_str)}_{p}_scales"][pos], sf[f"L{int(l_str)}_{p}_biases"][pos]) for p in ("gate_proj", "up_proj", "down_proj")}
            del sf; gc.collect(); mx.clear_cache()

        union_k = 0
        eff_pol = resolve_mount_routing_policy(loaded_m, default_policy=getattr(self.core, "routing_policy", "zero_masked")) if auto_routing_policy else getattr(self.core, "routing_policy", "zero_masked")
        for li, ld in sorted(by_l.items()):
            eids = sorted(ld.keys())
            union_k += len(eids)
            projs = {p: tuple(mx.stack([ld[e][p][k] for e in eids], axis=0) for k in range(3)) for p in ("gate_proj", "up_proj", "down_proj")}
            self.model.model.layers[li].mlp.routing_policy = eff_pol
            self.model.model.layers[li].mlp.mount(eids, projs)
            mx.eval(*[t for tup in projs.values() for t in tup])
            ld.clear()
        by_l.clear()
        gc.collect()
        mx.clear_cache()
        prov = collect_cartridge_provenance(chain, use_ctrl=use_ctrl)
        self.mounted_provenance = prov
        return {"union_k": union_k, "mount_ms": round((time.perf_counter() - t0) * 1000.0, 1), "routing_policy": eff_pol, "provenance": prov}

    def mount_raw_tensors(
        self,
        expert_map: dict[int, list[int]],
        raw_tensors: dict[int, dict[str, dict[str, tuple[np.ndarray, str]]]],
        *,
        provenance_label: str = "prompt_compiled_nvme_pread",
        overlay: bool = False,
    ) -> dict[str, Any]:
        """Mount `os.pread`-fetched raw numpy/BF16 expert slices directly into MLX without temp files."""
        import mlx.core as mx

        t0 = time.perf_counter()
        self.core.unmount_dynamic() if overlay else self.unmount()

        def _np_to_mx(arr: np.ndarray, dt_str: str) -> mx.array:
            return mx.array(arr, dtype=mx.uint16).view(mx.bfloat16) if (dt_str == "BF16" and arr.dtype == np.uint16) else mx.array(arr)

        union_k = 0
        for li, eids in sorted(expert_map.items()):
            clean_ids = sorted({int(e) for e in eids})
            if not clean_ids or li not in raw_tensors:
                continue
            union_k += len(clean_ids)
            pdict = raw_tensors[li]
            projs = {
                p: (_np_to_mx(*pdict[p]["weight"]), _np_to_mx(*pdict[p]["scales"]), _np_to_mx(*pdict[p]["biases"]) if "biases" in pdict[p] else None)
                for p in ("gate_proj", "up_proj", "down_proj")
            }
            mlp = self.model.model.layers[li].mlp
            mlp.mount_dynamic(clean_ids, projs) if overlay else mlp.mount(clean_ids, projs)
            mx.eval(*[t for tup in projs.values() for t in tup if t is not None])
        gc.collect()
        mx.clear_cache()
        prov = [{"domain": "prompt_compiled_dynamic", "mechanism": provenance_label, "union_k": union_k, "overlay": bool(overlay)}]
        if not overlay:
            self.mounted_provenance = prov
        return {"union_k": union_k, "mount_ms": round((time.perf_counter() - t0) * 1000.0, 1), "provenance": prov}

    def embed_tokens(self, token_ids: Sequence[int]) -> Any:
        import mlx.core as mx
        return self.model.model.embed_tokens(mx.array([list(token_ids)], dtype=mx.int32))

    def _run_layers(self, x: Any, start_layer: int, cache: list[Any] | None) -> Any:
        try:
            from mlx_lm.models.base import create_attention_mask, create_ssm_mask
        except ImportError:
            from mlx_lm.layers.attention import create_attention_mask
            from mlx_lm.layers.recurrent import create_ssm_mask

        inner = self.model.model
        layers = inner.layers
        fa_idx = next((i for i in range(start_layer, len(layers)) if not layers[i].is_linear), None)
        ssm_idx = next((i for i in range(start_layer, len(layers)) if layers[i].is_linear), None)
        fa_mask = create_attention_mask(x, cache[fa_idx] if (cache and fa_idx is not None) else None) if fa_idx is not None else None
        ssm_mask = create_ssm_mask(x, cache[ssm_idx] if (cache and ssm_idx is not None) else None) if ssm_idx is not None else None
        for li in range(start_layer, len(layers)):
            lyr = layers[li]
            x = lyr(x, mask=ssm_mask if lyr.is_linear else fa_mask, cache=None if cache is None else cache[li])
        out = inner.norm(x)
        return inner.embed_tokens.as_linear(out) if self.targs.tie_word_embeddings else self.model.lm_head(out)

    def forward_native(self, token_ids: Sequence[int], cache: list[Any] | None = None) -> Any:
        return self._run_layers(self.embed_tokens(token_ids), start_layer=0, cache=cache)

    def forward_from_cut(self, cut_layer: int, h_in: Any, cache: list[Any] | None = None) -> Any:
        import mlx.core as mx
        return self._run_layers(h_in.astype(mx.bfloat16), start_layer=int(cut_layer), cache=cache)

    def native_prose_ppl(self, passages: Sequence[str]) -> float:
        import mlx.core as mx
        total_nll, total_toks = 0.0, 0
        for txt in passages:
            ids = list(self.tokenizer.encode(txt, add_special_tokens=False))
            if len(ids) < 2:
                continue
            lg = self.forward_native(ids[:-1], cache=None)[0].astype(mx.float32)
            mx.eval(lg)
            v, targets = np.asarray(lg, dtype=np.float64), np.asarray(ids[1:], dtype=np.int64)
            m = v.max(axis=-1, keepdims=True)
            total_nll += float(np.sum(m[:, 0] + np.log(np.sum(np.exp(v - m), axis=-1)) - v[np.arange(len(targets)), targets]))
            total_toks += len(targets)
        return round(math.exp(total_nll / max(1, total_toks)), 4)
