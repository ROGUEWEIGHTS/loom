# Depends on: __future__, gc, json, math, pathlib, time, typing, numpy (lazy mlx.core, mlx.nn, mlx_lm.models.qwen3_moe, transformers on GPU use).
# Provides: Pure-MLX `Qwen3MoeLoomRuntime` loading standalone `qwen3_moe` LoomCores (e.g. 1.64 GB `LoomCore-SU-01`, `Qwen3-235B`) with `strict=True`, 0-byte-unmounted `SparseQwen3MoeBlock` supporting `renorm_if_hit` (no shared expert) & Q4/Q8 `.loomcart/` stacking, router telemetry, and incremental KV-cached streaming generation.
"""Standalone LoomCore runtime for Qwen3-MoE architectures (SU-01, Qwen3-235B, Qwen3-Coder)."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np


def make_sparse_qwen3_moe_block(
    orig_mlp: Any,
    *,
    num_experts: int = 128,
    top_k: int = 8,
    norm_topk_prob: bool = True,
    bits: int = 8,
    group_size: int = 64,
    mode: str = "affine",
    routing_policy: str = "renorm_if_hit",
) -> Any:
    """Create a 0-byte-unmounted `SparseQwen3MoeBlock` with `renorm_if_hit` / `zero_masked` routing."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.layers.common import swiglu

    class SparseQwen3MoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = orig_mlp.gate
            self.num_experts = int(num_experts)
            self.top_k = int(top_k)
            self.norm_topk_prob = bool(norm_topk_prob)
            self.bits = int(bits)
            self.group_size = int(group_size)
            self.mode = str(mode)
            self.routing_policy = str(routing_policy)
            self._lut: mx.array | None = None
            self._projs: dict[str, tuple[mx.array, mx.array, mx.array | None]] | None = None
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

        def mount(
            self,
            expert_ids: Sequence[int],
            projs: Mapping[str, tuple[mx.array, mx.array, mx.array | None]],
            *,
            bits: int | None = None,
            group_size: int | None = None,
            mode: str | None = None,
        ) -> None:
            if not expert_ids:
                self._lut, self._projs = None, None
                return
            if bits is not None:
                self.bits = int(bits)
            if group_size is not None:
                self.group_size = int(group_size)
            if mode is not None:
                self.mode = str(mode)
            lut = np.full((self.num_experts,), -1, dtype=np.int32)
            for li, ge in enumerate(expert_ids):
                lut[int(ge)] = li
            self._lut, self._projs = mx.array(lut, dtype=mx.int32), dict(projs)

        def _qmm(self, x: mx.array, name: str, local_i: mx.array) -> mx.array:
            assert self._projs is not None
            w, sc, bi = self._projs[name]
            return mx.gather_qmm(
                x, w, sc, bi, rhs_indices=local_i, transpose=True,
                group_size=self.group_size, bits=self.bits, mode=self.mode, sorted_indices=False,
            )

        def __call__(self, x: mx.array) -> mx.array:
            gates = mx.softmax(self.gate(x), axis=-1, precise=True)
            inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if self.norm_topk_prob:
                scores = scores / mx.maximum(mx.sum(scores, axis=-1, keepdims=True), 1e-12)
            if self._telemetry_enabled:
                self._telemetry_buf.append((inds, scores))
            if self._lut is None or self._projs is None:
                return mx.zeros_like(x)
            local = self._lut[inds]
            hit = local >= 0
            safe_i = mx.where(hit, local, mx.zeros_like(local))
            w_eff = mx.where(hit, scores.astype(mx.float32), mx.zeros_like(scores, dtype=mx.float32))
            if self.routing_policy == "renorm_if_hit":
                s_hit = mx.sum(w_eff, axis=-1, keepdims=True)
                w_eff = mx.where(s_hit > 1e-12, w_eff / mx.maximum(s_hit, 1e-12), w_eff)
            x_exp = mx.expand_dims(x, (-2, -3))
            g = self._qmm(x_exp, "gate_proj", safe_i)
            u = self._qmm(x_exp, "up_proj", safe_i)
            d = self._qmm(swiglu(g, u), "down_proj", safe_i).squeeze(-2)
            return mx.sum(d.astype(mx.float32) * w_eff[..., None], axis=-2).astype(x.dtype)

    return SparseQwen3MoeBlock()


class Qwen3MoeLoomRuntime:
    """Standalone Qwen3-MoE LoomCore runtime (e.g. 1.64 GB `LoomCore-SU-01`) with `renorm_if_hit`."""

    def __init__(self, core_dir: Path, *, routing_policy: str = "renorm_if_hit") -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm.models.qwen3_moe.config import ModelArgs
        from mlx_lm.models.qwen3_moe.model import Model as Qwen3MoeModel
        from transformers import AutoTokenizer

        t0 = time.perf_counter()
        self.core_dir = Path(core_dir).expanduser()
        self.cfg = json.loads((self.core_dir / "config.json").read_text(encoding="utf-8"))
        self.args = ModelArgs.from_dict(self.cfg)
        self.model = Qwen3MoeModel(self.args)

        q_cfg = self.cfg.get("quantization") or {}
        d_bits = int(q_cfg.get("bits", 8))
        d_gs = int(q_cfg.get("group_size", 64))
        d_mode = str(q_cfg.get("mode", "affine"))

        for lyr in self.model.model.layers:
            if hasattr(lyr.mlp, "switch_mlp"):
                lyr.mlp = make_sparse_qwen3_moe_block(
                    lyr.mlp,
                    num_experts=self.args.num_experts,
                    top_k=self.args.num_experts_per_tok,
                    norm_topk_prob=self.args.norm_topk_prob,
                    bits=d_bits, group_size=d_gs, mode=d_mode,
                    routing_policy=routing_policy,
                )

        weights = mx.load(str(self.core_dir / "loomcore.safetensors"))
        quant_prefixes = {k[: -len(".scales")] for k in weights if k.endswith(".scales")}

        def _pred(path: str, module: Any) -> Any:
            if path in quant_prefixes:
                ov = q_cfg.get(path) if isinstance(q_cfg.get(path), dict) else {}
                return {
                    "group_size": int(ov.get("group_size", d_gs)),
                    "bits": int(ov.get("bits", d_bits)),
                    "mode": str(ov.get("mode", d_mode)),
                }
            return False

        nn.quantize(self.model, class_predicate=_pred)
        self.model.load_weights(list(weights.items()), strict=True)
        mx.eval(self.model.parameters())
        del weights
        gc.collect()
        mx.clear_cache()

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.core_dir), trust_remote_code=False)
        self.load_s = round(time.perf_counter() - t0, 2)
        self.mounted_provenance: list[dict[str, Any]] = []

    def make_cache(self) -> list[Any]:
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(self.model)

    def unmount(self) -> None:
        import mlx.core as mx
        for lyr in self.model.model.layers:
            if hasattr(lyr.mlp, "mount"):
                lyr.mlp.mount([], {})
        self.mounted_provenance = []
        gc.collect()
        mx.clear_cache()

    def mount(self, *cart_dirs: Path, use_ctrl: bool = False) -> dict[str, Any]:
        import mlx.core as mx

        if not cart_dirs:
            self.unmount()
            return {"union_k": 0, "mount_ms": 0.0, "provenance": []}
        t0 = time.perf_counter()
        self.unmount()
        by_l: dict[int, dict[int, dict[str, tuple[mx.array, mx.array, mx.array | None]]]] = {}
        bits, gs, mode = 8, 64, "affine"
        prov: list[dict[str, Any]] = []

        for cd in cart_dirs:
            m = json.loads((Path(cd) / "manifest.json").read_text(encoding="utf-8"))
            eq = m.get("expert_quantization") or {}
            bits, gs, mode = int(eq.get("bits", 8)), int(eq.get("group_size", 64)), str(eq.get("mode", "affine"))
            emap = m["control_map"] if use_ctrl else m["expert_map"]
            sf = mx.load(str(Path(cd) / "experts.safetensors"))
            for l_str, eids in emap.items():
                li = int(l_str)
                ld = by_l.setdefault(li, {})
                for pos, eid in enumerate(eids):
                    ei = int(eid)
                    if ei in ld:
                        continue
                    ld[ei] = {
                        p: (
                            sf[f"L{li}_{p}_weight"][pos],
                            sf[f"L{li}_{p}_scales"][pos],
                            sf[f"L{li}_{p}_biases"][pos] if f"L{li}_{p}_biases" in sf else None,
                        )
                        for p in ("gate_proj", "up_proj", "down_proj")
                    }
            prov.append({"domain": m.get("domain_id", Path(cd).name), "mechanism": "random_ctrl" if use_ctrl else m.get("discovery_mechanism")})
            del sf
            gc.collect()
            mx.clear_cache()

        union_k = 0
        for li, ld in sorted(by_l.items()):
            eids = sorted(ld.keys())
            union_k += len(eids)
            projs = {
                p: (
                    mx.stack([ld[e][p][0] for e in eids], axis=0),
                    mx.stack([ld[e][p][1] for e in eids], axis=0),
                    mx.stack([ld[e][p][2] for e in eids], axis=0) if ld[eids[0]][p][2] is not None else None,
                )
                for p in ("gate_proj", "up_proj", "down_proj")
            }
            self.model.model.layers[li].mlp.mount(eids, projs, bits=bits, group_size=gs, mode=mode)
            mx.eval(*[t for tup in projs.values() for t in tup if t is not None])
            ld.clear()
        self.mounted_provenance = prov
        return {"union_k": union_k, "mount_ms": round((time.perf_counter() - t0) * 1000.0, 1), "provenance": prov}

    def forward_native(self, token_ids: Sequence[int], cache: list[Any] | None = None) -> Any:
        import mlx.core as mx
        return self.model(mx.array([list(token_ids)], dtype=mx.int32), cache=cache)

    def stream_generate(
        self, prompt: str, *, max_tokens: int = 96, stop_strings: Sequence[str] = ("<|im_end|>", "<|endoftext|>"),
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        import mlx.core as mx

        t0 = time.perf_counter()
        ids = list(self.tokenizer.encode(prompt, add_special_tokens=False))
        cache = self.make_cache()
        eos_raw = getattr(self.tokenizer, "eos_token_id", 151645)
        eos_set = {eos_raw} if isinstance(eos_raw, int) else set(eos_raw or [151645])

        lg = self.forward_native(ids, cache=cache)
        tok = int(mx.argmax(lg[0, -1, :]).item())
        t_first = time.perf_counter()
        all_ids = list(ids)
        prev = self.tokenizer.decode(all_ids)
        acc, n_gen = "", 0

        for step in range(max_tokens):
            if tok in eos_set:
                break
            all_ids.append(tok)
            cur = self.tokenizer.decode(all_ids).rstrip("\ufffd")
            piece = cur[len(prev):] if len(cur) >= len(prev) else ""
            if piece:
                prev = cur
                acc += piece
                yield piece
                if any(s and s in acc for s in stop_strings):
                    break
            n_gen += 1
            if step + 1 >= max_tokens:
                break
            lg = self.forward_native([tok], cache=cache)
            tok = int(mx.argmax(lg[0, -1, :]).item())

        if stats_out is not None:
            dt = max(1e-6, time.perf_counter() - t_first)
            stats_out.update({
                "text": acc, "n_tokens": n_gen,
                "ttft_ms": round((t_first - t0) * 1000.0, 1),
                "decode_tok_s": round(max(0, n_gen - 1) / dt, 1) if n_gen > 1 else 0.0,
            })

    def native_prose_ppl(self, passages: Sequence[str]) -> float:
        import mlx.core as mx
        tot_nll, tot_tok = 0.0, 0
        for txt in passages:
            ids = list(self.tokenizer.encode(txt, add_special_tokens=False))
            if len(ids) < 2:
                continue
            lg = self.forward_native(ids[:-1], cache=None)[0].astype(mx.float32)
            mx.eval(lg)
            v, tgt = np.asarray(lg, dtype=np.float64), np.asarray(ids[1:], dtype=np.int64)
            m = v.max(axis=-1, keepdims=True)
            tot_nll += float(np.sum(m[:, 0] + np.log(np.sum(np.exp(v - m), axis=-1)) - v[np.arange(len(tgt)), tgt]))
            tot_tok += len(tgt)
        return round(math.exp(tot_nll / max(1, tot_tok)), 3)
