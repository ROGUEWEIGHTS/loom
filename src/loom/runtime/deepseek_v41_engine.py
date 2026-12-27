# Depends on: __future__, gc, json, math, pathlib, time, typing, numpy (lazy mlx.core, mlx.nn, mlx_lm.models.deepseek_v41, transformers on GPU use).
# Provides: Pure-MLX `DeepSeekV41LoomRuntime` loading 12.32 GB `LoomCore-DeepSeek-V4.1-Flash` (4-stream mHC + 64-head MLA + dense MXFP8 shared experts, zero 196.6 GB Engram / 303 GB routed experts) with `strict=True`, sparse `.loomcart/` MXFP4/affine mounting, router telemetry, and incremental KV-cached streaming generation.
"""Standalone LoomCore runtime for DeepSeek-V4.1-Flash (12.32 GB 4-stream mHC + MLA OS)."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

_DROP_PREFIXES = ("vision.", "aligner.", "image_", "mtp.")


def _rename_deepseek_key(key: str) -> str:
    """Pure-CPU DeepSeek-V4.1 checkpoint key mapping matching mlx_lm deepseek_v41 layout."""
    if key == "head.weight":
        return "lm_head.weight"
    if key == "embed.weight":
        return "model.embed_tokens.weight"
    k = f"model.{key}"
    for old, new in (
        (".attn.", ".self_attn."), (".ffn.", ".mlp."),
        (".attn_norm.", ".input_layernorm."), (".ffn_norm.", ".post_attention_layernorm."),
        (".hc_attn_", ".attn_hc."), (".hc_ffn_", ".ffn_hc."), (".attn_sink", ".sinks"),
        (".wq_a.", ".q_a_proj."), (".wq_b.", ".q_b_proj."), (".wkv.", ".kv_proj."),
        (".wgate.", ".gate_proj."), (".wo_a.", ".o_a_proj."), (".wo_b.", ".o_b_proj."),
        (".q_norm.", ".q_a_norm."), (".compressor.norm.", ".compressor.kv_norm."),
        (".indexer.wk.", ".indexer.k_proj."), (".gate.bias", ".gate.e_score_correction_bias"),
        (".shared_experts.w1.", ".shared_experts.gate_proj."),
        (".shared_experts.w2.", ".shared_experts.down_proj."),
        (".shared_experts.w3.", ".shared_experts.up_proj."),
    ):
        k = k.replace(old, new)
    return k


def _sanitize_deepseek_loomcore_weights(
    raw: Mapping[str, Any], *, o_groups: int,
) -> tuple[dict[str, Any], set[str]]:
    """Strip `language_model.` prefix, drop vision/engram/bias_vl, map keys to mlx_lm deepseek_v41."""
    clean: dict[str, Any] = {}
    quant_prefixes: set[str] = set()
    for raw_k, val in raw.items():
        k = raw_k[len("language_model."):] if raw_k.startswith("language_model.") else raw_k
        if k.startswith(_DROP_PREFIXES) or ".engram." in k or k.endswith(".gate.bias_vl"):
            continue
        name = _rename_deepseek_key(k)
        # Checkpoint uses .indexer.wq_b.* -> mlx_lm Indexer uses .indexer.q_b_proj.*
        name = name.replace(".indexer.wq_b.", ".indexer.q_b_proj.")
        if name.endswith(".o_a_proj.weight") and val.ndim == 2:
            val = val.reshape(o_groups, -1, val.shape[-1])
        clean[name] = val
        if name.endswith(".scales"):
            quant_prefixes.add(name[: -len(".scales")])
    return clean, quant_prefixes


def make_sparse_deepseek_v41_experts(
    *,
    num_experts: int = 384,
    swiglu_limit: float = 10.0,
    bits: int = 4,
    group_size: int = 32,
    mode: str = "mxfp4",
    routing_policy: str = "zero_masked",
) -> Any:
    """Create a 0-byte-unmounted `SparseDeepSeekV41Experts` module with lazy router telemetry."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.deepseek_v41.layers import DeepseekV41SwiGLU

    class SparseDeepSeekV41Experts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_experts = int(num_experts)
            self.activation = DeepseekV41SwiGLU(float(swiglu_limit))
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

        def __call__(self, x: mx.array, indices: mx.array, weights: mx.array) -> mx.array:
            if self._telemetry_enabled:
                self._telemetry_buf.append((indices[None, ...], weights[None, ...]))
            if self._lut is None or self._projs is None:
                return mx.zeros_like(x, dtype=mx.float32)
            local = self._lut[indices]
            hit = local >= 0
            safe_i = mx.where(hit, local, mx.zeros_like(local))
            w_eff = mx.where(hit, weights.astype(mx.float32), mx.zeros_like(weights, dtype=mx.float32))
            if self.routing_policy == "renorm_if_hit":
                s_hit = mx.sum(w_eff, axis=-1, keepdims=True)
                s_orig = mx.sum(weights.astype(mx.float32), axis=-1, keepdims=True)
                w_eff = mx.where(s_hit > 1e-12, w_eff * (s_orig / mx.maximum(s_hit, 1e-12)), w_eff)
            x_exp = mx.expand_dims(x, (-2, -3))
            g = self._qmm(x_exp, "gate_proj", safe_i)
            u = self._qmm(x_exp, "up_proj", safe_i)
            h = self.activation(u, g).astype(x.dtype)
            d = self._qmm(h, "down_proj", safe_i).squeeze(-2)
            return mx.sum(d.astype(mx.float32) * w_eff[..., None], axis=1)

    return SparseDeepSeekV41Experts()


class DeepSeekV41LoomRuntime:
    """Standalone 12.32 GB LoomCore-DeepSeek-V4.1-Flash runtime (4-stream mHC + MLA + shared experts)."""

    def __init__(self, core_dir: Path, *, routing_policy: str = "zero_masked") -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm.models.deepseek_v41.config import ModelArgs
        from mlx_lm.models.deepseek_v41.model import Model as DSV41Model
        from transformers import AutoTokenizer

        t0 = time.perf_counter()
        self.core_dir = Path(core_dir).expanduser()
        self.cfg = json.loads((self.core_dir / "config.json").read_text(encoding="utf-8"))
        # Explicitly disable the 196.6 GB Engram N-gram lookup tables (stripped in LoomCore)
        args_dict = dict(self.cfg)
        if "text_config" in args_dict:
            args_dict["text_config"] = {**args_dict["text_config"], "engram_layer_ids": ()}
        else:
            args_dict["engram_layer_ids"] = ()
        self.args = ModelArgs.from_dict(args_dict)
        self.model = DSV41Model(self.args)

        for lyr in self.model.model.layers:
            lyr.mlp.experts = make_sparse_deepseek_v41_experts(
                num_experts=self.args.n_routed_experts,
                swiglu_limit=self.args.swiglu_limit,
                routing_policy=routing_policy,
            )

        raw = mx.load(str(self.core_dir / "loomcore.safetensors"))
        clean, quant_prefixes = _sanitize_deepseek_loomcore_weights(raw, o_groups=self.args.o_groups)
        del raw
        gc.collect()

        def _pred(path: str, module: Any) -> Any:
            if path in quant_prefixes:
                return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            return False

        nn.quantize(self.model, class_predicate=_pred)
        self.model.load_weights(list(clean.items()), strict=True)
        mx.eval(self.model.parameters())
        del clean
        gc.collect()
        mx.clear_cache()

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.core_dir), trust_remote_code=False)
        self.load_s = round(time.perf_counter() - t0, 2)
        self.mounted_provenance: list[dict[str, Any]] = []

    def make_cache(self) -> list[Any]:
        return self.model.make_cache()

    def unmount(self) -> None:
        import mlx.core as mx
        for lyr in self.model.model.layers:
            lyr.mlp.experts.mount([], {})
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
        bits, gs, mode = 4, 32, "mxfp4"
        prov: list[dict[str, Any]] = []
        proj_map = (("gate_proj", ("gate_proj", "w1")), ("up_proj", ("up_proj", "w3")), ("down_proj", ("down_proj", "w2")))

        for cd in cart_dirs:
            m = json.loads((Path(cd) / "manifest.json").read_text(encoding="utf-8"))
            eq = m.get("expert_quantization") or {}
            bits, gs, mode = int(eq.get("bits", 4)), int(eq.get("group_size", 32)), str(eq.get("mode", "mxfp4"))
            emap = m["control_map"] if use_ctrl else m["expert_map"]
            sf = mx.load(str(Path(cd) / "experts.safetensors"))
            for l_str, eids in emap.items():
                li = int(l_str)
                ld = by_l.setdefault(li, {})
                for pos, eid in enumerate(eids):
                    ei = int(eid)
                    if ei in ld:
                        continue
                    ent: dict[str, tuple[mx.array, mx.array, mx.array | None]] = {}
                    for dst_p, cands in proj_map:
                        src_p = next((cp for cp in cands if f"L{li}_{cp}_weight" in sf), dst_p)
                        w = sf[f"L{li}_{src_p}_weight"][pos]
                        sc = sf[f"L{li}_{src_p}_scales"][pos]
                        bi = sf[f"L{li}_{src_p}_biases"][pos] if f"L{li}_{src_p}_biases" in sf else None
                        ent[dst_p] = (w, sc, bi)
                    ld[ei] = ent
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
            self.model.model.layers[li].mlp.experts.mount(eids, projs, bits=bits, group_size=gs, mode=mode)
            mx.eval(*[t for tup in projs.values() for t in tup if t is not None])
            ld.clear()
        self.mounted_provenance = prov
        return {"union_k": union_k, "mount_ms": round((time.perf_counter() - t0) * 1000.0, 1), "provenance": prov}

    def forward_native(self, token_ids: Sequence[int], cache: list[Any] | None = None) -> Any:
        import mlx.core as mx
        return self.model(mx.array([list(token_ids)], dtype=mx.int32), cache=cache)

    def stream_generate(
        self, prompt: str, *, max_tokens: int = 96, stop_strings: Sequence[str] = ("<｜end▁of▁sentence｜>", "<|eos_token|>"),
        stats_out: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        import mlx.core as mx

        t0 = time.perf_counter()
        ids = list(self.tokenizer.encode(prompt, add_special_tokens=True))
        cache = self.make_cache()
        eos_id = getattr(self.tokenizer, "eos_token_id", 1)
        eos_set = {eos_id} if isinstance(eos_id, int) else set(eos_id or [1])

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
            ids = list(self.tokenizer.encode(txt, add_special_tokens=True))
            if len(ids) < 2:
                continue
            lg = self.forward_native(ids[:-1], cache=None)[0].astype(mx.float32)
            mx.eval(lg)
            v, tgt = np.asarray(lg, dtype=np.float64), np.asarray(ids[1:], dtype=np.int64)
            m = v.max(axis=-1, keepdims=True)
            tot_nll += float(np.sum(m[:, 0] + np.log(np.sum(np.exp(v - m), axis=-1)) - v[np.arange(len(tgt)), tgt]))
            tot_tok += len(tgt)
        return round(math.exp(tot_nll / max(1, tot_tok)), 3)
