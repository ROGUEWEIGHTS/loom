# Depends on: __future__, gc, json, pathlib, time, typing, mlx.core, mlx.nn, mlx_lm.models.cache, transformers, loom.runtime.{console,dory2_layers}.
# Provides: `Dory2Model` (4-loop recurrent transformer with tap capture & post-norm hidden export) and `load_dory2_host` (Q4 with 8-bit loop machinery, zero hardcoded paths).
"""Standalone MLX Dory 2.0 4B looped host model and loader for Loom Round-Trip Co-Processor."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache, KVCache

from loom.runtime.dory2_layers import (
    DecoderLayer,
    Dory2Args,
    LoopConditioner,
    LoopSeam,
    StateUpdate,
    create_attention_mask,
    create_ssm_mask,
)


class _VecCache:
    def __init__(self) -> None:
        self.table: dict[int, Any] = {}


class Dory2Backbone(nn.Module):
    def __init__(self, args: Dory2Args) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm_f = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.loop_conditioner = LoopConditioner(args)
        self.loop_seam = LoopSeam(args)
        self.state_update = StateUpdate(args)


class Dory2Model(nn.Module):
    """NVIDIA Nemotron-Labs Dory 2.0 4B looped transformer with tap-capture and post-norm write-back support."""

    def __init__(self, args: Dory2Args) -> None:
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Dory2Backbone(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self._vec = _VecCache()

    def set_loops(self, n: int) -> None:
        if not 1 <= n <= self.args.loop_conditioning_max_loops:
            raise ValueError(f"loops must be 1..{self.args.loop_conditioning_max_loops}")
        self.args.n_recurrent_loops = int(n)

    def _vectors(self, n: int) -> tuple[Any, Any, Any]:
        if n in self._vec.table:
            return self._vec.table[n]
        a, m = self.args, self.model
        budget = min(n, a.loop_conditioning_max_loops) / a.loop_conditioning_max_loops
        conds = [m.loop_conditioner((t + 1) / n, budget) for t in range(n)]
        lo, hi = a.n_input_layers, a.n_input_layers + a.n_recurrent_layers
        rec = [{i: m.layers[i].loop_conditioning.vectors(c) for i in range(lo, hi)} for c in conds]
        out = {i: m.layers[i].loop_conditioning.vectors(conds[-1]) for i in range(hi, a.num_hidden_layers)}
        seam = [m.loop_seam.vectors(c, t) for t, c in enumerate(conds)]
        mx.eval(rec, out, list(seam))
        self._vec.table[n] = (rec, out, seam)
        return self._vec.table[n]

    def _cache_plan(self) -> tuple[dict[tuple[int, int], int], int]:
        a = self.args
        assert a.layer_types is not None
        lo, hi = a.n_input_layers, a.n_input_layers + a.n_recurrent_layers
        plan: dict[tuple[int, int], int] = {}
        n = 0
        for i, t in enumerate(a.layer_types):
            if t == "mlp":
                continue
            if lo <= i < hi:
                shared = None
                for lp in range(a.n_recurrent_loops):
                    if t == "full_attention" and a.recurrent_kv_cache_mode == "last_loop":
                        if shared is None:
                            shared, n = n, n + 1
                        plan[(i, lp)] = shared
                    else:
                        plan[(i, lp)], n = n, n + 1
            else:
                plan[(i, 0)], n = n, n + 1
        return plan, n

    def make_cache(self) -> list[Any]:
        assert self.args.layer_types is not None
        plan, n = self._cache_plan()
        kinds: list[str] = [""] * n
        for (i, _), c in plan.items():
            kinds[c] = self.args.layer_types[i]
        return [KVCache() if k == "full_attention" else ArraysCache(size=2) for k in kinds]

    def forward_post_norm(
        self,
        inputs: mx.array,
        *,
        cache: list[Any] | None = None,
        capture_taps: bool = False,
    ) -> tuple[mx.array, dict[str, mx.array]]:
        """Run 4-loop forward returning `(h_post_norm (B, S, 3072), taps_dict)` for clean post-norm write-back."""
        a, m = self.args, self.model
        assert a.layer_types is not None
        n = a.n_recurrent_loops
        rec, out_vec, seam = self._vectors(n)
        plan, ncache = self._cache_plan()
        if cache is None:
            cache = [None] * ncache
        last_loop = a.recurrent_kv_cache_mode == "last_loop"

        h = m.embed_tokens(inputs)
        s_len = h.shape[1]
        attn_i = next(i for i, t in enumerate(a.layer_types) if t == "full_attention")
        ssm_i = next(i for i, t in enumerate(a.layer_types) if t == "linear_attention")
        attn_mask = create_attention_mask(h, cache[plan[(attn_i, 0)]])
        ssm_mask = create_ssm_mask(h, cache[plan[(ssm_i, 0)]])

        def _run(i: int, x: mx.array, vec: Any, loop: int) -> mx.array:
            layer = m.layers[i]
            c = None
            if layer.layer_type != "mlp":
                c = cache[plan[(i, loop)]]
                if last_loop and loop > 0 and layer.layer_type == "full_attention" and c is not None:
                    c.trim(s_len)
            return layer(x, vec, attn_mask, ssm_mask, c)

        taps: dict[str, mx.array] = {}
        lo, hi = a.n_input_layers, a.n_input_layers + a.n_recurrent_layers
        if capture_taps:
            taps["embed"] = h[0]
        for i in range(lo):
            h = _run(i, h, None, 0)
        if capture_taps:
            taps["post_input"] = h[0]
        input_h = state = h
        for loop in range(n):
            loop_input = state + input_h
            x = m.loop_seam.entry(loop_input, input_h, seam[loop]) if loop > 0 else loop_input
            for i in range(lo, hi):
                x = _run(i, x, rec[loop][i], loop)
            new_state = m.state_update(state, x, loop_input)
            state = state + seam[loop][3] * (new_state - state)
            if capture_taps and loop == (n // 2 - 1):
                taps["mid_loop"] = state[0]
        h = state
        if capture_taps:
            taps["post_loop"] = h[0]
        for i in range(hi, a.num_hidden_layers):
            h = _run(i, h, out_vec[i], 0)
        return m.norm_f(h), taps

    def project_logits(self, h_post_norm: mx.array) -> mx.array:
        return self.model.embed_tokens.as_linear(h_post_norm) if self.args.tie_word_embeddings else self.lm_head(h_post_norm)

    def __call__(self, inputs: mx.array, cache: list[Any] | None = None) -> mx.array:
        h_pn, _ = self.forward_post_norm(inputs, cache=cache, capture_taps=False)
        return self.project_logits(h_pn)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        for k, v in weights.items():
            if k.endswith("conv1d.weight") and v.ndim == 3 and v.shape[-1] != 1:
                v = v.moveaxis(2, 1)
            out[k] = v
        if self.args.tie_word_embeddings:
            out.pop("lm_head.weight", None)
        return out

    @property
    def quant_predicate(self):
        def _pred(path: str, module: Any) -> Any:
            if not hasattr(module, "to_quantized") or module.weight.shape[-1] % 64 != 0:
                return False
            if any(k in path for k in ("loop_conditioning", "loop_conditioner", "loop_seam", "state_update")):
                return {"group_size": 64, "bits": 8, "mode": "affine"}
            return True

        return _pred


def load_dory2_host(
    repo_or_path: str | Path,
    *,
    loops: int = 4,
    quantize_q4: bool = True,
) -> tuple[Dory2Model, Any]:
    """Load NVIDIA Nemotron-Labs Dory 2.0 4B from a local path or Hugging Face Hub snapshot."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, PreTrainedConfig
    from loom.runtime.console import resolve_local_hf_snapshot

    t0 = time.perf_counter()
    p = Path(str(repo_or_path)).expanduser()
    if p.is_dir() and (p / "config.json").is_file():
        model_dir = p
    else:
        local = resolve_local_hf_snapshot(str(repo_or_path))
        model_dir = Path(local) if local else Path(snapshot_download(str(repo_or_path)))

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg["n_recurrent_loops"] = int(loops)
    args = Dory2Args.from_dict(cfg)
    model = Dory2Model(args)
    try:
        tok = AutoTokenizer.from_pretrained(str(model_dir), config=PreTrainedConfig(), fix_mistral_regex=True)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(str(model_dir), config=PreTrainedConfig())

    weights: dict[str, mx.array] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        weights.update(mx.load(str(sf)))
    model.load_weights(list(model.sanitize(weights).items()), strict=True)
    del weights
    mx.eval(model.parameters())
    if quantize_q4:
        nn.quantize(model, group_size=64, bits=4, class_predicate=model.quant_predicate)
        mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()
    print(f"[loom serve] Loaded Dory 2.0 4B (loops={loops}, q4={quantize_q4}) in {time.perf_counter()-t0:.1f}s | RAM={mx.get_active_memory()/1e9:.2f} GB", flush=True)
    return model, tok
