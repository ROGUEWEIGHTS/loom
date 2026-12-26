# Depends on: __future__, gc, json, pathlib, time, typing, numpy, mlx.core, mlx.nn, mlx.utils, loom.qwen4_backbone, loom.schema, loom.sparse_moe, transformers.
# Provides: Standalone LoomCoreRuntime (~2.84 GB Lite / ~2.06 GB Q4, zero 35B model loaded, zero omlx/mlx_vlm dependency by default) supporting native L00..L39 KV-cached decode, cached L00 s3 tape forging, cross-family L_cut..L39 docking, and sub-second Q4/Q6/delta .loomcart/ hot-swap & stacking.
"""Standalone LoomCore MLX runtime: self-contained 4-Bus OS + sparse .loomcart/ hot-swap."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from loom.qwen4_backbone import Qwen4Config, Qwen4LanguageModel
from loom.schema import validate_loomcore
from loom.sparse_moe import SparseCartridgeMoeBlock, load_and_merge_cartridges


def _apply_optional_qwen4_patch() -> None:
    try:
        from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

        apply_mlx_vlm_qwen4_exp_compat_patch()
    except ImportError:
        pass


_QWEN4_PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class _TiktokenCoreTokenizer:
    """Zero-remote-code tiktoken wrapper matching Qwen4Tokenizer exact IDs without xgrammar."""

    def __init__(self, core_dir: Path) -> None:
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        cfg = json.loads((core_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        ranks = load_tiktoken_bpe(str(core_dir / "tiktoken.model"))
        special = {v["content"]: int(k) for k, v in cfg.get("added_tokens_decoder", {}).items()}
        self._enc = tiktoken.Encoding(name="qwen4", pat_str=_QWEN4_PAT_STR, mergeable_ranks=ranks, special_tokens=special)
        eos_tok = cfg.get("eos_token", "<|im_end|>")
        if isinstance(eos_tok, dict):
            eos_tok = eos_tok.get("content", "<|im_end|>")
        self.eos_token_id: int | None = special.get(str(eos_tok))
        self.vocab_size: int = self._enc.n_vocab

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return self._enc.encode(text, disallowed_special=())

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        ids = [int(t) for t in token_ids]
        if skip_special_tokens:
            ids = [t for t in ids if t not in self._enc.special_tokens_set]
        return self._enc.decode(ids, errors="replace")


def _load_tokenizer(core_dir: Path):
    if (core_dir / "tiktoken.model").is_file() and (core_dir / "tokenizer_config.json").is_file():
        return _TiktokenCoreTokenizer(core_dir)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(core_dir))


class LoomCoreRuntime:
    """Standalone Qwen4 Structural Intelligence OS with 0-byte sparse zero_masked .loomcart/ slots."""

    def __init__(
        self,
        core_dir: Path,
        *,
        load_l00_forge: bool = True,
        verify_sha: bool = True,
        cache_limit_mb: int = 256,
        backend: str = "standalone",
    ):
        t0 = time.perf_counter()
        self.core_dir = Path(core_dir).expanduser()
        self.backend = str(backend)
        self.manifest = validate_loomcore(self.core_dir) if verify_sha else json.loads((self.core_dir / "manifest.json").read_text())
        self.cfg = json.loads((self.core_dir / "config.json").read_text())
        self.expert_quant = dict(self.cfg["expert_quantization"])
        self.l00_quant = dict(self.cfg.get("l00_quantization", self.expert_quant))

        mx.set_cache_limit(cache_limit_mb * 1024 * 1024)
        if self.backend == "standalone":
            q4_cfg = Qwen4Config.from_dict(self.cfg["text_config"])
            lm = Qwen4LanguageModel(q4_cfg, expert_quant=self.expert_quant)
        elif self.backend == "omlx":
            _apply_optional_qwen4_patch()
            try:
                from mlx_vlm.models.qwen4_exp.config import ModelConfig, TextConfig
                from mlx_vlm.models.qwen4_exp.language import LanguageModel
            except ImportError as exc:
                raise RuntimeError("backend='omlx' requires optional `mlx-vlm` + `omlx`; omit backend to use pure-MLX standalone.") from exc
            text_args = TextConfig.from_dict(self.cfg["text_config"])
            text_args.ple_layer_ids = []
            model_cfg = ModelConfig(model_type="qwen4_exp", text_config=text_args, vision_config=None)
            lm = LanguageModel(text_args, config=model_cfg)
            for layer in lm.model.layers:
                old = layer.mlp
                layer.mlp = SparseCartridgeMoeBlock(
                    old.gate, old.shared_expert, old.shared_expert_gate,
                    num_experts=old.num_experts, top_k=old.top_k, norm_topk_prob=old.norm_topk_prob,
                    bits=int(self.expert_quant["bits"]), group_size=int(self.expert_quant["group_size"]), mode=str(self.expert_quant["mode"]),
                )
        else:
            raise ValueError(f"Unknown LoomCore backend {self.backend!r}; expected 'standalone' or 'omlx'")

        weights = mx.load(str(self.core_dir / "loomcore.safetensors"))
        wkeys = set(weights.keys())
        q_cfg = self.cfg.get("quantization", {})
        def_bits, def_gs = int(q_cfg.get("bits", 6)), int(q_cfg.get("group_size", 64))

        def _pred(path: str, module: nn.Module):
            if f"{path}.scales" not in wkeys:
                return False
            ov = q_cfg.get(path)
            if isinstance(ov, dict):
                return {"bits": int(ov["bits"]), "group_size": int(ov["group_size"]), "mode": str(ov.get("mode", "affine"))}
            return True

        nn.quantize(lm, group_size=def_gs, bits=def_bits, class_predicate=_pred)
        lm.load_weights(list(weights.items()), strict=True)
        mx.eval(lm.parameters())
        del weights
        gc.collect()
        mx.clear_cache()

        self.lm = lm
        self.model = lm.model
        self.layers = lm.model.layers
        self.tokenizer = _load_tokenizer(self.core_dir)
        self.mounted_meta: dict[str, Any] = {"cartridges": [], "union_k": 0}
        self._l00_forge_loaded = False

        if load_l00_forge and (self.core_dir / "l00_forge_experts.safetensors").is_file():
            self.load_l00_forge_experts()
        self.load_elapsed_s = round(time.perf_counter() - t0, 2)

    def load_l00_forge_experts(self) -> None:
        fp = self.core_dir / "l00_forge_experts.safetensors"
        if not fp.is_file():
            return
        d = mx.load(str(fp))
        prefix = "model.layers.0.mlp.switch_mlp"
        projs = {p: (d[f"{prefix}.{p}.weight"], d[f"{prefix}.{p}.scales"], d.get(f"{prefix}.{p}.biases")) for p in ("gate_proj", "up_proj", "down_proj")}
        n_exp = int(projs["gate_proj"][0].shape[0])
        self.layers[0].mlp.mount_experts(list(range(n_exp)), projs, bits=int(self.l00_quant["bits"]), group_size=int(self.l00_quant["group_size"]))
        mx.eval(*[t for tup in projs.values() for t in tup if t is not None])
        self._l00_forge_loaded = True
        del d
        gc.collect()
        mx.clear_cache()

    def unmount(self, *, keep_l00_forge: bool = True) -> None:
        start = 1 if (keep_l00_forge and self._l00_forge_loaded) else 0
        for li in range(start, len(self.layers)):
            self.layers[li].mlp.unmount_experts()
        self.mounted_meta = {"cartridges": [], "union_k": 0}
        gc.collect()
        mx.clear_cache()

    def mount(self, *cart_dirs: Path, use_control_map: bool = False, keep_l00_forge: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.unmount(keep_l00_forge=keep_l00_forge)
        if not cart_dirs:
            return {"mount_ms": 0.0, **self.mounted_meta}
        merged_ids, merged_projs, meta = load_and_merge_cartridges(cart_dirs, use_control_map=use_control_map)
        eq = meta.get("expert_quantization") or self.expert_quant
        for li, eids in merged_ids.items():
            if li == 0 and keep_l00_forge and self._l00_forge_loaded:
                continue
            self.layers[li].mlp.mount_experts(eids, merged_projs[li], bits=int(eq["bits"]), group_size=int(eq["group_size"]))
            mx.eval(*[t for tup in merged_projs[li].values() for t in tup if t is not None])
        meta["mount_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        meta["mounted_mb"] = round(self.mounted_cartridge_bytes() / 1e6, 2)
        self.mounted_meta = meta
        return meta

    def core_param_bytes(self) -> int:
        return int(sum(int(v.nbytes) for _, v in tree_flatten(self.lm.parameters())))

    def mounted_cartridge_bytes(self, *, include_l00: bool = False) -> int:
        start = 0 if include_l00 else 1
        return int(sum(self.layers[i].mlp.mounted_bytes for i in range(start, len(self.layers))))

    def make_cache(self):
        return self.lm.make_cache()

    def capture_l00_s3_mx(self, token_ids: Sequence[int], *, cache: list[Any] | None = None) -> mx.array:
        inp = mx.array([list(token_ids)], dtype=mx.int32)
        h = mx.tile(self.model.embed_tokens(inp), (1, 1, self.model.args.hc_count))
        l0_cache = None if cache is None else cache[0]
        if self.backend == "standalone":
            comp = self.layers[0](h, mask=None, cache=l0_cache)
            return comp[:, :, 3 * 2048 : 4 * 2048]

        from mlx_vlm.models.qwen4_exp import hc_fused
        from mlx_vlm.models.qwen4_exp.language import _hc_write

        defer = hc_fused.write_enabled()
        res = self.layers[0](h, inp, mask=None, cache=l0_cache, position_ids=None, gdn_sink=None, target_verify=False, write=None, defer_write=defer)
        comp = _hc_write(res[0], *res[1:]) if defer else res
        return comp[:, :, 3 * 2048 : 4 * 2048]

    def forward_from_cut(self, cut_layer: int, h_4bus_in: mx.array, *, cache: list[Any] | None = None, offset: int = 0) -> mx.array:
        h = h_4bus_in.astype(mx.bfloat16)
        T = int(h.shape[1])
        if self.backend == "standalone":
            fa_mask = "causal" if T > 1 else None
            for idx in range(cut_layer, len(self.layers)):
                layer = self.layers[idx]
                l_cache = None if cache is None else cache[idx]
                h = layer(h, mask=(None if layer.is_linear else fa_mask), cache=l_cache, offset=offset)
            mixed = self.model.hyper_connection_mixer(h)
            proj = self.model.embed_tokens.as_linear if self.lm.args.tie_word_embeddings else self.lm.lm_head
            return proj(mixed)

        from mlx_vlm.models.qwen4_exp import hc_fused
        from mlx_vlm.models.qwen4_exp.language import _create_qwen3_5_attention_mask

        fa_cache = None
        if cache is not None:
            fa_idx = next((i for i in range(cut_layer, len(self.layers)) if not self.layers[i].is_linear), None)
            fa_cache = cache[fa_idx] if fa_idx is not None else None
        fa_mask = _create_qwen3_5_attention_mask(h, fa_cache)
        pos_ids = mx.broadcast_to(mx.arange(offset, offset + T, dtype=mx.int32).reshape(1, 1, T), (3, 1, T))
        defer = hc_fused.write_enabled()
        write = None

        for idx in range(cut_layer, len(self.layers)):
            layer = self.layers[idx]
            out = layer(
                h, None, mask=(None if layer.is_linear else fa_mask), cache=(None if cache is None else cache[idx]),
                position_ids=pos_ids, gdn_sink=None, target_verify=False, write=write, defer_write=defer,
            )
            if defer:
                h, write = out[0], out[1:]
            else:
                h = out

        mixed = self.model.hyper_connection_mixer(h, target_verify=False, write=write)[0] if write is not None else self.model.hyper_connection_mixer(h, target_verify=False)
        proj = self.model.embed_tokens.as_linear if self.lm.args.tie_word_embeddings else self.lm.lm_head
        return proj(mixed)

    def forward_native(self, input_ids: mx.array, *, cache: list[Any] | None = None) -> mx.array:
        out = self.lm(input_ids, cache=cache)
        return out.logits if hasattr(out, "logits") else out

    def stream_generate_native(self, prompt: str, *, max_tokens: int = 48, stop_strings: Sequence[str] = ("\n",)) -> Iterator[tuple[int, str]]:
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        cache = self.make_cache()
        logits = self.forward_native(mx.array([ids], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(logits[0, -1, :]).item())
        eos = self.tokenizer.eos_token_id
        acc = ""
        for _ in range(max_tokens):
            if eos is not None and tok == eos:
                break
            piece = self.tokenizer.decode([tok])
            acc += piece
            yield tok, piece
            if any(s in acc for s in stop_strings):
                break
            logits = self.forward_native(mx.array([[tok]], dtype=mx.int32), cache=cache)
            tok = int(mx.argmax(logits[0, -1, :]).item())
