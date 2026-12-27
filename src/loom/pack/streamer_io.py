# Depends on: __future__, gc, json, shutil, time, pathlib, typing, mlx.core, loom.pack.schema.
# Provides: Memory-bounded MLX ShardStreamReader (<3 GB RAM), standalone LoomCore structural OS extractor, and direct Q4 safetensors .loomcart/ slicer with strict discovery_mechanism enforcement.
"""Shard-streaming MLX I/O for LoomCore extraction and direct Q4 .loomcart/ slicing."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence

import mlx.core as mx

from loom.pack.schema import SCHEMA_VERSION, sha256_file, validate_discovery_mechanism

PROJS = ("gate_proj", "up_proj", "down_proj")
_TOK_FILES = (
    "tiktoken.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
)


class ShardStreamReader:
    """Memory-bounded safetensors reader holding at most one shard in RAM at a time."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir).expanduser()
        self.config = json.loads((self.model_dir / "config.json").read_text())
        idx_p = self.model_dir / "model.safetensors.index.json"
        if idx_p.is_file():
            self.weight_map: dict[str, str] = json.loads(idx_p.read_text())["weight_map"]
        else:
            sf = self.model_dir / "model.safetensors"
            if not sf.is_file():
                raise FileNotFoundError(f"No model.safetensors[.index.json] in {self.model_dir}")
            d = mx.load(str(sf))
            self.weight_map = {k: "model.safetensors" for k in d.keys()}
            del d
        self._cached_name: str | None = None
        self._cached_shard: dict[str, mx.array] | None = None

    def get_shard(self, shard_name: str) -> dict[str, mx.array]:
        if self._cached_name != shard_name:
            self._cached_shard = None
            gc.collect()
            mx.clear_cache()
            self._cached_shard = mx.load(str(self.model_dir / shard_name))
            self._cached_name = shard_name
        return self._cached_shard  # type: ignore[return-value]

    def clear_cache(self) -> None:
        self._cached_name = None
        self._cached_shard = None
        gc.collect()
        mx.clear_cache()


def is_loomcore_tensor(key: str) -> bool:
    """True iff tensor belongs to Qwen4's connected structural OS (excludes vision, MTP, L01 PLE, routed experts)."""
    if any(tok in key for tok in ("vision", "visual", "mtp", ".ple.", "switch_mlp")):
        return False
    return key.startswith("language_model.")


def _strip_lm_prefix(key: str) -> str:
    return key[len("language_model.") :] if key.startswith("language_model.") else key


def _filter_core_quant_config(raw_q: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in raw_q.items():
        if k in ("bits", "group_size", "mode"):
            out[k] = v
        elif isinstance(v, Mapping) and is_loomcore_tensor(k):
            out[_strip_lm_prefix(k)] = dict(v)
    return out


def extract_loomcore(donor_dir: Path, out_dir: Path, *, donor_id: str | None = None) -> dict[str, Any]:
    """Stream-extract standalone LoomCore structural OS + L00 forge one shard at a time (<3 GB RAM)."""
    t0 = time.perf_counter()
    donor_dir, out_dir = Path(donor_dir).expanduser(), Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = ShardStreamReader(donor_dir)
    cfg = reader.config
    wmap = reader.weight_map
    d_id = donor_id or donor_dir.name

    by_shard: dict[str, list[str]] = {}
    l00_by_shard: dict[str, list[str]] = {}
    for k, sn in wmap.items():
        if is_loomcore_tensor(k):
            by_shard.setdefault(sn, []).append(k)
        elif k.startswith("language_model.model.layers.0.mlp.switch_mlp."):
            l00_by_shard.setdefault(sn, []).append(k)

    core_tensors: dict[str, mx.array] = {}
    l00_tensors: dict[str, mx.array] = {}
    for sn in sorted(set(by_shard) | set(l00_by_shard)):
        shard = reader.get_shard(sn)
        added = []
        for k in by_shard.get(sn, ()):
            dk = _strip_lm_prefix(k)
            core_tensors[dk] = shard[k]
            added.append(core_tensors[dk])
        for k in l00_by_shard.get(sn, ()):
            dk = _strip_lm_prefix(k)
            l00_tensors[dk] = shard[k]
            added.append(l00_tensors[dk])
        if added:
            mx.eval(*added)
    reader.clear_cache()

    weights_path = out_dir / "loomcore.safetensors"
    mx.save_safetensors(str(weights_path), core_tensors)
    total_bytes = sum(int(v.nbytes) for v in core_tensors.values())
    n_tensors = len(core_tensors)
    del core_tensors

    l00_path = out_dir / "l00_forge_experts.safetensors"
    l00_bytes = 0
    if l00_tensors:
        mx.save_safetensors(str(l00_path), l00_tensors)
        l00_bytes = sum(int(v.nbytes) for v in l00_tensors.values())
    del l00_tensors
    gc.collect()
    mx.clear_cache()

    text_cfg = dict(cfg.get("text_config", cfg))
    text_cfg["ple_layer_ids"] = []
    raw_q = cfg.get("quantization", {})
    out_cfg = {
        "loomcore_version": SCHEMA_VERSION,
        "donor_id": d_id,
        "text_config": text_cfg,
        "quantization": _filter_core_quant_config(raw_q),
        "expert_quantization": {
            "bits": int(raw_q.get("bits", 6)),
            "group_size": int(raw_q.get("group_size", 64)),
            "mode": str(raw_q.get("mode", "affine")),
        },
    }
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(out_cfg, indent=2) + "\n")

    copied_tok = []
    for fn in _TOK_FILES:
        sp = donor_dir / fn
        if sp.is_file():
            shutil.copy2(sp, out_dir / fn)
            copied_tok.append(fn)

    files: dict[str, dict[str, Any]] = {
        "loomcore.safetensors": {"sha256": sha256_file(weights_path), "bytes": int(weights_path.stat().st_size)},
        "config.json": {"sha256": sha256_file(cfg_path), "bytes": int(cfg_path.stat().st_size)},
    }
    if l00_bytes > 0:
        files["l00_forge_experts.safetensors"] = {"sha256": sha256_file(l00_path), "bytes": int(l00_path.stat().st_size)}

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "loomcore",
        "donor_id": d_id,
        "n_layers": int(text_cfg["num_hidden_layers"]),
        "hidden_size": int(text_cfg["hidden_size"]),
        "hc_count": int(text_cfg.get("hc_count", 4)),
        "vocab_size": int(text_cfg["vocab_size"]),
        "n_tensors": n_tensors,
        "tensor_bytes": total_bytes,
        "disk_gb": round(weights_path.stat().st_size / 1e9, 4),
        "ple_included": False,
        "routed_experts_included": False,
        "routing_policy": "zero_masked",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tokenizer_files": copied_tok,
        "files": files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _norm_emap(raw: Mapping[Any, Sequence[int]]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for k, v in sorted((int(k), v) for k, v in raw.items()):
        ids = sorted({int(e) for e in v})
        if ids:
            out[str(k)] = ids
    return out


def pack_q4_cartridge_from_shards(
    donor_dir: Path,
    manifest_in: Mapping[str, Any],
    out_dir: Path,
    *,
    bits: int = 4,
    group_size: int = 64,
    use_control_map: bool = False,
) -> dict[str, Any]:
    """Stream-slice Qwen4 donor shards one at a time into a sealed Q4 safetensors .loomcart/."""
    donor_dir, out_dir = Path(donor_dir).expanduser(), Path(out_dir).expanduser()
    mech = "random_ctrl" if use_control_map else validate_discovery_mechanism(manifest_in)
    raw_map = manifest_in["control_map"] if use_control_map else manifest_in["expert_map"]
    emap = _norm_emap(raw_map)
    cmap = {} if use_control_map else _norm_emap(manifest_in.get("control_map") or {})

    reader = ShardStreamReader(donor_dir)
    q_cfg = reader.config.get("quantization", {})
    src_bits, src_gs, src_mode = int(q_cfg.get("bits", 6)), int(q_cfg.get("group_size", 64)), str(q_cfg.get("mode", "affine"))
    wmap = reader.weight_map

    needed_by_shard: dict[str, list[tuple[int, str, str]]] = {}
    for l_str in emap:
        li = int(l_str)
        for proj in PROJS:
            p = f"language_model.model.layers.{li}.mlp.switch_mlp.{proj}"
            needed_by_shard.setdefault(wmap[f"{p}.weight"], []).append((li, proj, p))

    out_tensors: dict[str, mx.array] = {}
    for sn, items in sorted(needed_by_shard.items()):
        shard = reader.get_shard(sn)
        extra_shards: dict[str, dict[str, mx.array]] = {}

        def _get(k: str) -> mx.array:
            ksn = wmap[k]
            if ksn == sn:
                return shard[k]
            if ksn not in extra_shards:
                extra_shards[ksn] = mx.load(str(donor_dir / ksn))
            return extra_shards[ksn][k]

        for li, proj, p in items:
            idx_mx = mx.array(emap[str(li)], dtype=mx.int32)
            w_sub, sc_sub = _get(f"{p}.weight")[idx_mx], _get(f"{p}.scales")[idx_mx]
            bi_sub = _get(f"{p}.biases")[idx_mx] if f"{p}.biases" in wmap else None
            fp = mx.dequantize(w_sub, sc_sub, bi_sub, group_size=src_gs, bits=src_bits, mode=src_mode).astype(mx.bfloat16)
            res = mx.quantize(fp, group_size=group_size, bits=bits, mode="affine")
            qw, qsc = res[0], res[1]
            qbi = res[2] if len(res) == 3 else None
            mx.eval(qw, qsc, *([qbi] if qbi is not None else []))
            out_tensors[f"L{li}_{proj}_weight"] = qw
            out_tensors[f"L{li}_{proj}_scales"] = qsc
            if qbi is not None:
                out_tensors[f"L{li}_{proj}_biases"] = qbi
        del extra_shards
    reader.clear_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    sf_path = out_dir / "experts.safetensors"
    mx.save_safetensors(str(sf_path), out_tensors)
    del out_tensors
    gc.collect()
    mx.clear_cache()

    tcfg = reader.config.get("text_config", reader.config)
    k_kept = sum(len(v) for v in emap.values())
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "loomcart",
        "domain_id": str(manifest_in["domain_id"]),
        "discovery_mechanism": mech,
        "description": str(manifest_in.get("description", "")),
        "donor": {
            "id": donor_dir.name,
            "cut_layer": int(manifest_in.get("donor", {}).get("cut_layer", 4)),
            "n_layers": int(tcfg["num_hidden_layers"]),
            "num_experts_per_layer": int(tcfg["num_experts"]),
            "top_k": int(tcfg["num_experts_per_tok"]),
        },
        "routing_policy": str(manifest_in.get("routing_policy", "zero_masked")),
        "expert_quantization": {"bits": int(bits), "group_size": int(group_size), "mode": "affine"},
        "weights_included": True,
        "weights_format": "safetensors",
        "pruning": {"discovery_mechanism": mech, "k_kept": k_kept, "n_layers_active": len(emap)},
        "expert_map": emap,
        "control_map": cmap,
        "leakage_audit": dict(manifest_in.get("leakage_audit", {"status": "unmeasured", "zero_leakage_checked": False})),
        "files": {"experts.safetensors": {"sha256": sha256_file(sf_path), "bytes": int(sf_path.stat().st_size)}},
    }
    if manifest_in.get("discovery_meta"):
        manifest["discovery_meta"] = dict(manifest_in["discovery_meta"])
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
