# Depends on: __future__, gc, json, pathlib, shutil, time, typing, mlx.core, loom.pack.schema.
# Provides: Universal single-shard `ShardStreamReader` for extracting standalone `LoomCore` structural OS packages and slicing sparse `.loomcart/` experts from 26B-600B+ MoE checkpoints in <8 GB peak MLX RAM.
"""Universal 1-shard-at-a-time LoomCore OS extractor and sparse expert slicer for large MoEs."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Mapping, Sequence

import mlx.core as mx

from loom.pack.schema import SCHEMA_VERSION, sha256_file

_TOK_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tiktoken.model",
    "chat_template.jinja",
    "generation_config.json",
)


class ShardStreamReader:
    """Memory-bounded safetensors reader holding at most 1 shard in RAM for 26B-600B+ streaming."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        idx_p = self.model_dir / "model.safetensors.index.json"
        if idx_p.is_file():
            self.weight_map: dict[str, str] = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        else:
            sf = self.model_dir / "model.safetensors"
            if not sf.is_file():
                raise FileNotFoundError(f"No model.safetensors[.index.json] in {self.model_dir}")
            d = mx.load(str(sf))
            self.weight_map = {k: "model.safetensors" for k in d.keys()}
            del d
        self._cached_name: str | None = None
        self._cached_shard: dict[str, mx.array] | None = None

    def _get_shard(self, shard_name: str) -> dict[str, mx.array]:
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

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    def load_keys(self, keys: Sequence[str], *, strip_prefix: str = "") -> dict[str, mx.array]:
        """Load an exact subset of tensor keys grouped by shard to minimize disk seeks."""
        by_shard: dict[str, list[str]] = {}
        for k in keys:
            if k in self.weight_map:
                by_shard.setdefault(self.weight_map[k], []).append(k)
        out: dict[str, mx.array] = {}
        ordered = sorted(by_shard.keys(), key=lambda s: (0 if s == self._cached_name else 1, s))
        for sn in ordered:
            sh = self._get_shard(sn)
            batch = []
            for k in by_shard[sn]:
                dk = k[len(strip_prefix):] if (strip_prefix and k.startswith(strip_prefix)) else k
                arr = sh[k]
                out[dk] = arr
                batch.append(arr)
            if batch:
                mx.eval(*batch)
        return out

    def extract_structural_os(
        self,
        out_dir: Path,
        *,
        keep_fn: Callable[[str], bool],
        donor_id: str,
        strip_prefix: str = "",
        extra_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Stream all shards once (<4-8 GB peak RAM) and seal a standalone LoomCore OS package."""
        t0 = time.perf_counter()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        by_shard: dict[str, list[str]] = {}
        for k, sn in self.weight_map.items():
            if keep_fn(k):
                by_shard.setdefault(sn, []).append(k)

        core_tensors: dict[str, mx.array] = {}
        for sn in sorted(by_shard.keys()):
            sh = self._get_shard(sn)
            added = []
            for k in by_shard[sn]:
                dk = k[len(strip_prefix):] if (strip_prefix and k.startswith(strip_prefix)) else k
                core_tensors[dk] = sh[k]
                added.append(core_tensors[dk])
            if added:
                mx.eval(*added)
        self.clear_cache()

        weights_path = out_dir / "loomcore.safetensors"
        mx.save_safetensors(str(weights_path), core_tensors)
        tot_bytes = sum(int(v.nbytes) for v in core_tensors.values())
        n_tensors = len(core_tensors)
        del core_tensors
        gc.collect()
        mx.clear_cache()

        raw_q = self.config.get("quantization", {})
        clean_q: dict[str, Any] = {}
        for k, v in raw_q.items():
            if k in ("bits", "group_size", "mode"):
                clean_q[k] = v
            elif isinstance(v, dict) and keep_fn(k + ".weight"):
                dk = k[len(strip_prefix):] if (strip_prefix and k.startswith(strip_prefix)) else k
                clean_q[dk] = v

        out_cfg = {**self.config, "loomcore_version": SCHEMA_VERSION, "donor_id": donor_id, "quantization": clean_q}
        if extra_config:
            out_cfg.update(extra_config)
        cfg_path = out_dir / "config.json"
        cfg_path.write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

        copied = []
        for fn in _TOK_FILES:
            sp = self.model_dir / fn
            if sp.is_file():
                shutil.copy2(sp, out_dir / fn)
                copied.append(fn)

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "kind": "loomcore",
            "donor_id": donor_id,
            "n_tensors": n_tensors,
            "tensor_bytes": tot_bytes,
            "disk_gb": round(weights_path.stat().st_size / 1e9, 4),
            "routed_experts_included": False,
            "routing_policy": "zero_masked",
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "tokenizer_files": copied,
            "files": {
                "loomcore.safetensors": {"sha256": sha256_file(weights_path), "bytes": int(weights_path.stat().st_size)},
                "config.json": {"sha256": sha256_file(cfg_path), "bytes": int(cfg_path.stat().st_size)},
            },
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    def slice_sparse_experts(
        self,
        expert_map: Mapping[int, Sequence[int]],
        *,
        key_fn: Callable[[int, str, str], str],
        projs: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
        attrs: Sequence[str] = ("weight", "scales", "biases", "bias"),
        out_safetensors: Path,
    ) -> dict[str, Any]:
        """Stream-slice exact sparse expert tensors straight to `experts.safetensors`."""
        t0 = time.perf_counter()
        by_shard: dict[str, list[tuple[int, str, str, str]]] = {}
        for li, eids in sorted(expert_map.items()):
            if not eids:
                continue
            for p in projs:
                for a in attrs:
                    k = key_fn(int(li), p, a)
                    if k in self.weight_map:
                        by_shard.setdefault(self.weight_map[k], []).append((int(li), p, a, k))

        packed: dict[str, mx.array] = {}
        with mx.stream(mx.cpu):
            for sn, items in sorted(by_shard.items()):
                sh = self._get_shard(sn)
                for li, p, a, k in items:
                    eids = list(expert_map[li])
                    sub = sh[k][mx.array(eids, dtype=mx.int32)]
                    mx.eval(sub)
                    packed[f"L{li}_{p}_{a}"] = sub
        self.clear_cache()

        out_safetensors = Path(out_safetensors)
        out_safetensors.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(out_safetensors), packed)
        n_tensors = len(packed)
        del packed
        gc.collect()
        mx.clear_cache()
        return {
            "n_tensors": n_tensors,
            "bytes": int(out_safetensors.stat().st_size),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
