# Depends on: __future__, argparse, concurrent.futures, dataclasses, json, pathlib, re, struct, time, typing, loom.pack.{remote_http,schema}.
# Provides: Zero-disk-footprint `RemoteShardStreamReader` streaming LoomCore backbones and sparse `.loomcart/` expert slices over HTTPS byte-ranges directly from Hugging Face, plus `loom remote-{inspect,extract-core,pack-cart}` CLI commands.
"""Zero-disk-footprint HTTPS byte-range LoomCore & .loomcart extractor for giant remote MoEs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
import time
from typing import Any, Callable, Mapping, Sequence

from loom.pack.remote_http import RemoteRangeClient
from loom.pack.schema import SCHEMA_VERSION, sha256_file, validate_discovery_mechanism, validate_package

_TOK_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "tiktoken.model", "chat_template.jinja", "generation_config.json",
)
_ROUTED_PATTERNS = (
    ".switch_mlp.", ".mlp.experts.", ".ffn.experts.",
    ".block_sparse_moe.experts.", ".feed_forward.experts.", ".moe.experts.",
    ".engram.embed.", ".per_layer_model_projection.", ".embed_tokens_per_layer.",
)
_VISION_PREFIXES = ("vision_tower.", "visual.", "vision_model.", "model.visual.")


@dataclass(frozen=True)
class RemoteTensorMeta:
    """Exact remote byte-range descriptor for a tensor inside a safetensors shard."""

    key: str
    shard_name: str
    dtype_str: str
    shape: tuple[int, ...]
    data_start: int
    nbytes: int


def default_structural_keep_fn(key: str, *, include_vision: bool = False, include_mtp: bool = False) -> bool:
    """Keep structural OS (embeddings, norms, attn/SSM, routers, shared experts); drop routed experts."""
    if not include_vision and key.startswith(_VISION_PREFIXES):
        return False
    if not include_mtp and (key.startswith("mtp.") or ".mtp." in key):
        return False
    return not any(pat in key for pat in _ROUTED_PATTERNS)


def _detect_layer_prefix(keys: Sequence[str]) -> str:
    for prefix in ("language_model.model.layers.", "model.language_model.layers.", "language_model.layers.", "model.layers.", "layers."):
        if any(k.startswith(prefix) for k in keys):
            return prefix
    return "model.layers."


def _detect_expert_layout(keys: Sequence[str]) -> str:
    if any(".mlp.switch_mlp." in k for k in keys):
        return "switch_mlp"
    if any(re.search(r"\.(mlp|ffn)\.experts\.\d+\.", k) for k in keys):
        return "per_expert"
    if any(".ffn.experts." in k for k in keys):
        return "ffn_experts"
    if any(".mlp.experts." in k for k in keys):
        return "packed_experts"
    return "switch_mlp"


def _write_safetensors_header(f: Any, header: Mapping[str, Any]) -> None:
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((8 - (len(hdr_bytes) % 8)) % 8)
    f.write(struct.pack("<Q", len(hdr_bytes)))
    f.write(hdr_bytes)


def _norm_emap(raw: Mapping[Any, Sequence[int]] | None) -> dict[int, list[int]]:
    if not raw:
        return {}
    return {int(k): sorted({int(e) for e in v}) for k, v in sorted((int(k), v) for k, v in raw.items()) if v}


class RemoteShardStreamReader:
    """Streams exact tensor & expert byte-ranges directly from HF safetensors repos without full downloads."""

    def __init__(
        self,
        repo_or_url: str,
        *,
        revision: str = "main",
        token: str | None = None,
        cache_dir: Path | None = None,
        max_workers: int = 12,
        timeout: float = 60.0,
    ):
        self.repo_or_url = str(repo_or_url)
        self.revision = str(revision)
        self.max_workers = max(1, int(max_workers))
        self.client = RemoteRangeClient(
            repo_or_url, revision=revision, token=token, timeout=timeout, cache_dir=cache_dir,
        )
        self.config: dict[str, Any] = self.client.fetch_json("config.json")
        idx_raw = self.client.fetch_optional_bytes("model.safetensors.index.json")
        if idx_raw is not None:
            self.weight_map: dict[str, str] = json.loads(idx_raw.decode("utf-8"))["weight_map"]
            self.shard_names: list[str] = sorted(set(self.weight_map.values()))
        else:
            _, hdr = self.client.fetch_safetensors_header("model.safetensors")
            self.weight_map = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
            self.shard_names = ["model.safetensors"]
        keys = list(self.weight_map.keys())
        self.layer_prefix = _detect_layer_prefix(keys)
        self.expert_layout = _detect_expert_layout(keys)
        self._meta_cache: dict[str, RemoteTensorMeta] = {}
        self._loaded_shards: set[str] = set()

    def ensure_shard_headers(self, shard_names: Sequence[str]) -> None:
        """Fetch only the tiny JSON headers of the requested shards (zero weight bytes downloaded)."""
        todo = [s for s in dict.fromkeys(shard_names) if s not in self._loaded_shards]
        if not todo:
            return
        load_one = lambda sn: (sn, *self.client.fetch_safetensors_header(sn))
        workers = max(1, min(self.max_workers, len(todo)))
        if workers == 1:
            results = [load_one(sn) for sn in todo]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(load_one, todo))
        for sn, data_base, hdr in results:
            for k, m in hdr.items():
                if k == "__metadata__":
                    continue
                off0, off1 = int(m["data_offsets"][0]), int(m["data_offsets"][1])
                self._meta_cache[k] = RemoteTensorMeta(
                    key=k, shard_name=sn, dtype_str=str(m["dtype"]),
                    shape=tuple(int(x) for x in m["shape"]), data_start=data_base + off0, nbytes=off1 - off0,
                )
            self._loaded_shards.add(sn)

    def get_tensor_meta(self, keys: Sequence[str]) -> dict[str, RemoteTensorMeta]:
        self.ensure_shard_headers([self.weight_map[k] for k in keys if k in self.weight_map])
        return {k: self._meta_cache[k] for k in keys if k in self._meta_cache}

    def inspect_remote(self, *, keep_fn: Callable[[str], bool] = default_structural_keep_fn) -> dict[str, Any]:
        """Header-only dry-run: computes exact total model GB vs LoomCore OS GB without downloading weights."""
        self.ensure_shard_headers(self.shard_names)
        tot_b = sum(m.nbytes for m in self._meta_cache.values())
        core_keys = [k for k in self.weight_map if keep_fn(k) and k in self._meta_cache]
        core_b = sum(self._meta_cache[k].nbytes for k in core_keys)
        tc = self.config.get("text_config", self.config)
        return {
            "repo": self.repo_or_url,
            "model_type": tc.get("model_type") or self.config.get("model_type"),
            "n_shards": len(self.shard_names),
            "n_tensors": len(self._meta_cache),
            "layer_prefix": self.layer_prefix,
            "expert_layout": self.expert_layout,
            "full_model_gb": round(tot_b / 1e9, 2),
            "loomcore_os_gb": round(core_b / 1e9, 3),
            "compression_ratio": round(tot_b / max(core_b, 1), 2),
            "n_core_tensors": len(core_keys),
            "header_http_stats": self.client.stats(),
        }

    def extract_structural_os(
        self,
        out_dir: Path,
        *,
        donor_id: str | None = None,
        keep_fn: Callable[[str], bool] = default_structural_keep_fn,
        strip_prefix: str = "",
        routing_policy: str = "zero_masked",
        progress_cb: Callable[[int, int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Stream ONLY structural OS tensors straight from HTTPS -> `loomcore.safetensors` (<256 MB RAM)."""
        t0 = time.perf_counter()
        out_dir = Path(out_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        did = donor_id or self.repo_or_url.rstrip("/").split("/")[-1]

        metas = self.get_tensor_meta(sorted(k for k in self.weight_map if keep_fn(k)))
        ordered = sorted(metas.values(), key=lambda m: (m.shard_name, m.data_start))
        header: dict[str, Any] = {}
        cursor = 0
        for m in ordered:
            dk = m.key[len(strip_prefix):] if (strip_prefix and m.key.startswith(strip_prefix)) else m.key
            header[dk] = {"dtype": m.dtype_str, "shape": list(m.shape), "data_offsets": [cursor, cursor + m.nbytes]}
            cursor += m.nbytes

        weights_path = out_dir / "loomcore.safetensors"
        bytes_written = 0
        batch_max_bytes = 64 * 1024 * 1024
        with weights_path.open("wb") as f:
            _write_safetensors_header(f, header)
            idx, n_tot = 0, len(ordered)
            while idx < n_tot:
                batch: list[tuple[int, str, int, int]] = []
                b_bytes = 0
                while idx < n_tot and (not batch or b_bytes + ordered[idx].nbytes <= batch_max_bytes):
                    m = ordered[idx]
                    if m.nbytes > 0:
                        batch.append((idx, m.shard_name, m.data_start, m.data_start + m.nbytes - 1))
                        b_bytes += m.nbytes
                    idx += 1
                got = self.client.fetch_many_ranges(batch, max_workers=self.max_workers)
                for tag, _, _, _ in batch:
                    f.write(got[tag])
                    bytes_written += len(got[tag])
                if progress_cb is not None:
                    progress_cb(idx, n_tot, bytes_written)

        raw_q = self.config.get("quantization", {})
        clean_q: dict[str, Any] = {}
        for k, v in raw_q.items():
            if k in ("bits", "group_size", "mode"):
                clean_q[k] = v
            elif isinstance(v, dict) and keep_fn(k + ".weight"):
                dk = k[len(strip_prefix):] if (strip_prefix and k.startswith(strip_prefix)) else k
                clean_q[dk] = v

        cfg_path = out_dir / "config.json"
        cfg_path.write_text(json.dumps({**self.config, "loomcore_version": SCHEMA_VERSION, "donor_id": did, "quantization": clean_q}, indent=2) + "\n", encoding="utf-8")
        copied: list[str] = []
        for fn in _TOK_FILES:
            raw = self.client.fetch_optional_bytes(fn)
            if raw is not None:
                (out_dir / fn).write_bytes(raw)
                copied.append(fn)

        manifest = {
            "schema_version": SCHEMA_VERSION, "kind": "loomcore", "donor_id": did, "source_repo": self.repo_or_url,
            "n_tensors": len(ordered), "tensor_bytes": bytes_written, "disk_gb": round(weights_path.stat().st_size / 1e9, 4),
            "routed_experts_included": False, "routing_policy": routing_policy, "elapsed_s": round(time.perf_counter() - t0, 2),
            "http_stats": self.client.stats(), "tokenizer_files": copied,
            "files": {
                "loomcore.safetensors": {"sha256": sha256_file(weights_path), "bytes": int(weights_path.stat().st_size)},
                "config.json": {"sha256": sha256_file(cfg_path), "bytes": int(cfg_path.stat().st_size)},
            },
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    def _plan_expert_slices(
        self,
        expert_map: Mapping[int, Sequence[int]],
        *,
        projs: Sequence[str],
        attrs: Sequence[str],
    ) -> list[tuple[str, str, tuple[int, ...], list[tuple[str, int, int]]]]:
        """Build `(out_key, dtype_str, out_shape, [(shard, start, end_incl), ...])` for packed or per-expert layouts."""
        needed: list[str] = []
        entries: list[tuple[int, str, str, list[int], str]] = []
        sub = {"switch_mlp": "mlp.switch_mlp", "ffn_experts": "ffn.experts", "packed_experts": "mlp.experts"}.get(self.expert_layout, "mlp.switch_mlp")
        for li, eids in sorted((int(k), sorted({int(e) for e in v})) for k, v in expert_map.items()):
            if not eids:
                continue
            for p in projs:
                for a in attrs:
                    if self.expert_layout == "per_expert":
                        for cand_sub in ("mlp.experts", "ffn.experts"):
                            ks = [f"{self.layer_prefix}{li}.{cand_sub}.{e}.{p}.{a}" for e in eids]
                            if all(k in self.weight_map for k in ks):
                                needed.extend(ks)
                                entries.append((li, p, a, eids, cand_sub))
                                break
                    else:
                        k = f"{self.layer_prefix}{li}.{sub}.{p}.{a}"
                        if k in self.weight_map:
                            needed.append(k)
                            entries.append((li, p, a, eids, sub))

        metas = self.get_tensor_meta(needed)
        plan: list[tuple[str, str, tuple[int, ...], list[tuple[str, int, int]]]] = []
        for li, p, a, eids, esub in entries:
            out_key = f"L{li}_{p}_{a}"
            if self.expert_layout == "per_expert":
                ms = [metas[f"{self.layer_prefix}{li}.{esub}.{e}.{p}.{a}"] for e in eids]
                ranges = [(m.shard_name, m.data_start, m.data_start + m.nbytes - 1) for m in ms]
                plan.append((out_key, ms[0].dtype_str, (len(eids), *ms[0].shape), ranges))
            else:
                m = metas[f"{self.layer_prefix}{li}.{esub}.{p}.{a}"]
                row_nbytes = m.nbytes // m.shape[0]
                ranges, i, n = [], 0, len(eids)
                while i < n:
                    j = i + 1
                    while j < n and eids[j] == eids[j - 1] + 1:
                        j += 1
                    s = m.data_start + eids[i] * row_nbytes
                    ranges.append((m.shard_name, s, s + (j - i) * row_nbytes - 1))
                    i = j
                plan.append((out_key, m.dtype_str, (len(eids), *m.shape[1:]), ranges))
        return plan

    def pack_cartridge_remote(
        self,
        manifest_in: Mapping[str, Any],
        out_dir: Path,
        *,
        use_control_map: bool = False,
        projs: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
        attrs: Sequence[str] = ("weight", "scales", "biases"),
        progress_cb: Callable[[int, int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Slice ONLY selected sparse experts directly from Hugging Face -> sealed `.loomcart/`."""
        t0 = time.perf_counter()
        out_dir = Path(out_dir).expanduser()
        mech = "random_ctrl" if use_control_map else validate_discovery_mechanism(manifest_in)
        emap_int = _norm_emap(manifest_in["control_map"] if use_control_map else manifest_in["expert_map"])
        cmap_int = {} if use_control_map else _norm_emap(manifest_in.get("control_map"))

        plan = self._plan_expert_slices(emap_int, projs=projs, attrs=attrs)
        if not plan:
            raise ValueError(f"No matching expert tensors found in {self.repo_or_url} (layout={self.expert_layout})")

        header: dict[str, Any] = {}
        cursor = 0
        for out_key, dt, out_shape, ranges in plan:
            nbytes = sum(e - s + 1 for _, s, e in ranges)
            header[out_key] = {"dtype": dt, "shape": list(out_shape), "data_offsets": [cursor, cursor + nbytes]}
            cursor += nbytes

        out_dir.mkdir(parents=True, exist_ok=True)
        sf_path = out_dir / "experts.safetensors"
        bytes_written = 0
        # Macro-batch across consecutive tensors (up to 48 MB or 128 ranges) to saturate keep-alive sockets
        with sf_path.open("wb") as f:
            _write_safetensors_header(f, header)
            idx, n_plan = 0, len(plan)
            while idx < n_plan:
                batch_tasks: list[tuple[tuple[int, int], str, int, int]] = []
                batch_tensors: list[tuple[int, int]] = []
                b_bytes = 0
                while idx < n_plan:
                    ranges = plan[idx][3]
                    t_bytes = sum(e - s + 1 for _, s, e in ranges)
                    if batch_tasks and (b_bytes + t_bytes > 48 * 1024 * 1024 or len(batch_tasks) + len(ranges) > 128):
                        break
                    for ri, (sn, s, e) in enumerate(ranges):
                        batch_tasks.append(((idx, ri), sn, s, e))
                    batch_tensors.append((idx, len(ranges)))
                    b_bytes += t_bytes
                    idx += 1
                got = self.client.fetch_many_ranges(batch_tasks, max_workers=self.max_workers)
                for ti, n_r in batch_tensors:
                    for ri in range(n_r):
                        raw = got[(ti, ri)]
                        f.write(raw)
                        bytes_written += len(raw)
                if progress_cb is not None:
                    progress_cb(idx, n_plan, bytes_written)

        q_cfg = {**(self.config.get("quantization") or {}), **(manifest_in.get("expert_quantization") or {})}
        has_scales = any(out_key.endswith("_scales") for out_key, _, _, _ in plan)
        deq = {"bits": 4, "group_size": 64, "mode": "affine"} if (q_cfg or has_scales) else {"bits": 16, "group_size": 0, "mode": "bf16"}
        eq_meta = {"bits": int(q_cfg.get("bits", deq["bits"])), "group_size": int(q_cfg.get("group_size", deq["group_size"])), "mode": str(q_cfg.get("mode", deq["mode"]))}
        pruning = {**(manifest_in.get("pruning") or {}), "k_kept": sum(len(v) for v in emap_int.values()), "discovery_mechanism": mech}
        out_manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "kind": "loomcart",
            "domain_id": str(manifest_in.get("domain_id") or out_dir.stem),
            "discovery_mechanism": mech, "routing_policy": str(manifest_in.get("routing_policy", "zero_masked")),
            "donor": dict(manifest_in.get("donor") or {"donor_id": self.repo_or_url}),
            "pruning": pruning, "weights_included": True, "expert_quantization": eq_meta,
            "expert_map": {str(k): v for k, v in emap_int.items()}, "control_map": {str(k): v for k, v in cmap_int.items()},
            "remote_stream_stats": {"source_repo": self.repo_or_url, "elapsed_s": round(time.perf_counter() - t0, 2), **self.client.stats()},
            "files": {"experts.safetensors": {"sha256": sha256_file(sf_path), "bytes": int(sf_path.stat().st_size)}},
        }
        for opt_k in ("cartridge_role", "leakage_audit"):
            if opt_k in manifest_in:
                out_manifest[opt_k] = manifest_in[opt_k]
        (out_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")
        validate_package(out_dir, strict_mechanism=True)
        return out_manifest


def add_remote_stream_subcommands(sub: argparse._SubParsersAction) -> None:
    """Register `loom remote-inspect`, `remote-extract-core`, and `remote-pack-cart` CLI commands."""
    def _common(p: argparse.ArgumentParser) -> None:
        p.add_argument("repo", help="Hugging Face repo ID (org/name) or HTTP(S) base URL")
        p.add_argument("--revision", default="main")
        p.add_argument("--cache-dir", type=Path, default=None)
        p.add_argument("--workers", type=int, default=12)
    p = sub.add_parser("remote-inspect", help="Header-only remote inspection of any HF MoE (0 weight bytes)")
    _common(p)
    p.set_defaults(func=lambda a: print(json.dumps(RemoteShardStreamReader(a.repo, revision=a.revision, cache_dir=a.cache_dir, max_workers=a.workers).inspect_remote(), indent=2)))
    p = sub.add_parser("remote-extract-core", help="Stream ONLY the ~2-15 GB LoomCore OS directly from HF")
    _common(p)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--donor-id", default=None)
    p.add_argument("--strip-prefix", default="")
    p.set_defaults(func=lambda a: print(json.dumps(RemoteShardStreamReader(a.repo, revision=a.revision, cache_dir=a.cache_dir, max_workers=a.workers).extract_structural_os(a.out_dir, donor_id=a.donor_id, strip_prefix=a.strip_prefix), indent=2)))
    p = sub.add_parser("remote-pack-cart", help="Stream ONLY selected sparse experts from HF -> .loomcart/")
    _common(p)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--control", action="store_true")
    p.set_defaults(func=lambda a: print(json.dumps(RemoteShardStreamReader(a.repo, revision=a.revision, cache_dir=a.cache_dir, max_workers=a.workers).pack_cartridge_remote(json.loads(a.manifest.read_text(encoding="utf-8")), a.out_dir, use_control_map=a.control), indent=2)))
