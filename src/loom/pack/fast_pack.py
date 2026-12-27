# Depends on: __future__, argparse, json, pathlib, typing, loom.pack.{bridge,schema}, loom.runtime.nvme_store.
# Provides: Pure-CPU zero-shard-load `os.pread` `.loomcart/` packer (`pack_cartridge_pread`, <1 GB RAM, no MLX required) and `add_v03_pack_subcommands` CLI hook (`loom compress-key`).
"""Pure-CPU zero-shard-load `os.pread` `.loomcart/` packer and `compress-key` CLI hook."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from loom.pack.bridge import compress_loomkey_svd
from loom.pack.schema import (
    SCHEMA_VERSION,
    sha256_file,
    validate_discovery_mechanism,
    validate_package,
)
from loom.runtime.nvme_store import RawSafetensorsExpertStore


def _norm_emap_int(raw: Mapping[Any, Sequence[int]]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for k, v in sorted((int(k), v) for k, v in raw.items()):
        ids = sorted({int(e) for e in v})
        if ids:
            out[int(k)] = ids
    return out


def pack_cartridge_pread(
    donor_dir: Path,
    manifest_in: Mapping[str, Any],
    out_dir: Path,
    *,
    use_control_map: bool = False,
) -> dict[str, Any]:
    """Pack a sealed `.loomcart/` directly via `os.pread` without loading full shards or MLX (<1 GB RAM)."""
    donor_dir = Path(donor_dir).expanduser()
    out_dir = Path(out_dir).expanduser()
    mech = "random_ctrl" if use_control_map else validate_discovery_mechanism(manifest_in)
    raw_map = manifest_in["control_map"] if use_control_map else manifest_in["expert_map"]
    emap_int = _norm_emap_int(raw_map)
    cmap_int = {} if use_control_map else _norm_emap_int(manifest_in.get("control_map") or {})

    cfg_p = donor_dir / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    q_cfg = cfg.get("quantization")
    if isinstance(q_cfg, Mapping) and q_cfg:
        bits = int(q_cfg.get("bits", 4))
        group_size = int(q_cfg.get("group_size", 64))
        mode = str(q_cfg.get("mode", "affine"))
    else:
        bits, group_size, mode = 16, 0, "bf16"

    out_dir.mkdir(parents=True, exist_ok=True)
    sf_path = out_dir / "experts.safetensors"
    with RawSafetensorsExpertStore(donor_dir) as store:
        io_stats = store.write_dynamic_safetensors(emap_int, sf_path)

    emap_str = {str(k): v for k, v in emap_int.items()}
    cmap_str = {str(k): v for k, v in cmap_int.items()}
    k_kept = sum(len(v) for v in emap_int.values())
    pruning = dict(manifest_in.get("pruning") or {})
    pruning["k_kept"] = k_kept
    pruning["discovery_mechanism"] = mech

    out_manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "loomcart",
        "domain_id": str(manifest_in.get("domain_id") or out_dir.stem),
        "discovery_mechanism": mech,
        "routing_policy": str(manifest_in.get("routing_policy", "zero_masked")),
        "donor": dict(manifest_in.get("donor") or {"donor_id": donor_dir.name}),
        "pruning": pruning,
        "weights_included": True,
        "expert_quantization": {"bits": bits, "group_size": group_size, "mode": mode},
        "expert_map": emap_str,
        "control_map": cmap_str,
        "pack_io_stats": io_stats,
        "files": {
            "experts.safetensors": {"sha256": sha256_file(sf_path), "bytes": int(sf_path.stat().st_size)},
        },
    }
    if "cartridge_role" in manifest_in:
        out_manifest["cartridge_role"] = manifest_in["cartridge_role"]
    if "leakage_audit" in manifest_in:
        out_manifest["leakage_audit"] = manifest_in["leakage_audit"]

    (out_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")
    validate_package(out_dir, strict_mechanism=True)
    return out_manifest


def add_v03_pack_subcommands(sub: argparse._SubParsersAction) -> None:
    """Register `loom compress-key` on the root CLI parser."""
    p = sub.add_parser("compress-key", help="SVD-compress a .loomkey/ (e.g. 268 MB -> 14.7 MB @ rank 600)")
    p.add_argument("--in-key", type=Path, required=True)
    p.add_argument("--out-key", type=Path, required=True)
    p.add_argument("--rank", type=int, default=600)
    p.add_argument("--dtype", default="float16", choices=("float16", "float32"))

    def _run(a: argparse.Namespace) -> None:
        man = compress_loomkey_svd(a.in_key, a.out_key, rank=a.rank, dtype=a.dtype)
        print(json.dumps({"out_key": str(a.out_key), "svd_compression": man["svd_compression"]}, indent=2))

    p.set_defaults(func=_run)
