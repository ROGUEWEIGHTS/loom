# Depends on: __future__, argparse, json, pathlib, typing, numpy, loom.pack.schema, loom.scry_moe.{discovery,wavefront_math}.
# Provides: Pure-CPU unsupervised DC-peeled sub-cone manifest sharding (`shard_manifests_by_subcones`) and `loom discover {wavefront,shard-subcones}` CLI subcommands.
"""Pure-CPU sub-cone manifest sharding pipeline and universal discovery CLI subcommands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from loom.pack.schema import SCHEMA_VERSION
from loom.scry_moe.discovery import make_layer_matched_random_control
from loom.scry_moe.wavefront_math import shard_wide_pool_by_subcones


def shard_manifests_by_subcones(
    *,
    atlas_path: Path,
    manifests: Sequence[Path],
    out_dir: Path,
    n_shards: int = 6,
    dc_graph_path: Path | None = None,
    shared_hub_min_freq: int = 3,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Pure-CPU unsupervised DC-peeled router sub-cone sharding over a wide pool of manifests."""
    atlas = np.load(Path(atlas_path).expanduser())
    r_unit = atlas["r_unit"]
    l0 = int(atlas["layer_indices"][0])
    n_e = int(r_unit.shape[1])

    a_rw_dc = a_cf_dc = None
    if dc_graph_path is not None and Path(dc_graph_path).is_file():
        g = np.load(Path(dc_graph_path))
        a_rw_dc, a_cf_dc = g["a_rw_dc"].astype(np.float32), g["a_cf_dc"].astype(np.float32)

    freq: dict[tuple[int, int], int] = {}
    for mp in manifests:
        p = Path(mp).expanduser()
        if p.is_dir():
            p = p / "manifest.json"
        m = json.loads(p.read_text(encoding="utf-8"))
        for l_s, eids in m["expert_map"].items():
            for e in eids:
                freq[(int(l_s), int(e))] = freq.get((int(l_s), int(e)), 0) + 1

    hubs: dict[int, list[int]] = {}
    shell: dict[int, list[int]] = {}
    for (l, e), cnt in sorted(freq.items()):
        if len(manifests) >= shared_hub_min_freq and cnt >= shared_hub_min_freq:
            hubs.setdefault(l, []).append(e)
        else:
            shell.setdefault(l, []).append(e)

    raw_shards = shard_wide_pool_by_subcones(
        shell, r_unit, layer_offset=l0, n_shards=n_shards,
        a_rw_dc=a_rw_dc, a_cf_dc=a_cf_dc, seed=seed,
    )
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[dict[str, Any]] = []
    for si, sh in enumerate(raw_shards):
        merged = {l: sorted(set(sh.get(l, [])) | set(hubs.get(l, []))) for l in sorted(set(sh) | set(hubs))}
        cmap = make_layer_matched_random_control(merged, n_experts=n_e, seed=seed + si + 1)
        m_out = {
            "schema_version": SCHEMA_VERSION, "kind": "loomcart",
            "domain_id": f"subcone_shard_{si:02d}",
            "discovery_mechanism": "static_scry_3d_blind",
            "description": f"Unsupervised DC-peeled sub-cone shard #{si} ({sum(len(v) for v in sh.values())} spec + {sum(len(v) for v in hubs.values())} hubs)",
            "routing_policy": "zero_masked", "weights_included": False,
            "pruning": {"discovery_mechanism": "static_scry_3d_blind", "k_kept": sum(len(v) for v in merged.values())},
            "expert_map": {str(k): v for k, v in merged.items()},
            "control_map": {str(k): v for k, v in cmap.items()},
            "leakage_audit": {"status": "unmeasured", "zero_leakage_checked": False}, "files": {},
        }
        fp = out_dir / f"subcone_shard_{si:02d}.manifest.json"
        fp.write_text(json.dumps(m_out, indent=2) + "\n", encoding="utf-8")
        written.append({"shard": si, "file": fp.name, "spec_k": sum(len(v) for v in sh.values()), "total_k": m_out["pruning"]["k_kept"]})

    summary = {
        "n_input_manifests": len(manifests),
        "wide_pool_unique": len(freq),
        "shared_hubs_k": sum(len(v) for v in hubs.values()),
        "specialist_shell_k": sum(len(v) for v in shell.values()),
        "shards": written,
    }
    (out_dir / "subcone_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _run_wavefront_cli(args: argparse.Namespace) -> None:
    if args.sparse_graph is not None and args.atlas_dir is not None:
        from loom.scry_moe.wavefront_397b import discover_sparse_wavefront_manifest

        man = discover_sparse_wavefront_manifest(
            atlas_dir=args.atlas_dir, sparse_graph_path=args.sparse_graph, core_dir=args.core,
            text_dir=args.text_dir, out_manifest=args.out_manifest, domain_id=args.domain_id,
            base_glue_cart=args.base_glue, exclude_base_glue=args.exclude_base_glue,
            donor_id=args.donor_id, layer_start=args.layer_start, n_layers=args.n_layers,
            n_experts=args.n_experts, k_total=args.k_total, min_per_layer=args.min_per_layer,
            simplex_weight_power=args.simplex_power, auto_k=args.auto_k, max_auto_k=args.max_k,
        )
        print(json.dumps(man["discovery_meta"], indent=2))
        return
    if args.atlas is None or args.donor_dir is None:
        raise ValueError("Dense wavefront requires --atlas and --donor-dir (or pass --atlas-dir and --sparse-graph for 397B+ sparse mode)")
    from loom.scry_moe.wavefront import discover_wavefront_manifest

    man = discover_wavefront_manifest(
        atlas_path=args.atlas, core_dir=args.core, donor_dir=args.donor_dir, text_dir=args.text_dir,
        out_manifest=args.out_manifest, domain_id=args.domain_id, dc_graph_path=args.dc_graph,
        k_total=args.k_total, min_per_layer=args.min_per_layer, glue_quota=args.glue_quota,
        target_mass=args.target_mass, use_quiver=not args.no_quiver,
        adaptive_mass=args.adaptive_mass, layer_start_cut=args.layer_start_cut,
        auto_k=args.auto_k, max_auto_k=args.max_k,
        simplex_weight_power=args.simplex_power, exclude_base_glue=args.exclude_base_glue,
    )
    print(json.dumps(man["discovery_meta"], indent=2))


def add_wavefront_subcommands(discover_sub: Any) -> None:
    """Register `loom discover wavefront` and `loom discover shard-subcones`."""
    pw = discover_sub.add_parser("wavefront", help="On-manifold Wavefront Cascade scry + Quiver Conduit discovery (dense or 397B+ sparse)")
    pw.add_argument("--atlas", type=Path, default=None)
    pw.add_argument("--atlas-dir", type=Path, default=None, help="Per-layer atlas directory (for 28kE+ sparse mode, e.g. Qwen3.5-397B)")
    pw.add_argument("--sparse-graph", type=Path, default=None, help="Sparse DC circuit graph .npz (activates 397B+ sparse wavefront mode)")
    pw.add_argument("--core", type=Path, required=True)
    pw.add_argument("--donor-dir", type=Path, default=None)
    pw.add_argument("--donor-id", default="mlx-community/Qwen3.5-397B-A17B-4bit", help="Donor repo/id metadata for sparse wavefront manifests")
    pw.add_argument("--base-glue", type=Path, default=None, help="Optional Base-Glue cartridge to mount during sparse wavefront capture")
    pw.add_argument("--text-dir", type=Path, required=True)
    pw.add_argument("--out-manifest", type=Path, required=True)
    pw.add_argument("--domain-id", required=True)
    pw.add_argument("--dc-graph", type=Path, default=None)
    pw.add_argument("--layer-start", type=int, default=4)
    pw.add_argument("--n-layers", type=int, default=56)
    pw.add_argument("--n-experts", type=int, default=512)
    pw.add_argument("--k-total", type=int, default=512)
    pw.add_argument("--min-per-layer", type=int, default=4)
    pw.add_argument("--glue-quota", type=int, default=0)
    pw.add_argument("--target-mass", type=float, default=0.85)
    pw.add_argument("--no-quiver", action="store_true")
    pw.add_argument("--adaptive-mass", action="store_true")
    pw.add_argument("--layer-start-cut", type=int, default=None)
    pw.add_argument("--auto-k", action="store_true", help="Automatically size k_total from tier_analysis (up to --max-k)")
    pw.add_argument("--max-k", type=int, default=1024, help="Upper cap for --auto-k sizing (default 1024)")
    pw.add_argument("--simplex-power", type=float, default=2.0, help="Unsupervised simplex-departure token weighting power (0=uniform, default 2.0)")
    pw.add_argument("--exclude-base-glue", type=Path, default=None, help="Optional Base-Glue manifest/cart dir to exclude from specialist budget")
    pw.set_defaults(func=_run_wavefront_cli)

    ps = discover_sub.add_parser("shard-subcones", help="Unsupervised DC-peeled sub-cone sharding of wide pools")
    ps.add_argument("--atlas", type=Path, required=True)
    ps.add_argument("--manifests", nargs="+", type=Path, required=True)
    ps.add_argument("--out-dir", type=Path, required=True)
    ps.add_argument("--n-shards", type=int, default=6)
    ps.add_argument("--dc-graph", type=Path, default=None)
    ps.add_argument("--shared-hub-min-freq", type=int, default=3)
    ps.set_defaults(func=lambda a: print(json.dumps(shard_manifests_by_subcones(
        atlas_path=a.atlas, manifests=a.manifests, out_dir=a.out_dir,
        n_shards=a.n_shards, dc_graph_path=a.dc_graph, shared_hub_min_freq=a.shared_hub_min_freq,
    ), indent=2)))
