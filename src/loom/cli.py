# Depends on: __future__, argparse, json, pathlib, sys, typing, numpy, loom.pack.{bridge,delta,fast_pack,schema}, loom.runtime.{catalog,hub,serve}, loom.scry_moe.{communities,discovery,graph}.
# Provides: Unified `loom` CLI covering the full scry -> Loom lifecycle (pull, extract-core, scan-atlas, discover, pack-cart, delta-pack, fit-key, inspect, verify, list, generate, console, serve, chat).
"""Unified CLI for RogueWeights Loom (`scry -> LoomCore -> .loomcart`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from loom import __version__
from loom.pack.schema import SCHEMA_VERSION, validate_package
from loom.runtime.catalog import HOST_SPECS, discover_loom_assets


def _pkg_summary(pkg_dir: Path, m: dict[str, Any]) -> dict[str, Any]:
    files = m.get("files", {})
    total_bytes = sum(int(v.get("bytes", 0)) for v in files.values())
    pruning = m.get("pruning", {})
    k_kept = pruning.get("k_kept")
    if k_kept is None and isinstance(m.get("expert_map"), dict):
        k_kept = sum(len(v) for v in m["expert_map"].values())
    return {
        "package": pkg_dir.name,
        "kind": m.get("kind"),
        "schema_version": m.get("schema_version"),
        "domain_id": m.get("domain_id"),
        "discovery_mechanism": m.get("discovery_mechanism") or pruning.get("discovery_mechanism"),
        "k_kept": k_kept,
        "delta_of": m.get("delta_of"),
        "footprint_mb": round(total_bytes / 1e6, 2),
        "n_files": len(files),
    }


def _cmd_verify(args: argparse.Namespace) -> None:
    m = validate_package(args.path, strict_mechanism=True)
    info = _pkg_summary(args.path, m)
    print(
        f"PASS: {info['package']} | kind={info['kind']} | mech={info['discovery_mechanism']} "
        f"| k={info['k_kept']} | delta_of={info['delta_of']} | {info['footprint_mb']:.2f} MB | SHA-256 OK"
    )


def _cmd_inspect(args: argparse.Namespace) -> None:
    m = validate_package(args.path, strict_mechanism=True) if args.verify else json.loads((args.path / "manifest.json").read_text())
    out = _pkg_summary(args.path, m)
    if args.full:
        out["manifest"] = m
    print(json.dumps(out, indent=2))


def _cmd_list(args: argparse.Namespace) -> None:
    assets = discover_loom_assets(args.models_dir, host_key=args.host)
    if args.json:
        print(json.dumps({
            "loom_dir": str(assets["loom_dir"]),
            "core_dir": str(assets["core_dir"]) if assets["core_dir"] else None,
            "host": assets["host"].key,
            "key_dir": str(assets["key_dir"]) if assets["key_dir"] else None,
            "cartridges": assets["all_cartridges"],
        }, indent=2))
        return
    print(f"Loom Home : {assets['loom_dir']}")
    print(f"LoomCore  : {assets['core_dir'] or '(not found)'}")
    print(f"Host Key  : {assets['key_dir'] or f'(missing for {args.host})'}")
    print(f"\nDiscovered Cartridges ({len(assets['all_cartridges'])}):")
    for c in assets["all_cartridges"]:
        print(f"  {c['domain_id']:20s} | mech={c['discovery_mechanism']:20s} | k={c['k_kept']:4d} | Q{c['bits']} {c['size_mb']:6.1f} MB | {c['name']}")


def _cmd_extract_core(args: argparse.Namespace) -> None:
    from loom.pack.streamer_io import extract_loomcore
    print(json.dumps(extract_loomcore(args.donor_dir, args.out_dir, donor_id=args.donor_id), indent=2))


def _cmd_scan_atlas(args: argparse.Namespace) -> None:
    from loom.scry_moe.atlas import extract_static_moe_atlas
    print(json.dumps(extract_static_moe_atlas(args.donor_dir, args.out_dir, layer_start=args.layer_start, layer_end=args.layer_end, rank=args.rank, core_dir=args.core_dir), indent=2))


def _cmd_discover_base_glue(args: argparse.Namespace) -> None:
    from loom.scry_moe.discovery import make_layer_matched_random_control, select_budgeted_experts
    from loom.scry_moe.graph import build_dc_cleaned_circuit_graph, predict_static_base_glue

    if int(args.k_total) <= 0:
        raise ValueError(f"--k-total must be positive, got {args.k_total}")
    if args.sparse_graph is not None:
        from loom.scry_moe.sheaf_cohomology import hodge_h1_hole_fill
        from loom.scry_moe.sparse_graph import score_dc_static_glue

        sg = np.load(args.sparse_graph)
        n_l, n_e, l0 = int(args.n_layers), int(args.n_experts), int(args.layer_start)
        scores = score_dc_static_glue(sg["out_rw"], sg["out_cf"], n_l, n_e)
        if args.hodge_hole_fill:
            slots, hinfo = hodge_h1_hole_fill(
                scores, sg["fwd_idx"], sg["fwd_val"], sg["bwd_idx"], sg["bwd_val"],
                n_layers=n_l, n_experts=n_e, budget_k=args.k_total,
                seed_frac=args.seed_frac, bridge_weight=args.bridge_weight, laplace_rate=args.laplace_rate,
            )
            emap: dict[int, list[int]] = {}
            for s in slots.tolist():
                li, ei = divmod(int(s), n_e)
                emap.setdefault(l0 + li, []).append(ei)
            pruning_extra: dict[str, Any] = {"hodge_hole_fill": True, "chi_gain": hinfo["chi_gain"], "riemann_roch_chi": hinfo["hole_filled"]["riemann_roch_chi"], "betti0": hinfo["hole_filled"]["betti0_components"]}
        else:
            emap = select_budgeted_experts(scores, layer_offset=l0, n_layers=n_l, n_experts=n_e, k_total=args.k_total, min_per_layer=args.min_per_layer)
            pruning_extra = {"hodge_hole_fill": False}
    else:
        if args.hodge_hole_fill:
            raise ValueError("--hodge-hole-fill requires --sparse-graph")
        if args.atlas is None:
            raise ValueError("discover base-glue requires either --atlas or --sparse-graph")
        atlas = np.load(args.atlas)
        u_out, s_out, u_in, s_in, r_unit = atlas["u_out"], atlas["s_out"], atlas["u_in"], atlas["s_in"], atlas["r_unit"]
        l0, n_l, n_e = int(atlas["layer_indices"][0]), int(u_out.shape[0]), int(u_out.shape[1])
        g = build_dc_cleaned_circuit_graph(u_out, s_out, u_in, s_in, r_unit)
        scores = predict_static_base_glue(g["a_rw_dc"], g["a_cf_dc"], n_l, n_e)
        emap = select_budgeted_experts(scores, layer_offset=l0, n_layers=n_l, n_experts=n_e, k_total=args.k_total, min_per_layer=args.min_per_layer)
        pruning_extra = {"hodge_hole_fill": False}
    cmap = make_layer_matched_random_control(emap, n_experts=n_e)
    manifest = {
        "schema_version": SCHEMA_VERSION, "kind": "loomcart",
        "cartridge_role": "base_glue", "domain_id": "base_glue",
        "discovery_mechanism": "static_scry_3d_dc",
        "description": "Zero-prompt DC-cleaned static scry Base-Glue (dc_out_rw_plus_cf)",
        "routing_policy": "zero_masked", "weights_included": False,
        "pruning": {"discovery_mechanism": "static_scry_3d_dc", "k_kept": sum(len(v) for v in emap.values()), **pruning_extra},
        "expert_map": {str(k): v for k, v in emap.items()},
        "control_map": {str(k): v for k, v in cmap.items()},
        "leakage_audit": {"status": "unmeasured", "zero_leakage_checked": False}, "files": {},
    }
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote static_scry_3d_dc Base-Glue manifest (k={manifest['pruning']['k_kept']}, hodge={pruning_extra.get('hodge_hole_fill')}) -> {args.out_manifest}")


def _cmd_discover_blind(args: argparse.Namespace) -> None:
    from loom.scry_moe.communities import auto_label_communities_from_wu, discover_blind_communities
    from loom.scry_moe.graph import build_dc_cleaned_circuit_graph, predict_static_base_glue

    atlas = np.load(args.atlas)
    u_out, s_out, u_in, s_in = atlas["u_out"], atlas["s_out"], atlas["u_in"], atlas["s_in"]
    r_unit, e_3d = atlas["r_unit"], atlas["e_3d"]
    l0 = int(atlas["layer_indices"][0])
    n_l, n_e = int(u_out.shape[0]), int(u_out.shape[1])
    g = build_dc_cleaned_circuit_graph(u_out, s_out, u_in, s_in, r_unit)
    glue_sc = predict_static_base_glue(g["a_rw_dc"], g["a_cf_dc"], n_l, n_e)
    base_mask = np.zeros(n_l * n_e, dtype=bool)
    base_mask[np.argsort(-glue_sc, kind="stable")[: int(round(args.glue_frac * n_l * n_e))]] = True

    res = discover_blind_communities(
        u_out=u_out, s_out=s_out, e_3d=e_3d, r_unit=r_unit,
        a_rw=g["a_rw_dc"], a_cf=g["a_cf_dc"], base_glue_mask=base_mask,
        layer_offset=l0, n_clusters=args.n_clusters,
    )
    if "wu_top_signed_ids" in atlas.files:
        tok = None
        if args.tokenizer_dir is not None:
            from loom.runtime.engine import _load_tokenizer
            tok = _load_tokenizer(args.tokenizer_dir)
        res["communities"] = auto_label_communities_from_wu(res["communities"], atlas["wu_top_signed_ids"], tok)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_p = args.out_dir / "blind_communities.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Discovered {res['n_communities']} blind communities (Q={res['modularity_q']:.4f}) -> {out_p}")


def _cmd_discover_manifold(args: argparse.Namespace) -> None:
    from loom.scry_moe.manifold import discover_manifold_manifest

    man = discover_manifold_manifest(
        atlas_path=args.atlas, core_dir=args.core, text_dir=args.text_dir,
        out_manifest=args.out_manifest, domain_id=args.domain_id,
        base_glue_cart=args.base_glue, dc_graph_path=args.dc_graph,
        k_total=args.k_total, min_per_layer=args.min_per_layer, glue_quota=args.glue_quota,
    )
    print(f"Wrote manifold_scry_3d manifest (k={man['pruning']['k_kept']}, 0 donor fwd) -> {args.out_manifest}")


def _cmd_pack_cart(args: argparse.Namespace) -> None:
    man_in = json.loads(args.manifest.read_text())
    if args.fast_pread:
        from loom.pack.fast_pack import pack_cartridge_pread

        man = pack_cartridge_pread(args.donor_dir, man_in, args.out_dir, use_control_map=args.control)
    else:
        from loom.pack.streamer_io import pack_q4_cartridge_from_shards

        man = pack_q4_cartridge_from_shards(
            args.donor_dir, man_in, args.out_dir, bits=args.bits, group_size=args.group_size, use_control_map=args.control,
        )
    print(json.dumps(_pkg_summary(args.out_dir, man), indent=2))


def _cmd_delta_pack(args: argparse.Namespace) -> None:
    from loom.pack.delta import pack_base_and_delta_cartridges

    rep = pack_base_and_delta_cartridges(
        args.cartridges, args.out_dir, min_freq=args.min_freq,
        base_glue_cart=args.base_glue, base_name=args.base_name, base_mechanism=args.base_mechanism,
    )
    print(json.dumps(rep, indent=2))


def _cmd_fit_key(args: argparse.Namespace) -> None:
    from loom.pack.bridge import build_and_save_loomkey

    man = build_and_save_loomkey(
        host_states_npz=args.host_states, donor_states_npz=args.donor_states,
        out_dir=args.out_dir, mode=args.mode, dtype=args.dtype,
    )
    print(json.dumps({"out_dir": str(args.out_dir), "fit_metrics": man["fit_metrics"]}, indent=2))


def _cmd_generate(args: argparse.Namespace) -> None:
    from loom.runtime.cli_generate import run_generate_cli

    run_generate_cli(args)


def _cmd_console(args: argparse.Namespace) -> None:
    from loom.runtime.cli_generate import run_console_cli

    run_console_cli(args)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="loom", description="RogueWeights Loom — scry 3D MoE Cartography & LoomCore Runtime")
    ap.add_argument("--version", action="version", version=f"loom {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract-core", help="Stream-extract standalone LoomCore OS (<3 GB RAM)")
    p.add_argument("--donor-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--donor-id", default=None)
    p.set_defaults(func=_cmd_extract_core)

    p = sub.add_parser("scan-atlas", help="Stream-extract zero-prompt scry 3D MoE Atlas")
    p.add_argument("--donor-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--layer-start", type=int, default=None)
    p.add_argument("--layer-end", type=int, default=None)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--core-dir", type=Path, default=None)
    p.set_defaults(func=_cmd_scan_atlas)

    p_disc = sub.add_parser("discover", help="Discover Base-Glue, blind communities, or manifold cartridges")
    dsub = p_disc.add_subparsers(dest="discover_cmd", required=True)

    pb = dsub.add_parser("base-glue", help="Zero-prompt DC-cleaned static_scry_3d_dc Base-Glue")
    pb.add_argument("--atlas", type=Path, default=None)
    pb.add_argument("--sparse-graph", type=Path, default=None, help="Sparse scry graph .npz for large MoEs (e.g. 397B)")
    pb.add_argument("--hodge-hole-fill", action="store_true", help="Use Hodge H^1 gluing-bridge hole-filling over --sparse-graph")
    pb.add_argument("--seed-frac", type=float, default=0.65)
    pb.add_argument("--bridge-weight", type=float, default=0.65)
    pb.add_argument("--laplace-rate", type=float, default=0.20)
    pb.add_argument("--n-layers", type=int, default=56)
    pb.add_argument("--n-experts", type=int, default=512)
    pb.add_argument("--layer-start", type=int, default=4)
    pb.add_argument("--out-manifest", type=Path, required=True)
    pb.add_argument("--k-total", type=int, default=1330)
    pb.add_argument("--min-per-layer", type=int, default=12)
    pb.set_defaults(func=_cmd_discover_base_glue)

    pl = dsub.add_parser("blind", help="Zero-prompt orthogonal-peeled blind community discovery")
    pl.add_argument("--atlas", type=Path, required=True)
    pl.add_argument("--out-dir", type=Path, required=True)
    pl.add_argument("--n-clusters", type=int, default=24)
    pl.add_argument("--glue-frac", type=float, default=0.145)
    pl.add_argument("--tokenizer-dir", type=Path, default=None)
    pl.set_defaults(func=_cmd_discover_blind)

    pm = dsub.add_parser("manifold", help="Unstructured-text manifold_scry_3d on 2.8 GB LoomCore OS")
    pm.add_argument("--atlas", type=Path, required=True)
    pm.add_argument("--core", type=Path, required=True)
    pm.add_argument("--text-dir", type=Path, required=True)
    pm.add_argument("--out-manifest", type=Path, required=True)
    pm.add_argument("--domain-id", required=True)
    pm.add_argument("--base-glue", type=Path, default=None)
    pm.add_argument("--dc-graph", type=Path, default=None)
    pm.add_argument("--k-total", type=int, default=512)
    pm.add_argument("--min-per-layer", type=int, default=6)
    pm.add_argument("--glue-quota", type=int, default=0)
    pm.set_defaults(func=_cmd_discover_manifold)

    from loom.scry_moe.subcone_cli import add_wavefront_subcommands

    add_wavefront_subcommands(dsub)

    p = sub.add_parser("pack-cart", help="Direct Q4 safetensors .loomcart/ slicer (or --fast-pread pure-CPU os.pread)")
    p.add_argument("--donor-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--control", action="store_true")
    p.add_argument("--fast-pread", action="store_true", help="Zero-shard-load pure-CPU os.pread copy (keeps source quant)")
    p.set_defaults(func=_cmd_pack_cart)

    p = sub.add_parser("delta-pack", help="Lossless Base-Glue + Delta library compression (pure CPU)")
    p.add_argument("--base-glue", type=Path, default=None)
    p.add_argument("--cartridges", nargs="+", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--min-freq", type=int, default=3)
    p.add_argument("--base-name", default="base_glue__qwen4_L04.loomcart")
    p.add_argument("--base-mechanism", default=None)
    p.set_defaults(func=_cmd_delta_pack)

    p = sub.add_parser("fit-key", help="Pure-CPU per-bus ridge Plato's Key .loomkey builder")
    p.add_argument("--host-states", type=Path, required=True)
    p.add_argument("--donor-states", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--mode", default="split_bus", choices=("split_bus", "all4_native"))
    p.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    p.set_defaults(func=_cmd_fit_key)

    p = sub.add_parser("verify", help="Verify strict schema, discovery_mechanism, and SHA-256 digests")
    p.add_argument("path", type=Path)
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("inspect", help="Inspect package summary, discovery_mechanism, k_kept, and footprint")
    p.add_argument("path", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--full", action="store_true")
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("list", help="List discovered LoomCore, .loomkey, and .loomcart packages in LOOM_HOME")
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--host", default="olmo2_1b", choices=sorted(HOST_SPECS))
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_list)

    p = sub.add_parser("generate", help="Standalone streaming generation (Qwen4 & Qwen3.5-397B) with .loomcart/")
    p.add_argument("--prompt", required=True)
    p.add_argument("--mount", nargs="*", type=Path, default=[])
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--core", type=Path, default=None)
    p.add_argument("--key", type=Path, default=None)
    p.add_argument("--host", default="olmo2_1b", choices=sorted(HOST_SPECS))
    p.add_argument("--svd-rank", type=int, default=None, help="Optional SVD rank for 397B Plato's Key (e.g. 600)")
    p.add_argument("--native", action="store_true", help="Run native LoomCore without a 1B host")
    p.add_argument("--bf16-host", action="store_true")
    p.add_argument("--control", action="store_true")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--stop-newline", action="store_true")
    p.add_argument("--verify-sha", action="store_true")
    p.add_argument("--stats", action="store_true")
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("console", help="Interactive Cartridge Deck (or --demo showstopper)")
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--core", type=Path, default=None)
    p.add_argument("--host", default="olmo2_1b", choices=sorted(HOST_SPECS))
    p.add_argument("--bf16-host", action="store_true")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--pace", type=float, default=1.4)
    p.add_argument("--pull", action="store_true", help="Auto-pull missing starter/chimera packages from Hugging Face before launching")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--verify-sha", action="store_true")
    p.set_defaults(func=_cmd_console)

    from loom.drivers.cli import add_driver_subcommands
    from loom.ergo.cli import add_ergo_subcommands
    from loom.native.catalog_cli import add_catalog_subcommand
    from loom.native.cli import add_native_subcommands
    from loom.pack.fast_pack import add_v03_pack_subcommands
    from loom.pack.remote_stream import add_remote_stream_subcommands
    from loom.runtime.compat import add_compat_subcommand
    from loom.runtime.demo_coprocessor import add_demo_subcommands
    from loom.runtime.hub import add_pull_subcommand
    from loom.runtime.serve import add_serve_subcommands

    for fn in (
        add_pull_subcommand, add_catalog_subcommand, add_v03_pack_subcommands, add_remote_stream_subcommands,
        add_serve_subcommands, add_compat_subcommand, add_native_subcommands, add_driver_subcommands,
        add_ergo_subcommands, add_demo_subcommands,
    ):
        fn(sub)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
