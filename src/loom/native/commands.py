# Depends on: __future__, argparse, json, pathlib, sys, typing (lazy loom.compiler.{compile,ir}, loom.native.{bundle,server,tucker_cartridge,vresloop}).
# Provides: High-level ergonomic CLI subcommands (`cmd_native_inspect`, `cmd_native_export_geoq4`, `cmd_native_shrinkwrap`, `cmd_native_pack_atlas`, `cmd_native_compile`, `cmd_native_serve`, `register_native_extra_commands`) for bundle verification, GeoQ4 export, shrinkwrapping, atlas packing, IR compilation, and OpenAI-compatible HTTP serving.
"""Ergonomic CLI subcommands: shrinkwrap, pack-atlas, compile, and OpenAI-compatible serve."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable


def cmd_native_shrinkwrap(args: argparse.Namespace) -> None:
    """Compress a native SwiGLU `.safetensors` cartridge up to ~126x (Composite-ALS Tucker Q4 or Bal+Sort Q3/Q4)."""
    from loom.native.tucker_cartridge import (
        compress_dense_cartridge_mlx,
        compress_tucker_cartridge_mlx,
        save_packed_cartridge,
    )

    in_path = Path(args.input).expanduser()
    if not in_path.is_file():
        raise FileNotFoundError(f"Input cartridge not found: {in_path}")
    in_bytes = int(in_path.stat().st_size)
    out_path = Path(args.out).expanduser() if args.out else in_path.with_name(f"{in_path.stem}_shrinkwrap.safetensors")

    if args.dense_only:
        mod, meta = compress_dense_cartridge_mlx(
            in_path, bits=int(args.bits), group_size=int(args.group_size), keep_neurons=args.neurons,
        )
    else:
        mod, meta = compress_tucker_cartridge_mlx(
            in_path,
            r_in=int(args.r_in),
            r_out=int(args.r_out),
            keep_neurons=args.neurons,
            bits_basis=int(args.bits),
            bits_core=int(args.bits),
            group_size=int(args.group_size),
        )
    saved = save_packed_cartridge(mod, meta, out_path)
    ratio = round(in_bytes / max(1, saved["size_bytes"]), 2)
    report = {
        "input": str(in_path),
        "output": saved["path"],
        "kind": saved["kind"],
        "input_bytes": in_bytes,
        "output_bytes": saved["size_bytes"],
        "resident_bytes": saved["resident_bytes"],
        "compression_ratio": ratio,
        "tensor_rel_err": meta.get("tensor_rel_err"),
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"Shrinkwrapped {in_path.name} -> {out_path.name} ({saved['kind']})\n"
            f"  {in_bytes / 1e6:.2f} MB -> {saved['size_bytes'] / 1024:.1f} KiB ({ratio:.2f}x smaller)"
            + (f" | 3D rel_err={meta['tensor_rel_err']:.4f}" if meta.get("tensor_rel_err") is not None else "")
        )


def cmd_native_pack_atlas(args: argparse.Namespace) -> None:
    """Pack 2+ native `.safetensors` cartridges from any donor into ONE unified SharedReadAtlasMLX."""
    from loom.native.tucker_cartridge import compress_shared_read_atlas_mlx, save_packed_cartridge

    cart_map: dict[str, Path] = {}
    in_bytes = 0
    for raw_p in args.inputs:
        p = Path(raw_p).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Cartridge not found: {p}")
        nm = p.stem.removeprefix("cart_").removesuffix("_folded")
        while nm in cart_map:
            nm = f"{nm}_dup"
        cart_map[nm] = p
        in_bytes += int(p.stat().st_size)
    if len(cart_map) < 2:
        raise ValueError("pack-atlas requires at least 2 cartridge `.safetensors` files")

    atlas, meta = compress_shared_read_atlas_mlx(
        cart_map,
        r_shared_in=int(args.r_shared),
        r_priv_in=int(args.r_priv),
        r_out=int(args.r_out),
        keep_neurons=args.neurons,
        bits_basis=int(args.bits),
        bits_core=int(args.bits),
        group_size=int(args.group_size),
    )
    out_path = Path(args.out).expanduser()
    saved = save_packed_cartridge(atlas, meta, out_path)
    ratio = round(in_bytes / max(1, saved["size_bytes"]), 2)
    report = {
        "output": saved["path"],
        "n_skills": len(cart_map),
        "skills": sorted(cart_map.keys()),
        "input_bytes": in_bytes,
        "output_bytes": saved["size_bytes"],
        "resident_bytes": saved["resident_bytes"],
        "compression_ratio": ratio,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"Packed {len(cart_map)} skills into {out_path.name}\n"
            f"  {in_bytes / 1e6:.2f} MB -> {saved['size_bytes'] / 1024:.1f} KiB ({ratio:.2f}x smaller)\n"
            f"  skills: {', '.join(sorted(cart_map.keys()))}"
        )


def cmd_native_compile(args: argparse.Namespace, loader_fn: Callable[[argparse.Namespace], tuple[Any, Any, dict[str, Path]]]) -> None:
    """Compile a portable Behavioral Knowledge IR JSON onto a frozen Loom-Core chassis (`0.0` drift)."""
    from loom.compiler.compile import CompileConfig, compile_ir_to_cartridge
    from loom.compiler.ir import load_knowledge_ir

    doc = load_knowledge_ir(Path(args.ir).expanduser(), verify_sha=(not args.no_verify))
    domains = doc.get("domains", {})
    dom = args.domain or (next(iter(domains)) if len(domains) == 1 else None)
    if dom is None or dom not in domains:
        raise ValueError(f"Specify --domain from available IR domains: {sorted(domains.keys())}")
    model, tok, _ = loader_fn(args)
    enc = lambda s: tok.encode(s).ids
    cfg = CompileConfig(
        d_ff=int(args.d_ff),
        k_loops=int(args.k),
        steps=int(args.steps),
        lr=float(args.lr),
        realize_weight=float(args.realize_weight),
        replay_kl_weight=float(args.replay_kl_weight),
        shrinkwrap=bool(args.shrinkwrap),
        tucker_r_in=int(args.r_in),
        tucker_r_out=int(args.r_out),
        tucker_neurons=int(args.neurons),
        tucker_bits=int(args.bits),
    )
    res = compile_ir_to_cartridge(model, enc, domains[dom], args.out, cfg=cfg, domain_name=dom)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        sz = (res.get("packed_bytes", res["dense_bytes"])) / 1024.0
        extra = f" ({res['compression_ratio']:.1f}x shrinkwrapped)" if res["shrinkwrapped"] else ""
        print(
            f"Compiled domain '{dom}' -> {res['out_path']} ({sz:.1f} KiB{extra}, {res['elapsed_s']}s, 0.0 drift)\n"
            f"  bind_loss={res['final_bind_loss']} | realize={res['final_realize_loss']} | replay_kl={res['final_replay_kl']}"
        )


def cmd_native_serve(args: argparse.Namespace, loader_fn: Callable[[argparse.Namespace], tuple[Any, Any, dict[str, Path]]]) -> None:
    """Start the OpenAI-compatible HTTP server (`loom native serve`) with SSE streaming and `/v1/cartridges`."""
    from loom.native.server import NativeServerState, run_native_server

    if getattr(args, "db", None):
        raise ValueError("--db is not supported in `loom native serve` (SQLite connections require per-request isolation and authorization).")
    model, tok, avail = loader_fn(args)
    state = NativeServerState(
        model, tok, avail,
        model_id=str(args.model),
        default_k=int(args.k),
        default_chat=bool(args.chat),
        allow_local_paths=bool(getattr(args, "allow_local_paths", False)),
        manifest_packs=getattr(model, "_bundle_packs", None),
    )
    run_native_server(state, host=str(args.host), port=int(args.port))


def cmd_native_inspect(args: argparse.Namespace, resolve_model_fn: Callable[..., Path]) -> None:
    """Inspect and optionally SHA-256 verify a Loom native release bundle (distinguishing manifest-verified vs extra cones)."""
    from loom.native.bundle import resolve_native_bundle, validate_native_bundle

    p = resolve_model_fn(args.path, loom_dir=args.models_dir, auto_pull=args.pull)
    info = resolve_native_bundle(p)
    if (p / "manifest.json").is_file():
        has_fp32 = (p / "weights_fp32.safetensors").is_file()
        has_geoq4 = (p / "weights_geoq4.safetensors").is_file() or (p / "geoq4" / "weights_geoq4.safetensors").is_file()
        if not has_fp32 and not has_geoq4:
            raise FileNotFoundError(f"Native bundle {p} contains neither weights_fp32.safetensors nor GeoQ4 weights")
        ignore = ("weights_fp32.safetensors",) if (not has_fp32 and has_geoq4) else ()
        m = validate_native_bundle(p, verify_sha=args.verify, ignore_missing=ignore)
        total_mb = round(sum(int(v["bytes"]) for k, v in m["files"].items() if k not in ignore) / 1e6, 2)
        m_files = set(m["files"].keys())
        cone_entries = info.get("cone_files") or list(info["cones"].items())
        manifest_cones = sorted({k for k, cp in cone_entries if cp.is_relative_to(p) and cp.relative_to(p).as_posix() in m_files})
        extra_cone_files = [
            cp.relative_to(p).as_posix() if cp.is_relative_to(p) else str(cp)
            for _, cp in cone_entries
            if not (cp.is_relative_to(p) and cp.relative_to(p).as_posix() in m_files)
        ]
        extra_cones = sorted({k for k, cp in cone_entries if not (cp.is_relative_to(p) and cp.relative_to(p).as_posix() in m_files)})
        rc = info.get("router_cache")
        rc_rel = rc.relative_to(p).as_posix() if (rc is not None and rc.is_relative_to(p)) else (str(rc) if rc else None)
        print(json.dumps({
            "model_id": m.get("model_id"), "architecture": m.get("architecture"),
            "schema_version": m.get("schema_version"), "cartridges": m.get("cartridges", []),
            "manifest_cones": manifest_cones, "extra_cones": extra_cones, "extra_cone_files": extra_cone_files,
            "cones": manifest_cones if args.verify else sorted(info["cones"].keys()),
            "router_cache": rc_rel, "total_mb": total_mb,
            "n_files": len(m["files"]) - len(ignore), "sha256_verified": bool(args.verify),
            "metrics": m.get("metrics", {}),
        }, indent=2))
        return
    if args.verify:
        raise FileNotFoundError(f"Cannot verify native bundle {p}: missing manifest.json")
    print(json.dumps({
        "weights_path": str(info["weights_path"]), "is_geoq4": info["is_geoq4"],
        "tokenizer_path": str(info["tokenizer_path"]) if info["tokenizer_path"] else None,
        "cartridges": sorted(info["cartridges"].keys()), "cones": sorted(info["cones"].keys()),
        "router_cache": str(info["router_cache"]) if info.get("router_cache") else None,
    }, indent=2))


def cmd_native_export_geoq4(args: argparse.Namespace) -> None:
    """Export an FP32 LoomVResLoop checkpoint to exit-protected GeoQ4."""
    from loom.native.vresloop import export_geoq4, load_native_model

    model = load_native_model(args.model, precision="fp32", use_geoq4=False)
    meta = export_geoq4(model, args.out_dir, group_size=args.group_size, bits=args.bits)
    print(json.dumps(meta, indent=2))


def register_native_extra_commands(
    nsub: Any,
    add_runtime_args: Callable[[argparse.ArgumentParser], None],
    loader_fn: Callable[[argparse.Namespace], tuple[Any, Any, dict[str, Path]]],
    resolve_model_fn: Callable[..., Path] | None = None,
) -> None:
    """Attach `inspect`, `export-geoq4`, `shrinkwrap`, `pack-atlas`, `compile`, and `serve` to `loom native`."""
    if resolve_model_fn is not None:
        p_ins = nsub.add_parser("inspect", help="Inspect and SHA-256 verify a Loom native release bundle")
        p_ins.add_argument("path", nargs="?", default="Loom-Core-350M-v1.5")
        p_ins.add_argument("--models-dir", type=Path, default=None)
        p_ins.add_argument("--pull", action="store_true"); p_ins.add_argument("--verify", action="store_true")
        p_ins.set_defaults(func=lambda a: cmd_native_inspect(a, resolve_model_fn))

        p_q4 = nsub.add_parser("export-geoq4", help="Export FP32 LoomVResLoop checkpoint to exit-protected GeoQ4")
        p_q4.add_argument("--model", type=Path, required=True); p_q4.add_argument("--out-dir", type=Path, required=True)
        p_q4.add_argument("--bits", type=int, default=4); p_q4.add_argument("--group-size", type=int, default=64)
        p_q4.set_defaults(func=cmd_native_export_geoq4)
    p_sw = nsub.add_parser("shrinkwrap", help="Compress a native SwiGLU cartridge up to ~126x (Tucker Q4 or Bal+Sort)")
    p_sw.add_argument("input", type=Path, help="Input dense cartridge `.safetensors`")
    p_sw.add_argument("-o", "--out", type=Path, default=None, help="Output packed `.safetensors` path")
    p_sw.add_argument("--r-in", type=int, default=64)
    p_sw.add_argument("--r-out", type=int, default=32)
    p_sw.add_argument("--neurons", type=int, default=256)
    p_sw.add_argument("--bits", type=int, default=4)
    p_sw.add_argument("--group-size", type=int, default=64)
    p_sw.add_argument("--dense-only", action="store_true", help="Keep full rank using canonical Bal+Sort quantization")
    p_sw.add_argument("--json", action="store_true")
    p_sw.set_defaults(func=cmd_native_shrinkwrap)

    p_pa = nsub.add_parser("pack-atlas", help="Pack 2+ cartridges (from any LLM donor) into ONE SharedReadAtlasMLX")
    p_pa.add_argument("inputs", nargs="+", type=Path, help="Input cartridge `.safetensors` files")
    p_pa.add_argument("-o", "--out", type=Path, required=True, help="Output atlas `.safetensors` path")
    p_pa.add_argument("--r-shared", type=int, default=64)
    p_pa.add_argument("--r-priv", type=int, default=32)
    p_pa.add_argument("--r-out", type=int, default=32)
    p_pa.add_argument("--neurons", type=int, default=256)
    p_pa.add_argument("--bits", type=int, default=4)
    p_pa.add_argument("--group-size", type=int, default=64)
    p_pa.add_argument("--json", action="store_true")
    p_pa.set_defaults(func=cmd_native_pack_atlas)

    p_cp = nsub.add_parser("compile", help="Compile tokenizer-free Behavioral Knowledge IR onto frozen Loom-Core")
    add_runtime_args(p_cp)
    p_cp.add_argument("--ir", type=Path, required=True, help="Portable Behavioral Knowledge IR `.json`")
    p_cp.add_argument("--domain", type=str, default=None, help="Domain key inside the IR JSON")
    p_cp.add_argument("-o", "--out", type=Path, required=True, help="Output native cartridge `.safetensors`")
    p_cp.add_argument("--d-ff", type=int, default=768)
    p_cp.add_argument("--steps", type=int, default=120)
    p_cp.add_argument("--lr", type=float, default=2e-3)
    p_cp.add_argument("--realize-weight", type=float, default=1.0)
    p_cp.add_argument("--replay-kl-weight", type=float, default=1.0)
    p_cp.add_argument("--shrinkwrap", action="store_true", help="Immediately shrinkwrap output to ~112 KB Tucker Q4")
    p_cp.add_argument("--r-in", type=int, default=64)
    p_cp.add_argument("--r-out", type=int, default=32)
    p_cp.add_argument("--neurons", type=int, default=256)
    p_cp.add_argument("--bits", type=int, default=4)
    p_cp.add_argument("--no-verify", action="store_true")
    p_cp.add_argument("--json", action="store_true")
    p_cp.set_defaults(func=lambda a: cmd_native_compile(a, loader_fn))

    p_sv = nsub.add_parser("serve", help="OpenAI-compatible HTTP server (/v1/chat/completions SSE + /v1/cartridges + /v1/packs)")
    add_runtime_args(p_sv)
    p_sv.set_defaults(chat=True, _default_full=True)
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8790)
    p_sv.add_argument("--allow-local-paths", action="store_true", help="Allow HTTP clients to mount cartridges/fact banks by local filesystem path.")
    p_sv.set_defaults(func=lambda a: cmd_native_serve(a, loader_fn))
