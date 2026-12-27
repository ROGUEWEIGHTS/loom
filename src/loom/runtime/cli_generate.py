# Depends on: __future__, argparse, json, sys, typing, loom.runtime.{arch,catalog} (lazy MLX & engines on live GPU use).
# Provides: Multi-donor `run_generate_cli` (Qwen4 4-bus + Qwen3.5-397B native/cross-family + SVD keys) and `run_console_cli` handlers for `loom` CLI.
"""Multi-donor `loom generate` and `loom console` CLI handlers (Qwen4 + Qwen3.5-397B)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from loom.runtime.arch import detect_core_arch
from loom.runtime.catalog import discover_loom_assets


def _require_mlx() -> tuple[Any, Any]:
    try:
        import mlx.core as mx
        from mlx_lm import load as load_lm
    except ImportError as exc:
        raise SystemExit(
            "Live generation requires Apple Silicon MLX dependencies. Install with: pip install 'rogueweights-loom[mlx]'"
        ) from exc
    return mx, load_lm


def run_generate_cli(args: argparse.Namespace) -> None:
    """Run standalone streaming generation on Qwen4 or Qwen3.5-397B LoomCore."""
    mx, load_lm = _require_mlx()
    from loom.pack.quantize import quantize_host_in_memory
    from loom.runtime.console import resolve_local_hf_snapshot

    assets = discover_loom_assets(args.models_dir, host_key=args.host, core_override=args.core)
    core_dir = args.core or assets["core_dir"]
    key_dir = args.key or assets["key_dir"]
    if core_dir is None:
        raise SystemExit(f"Missing LoomCore. Pass --core or --models-dir (checked {assets['loom_dir']}).")

    spec = detect_core_arch(core_dir)
    prompt = args.prompt.replace("\\n", "\n")
    stops = ("\n",) if args.stop_newline else ()

    if spec.arch == "qwen35":
        from loom.pack.schema import load_loomkey
        from loom.runtime.qwen35_engine import Qwen35LoomRuntime
        from loom.runtime.qwen35_streamer import CrossFamily397BStreamer, Native397BStreamer

        rt35 = Qwen35LoomRuntime(core_dir, routing_policy=spec.routing_policy)
        if args.mount:
            rt35.mount(*args.mount, use_ctrl=args.control)
        stats: dict[str, Any] = {}
        if args.native or key_dir is None:
            streamer: Any = Native397BStreamer(rt35)
        else:
            hspec = assets["host"]
            host_m, host_tok = load_lm(resolve_local_hf_snapshot(hspec.repo) or hspec.repo)
            if hspec.default_q4 and not args.bf16_host:
                quantize_host_in_memory(host_m, bits=4, group_size=64)
            km, karr = load_loomkey(key_dir, verify_sha=args.verify_sha)
            w_key = karr.get("W_key") if "W_key" in karr else karr["W_delta"]
            taps = tuple(int(t) for t in km.get("host", {}).get("tap_layers", (0, 4, 8, 12)))
            streamer = CrossFamily397BStreamer(
                rt35, host_m, host_tok, W_key=w_key, tap_layers=taps,
                cut_layer=int(km.get("donor", {}).get("cut_layer", 4)), svd_rank=args.svd_rank,
            )
        for _, piece in streamer.stream(prompt, max_tokens=args.max_tokens, stop_strings=stops, stats_out=stats):
            sys.stdout.write(piece)
            sys.stdout.flush()
        sys.stdout.write("\n")
        if args.stats:
            stats["arch"] = "qwen35"
            stats["peak_mlx_gb"] = round(mx.get_peak_memory() / (1024 ** 3), 2)
            print(json.dumps(stats, indent=2), file=sys.stderr)
        return

    from loom.runtime.engine import LoomCoreRuntime
    from loom.runtime.streamer import CrossFamilyStreamer

    if args.native:
        rt = LoomCoreRuntime(core_dir, load_l00_forge=True, verify_sha=args.verify_sha)
        if args.mount:
            rt.mount(*args.mount, use_control_map=args.control)
        for _, piece in rt.stream_generate_native(prompt, max_tokens=args.max_tokens, stop_strings=stops):
            sys.stdout.write(piece)
            sys.stdout.flush()
        sys.stdout.write("\n")
        return

    if key_dir is None:
        raise SystemExit(f"Missing .loomkey for {args.host}. Pass --key or --models-dir.")
    hspec = assets["host"]
    host_m, host_tok = load_lm(resolve_local_hf_snapshot(hspec.repo) or hspec.repo)
    if hspec.default_q4 and not args.bf16_host:
        quantize_host_in_memory(host_m, bits=4, group_size=64)
    mx.eval(host_m.parameters())
    rt = LoomCoreRuntime(core_dir, load_l00_forge=True, verify_sha=args.verify_sha)
    if args.mount:
        rt.mount(*args.mount, use_control_map=args.control)
    stats = {}
    for _, piece in CrossFamilyStreamer(rt, host_m, host_tok, key_dir, use_compact_key=True).stream(
        prompt, max_tokens=args.max_tokens, stop_strings=stops, stats_out=stats
    ):
        sys.stdout.write(piece)
        sys.stdout.flush()
    sys.stdout.write("\n")
    if args.stats:
        stats["active_mlx_gb"] = round(mx.get_active_memory() / (1024 ** 3), 2)
        stats["peak_mlx_gb"] = round(mx.get_peak_memory() / (1024 ** 3), 2)
        stats["mounted_meta"] = rt.mounted_meta
        print(json.dumps(stats, indent=2), file=sys.stderr)


def run_console_cli(args: argparse.Namespace) -> None:
    _require_mlx()
    if getattr(args, "pull", False):
        from loom.runtime.hub import ensure_ready

        ensure_ready(
            host_key=args.host,
            bundle="chimera" if args.demo else "starter",
            loom_dir=args.models_dir,
        )
    from loom.runtime.console import LoomConsole

    con = LoomConsole(
        loom_dir=args.models_dir, host_key=args.host, core_override=args.core,
        bf16_host=args.bf16_host, no_color=args.no_color, verify_sha=args.verify_sha,
    )
    if args.demo:
        con.run_demo(pace_s=0.0 if args.fast else args.pace)
    else:
        con.run_interactive()
