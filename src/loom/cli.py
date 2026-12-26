# Depends on: __future__, argparse, json, pathlib, sys, loom.catalog, loom.hub, loom.schema, lazy MLX runtime/console.
# Provides: Unified public `loom` CLI (console, pull, list, inspect, verify, run, pack).
"""Public CLI for RogueWeights Loom (`loom console`, `loom pull`, `loom list`, `loom verify`, `loom run`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from loom import __version__
from loom.catalog import HOST_SPECS, discover_loom_assets
from loom.hub import BUNDLES, DEFAULT_HF_ORG, pull_cartridges, pull_core, pull_key, resolve_cartridge_names
from loom.schema import validate_package


def _cmd_list(args: argparse.Namespace) -> None:
    assets = discover_loom_assets(args.loom_dir, host_key=args.host)
    if args.json:
        out = {
            "loom_dir": str(assets["loom_dir"]),
            "core_dir": str(assets["core_dir"]) if assets["core_dir"] else None,
            "host": assets["host"].key,
            "key_dir": str(assets["key_dir"]) if assets["key_dir"] else None,
            "slots": [
                {
                    "key": s.key, "domain_id": s.domain_id, "label": s.label, "tag": s.tag,
                    "available": s.available, "has_ctrl": s.has_ctrl, "size_mb": s.size_mb, "bits": s.bits,
                }
                for s in assets["slots"]
            ],
        }
        print(json.dumps(out, indent=2))
        return
    print(f"Loom Home : {assets['loom_dir']}")
    print(f"LoomCore  : {assets['core_dir'] or '(not downloaded — run `loom pull`)'}")
    print(f"Host Key  : {assets['key_dir'] or f'(missing for {args.host} — run `loom pull --host {args.host}`)'}")
    print("\nCartridge Bay:")
    for s in assets["slots"]:
        st = f"READY ({s.size_mb:.0f} MB Q{s.bits}{', +ctrl' if s.has_ctrl else ''})" if s.available else "not pulled"
        print(f"  [{s.key.upper()}] {s.label:10s} ({s.domain_id:16s})  {st}")


def _cmd_pull(args: argparse.Namespace) -> None:
    if not args.skip_core:
        p = pull_core(variant=args.core_variant, loom_dir=args.loom_dir, hf_org=args.hf_org, verify_sha=not args.no_verify)
        print(f"[OK] LoomCore verified at {p}")
    if not args.skip_key:
        kp = pull_key(args.host, loom_dir=args.loom_dir, hf_org=args.hf_org, verify_sha=not args.no_verify)
        print(f"[OK] Host .loomkey verified at {kp}")
    targets = list(args.cartridges) if args.cartridges else [args.bundle]
    paths = pull_cartridges(targets, include_controls=not args.no_controls, loom_dir=args.loom_dir, hf_org=args.hf_org, verify_sha=not args.no_verify)
    for cp in paths:
        print(f"[OK] Cartridge verified at {cp}")


def _cmd_verify(args: argparse.Namespace) -> None:
    m = validate_package(args.path)
    print(f"PASS: {args.path.name} (kind={m.get('kind')}, files={len(m.get('files', {}))}, SHA-256 verified)")


def _cmd_inspect(args: argparse.Namespace) -> None:
    m = validate_package(args.path) if args.verify else json.loads((args.path / "manifest.json").read_text())
    print(json.dumps(m, indent=2))


def _cmd_console(args: argparse.Namespace) -> None:
    if args.pull:
        _cmd_pull(argparse.Namespace(
            loom_dir=args.loom_dir, host=args.host, bundle="chimera" if args.demo else "starter",
            cartridges=[], core_variant="lite", hf_org=DEFAULT_HF_ORG,
            skip_core=False, skip_key=False, no_controls=False, no_verify=False,
        ))
    from loom.console import LoomConsole

    con = LoomConsole(
        loom_dir=args.loom_dir, host_key=args.host, core_override=args.core,
        bf16_host=args.bf16_host, no_color=args.no_color, verify_sha=args.verify_sha,
    )
    if args.demo:
        con.run_demo(pace_s=0.0 if args.fast else args.pace)
    else:
        con.run_interactive()


def _cmd_delta_pack(args: argparse.Namespace) -> None:
    from loom.delta import pack_base_and_delta_cartridges

    rep = pack_base_and_delta_cartridges(
        args.carts,
        args.out,
        min_freq=args.min_freq,
        base_name=args.base_name,
    )
    print(json.dumps(rep, indent=2))


def _cmd_run(args: argparse.Namespace) -> None:
    import mlx.core as mx
    from mlx_lm import load as load_lm
    from loom.console import _resolve_local_hf_snapshot
    from loom.quantize import quantize_host_in_memory
    from loom.runtime import LoomCoreRuntime
    from loom.streamer import CrossFamilyStreamer

    assets = discover_loom_assets(args.loom_dir, host_key=args.host, core_override=args.core)
    if assets["core_dir"] is None or assets["key_dir"] is None:
        raise SystemExit("Missing LoomCore or .loomkey. Run `loom pull` first.")
    doms = resolve_cartridge_names(args.mount) if args.mount else []
    by_dom = {s.domain_id: s for s in assets["slots"]}
    cart_paths = []
    for d in doms:
        sl = by_dom[d]
        if not sl.available:
            raise SystemExit(f"Cartridge {d!r} not found locally. Run `loom pull {d}`.")
        if args.control and not sl.has_ctrl:
            raise SystemExit(f"Random control (.ctrl) for {d!r} not found locally. Re-run `loom pull {d}` without --no-controls.")
        cart_paths.append(sl.ctrl_dir if args.control else sl.cart_dir)

    rt = LoomCoreRuntime(assets["core_dir"], load_l00_forge=True, verify_sha=args.verify_sha)
    if cart_paths:
        rt.mount(*cart_paths, use_control_map=args.control)
    hspec = assets["host"]
    host_m, host_tok = load_lm(_resolve_local_hf_snapshot(hspec.repo) or hspec.repo)
    if hspec.default_q4 and not args.bf16_host:
        quantize_host_in_memory(host_m, bits=4, group_size=64)
    mx.eval(host_m.parameters())

    streamer = CrossFamilyStreamer(rt, host_m, host_tok, assets["key_dir"], use_compact_key=True)
    stats: dict = {}
    stops = ("\n",) if args.stop_newline else ()
    for _, piece in streamer.stream(args.prompt.replace("\\n", "\n"), max_tokens=args.max_tokens, stop_strings=stops, stats_out=stats):
        sys.stdout.write(piece)
        sys.stdout.flush()
    sys.stdout.write("\n")
    if args.stats:
        print(json.dumps(stats, indent=2), file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="loom", description="RogueWeights Loom — Plug-and-Play Knowledge Cartridges for Small LLMs")
    ap.add_argument("--version", action="version", version=f"loom {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ls = sub.add_parser("list", help="List local LoomCore, .loomkey, and .loomcart inventory")
    p_ls.add_argument("--loom-dir", type=Path, default=None)
    p_ls.add_argument("--host", default="olmo2_1b", choices=sorted(HOST_SPECS))
    p_ls.add_argument("--json", action="store_true")
    p_ls.set_defaults(func=_cmd_list)

    p_pl = sub.add_parser("pull", help="Download LoomCore, .loomkey, and Q4 .loomcart packs from Hugging Face Hub")
    p_pl.add_argument("cartridges", nargs="*", help="Cartridge names/slots or bundles (starter, polyglot, chimera, all)")
    p_pl.add_argument("--bundle", default="starter", choices=sorted(BUNDLES))
    p_pl.add_argument("--host", default="olmo2_1b", choices=sorted(HOST_SPECS))
    p_pl.add_argument("--core-variant", default="lite", choices=("lite", "q4"))
    p_pl.add_argument("--loom-dir", type=Path, default=None)
    p_pl.add_argument("--hf-org", default=DEFAULT_HF_ORG)
    p_pl.add_argument("--skip-core", action="store_true")
    p_pl.add_argument("--skip-key", action="store_true")
    p_pl.add_argument("--no-controls", action="store_true")
    p_pl.add_argument("--no-verify", action="store_true")
    p_pl.set_defaults(func=_cmd_pull)

    p_vf = sub.add_parser("verify", help="Verify SHA-256 integrity of a .loomcore, .loomkey, or .loomcart directory")
    p_vf.add_argument("path", type=Path)
    p_vf.set_defaults(func=_cmd_verify)

    p_in = sub.add_parser("inspect", help="Print manifest.json of a Loom package")
    p_in.add_argument("path", type=Path)
    p_in.add_argument("--verify", action="store_true")
    p_in.set_defaults(func=_cmd_inspect)

    p_co = sub.add_parser("console", help="Launch interactive Cartridge Console (or --demo 45s showstopper)")
    p_co.add_argument("--loom-dir", type=Path, default=None)
    p_co.add_argument("--core", type=Path, default=None)
    p_co.add_argument("--host", default="olmo2_1b", choices=sorted(HOST_SPECS))
    p_co.add_argument("--bf16-host", action="store_true")
    p_co.add_argument("--demo", action="store_true")
    p_co.add_argument("--fast", action="store_true")
    p_co.add_argument("--pace", type=float, default=1.4)
    p_co.add_argument("--pull", action="store_true", help="Auto-pull missing packages from Hugging Face before launching")
    p_co.add_argument("--no-color", action="store_true")
    p_co.add_argument("--verify-sha", action="store_true")
    p_co.set_defaults(func=_cmd_console)

    p_rn = sub.add_parser("run", help="One-shot streaming generation with mounted .loomcart/ cartridges")
    p_rn.add_argument("--prompt", required=True)
    p_rn.add_argument("--mount", nargs="*", default=["swahili_vocab"], help="Cartridge names/keys/bundles")
    p_rn.add_argument("--host", default="olmo2_1b", choices=sorted(HOST_SPECS))
    p_rn.add_argument("--loom-dir", type=Path, default=None)
    p_rn.add_argument("--core", type=Path, default=None)
    p_rn.add_argument("--bf16-host", action="store_true")
    p_rn.add_argument("--control", action="store_true", help="Mount disjoint random control experts")
    p_rn.add_argument("--max-tokens", type=int, default=32)
    p_rn.add_argument("--stop-newline", action="store_true")
    p_rn.add_argument("--verify-sha", action="store_true")
    p_rn.add_argument("--stats", action="store_true")
    p_rn.set_defaults(func=_cmd_run)
    p_dp = sub.add_parser("delta-pack", help="Factor packed Q4 .loomcart/s into shared base_glue + lossless delta packs (pure CPU)")
    p_dp.add_argument("--carts", nargs="+", type=Path, required=True)
    p_dp.add_argument("--out", type=Path, required=True)
    p_dp.add_argument("--min-freq", type=int, default=3)
    p_dp.add_argument("--base-name", default="base_glue__qwen4_L04.loomcart")
    p_dp.set_defaults(func=_cmd_delta_pack)

    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
