# Depends on: __future__, argparse, pathlib, sys, typing, loom.ergo.catalog, loom.ergo.engine, loom.ergo.server.
# Provides: `loom ergo {pull,carts,generate,chat,serve}` CLI subcommands with live cartridge hot-swapping, streaming token output, and OpenAI-compatible HTTP serving (zero top-level mlx imports).
"""CLI wiring for `loom ergo` (LoomCore-Ergo-1.1T standalone runtime & server)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from loom.ergo.catalog import DEFAULT_ERGO_HF_REPO, default_ergo_dir, discover_ergo_cartridges
from loom.ergo.engine import ErgoEngine, pull_ergo_release
from loom.ergo.server import serve_ergo_http


def _add_common_engine_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--core", type=Path, default=None, help="Path to LoomCore-Ergo-1.1T directory (default: $LOOM_HOME/LoomCore-Ergo-1.1T)")
    p.add_argument("--graft", type=Path, default=None, help="Path to Hermit Crab graft directory (default: <core>/hermit_crab_v4_e98)")
    p.add_argument("--cart", action="append", default=[], help="Mount cartridge by name or path (repeatable for multi-cart stacking)")
    p.add_argument("--cart-gamma", type=float, default=2.5, help="Complementary-mass exponent when cartridges are mounted")
    p.add_argument("--graft-scale", type=float, default=0.75, help="Hermit Crab scale when cartridges are mounted")
    p.add_argument("--no-silicon-alu", action="store_true", help="Disable hybrid Router-Triggered Silicon ALU (100%% pure weights)")
    p.add_argument("--tau-alu", type=float, default=0.4539, help="Ergo frozen 13-expert ALU router trigger threshold")


def _build_engine(args: argparse.Namespace) -> ErgoEngine:
    return ErgoEngine(
        core_dir=args.core,
        graft_dir=args.graft,
        cart_specs=args.cart,
        tau_alu=args.tau_alu,
        cart_gamma=args.cart_gamma,
        graft_scale=args.graft_scale,
        enable_alu=not args.no_silicon_alu,
    )


def _cmd_pull(args: argparse.Namespace) -> None:
    out = pull_ergo_release(
        repo_id=args.repo,
        out_dir=args.out_dir,
        include_carts=args.cart,
        all_carts=args.all_carts,
    )
    print(f"Pulled {args.repo} -> {out}")


def _cmd_carts(args: argparse.Namespace) -> None:
    cdir = Path(args.core).expanduser() if args.core is not None else default_ergo_dir()
    croot = cdir / "cartridges"
    carts = discover_ergo_cartridges(croot)
    if not carts:
        print(f"No Ergo cartridges found under {croot}.")
        return
    print(f"Installed Ergo-1.1T cartridges under {croot}:")
    for c in carts:
        print(f"  - {c['id']:34s} | {c['n_experts']:4d}E ({c['n_layers']:2d}L) | {c['format']:12s} | {c['file_gb']:.2f} GB")


def _cmd_generate(args: argparse.Namespace) -> None:
    eng = _build_engine(args)
    stream_cb = (lambda s: (sys.stdout.write(s), sys.stdout.flush())) if args.stream else None
    r = eng.generate(args.prompt, max_new=args.max_new, temperature=args.temperature, on_token=stream_cb)
    if args.stream:
        print()
    else:
        print(r["text"])
    if args.stats:
        print(f"[{r['tok_s']} tok/s | active={r['active_gb']} GB | carts={r['mounted_carts'] or 'none'} | alu_triggers={r['n_triggers']}]")


def _cmd_chat(args: argparse.Namespace) -> None:
    eng = _build_engine(args)
    print(f"LoomCore-Ergo-1.1T Ready! (active={eng.active_ram_gb()} GB, ALU={'ON' if eng.enable_alu else 'OFF'}, carts={eng.mounted_specs or 'none'})")
    print("Commands: /carts | /mount <name|path> | /unmount | /alu on|off | quit")
    while True:
        try:
            u = input("\nYou> ").strip()
        except EOFError:
            break
        if not u or u.lower() in ("quit", "exit"):
            break
        if u == "/carts":
            print("Mounted:", eng.mounted_specs or "None")
            for c in eng.available_cartridges():
                print(f"  available: {c['id']} ({c['n_experts']}E, {c['format']}, {c['file_gb']:.2f} GB)")
            continue
        if u.startswith("/mount "):
            try:
                info = eng.mount([u[7:].strip()], replace=False)
                print(f"Mounted {info['mounted']} ({info['unique_experts']} unique E, deduped {info['deduped']}) | active={info['active_gb']} GB")
            except Exception as exc:
                print(f"Mount failed: {exc}")
            continue
        if u == "/unmount":
            info = eng.unmount()
            print(f"Unmounted all cartridges | active={info['active_gb']} GB")
            continue
        if u in ("/alu on", "/alu off"):
            eng.enable_alu = (u == "/alu on")
            print(f"Router-Triggered Silicon ALU = {'ON' if eng.enable_alu else 'OFF'}")
            continue
        sys.stdout.write("Ergo> ")
        sys.stdout.flush()
        r = eng.generate(
            f"### user\n{u}\n### assistant\n",
            max_new=args.max_new,
            temperature=args.temperature,
            on_token=lambda s: (sys.stdout.write(s), sys.stdout.flush()),
        )
        print(f"\n[{r['tok_s']} tok/s | ALU={r['n_triggers']}]")


def _cmd_serve(args: argparse.Namespace) -> None:
    eng = _build_engine(args)
    serve_ergo_http(eng, host=args.host, port=args.port, model_id=args.model_id)


def add_ergo_subcommands(sub: Any) -> None:
    """Register `loom ergo {pull,carts,generate,chat,serve}` on the top-level CLI parser."""
    pe = sub.add_parser("ergo", help="Standalone LoomCore-Ergo-1.1T + Hermit Crab v4 + multi-cartridge runtime")
    esub = pe.add_subparsers(dest="ergo_cmd", required=True)

    p = esub.add_parser("pull", help="Pull RogueWeights/LoomCore-Ergo-1.1T (+ optional cartridges) from Hugging Face")
    p.add_argument("--repo", default=DEFAULT_ERGO_HF_REPO)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--cart", action="append", default=[], help="Also pull named cartridge subfolder(s)")
    p.add_argument("--all-carts", action="store_true", help="Pull all cartridges in the HF repository")
    p.set_defaults(func=_cmd_pull)

    p = esub.add_parser("carts", help="List installed Ergo-1.1T cartridges")
    p.add_argument("--core", type=Path, default=None)
    p.set_defaults(func=_cmd_carts)

    p = esub.add_parser("generate", help="Run one-shot generation on LoomCore-Ergo-1.1T")
    _add_common_engine_args(p)
    p.add_argument("--prompt", type=str, required=True)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--stats", action="store_true")
    p.set_defaults(func=_cmd_generate)

    p = esub.add_parser("chat", help="Interactive streaming REPL with live /mount & /unmount cartridge hot-swap")
    _add_common_engine_args(p)
    p.add_argument("--max-new", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.0)
    p.set_defaults(func=_cmd_chat)

    p = esub.add_parser("serve", help="OpenAI-compatible HTTP server (/v1/chat/completions + /v1/ergo/mount)")
    _add_common_engine_args(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8088)
    p.add_argument("--model-id", default="loomcore-ergo-1.1t")
    p.set_defaults(func=_cmd_serve)
