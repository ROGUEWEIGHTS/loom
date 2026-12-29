# Depends on: __future__, argparse, json, pathlib, typing, loom.drivers.ops.
# Provides: `loom driver {ask, chat, serve, inspect}` CLI subcommands for running Triple-Gauge GeoQ4Mix + LoopRes R>=2 + MTP/draft speculative drivers (e.g. `Noema-Riemann-27B-GeoQ4Mix`, `Clean-5-27B-GeoQ4Mix`).
"""CLI subcommands (`loom driver ...`) for Triple-Gauge LoopRes GeoQ4Mix drivers."""

from __future__ import annotations

import argparse
import json
from typing import Any

from loom.drivers.ops import (
    DEFAULT_DRIVER_SYSTEM,
    DEFAULT_HF_ORG,
    inspect_driver_dir,
)


def _build_runtime(args: argparse.Namespace) -> Any:
    from loom.drivers.runner import GeoDriverRuntime

    return GeoDriverRuntime(
        args.model,
        num_loops=args.num_loops,
        spec_mode=args.spec_mode,
        spec_k=args.spec_k,
        mtp_dir=args.mtp_dir,
        spec_draft=args.spec_draft,
        hf_org=args.hf_org,
    )


def _cmd_driver_inspect(args: argparse.Namespace) -> None:
    print(json.dumps(inspect_driver_dir(args.path), indent=2))


def _cmd_driver_ask(args: argparse.Namespace) -> None:
    rt = _build_runtime(args)
    load_s = rt.load()
    msgs = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
    ]
    res = rt.generate_messages(
        msgs,
        enable_think=(not args.no_think),
        think_budget=args.think_budget,
        max_tokens=args.max_tokens,
        temp=args.temp,
        top_p=args.top_p,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps({
            "model": rt.model_id,
            "loopres_active": rt.loopres_active,
            "num_loops": rt.num_loops if rt.loopres_active else 1,
            "spec_mode": res["spec_mode"],
            "load_s": load_s,
            **res,
        }, indent=2))
        return
    r_eff = rt.num_loops if rt.loopres_active else 1
    print(
        f"[{rt.model_id} | R={r_eff} | spec={res['spec_mode']} | "
        f"{res['completion_tokens']} tok @ {res['tok_s']:.1f} tok/s ({res['elapsed_s']:.2f}s)]"
    )
    if args.show_think and res["thinking"]:
        print(f"\n<think>\n{res['thinking']}\n</think>")
    print(f"\n{res['text']}")


def _cmd_driver_chat(args: argparse.Namespace) -> None:
    rt = _build_runtime(args)
    load_s = rt.load()
    r_eff = rt.num_loops if rt.loopres_active else 1
    think_on = not args.no_think
    budget = int(args.think_budget)
    max_tok = int(args.max_tokens)
    temp = float(args.temp)
    history: list[tuple[str, str]] = []
    print(
        f"[loom driver chat READY | model={rt.model_id} | R={r_eff} | spec={rt.spec_mode}(K={rt.spec_k}) "
        f"| load={load_s}s | think={think_on} budget={budget} max={max_tok}]"
    )
    print("Commands: /think on|off | /budget <n> | /max <n> | /temp <f> | /reset | /status | /quit")
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/reset":
            history.clear()
            print("Cleared conversation history.")
            continue
        if line == "/status":
            print(f"model={rt.model_id} R={r_eff} spec={rt.spec_mode}(K={rt.spec_k}) think={think_on} budget={budget} max={max_tok} temp={temp} turns={len(history)}")
            continue
        if line.startswith("/think "):
            think_on = line.split()[1].lower() in ("on", "1", "true")
            print(f"think={think_on}")
            continue
        if line.startswith("/budget "):
            budget = max(1, int(line.split()[1]))
            print(f"think_budget={budget}")
            continue
        if line.startswith("/max "):
            max_tok = max(1, int(line.split()[1]))
            print(f"max_tokens={max_tok}")
            continue
        if line.startswith("/temp "):
            temp = max(0.0, float(line.split()[1]))
            print(f"temp={temp}")
            continue

        msgs = [{"role": "system", "content": args.system}]
        for u_prev, a_prev in history:
            msgs.append({"role": "user", "content": u_prev})
            msgs.append({"role": "assistant", "content": a_prev})
        msgs.append({"role": "user", "content": line})
        res = rt.generate_messages(
            msgs, enable_think=think_on, think_budget=budget,
            max_tokens=max_tok, temp=temp, top_p=args.top_p,
        )
        print(f"\n[{res['completion_tokens']} tok @ {res['tok_s']:.1f} tok/s | spec={res['spec_mode']}]\n{res['text']}")
        history.append((line, res["text"]))


def _cmd_driver_serve(args: argparse.Namespace) -> None:
    from loom.drivers.runner import serve_driver_http

    rt = _build_runtime(args)
    serve_driver_http(
        rt,
        host=args.host,
        port=args.port,
        default_think=(not args.no_think),
        default_think_budget=args.think_budget,
        default_max_tokens=args.max_tokens,
        default_system=args.system,
    )


def _add_common_driver_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("model", help="Local driver dir, alias (noema_riemann, clean5), or HF repo ID")
    p.add_argument("--num-loops", type=int, default=2, help="LoopRes loop passes (default: 2 -> 96 effective layers)")
    p.add_argument("--spec-mode", default="auto", choices=("auto", "mtp", "draft", "none"), help="Speculative mode (default: auto -> bundled MTP K=2 if present)")
    p.add_argument("--spec-k", type=int, default=None, help="Speculative draft horizon K (default: 2 for mtp, 3 for draft)")
    p.add_argument("--mtp-dir", default=None, help="Optional explicit path to mtp_head_geoq4/ directory")
    p.add_argument("--spec-draft", default=None, help="Optional draft repo/path for --spec-mode draft")
    p.add_argument("--hf-org", default=DEFAULT_HF_ORG, help="Default HF org for short aliases")
    p.add_argument("--no-think", action="store_true", help="Disable <think> reasoning block")
    p.add_argument("--think-budget", type=int, default=900, help="Max tokens inside <think> before clean handoff")
    p.add_argument("--max-tokens", type=int, default=1024, help="Max visible answer tokens")
    p.add_argument("--system", default=DEFAULT_DRIVER_SYSTEM, help="System prompt")


def add_driver_subcommands(sub: Any) -> None:
    """Register `loom driver {ask, chat, serve, inspect}` on the unified `loom` CLI."""
    pd = sub.add_parser(
        "driver",
        help="Run Triple-Gauge GeoQ4Mix + LoopRes R>=2 + MTP/draft speculative drivers (Noema-Riemann, Clean-5)",
    )
    dsub = pd.add_subparsers(dest="driver_cmd", required=True)

    pi = dsub.add_parser("inspect", help="Inspect a driver dir (LoopRes, BlockH128 gauge, MTP head, quant profile)")
    pi.add_argument("path", help="Local driver directory")
    pi.set_defaults(func=_cmd_driver_inspect)

    pa = dsub.add_parser("ask", help="One-shot prompt with auto LoopRes R=2, MTP/draft spec decode & <think> budget")
    _add_common_driver_flags(pa)
    pa.add_argument("prompt", help="User prompt")
    pa.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0.0 enables exact spec decode)")
    pa.add_argument("--top-p", type=float, default=0.95)
    pa.add_argument("--seed", type=int, default=None)
    pa.add_argument("--show-think", action="store_true", help="Print the <think> trace before the final answer")
    pa.add_argument("--json", action="store_true", help="Emit structured JSON")
    pa.set_defaults(func=_cmd_driver_ask)

    pc = dsub.add_parser("chat", help="Interactive REPL with auto LoopRes R=2 & MTP/draft speculative decoding")
    _add_common_driver_flags(pc)
    pc.add_argument("--temp", type=float, default=0.0)
    pc.add_argument("--top-p", type=float, default=0.95)
    pc.set_defaults(func=_cmd_driver_chat)

    ps = dsub.add_parser("serve", help="OpenAI-compatible HTTP server (/v1/chat/completions) for LoopRes drivers")
    _add_common_driver_flags(ps)
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8795)
    ps.set_defaults(func=_cmd_driver_serve)
