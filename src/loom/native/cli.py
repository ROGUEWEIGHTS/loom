# Depends on: __future__, argparse, json, pathlib, sys, time, typing, loom.native.{adaptive_halt,bundle,commands,sensory,stream}.
# Provides: Unified ergonomic CLI for custom looped `LoomVResLoop` v1.1–v1.5 models (`loom native chat`, `console`, `generate`, `serve`, `shrinkwrap`, `pack-atlas`, `compile`, `inspect`, `export-geoq4`) with real-time token streaming, live routing/TTFT telemetry, `/compare`, Memory B fact banks, and 1-row `<eos>` dial.
"""CLI (`loom native chat|console|generate|serve|shrinkwrap|pack-atlas|compile|inspect|export-geoq4`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from loom.native.adaptive_halt import AdaptiveHaltConfig
from loom.native.bundle import (
    default_native_model_dir,
    pull_native_model,
    resolve_native_bundle,
    validate_native_bundle,
)
from loom.native.commands import register_native_extra_commands
from loom.native.sensory import load_eos_dial
from loom.native.stream import StreamResult, stream_generate_native


def format_chat_prompt(history: list[tuple[str, str]], user_msg: str, max_turns: int = 4) -> str:
    """Format User/Assistant conversation for the zero-FLOP chat_instruct cartridge."""
    parts = [f"User: {u}\nAssistant: {a}" for u, a in history[-max_turns:]]
    parts.append(f"User: {user_msg.strip()}\nAssistant:")
    return "\n".join(parts) + " "


def _resolve_model_arg(
    model_arg: str | Path,
    *,
    loom_dir: Path | None = None,
    auto_pull: bool = False,
    geoq4_only: bool = False,
) -> Path:
    p = Path(str(model_arg)).expanduser()
    if p.exists():
        return p
    cached = default_native_model_dir(str(model_arg), loom_dir=loom_dir)
    if cached.is_dir():
        return cached
    if auto_pull:
        print(f"Downloading {model_arg} from Hugging Face Hub...", file=sys.stderr, flush=True)
        return pull_native_model(str(model_arg), loom_dir=loom_dir, geoq4_only=geoq4_only, verify_sha=True)
    raise FileNotFoundError(
        f"Native model {str(model_arg)!r} not found at {p} or {cached}.\n"
        f"Run with --pull or download first: loom pull --model {model_arg}"
    )


def generate_stream_native(
    model: Any,
    tok: Any,
    prompt: str,
    *,
    k_loops: int = 4,
    max_tokens: int = 128,
    temp: float = 0.0,
    adaptive_halt: AdaptiveHaltConfig | None = None,
    stop_strings: tuple[str, ...] = (),
    rep_penalty: float = 1.0,
) -> tuple[str, float, int, float | None]:
    """Backward-compatible wrapper returning `(text, tok_s, n_tokens, mean_k)`."""
    final: StreamResult | None = None
    for _, res in stream_generate_native(
        model, tok, prompt, k_loops=k_loops, max_tokens=max_tokens, temp=temp,
        adaptive_halt=adaptive_halt, stop_strings=stop_strings, rep_penalty=rep_penalty,
    ):
        if res is not None:
            final = res
    assert final is not None
    return final.text, final.tok_s, final.tokens, final.mean_k


def _make_halt_cfg(args: argparse.Namespace) -> AdaptiveHaltConfig | None:
    if not getattr(args, "adaptive_halt", False):
        return None
    return AdaptiveHaltConfig(
        k_min=args.k_min, k_max=args.k_max, halt_rel_tol=args.halt_tol,
        halt_mode=args.halt_mode, pmax_thr=args.pmax_thr,
    )


def _cmd_native_inspect(args: argparse.Namespace) -> None:
    p = _resolve_model_arg(args.path, loom_dir=args.models_dir, auto_pull=args.pull)
    if (p / "manifest.json").is_file():
        has_fp32 = (p / "weights_fp32.safetensors").is_file()
        has_geoq4 = (p / "weights_geoq4.safetensors").is_file() or (p / "geoq4" / "weights_geoq4.safetensors").is_file()
        if not has_fp32 and not has_geoq4:
            raise FileNotFoundError(f"Native bundle {p} contains neither weights_fp32.safetensors nor GeoQ4 weights")
        ignore = ("weights_fp32.safetensors",) if (not has_fp32 and has_geoq4) else ()
        m = validate_native_bundle(p, verify_sha=args.verify, ignore_missing=ignore)
        total_mb = round(sum(int(v["bytes"]) for k, v in m["files"].items() if k not in ignore) / 1e6, 2)
        print(json.dumps({
            "model_id": m.get("model_id"), "architecture": m.get("architecture"),
            "schema_version": m.get("schema_version"), "cartridges": m.get("cartridges", []),
            "total_mb": total_mb, "n_files": len(m["files"]) - len(ignore),
            "sha256_verified": bool(args.verify), "metrics": m.get("metrics", {}),
        }, indent=2))
        return
    if args.verify:
        raise FileNotFoundError(f"Cannot verify native bundle {p}: missing manifest.json")
    info = resolve_native_bundle(p)
    print(json.dumps({
        "weights_path": str(info["weights_path"]), "is_geoq4": info["is_geoq4"],
        "tokenizer_path": str(info["tokenizer_path"]) if info["tokenizer_path"] else None,
        "cartridges": sorted(info["cartridges"].keys()),
    }, indent=2))


def _load_runtime_and_carts(args: argparse.Namespace) -> tuple[Any, Any, dict[str, Path]]:
    from tokenizers import Tokenizer
    from loom.native.vresloop import load_native_model

    t0 = time.perf_counter()
    model_path = _resolve_model_arg(args.model, loom_dir=args.models_dir, auto_pull=args.pull, geoq4_only=args.geoq4)
    info = resolve_native_bundle(model_path, tokenizer_path=args.tokenizer, cart_dir=args.cart_dir, use_geoq4=args.geoq4)
    if info["tokenizer_path"] is None:
        raise FileNotFoundError("Could not find tokenizer.json; pass --tokenizer <path>.")
    tok = Tokenizer.from_file(str(info["tokenizer_path"]))
    model = load_native_model(model_path, precision=args.precision, use_geoq4=args.geoq4)
    avail: dict[str, Path] = info["cartridges"]
    to_mount = sorted(avail.keys()) if args.mount_all else list(args.mount)
    pinned = list(args.pin)
    if args.chat and "chat_instruct" in avail:
        if "chat_instruct" not in to_mount:
            to_mount.insert(0, "chat_instruct")
        if "chat_instruct" not in pinned:
            pinned.append("chat_instruct")
    if not args.no_route:
        model.enable_cartridge_router(
            tok, max_active=args.route_top_k, surge_threshold=args.surge_threshold, pinned=tuple(pinned),
        )
    for spec in to_mount:
        if spec in avail:
            model.mount_cartridge(spec, avail[spec], alpha=float(args.cart_alpha))
        elif Path(spec).expanduser().is_file():
            fp = Path(spec).expanduser()
            nm = fp.stem.removeprefix("cart_").removesuffix("_folded")
            model.mount_cartridge(nm, fp, alpha=float(args.cart_alpha))
        else:
            print(f"[warn] cartridge '{spec}' not found (available: {sorted(avail)})", file=sys.stderr)
    if getattr(args, "facts", None):
        model.mount_fact_bank(Path(args.facts).expanduser())
    if getattr(args, "eos_dial", None):
        vec, eos_id, def_a = load_eos_dial(Path(args.eos_dial).expanduser())
        alpha_e = def_a if args.eos_alpha is None else float(args.eos_alpha)
        model.set_eos_dial(vec, eos_id, alpha=alpha_e)
    if getattr(args, "pass_mask", None):
        model.set_cartridge_pass_mask(args.pass_mask)
    if not getattr(args, "json", False):
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Ready in {dt_ms:.0f} ms | carts={model.list_cartridges()} | donor_ram=0 B", file=sys.stderr, flush=True)
    return model, tok, avail


def _fmt_meta_line(model: Any, res: StreamResult, k_cur: int, ah_cfg: AdaptiveHaltConfig | None) -> str:
    k_info = f"adaptive({ah_cfg.halt_mode}, mean_k={res.mean_k})" if ah_cfg is not None else f"k={k_cur} ({4 + len(model.core) * k_cur}L)"
    r_info = f" | routed={list(res.routed_names)}" if res.routed_names is not None else ""
    return f"  [{k_info}{r_info} | {res.tokens} tok @ {res.tok_s:.1f} tok/s | TTFT {res.ttft_ms:.0f}ms | 0 B donor RAM]"


def _stream_to_stdout(
    model: Any, tok: Any, prompt: str, *, k_loops: int, max_tokens: int, temp: float,
    adaptive_halt: AdaptiveHaltConfig | None, stop_strings: tuple[str, ...], rep_penalty: float,
) -> StreamResult:
    final: StreamResult | None = None
    for delta, res in stream_generate_native(
        model, tok, prompt, k_loops=k_loops, max_tokens=max_tokens, temp=temp,
        adaptive_halt=adaptive_halt, stop_strings=stop_strings, rep_penalty=rep_penalty,
    ):
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()
        if res is not None:
            final = res
    sys.stdout.write("\n")
    sys.stdout.flush()
    assert final is not None
    return final


def _cmd_native_generate(args: argparse.Namespace) -> None:
    model, tok, _ = _load_runtime_and_carts(args)
    ah_cfg = _make_halt_cfg(args)
    chat_stops = ("\nUser:", "\nUser :") if args.chat else ()
    rep_pen = (1.12 if args.chat else 1.0) if args.rep_penalty is None else float(args.rep_penalty)
    eff_prompt = format_chat_prompt([], args.prompt) if args.chat else args.prompt
    if args.json:
        res: StreamResult | None = None
        for _, r in stream_generate_native(
            model, tok, eff_prompt, k_loops=args.k, max_tokens=args.max_tokens, temp=args.temp,
            adaptive_halt=ah_cfg, stop_strings=chat_stops, rep_penalty=rep_pen,
        ):
            if r is not None:
                res = r
        assert res is not None
        dec = model.last_route_decision
        print(json.dumps({
            "text": res.text, "tokens": res.tokens, "tok_s": res.tok_s, "ttft_ms": res.ttft_ms,
            "k_loops": args.k, "adaptive_mean_k": res.mean_k, "chat": bool(args.chat),
            "cart_alpha": float(args.cart_alpha), "mounted_cartridges": model.list_cartridges(),
            "routed_cartridges": list(res.routed_names) if res.routed_names is not None else None,
            "route_scores": dec.scores if dec is not None else None, "donor_ram_bytes": 0,
        }, indent=2))
        return
    res = _stream_to_stdout(
        model, tok, eff_prompt, k_loops=args.k, max_tokens=args.max_tokens, temp=args.temp,
        adaptive_halt=ah_cfg, stop_strings=chat_stops, rep_penalty=rep_pen,
    )
    print(_fmt_meta_line(model, res, args.k, ah_cfg))


def _cmd_native_console(args: argparse.Namespace) -> None:
    model, tok, avail = _load_runtime_and_carts(args)
    k_cur, temp_cur, max_cur, alpha_cur = args.k, args.temp, args.max_tokens, float(args.cart_alpha)
    ah_cfg = _make_halt_cfg(args)
    chat_stops = ("\nUser:", "\nUser :") if args.chat else ()
    rep_pen = (1.12 if args.chat else 1.0) if args.rep_penalty is None else float(args.rep_penalty)
    history: list[tuple[str, str]] = []
    keep_history = bool(args.chat)
    mode_lbl = "Chat" if args.chat else "Base"
    print(f"Loom Native {mode_lbl} | k={k_cur} ({4 + len(model.core) * k_cur}L) | alpha={alpha_cur:.2f} | carts={model.list_cartridges()}")
    print("Type /help for slash commands (/k, /alpha, /mask, /mount, /facts, /eos, /compare, /quit).")
    while True:
        try:
            line = input(f"\n[k={k_cur}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/help":
            print("/k <1..32> | /adaptive on|off | /alpha <f> [cart] | /mask <1111|0011|0.5|off> | /mount <name|path> | /unmount <name> | /carts | /facts <path|off> | /eos <alpha|off> | /compare <prompt> | /temp <f> | /max <int> | /history | /status | /clear | /quit")
            continue
        if line == "/clear":
            history.clear(); print("Cleared chat history."); continue
        if line == "/status":
            fb_n = 0 if getattr(model, "_fact_bank", None) is None else int(model._fact_bank.keys.shape[-2])
            print(f"k={k_cur} | adaptive={ah_cfg is not None} | alpha={alpha_cur:.2f} | mask={model._cart_pass_mask} | carts={model.list_cartridges()} | facts={fb_n} | history={len(history)}t")
            continue
        if line.startswith("/history"):
            keep_history = not keep_history if line == "/history" else line.endswith("on")
            if not keep_history: history.clear()
            print(f"Multi-turn history: {'ON' if keep_history else 'OFF'}"); continue
        if line.startswith("/k "):
            k_cur = max(1, min(32, int(line.split()[1])))
            print(f"Set k={k_cur} ({4 + len(model.core) * k_cur}L)"); continue
        if line.startswith("/adaptive "):
            on = line.split()[1].lower() in ("on", "1", "true")
            ah_cfg = AdaptiveHaltConfig(k_min=args.k_min, k_max=args.k_max, halt_rel_tol=args.halt_tol, halt_mode=args.halt_mode, pmax_thr=args.pmax_thr) if on else None
            print(f"Adaptive halting: {'ON' if ah_cfg else 'OFF'}"); continue
        if line in ("/carts", "/atlas"):
            print(f"Mounted: {model.list_cartridges()} | Bundle available: {sorted(avail)}"); continue
        if line.startswith("/alpha "):
            parts = line.split()
            alpha_cur = float(parts[1])
            model.set_cartridge_alpha(parts[2] if len(parts) >= 3 else None, alpha_cur)
            print(f"Set cartridge alpha={alpha_cur:.2f}"); continue
        if line.startswith("/mask "):
            arg = line.split(None, 1)[1].strip()
            model.set_cartridge_pass_mask(None if arg in ("off", "none") else arg)
            print(f"Pass mask: {model._cart_pass_mask}"); continue
        if line.startswith("/facts "):
            arg = line.split(None, 1)[1].strip()
            n_f = model.mount_fact_bank(None if arg in ("off", "none") else Path(arg).expanduser())
            print(f"Mounted Memory B fact bank: {n_f} facts"); continue
        if line.startswith("/eos "):
            arg = line.split(None, 1)[1].strip()
            if arg in ("off", "none"):
                model.clear_eos_dial(); print("Cleared <eos> dial.")
            elif model._eos_dial is not None:
                v, eid, _ = model._eos_dial
                model.set_eos_dial(v, eid, alpha=float(arg)); print(f"Set <eos> dial alpha={float(arg):.2f}")
            else:
                print("Load a dial first via --eos-dial <path.safetensors>")
            continue
        if line.startswith("/mount "):
            spec = line.split(None, 1)[1].strip()
            if spec in avail:
                model.mount_cartridge(spec, avail[spec], alpha=alpha_cur); print(f"Mounted +{spec}")
            elif Path(spec).expanduser().is_file():
                fp = Path(spec).expanduser()
                nm = fp.stem.removeprefix("cart_").removesuffix("_folded")
                model.mount_cartridge(nm, fp, alpha=alpha_cur); print(f"Mounted +{nm} from {fp.name}")
            else:
                print(f"Unknown cartridge '{spec}'. Available: {sorted(avail)}")
            continue
        if line.startswith("/unmount "):
            print(f"Unmounted: {model.unmount_cartridge(line.split()[1])}"); continue
        if line.startswith("/temp "):
            temp_cur = max(0.0, float(line.split()[1])); continue
        if line.startswith("/max "):
            max_cur = max(8, int(line.split()[1])); continue
        if line.startswith("/compare "):
            q = line.split(None, 1)[1].strip()
            eff = format_chat_prompt([], q) if args.chat else q
            saved_carts, saved_alphas = dict(model._cartridges), dict(model._cart_alphas)
            try:
                model._cartridges = {}
                print("\n--- Base Core OS (0 cartridges) ---")
                r0 = _stream_to_stdout(model, tok, eff, k_loops=k_cur, max_tokens=max_cur, temp=temp_cur, adaptive_halt=ah_cfg, stop_strings=chat_stops, rep_penalty=rep_pen)
                print(_fmt_meta_line(model, r0, k_cur, ah_cfg))
            finally:
                model._cartridges, model._cart_alphas = saved_carts, saved_alphas
            if r0.stopped_reason != "interrupted":
                print(f"\n--- With Cartridges ({model.list_cartridges()}) ---")
                r1 = _stream_to_stdout(model, tok, eff, k_loops=k_cur, max_tokens=max_cur, temp=temp_cur, adaptive_halt=ah_cfg, stop_strings=chat_stops, rep_penalty=rep_pen)
                print(_fmt_meta_line(model, r1, k_cur, ah_cfg))
            continue

        eff_prompt = format_chat_prompt(history if keep_history else [], line) if args.chat else line
        res = _stream_to_stdout(
            model, tok, eff_prompt, k_loops=k_cur, max_tokens=max_cur, temp=temp_cur,
            adaptive_halt=ah_cfg, stop_strings=chat_stops, rep_penalty=rep_pen,
        )
        print(_fmt_meta_line(model, res, k_cur, ah_cfg))
        if args.chat and keep_history:
            history.append((line, res.text))


def _cmd_native_export_geoq4(args: argparse.Namespace) -> None:
    from loom.native.vresloop import export_geoq4, load_native_model

    model = load_native_model(args.model, precision="fp32", use_geoq4=False)
    meta = export_geoq4(model, args.out_dir, group_size=args.group_size, bits=args.bits)
    print(json.dumps(meta, indent=2))


def _add_common_native_args(p: argparse.ArgumentParser, *, chat_defaults: bool = False) -> None:
    p.add_argument("--model", type=str, default="Loom-Core-350M-v1.5", help="Model alias (v1.5, v1.4, v1.3, v1.2, 150m), bundle dir, or .safetensors.")
    p.add_argument("--models-dir", type=Path, default=None, help="Optional LOOM_HOME directory (default: ~/.cache/loom).")
    p.add_argument("--pull", action="store_true", default=chat_defaults, help="Auto-download --model from Hugging Face Hub if missing.")
    p.add_argument("--tokenizer", type=Path, default=None, help="Optional path to tokenizer.json.")
    p.add_argument("--cart-dir", type=Path, default=None, help="Optional cartridge dir.")
    p.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument("--geoq4", action="store_true", default=chat_defaults, help="Use compact GeoQ4 weights (default on `loom native chat`).")
    p.add_argument("--k", type=int, default=4, help="Core loop depth k.")
    p.add_argument("--adaptive-halt", action="store_true", help="Enable per-token dynamic looping.")
    p.add_argument("--halt-mode", choices=("self_confidence", "canonical", "hybrid"), default="self_confidence")
    p.add_argument("--pmax-thr", type=float, default=0.45)
    p.add_argument("--k-min", type=int, default=2); p.add_argument("--k-max", type=int, default=8); p.add_argument("--halt-tol", type=float, default=0.06)
    p.add_argument("--mount", action="extend", nargs="+", default=[], help="Cartridge names or `.safetensors` paths (dense, Tucker, or Atlas) to mount.")
    p.add_argument("--pin", action="extend", nargs="+", default=[], help="Cartridges pinned always-active alongside routed skills.")
    p.add_argument("--mount-all", action="store_true", help="Mount all discovered bundle cartridges.")
    p.add_argument("--cart-alpha", type=float, default=1.0, help="Cartridge gain dial (0.0=base, 0.25-0.50=diversity Pareto, 1.0=full).")
    p.add_argument("--pass-mask", type=str, default=None, help="Pass-selective cartridge write mask (e.g. '0011', '0111', or '0.5,0.5,0.5,0.5').")
    p.add_argument("--facts", type=Path, default=None, help="Optional v1.5 Memory B fact bank `.safetensors`.")
    p.add_argument("--eos-dial", type=Path, default=None, help="Optional 1-row directional `<eos>` verbosity dial `.safetensors`.")
    p.add_argument("--eos-alpha", type=float, default=None, help="Override `<eos>` dial alpha (e.g. 1.5 concise, -1.0 expansive).")
    p.add_argument("--chat", action="store_true", default=chat_defaults, help="User/Assistant chat mode (default on `loom native chat`).")
    p.add_argument("--route-top-k", type=int, default=1); p.add_argument("--surge-threshold", type=float, default=0.25)
    p.add_argument("--no-route", action="store_true"); p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--rep-penalty", type=float, default=None); p.add_argument("--max-tokens", type=int, default=160)


def add_native_subcommands(sub: Any) -> None:
    p_nat = sub.add_parser("native", help="Run, shrinkwrap, compile & serve custom looped Loom-Core models (v1.1–v1.5)")
    nsub = p_nat.add_subparsers(dest="native_cmd", required=True)

    p_chat = nsub.add_parser("chat", help="Zero-friction streaming chat (auto GeoQ4, --pull, /compare, /k, /mount)")
    _add_common_native_args(p_chat, chat_defaults=True)
    p_chat.set_defaults(func=_cmd_native_console)

    p_gen = nsub.add_parser("generate", help="One-shot streaming generation (or --json for agents)")
    _add_common_native_args(p_gen)
    p_gen.add_argument("--prompt", type=str, required=True)
    p_gen.add_argument("--json", action="store_true")
    p_gen.set_defaults(func=_cmd_native_generate)

    p_con = nsub.add_parser("console", help="Interactive console (base mode by default; pass --chat for chat)")
    _add_common_native_args(p_con)
    p_con.set_defaults(func=_cmd_native_console)

    p_ins = nsub.add_parser("inspect", help="Inspect and SHA-256 verify a Loom native release bundle")
    p_ins.add_argument("path", nargs="?", default="Loom-Core-350M-v1.5")
    p_ins.add_argument("--models-dir", type=Path, default=None)
    p_ins.add_argument("--pull", action="store_true"); p_ins.add_argument("--verify", action="store_true")
    p_ins.set_defaults(func=_cmd_native_inspect)

    p_q4 = nsub.add_parser("export-geoq4", help="Export FP32 LoomVResLoop checkpoint to exit-protected GeoQ4")
    p_q4.add_argument("--model", type=Path, required=True); p_q4.add_argument("--out-dir", type=Path, required=True)
    p_q4.add_argument("--bits", type=int, default=4); p_q4.add_argument("--group-size", type=int, default=64)
    p_q4.set_defaults(func=_cmd_native_export_geoq4)

    register_native_extra_commands(nsub, _add_common_native_args, _load_runtime_and_carts)
