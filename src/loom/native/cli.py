# Depends on: __future__, argparse, json, pathlib, time, typing, loom.native.{adaptive_halt,bundle} (lazy mlx.core/tokenizers/vresloop on MLX commands).
# Provides: `loom native {generate, console, inspect, export-geoq4}` CLI subcommands running custom looped `LoomVResLoop` v1.1–v1.4 (`Loom-Core-350M-v1.4`, `v1.3`, `v1.2`, `150M-v1`) in pure MLX with live `/k`, `/alpha` diversity dial, `--chat` pinned driver mode, zero-FLOP cartridge hot-swap, Weber-Fechner inline routing, and cached adaptive halting.
"""CLI subcommands (`loom native ...`) for custom looped LoomVResLoop models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from loom.native.adaptive_halt import AdaptiveHaltConfig
from loom.native.bundle import (
    default_native_model_dir,
    pull_native_model,
    resolve_native_bundle,
    validate_native_bundle,
)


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
    """Resolve a local path OR short model alias (`Loom-Core-350M-v1.4`, `150m`), auto-pulling if `--pull` is set."""
    p = Path(str(model_arg)).expanduser()
    if p.exists():
        return p
    cached = default_native_model_dir(str(model_arg), loom_dir=loom_dir)
    if cached.is_dir():
        return cached
    if auto_pull:
        return pull_native_model(str(model_arg), loom_dir=loom_dir, geoq4_only=geoq4_only, verify_sha=True)
    raise FileNotFoundError(
        f"Native model {str(model_arg)!r} not found at {p} or {cached}.\n"
        f"Download it first with:\n  loom pull --model {model_arg}"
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
    """Stream tokens incrementally via VResLoopKVCacheMLX at fixed or adaptive loop depth."""
    import mlx.core as mx
    from loom.native.vresloop import VResLoopKVCacheMLX

    eos_id = int(tok.token_to_id("<eos>"))
    ids = tok.encode(prompt).ids
    if not ids:
        return "", 0.0, 0, None
    k_cache = adaptive_halt.k_max if adaptive_halt is not None else k_loops
    cache = VResLoopKVCacheMLX(n_core=len(model.core), k_loops=k_cache)
    t0 = time.perf_counter()
    logits = model(mx.array([ids], dtype=mx.int32), k_loops=k_loops, cache=cache, adaptive_halt=adaptive_halt)
    mx.eval(logits)
    loops_hist: list[float] = []
    if model.last_halt_trace is not None:
        loops_hist.append(float(model.last_halt_trace.mean_loops))
    out_ids: list[int] = []
    for _ in range(max_tokens):
        last = logits[0, -1, :].astype(mx.float32)
        if rep_penalty > 1.0 and out_ids:
            recent = mx.array(sorted(set(out_ids[-64:])), dtype=mx.int32)
            vals = last[recent]
            last = last.at[recent].add(mx.where(vals > 0.0, vals / rep_penalty - vals, vals * rep_penalty - vals))
        nxt = int(mx.argmax(last).item()) if temp <= 1e-4 else int(mx.random.categorical(last / temp).item())
        if nxt == eos_id:
            break
        out_ids.append(nxt)
        if stop_strings and len(out_ids) >= 2:
            if any(s in tok.decode(out_ids[-8:]) for s in stop_strings):
                break
        logits = model(mx.array([[nxt]], dtype=mx.int32), k_loops=k_loops, cache=cache, adaptive_halt=adaptive_halt)
        mx.eval(logits)
        if model.last_halt_trace is not None:
            loops_hist.append(float(model.last_halt_trace.mean_loops))
    dt = max(1e-6, time.perf_counter() - t0)
    text = tok.decode(out_ids)
    for s in stop_strings:
        if s in text:
            text = text.split(s, 1)[0]
    mean_k = round(sum(loops_hist) / len(loops_hist), 3) if loops_hist else None
    return text.rstrip(), len(out_ids) / dt, len(out_ids), mean_k


def _make_halt_cfg(args: argparse.Namespace) -> AdaptiveHaltConfig | None:
    if not args.adaptive_halt:
        return None
    return AdaptiveHaltConfig(
        k_min=args.k_min,
        k_max=args.k_max,
        halt_rel_tol=args.halt_tol,
        halt_mode=args.halt_mode,
        pmax_thr=args.pmax_thr,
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
            "model_id": m.get("model_id"),
            "architecture": m.get("architecture"),
            "schema_version": m.get("schema_version"),
            "cartridges": m.get("cartridges", []),
            "total_mb": total_mb,
            "n_files": len(m["files"]) - len(ignore),
            "sha256_verified": bool(args.verify),
            "metrics": m.get("metrics", {}),
        }, indent=2))
        return
    if args.verify:
        raise FileNotFoundError(f"Cannot verify native bundle {p}: missing manifest.json")
    info = resolve_native_bundle(p)
    print(json.dumps({
        "weights_path": str(info["weights_path"]),
        "is_geoq4": info["is_geoq4"],
        "tokenizer_path": str(info["tokenizer_path"]) if info["tokenizer_path"] else None,
        "cartridges": sorted(info["cartridges"].keys()),
    }, indent=2))


def _load_runtime_and_carts(args: argparse.Namespace) -> tuple[Any, Any, dict[str, Path]]:
    from tokenizers import Tokenizer
    from loom.native.vresloop import load_native_model

    model_path = _resolve_model_arg(args.model, loom_dir=args.models_dir, auto_pull=args.pull, geoq4_only=args.geoq4)
    info = resolve_native_bundle(
        model_path, tokenizer_path=args.tokenizer, cart_dir=args.cart_dir, use_geoq4=args.geoq4,
    )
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
    for nm in to_mount:
        if nm in avail:
            model.mount_cartridge(nm, avail[nm], alpha=float(args.cart_alpha))
        else:
            print(f"[warn] cartridge '{nm}' not found (available: {sorted(avail)})")
    return model, tok, avail


def _cmd_native_generate(args: argparse.Namespace) -> None:
    model, tok, _ = _load_runtime_and_carts(args)
    ah_cfg = _make_halt_cfg(args)
    chat_stops = ("\nUser:", "\nUser :") if args.chat else ()
    rep_pen = (1.12 if args.chat else 1.0) if args.rep_penalty is None else float(args.rep_penalty)
    eff_prompt = format_chat_prompt([], args.prompt) if args.chat else args.prompt
    text, tps, n, mean_k = generate_stream_native(
        model, tok, eff_prompt, k_loops=args.k, max_tokens=args.max_tokens, temp=args.temp,
        adaptive_halt=ah_cfg, stop_strings=chat_stops, rep_penalty=rep_pen,
    )
    dec = model.last_route_decision
    if args.json:
        print(json.dumps({
            "text": text, "tokens": n, "tok_s": round(tps, 1),
            "k_loops": args.k, "adaptive_mean_k": mean_k, "chat": bool(args.chat),
            "cart_alpha": float(args.cart_alpha),
            "mounted_cartridges": model.list_cartridges(),
            "routed_cartridges": list(dec.active_names) if dec is not None else None,
            "route_scores": dec.scores if dec is not None else None,
        }, indent=2))
        return
    r_info = f" | routed={list(dec.active_names)}" if dec is not None else ""
    k_info = f"adaptive({ah_cfg.halt_mode}, mean_k={mean_k})" if ah_cfg is not None else f"k={args.k} ({4 + len(model.core)*args.k}L)"
    print(f"[{k_info} | carts={model.list_cartridges()}{r_info} | {n} tok @ {tps:.1f} tok/s]\n{text}")


def _cmd_native_console(args: argparse.Namespace) -> None:
    model, tok, avail = _load_runtime_and_carts(args)
    k_cur, temp_cur, max_cur, alpha_cur = args.k, args.temp, args.max_tokens, float(args.cart_alpha)
    ah_cfg = _make_halt_cfg(args)
    chat_stops = ("\nUser:", "\nUser :") if args.chat else ()
    rep_pen = (1.12 if args.chat else 1.0) if args.rep_penalty is None else float(args.rep_penalty)
    history: list[tuple[str, str]] = []
    keep_history = False
    mode_lbl = "Chat" if args.chat else "Base"
    print(f"Loom Native {mode_lbl} Console | k={k_cur} ({4 + len(model.core)*k_cur}L) | alpha={alpha_cur:.2f} | adaptive={ah_cfg is not None} | carts: {sorted(avail)}")
    print("Commands: /k <int> | /alpha <f> [cart] | /adaptive on|off | /mount <name> | /unmount <name> | /carts | /temp <f> | /max <int> | /history | /clear | /quit")
    while True:
        try:
            line = input(f"\n[k={k_cur} carts={model.list_cartridges()}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/clear":
            history.clear()
            print("Cleared chat history.")
            continue
        if line.startswith("/history"):
            keep_history = not keep_history if line == "/history" else line.endswith("on")
            if not keep_history:
                history.clear()
            print(f"Multi-turn history: {'ON' if keep_history else 'OFF'}")
            continue
        if line.startswith("/k "):
            k_cur = max(1, min(32, int(line.split()[1])))
            print(f"Set k={k_cur} (effective depth = {4 + len(model.core)*k_cur}L)")
            continue
        if line.startswith("/adaptive "):
            on = line.split()[1].lower() in ("on", "1", "true")
            ah_cfg = AdaptiveHaltConfig(k_min=args.k_min, k_max=args.k_max, halt_rel_tol=args.halt_tol, halt_mode=args.halt_mode, pmax_thr=args.pmax_thr) if on else None
            print(f"Adaptive halting: {'ON' if ah_cfg else 'OFF'}")
            continue
        if line == "/carts":
            print(f"Mounted: {model.list_cartridges()} | Available: {sorted(avail)}")
            continue
        if line.startswith("/alpha "):
            parts = line.split()
            alpha_cur = float(parts[1])
            target_nm = parts[2] if len(parts) >= 3 else None
            model.set_cartridge_alpha(target_nm, alpha_cur)
            print(f"Set cartridge alpha={alpha_cur:.2f} ({target_nm or 'all mounted'})")
            continue
        if line.startswith("/mount "):
            nm = line.split()[1]
            if nm in avail:
                model.mount_cartridge(nm, avail[nm], alpha=alpha_cur)
                print(f"Mounted +{nm} (zero-FLOP folded, alpha={alpha_cur:.2f})")
            else:
                print(f"Unknown cartridge '{nm}'. Available: {sorted(avail)}")
            continue
        if line.startswith("/unmount "):
            print(f"Unmounted: {model.unmount_cartridge(line.split()[1])}")
            continue
        if line.startswith("/temp "):
            temp_cur = max(0.0, float(line.split()[1]))
            continue
        if line.startswith("/max "):
            max_cur = max(8, int(line.split()[1]))
            continue
        eff_prompt = format_chat_prompt(history if keep_history else [], line) if args.chat else line
        text, tps, n, mean_k = generate_stream_native(
            model, tok, eff_prompt, k_loops=k_cur, max_tokens=max_cur, temp=temp_cur,
            adaptive_halt=ah_cfg, stop_strings=chat_stops, rep_penalty=rep_pen,
        )
        if args.chat and keep_history:
            history.append((line, text))
        dec = model.last_route_decision
        r_info = f" | routed={list(dec.active_names)}" if dec is not None else ""
        k_info = f"adaptive(mean_k={mean_k})" if ah_cfg is not None else f"k={k_cur} ({4 + len(model.core)*k_cur}L)"
        print(f"{text}\n[{n} tok @ {tps:.1f} tok/s | {k_info}{r_info}]")


def _cmd_native_export_geoq4(args: argparse.Namespace) -> None:
    from loom.native.vresloop import export_geoq4, load_native_model

    model = load_native_model(args.model, precision="fp32", use_geoq4=False)
    meta = export_geoq4(model, args.out_dir, group_size=args.group_size, bits=args.bits)
    print(json.dumps(meta, indent=2))


def _add_common_native_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", type=str, default="Loom-Core-350M-v1.4", help="Model alias (default: Loom-Core-350M-v1.4; also v1.3, v1.2, 150m), bundle dir, GeoQ4 dir, or FP32 .safetensors.")
    p.add_argument("--models-dir", type=Path, default=None, help="Optional LOOM_HOME directory (default: ~/.cache/loom).")
    p.add_argument("--pull", action="store_true", help="Auto-download --model from Hugging Face Hub if not cached locally.")
    p.add_argument("--tokenizer", type=Path, default=None, help="Optional path to tokenizer.json (auto-discovered in bundle).")
    p.add_argument("--cart-dir", type=Path, default=None, help="Optional cartridge dir (auto-discovered in bundle).")
    p.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument("--geoq4", action="store_true", help="Prefer GeoQ4 weights when loading a bundle dir.")
    p.add_argument("--k", type=int, default=4, help="Core loop depth k (effective depth = 4 + core_layers*k).")
    p.add_argument("--adaptive-halt", action="store_true", help="Enable per-token dynamic looping.")
    p.add_argument("--halt-mode", choices=("self_confidence", "canonical", "hybrid"), default="self_confidence", help="Dynamic looping criterion (default: self_confidence with cached exit probe).")
    p.add_argument("--pmax-thr", type=float, default=0.45, help="Top-1 confidence threshold for self_confidence/hybrid halting.")
    p.add_argument("--k-min", type=int, default=2)
    p.add_argument("--k-max", type=int, default=8)
    p.add_argument("--halt-tol", type=float, default=0.06)
    p.add_argument("--mount", action="extend", nargs="+", default=[], help="Named cartridges to mount on startup (repeatable or space-separated).")
    p.add_argument("--pin", action="extend", nargs="+", default=[], help="Cartridges pinned always-active alongside routed domain carts.")
    p.add_argument("--mount-all", action="store_true", help="Mount all discovered cartridges in the bundle.")
    p.add_argument("--cart-alpha", type=float, default=1.0, help="Cartridge gain dial (0.0=base, 0.25-0.50=high-diversity Pareto, 1.0=full).")
    p.add_argument("--chat", action="store_true", help="Enable User/Assistant chat mode (auto-pins chat_instruct if present).")
    p.add_argument("--route-top-k", type=int, default=1, help="Max active routed cartridges per prompt.")
    p.add_argument("--surge-threshold", type=float, default=0.25, help="Weber-Fechner 3D write-energy surge threshold.")
    p.add_argument("--no-route", action="store_true", help="Disable inline cartridge routing.")
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--rep-penalty", type=float, default=None, help="Repetition penalty (default 1.12 in --chat mode, 1.0 otherwise).")
    p.add_argument("--max-tokens", type=int, default=128)


def add_native_subcommands(sub: Any) -> None:
    p_nat = sub.add_parser("native", help="Run & inspect custom looped LoomVResLoop models (Loom-Core-350M-v1.4, v1.3, v1.2, 150M-v1)")
    nsub = p_nat.add_subparsers(dest="native_cmd", required=True)

    p_gen = nsub.add_parser("generate", help="One-shot pure-MLX generation with live k / adaptive-halt / cartridges")
    _add_common_native_args(p_gen)
    p_gen.add_argument("--prompt", type=str, required=True)
    p_gen.add_argument("--json", action="store_true", help="Print machine-readable JSON output for agents/scripts.")
    p_gen.set_defaults(func=_cmd_native_generate)

    p_con = nsub.add_parser("console", help="Interactive pure-MLX console with /k, /alpha, /adaptive, /mount, --chat")
    _add_common_native_args(p_con)
    p_con.set_defaults(func=_cmd_native_console)

    p_ins = nsub.add_parser("inspect", help="Inspect and SHA-256 verify a Loom native release bundle")
    p_ins.add_argument("path", nargs="?", default="Loom-Core-350M-v1.4", help="Model alias (default: Loom-Core-350M-v1.4) or bundle path.")
    p_ins.add_argument("--models-dir", type=Path, default=None)
    p_ins.add_argument("--pull", action="store_true")
    p_ins.add_argument("--verify", action="store_true")
    p_ins.set_defaults(func=_cmd_native_inspect)

    p_q4 = nsub.add_parser("export-geoq4", help="Export FP32 LoomVResLoop checkpoint to GeoQ4")
    p_q4.add_argument("--model", type=Path, required=True)
    p_q4.add_argument("--out-dir", type=Path, required=True)
    p_q4.add_argument("--bits", type=int, default=4)
    p_q4.add_argument("--group-size", type=int, default=64)
    p_q4.set_defaults(func=_cmd_native_export_geoq4)
