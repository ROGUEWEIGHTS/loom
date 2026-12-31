# Depends on: __future__, argparse, json, pathlib, sys, time, typing, loom.native.{adaptive_halt,bundle,commands,packs,sensory,silicon_runtime,stream}.
# Provides: Unified ergonomic CLI for custom looped `LoomVResLoop` v1.1–v1.6 models (`loom native chat`, `console`, `generate`, `serve`, `shrinkwrap`, `pack-atlas`, `compile`, `inspect`, `export-geoq4`) with real-time streaming, Silicon Co-Processors, Memory B fact banks, SQLite/Sandbox reflexes, `/compare`, and `<eos>` dial.
"""CLI (`loom native chat|console|generate|serve|shrinkwrap|pack-atlas|compile|inspect|export-geoq4`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from loom.native.adaptive_halt import AdaptiveHaltConfig
from loom.native.bundle import default_native_model_dir, pull_native_model, resolve_native_bundle
from loom.native.catalog_cli import handle_registry_slash_command
from loom.native.commands import cmd_native_inspect, register_native_extra_commands
from loom.native.packs import handle_pack_slash_command, plan_initial_loadout, resolve_cartridge_alias
from loom.native.registry_schema import resolve_core_abi
from loom.native.registry_store import infer_core_abi_for_model, load_pack_fact_banks, merge_bundle_and_registry_assets
from loom.native.sensory import load_eos_dial
from loom.native.silicon_runtime import SiliconCoprocessorDeck, handle_silicon_slash_command, load_silicon_cones, mount_bundle_cartridge
from loom.native.stream import StreamResult, stream_generate_native


def format_chat_prompt(history: list[tuple[str, str]], user_msg: str, max_turns: int = 8) -> str:
    """Format User/Assistant conversation for the zero-FLOP chat_instruct / chat_v4+ cartridge."""
    parts = [f"User: {u}\nAssistant: {a}" for u, a in history[-max_turns:]]
    parts.append(f"User: {user_msg.strip()}\nAssistant:")
    return "\n".join(parts) + " "


def _resolve_model_arg(model_arg: str | Path, *, loom_dir: Path | None = None, auto_pull: bool = False, geoq4_only: bool = False) -> Path:
    p = Path(str(model_arg)).expanduser()
    if p.exists(): return p
    cached = default_native_model_dir(str(model_arg), loom_dir=loom_dir)
    if cached.is_dir(): return cached
    if auto_pull:
        print(f"Downloading {model_arg} from Hugging Face Hub...", file=sys.stderr, flush=True)
        return pull_native_model(str(model_arg), loom_dir=loom_dir, geoq4_only=geoq4_only, verify_sha=True)
    raise FileNotFoundError(f"Native model {str(model_arg)!r} not found at {p} or {cached}.\nRun with --pull or: loom pull --model {model_arg}")


def generate_stream_native(
    model: Any, tok: Any, prompt: str, *, k_loops: int = 4, max_tokens: int = 128, temp: float = 0.0,
    adaptive_halt: AdaptiveHaltConfig | None = None, stop_strings: tuple[str, ...] = (), rep_penalty: float = 1.0,
) -> tuple[str, float, int, float | None]:
    """Backward-compatible wrapper returning `(text, tok_s, n_tokens, mean_k)`."""
    final: StreamResult | None = None
    for _, res in stream_generate_native(
        model, tok, prompt, k_loops=k_loops, max_tokens=max_tokens, temp=temp,
        adaptive_halt=adaptive_halt, stop_strings=stop_strings, rep_penalty=rep_penalty,
    ):
        if res is not None: final = res
    assert final is not None
    return final.text, final.tok_s, final.tokens, final.mean_k


def _cmd_native_inspect(args: argparse.Namespace) -> None: cmd_native_inspect(args, _resolve_model_arg)


def _make_halt_cfg(args: argparse.Namespace) -> AdaptiveHaltConfig | None:
    if not getattr(args, "adaptive_halt", False): return None
    return AdaptiveHaltConfig(k_min=args.k_min, k_max=args.k_max, halt_rel_tol=args.halt_tol, halt_mode=args.halt_mode, pmax_thr=args.pmax_thr)


def _load_runtime_and_carts(args: argparse.Namespace) -> tuple[Any, Any, dict[str, Path]]:
    from tokenizers import Tokenizer
    from loom.native.vresloop import load_native_model

    if getattr(args, "facts", None) and (getattr(args, "fact", ()) or getattr(args, "facts_cache", None)):
        raise ValueError("Cannot combine binary --facts with text --fact or --facts-cache; choose one Memory B source.")
    if getattr(args, "db", None) and (getattr(args, "code_fn", None) or getattr(args, "code_test", ())):
        raise ValueError("Cannot combine --db (SQLite mode) with --code-fn/--code-test (Python sandbox mode).")
    if bool(getattr(args, "code_fn", None)) != bool(getattr(args, "code_test", ())):
        raise ValueError("Python sandbox reflex requires both --code-fn and at least one --code-test assertion.")

    t0 = time.perf_counter()
    model_path = _resolve_model_arg(args.model, loom_dir=args.models_dir, auto_pull=args.pull, geoq4_only=args.geoq4)
    info = resolve_native_bundle(
        model_path, tokenizer_path=args.tokenizer, cart_dir=args.cart_dir,
        cone_dir=getattr(args, "cones_dir", None), use_geoq4=args.geoq4,
    )
    if info["tokenizer_path"] is None:
        raise FileNotFoundError("Could not find tokenizer.json; pass --tokenizer <path>.")
    explicit_rc = bool(getattr(args, "router_cache", None))
    rc_path: Path | None = Path(args.router_cache).expanduser() if explicit_rc else info.get("router_cache")
    if not explicit_rc and info.get("router_cache_ambiguous"):
        raise ValueError(f"Multiple router_cache*.npz files found in {info['cart_dir']}; pass --router-cache explicitly.")
    tok = Tokenizer.from_file(str(info["tokenizer_path"]))
    model = load_native_model(model_path, precision=args.precision, use_geoq4=args.geoq4)
    model._bundle_router_cache_spec = (rc_path, explicit_rc)
    core_abi = infer_core_abi_for_model(args.model, model_path)
    merged = merge_bundle_and_registry_assets(info, core_abi=core_abi, loom_dir=args.models_dir)
    avail: dict[str, Path] = merged["cartridges"]
    manifest_packs = merged["packs"] or info.get("manifest_packs")
    model._bundle_avail, model._bundle_packs, model._core_abi = avail, manifest_packs, core_abi
    to_mount, pinned, active_pack = plan_initial_loadout(
        avail, pack=getattr(args, "pack", None), bare=bool(getattr(args, "bare", False)),
        mount_all=bool(args.mount_all), explicit_mounts=args.mount, explicit_pins=args.pin,
        chat_mode=bool(args.chat), default_full=bool(getattr(args, "_default_full", False)),
        has_db=bool(getattr(args, "db", None)), manifest_packs=manifest_packs,
    )
    if not args.no_route:
        model.enable_cartridge_router(
            tok, max_active=args.route_top_k, surge_threshold=args.surge_threshold, pinned=tuple(pinned),
        )
    for spec in to_mount:
        res_nm = resolve_cartridge_alias(spec, avail)
        fp = avail.get(res_nm) if res_nm is not None else (Path(spec).expanduser() if Path(spec).expanduser().is_file() else None)
        if fp is None:
            print(f"[warn] cartridge '{spec}' not found (available: {sorted(avail)})", file=sys.stderr)
            continue
        nm = res_nm if res_nm is not None else fp.stem.removeprefix("cart_").removesuffix("_folded")
        mount_bundle_cartridge(model, nm, fp, alpha=float(args.cart_alpha), router_cache=rc_path, explicit_router_cache=explicit_rc)
    d_m = getattr(getattr(model, "cfg", None), "d_model", None)
    cones = {} if getattr(args, "no_coprocs", False) else load_silicon_cones(merged["cones"], expected_d_model=d_m)
    deck = SiliconCoprocessorDeck(cones, tok=tok, enabled=(not getattr(args, "no_coprocs", False)))
    if getattr(args, "facts", None):
        model.mount_fact_bank(Path(args.facts).expanduser())
    if getattr(args, "facts_cache", None):
        deck.load_fact_cache(model, tok, Path(args.facts_cache).expanduser())
    elif active_pack and isinstance(manifest_packs, dict):
        load_pack_fact_banks(deck, model, tok, manifest_packs.get(active_pack), merged["facts"])
    for f_txt in getattr(args, "fact", ()):
        deck.update_memory_b(model, tok, f_txt)
    if getattr(args, "db", None):
        deck.attach_db(args.db)
    model._silicon_deck = deck
    if getattr(args, "eos_dial", None):
        vec, eos_id, def_a = load_eos_dial(Path(args.eos_dial).expanduser())
        model.set_eos_dial(vec, eos_id, alpha=(def_a if args.eos_alpha is None else float(args.eos_alpha)))
    if getattr(args, "pass_mask", None):
        model.set_cartridge_pass_mask(args.pass_mask)
    if not getattr(args, "json", False):
        dt_ms = (time.perf_counter() - t0) * 1000.0
        pk_s = f" | pack={active_pack}" if active_pack else ""
        cp_s = f" | cones={deck.active_cone_names()}" if deck.cones else ""
        mb_s = f" | memB={len(deck.facts)}" if deck.facts else ""
        print(f"Ready in {dt_ms:.0f} ms{pk_s} | carts={model.list_cartridges()}{cp_s}{mb_s} | donor_ram=0 B", file=sys.stderr, flush=True)
    return model, tok, avail


def _fmt_meta_line(model: Any, res: StreamResult, k_cur: int, ah_cfg: AdaptiveHaltConfig | None) -> str:
    k_info = f"adaptive({ah_cfg.halt_mode}, mean_k={res.mean_k})" if ah_cfg is not None else f"k={k_cur} ({4 + len(model.core) * k_cur}L)"
    r_info = f" | routed={list(res.routed_names)}" if res.routed_names is not None else ""
    cp_info = f" | coproc={list(res.coproc_events)}" if res.coproc_events else ""
    return f"  [{k_info}{r_info}{cp_info} | {res.tokens} tok @ {res.tok_s:.1f} tok/s | TTFT {res.ttft_ms:.0f}ms | 0 B donor RAM]"


def _stream_to_stdout(
    model: Any, tok: Any, prompt: str, *, k_loops: int, max_tokens: int, temp: float,
    adaptive_halt: AdaptiveHaltConfig | None, stop_strings: tuple[str, ...], rep_penalty: float,
    coprocessors: Any | None = None, user_query: str | None = None,
) -> StreamResult:
    final: StreamResult | None = None
    for delta, res in stream_generate_native(
        model, tok, prompt, k_loops=k_loops, max_tokens=max_tokens, temp=temp,
        adaptive_halt=adaptive_halt, stop_strings=stop_strings, rep_penalty=rep_penalty,
        coprocessors=coprocessors, user_query=user_query,
    ):
        if delta: sys.stdout.write(delta); sys.stdout.flush()
        if res is not None: final = res
    sys.stdout.write("\n"); sys.stdout.flush()
    assert final is not None
    return final


def _cmd_native_generate(args: argparse.Namespace) -> None:
    model, tok, _ = _load_runtime_and_carts(args)
    deck: SiliconCoprocessorDeck | None = getattr(model, "_silicon_deck", None)
    try:
        if deck is not None and deck.db_conn is not None:
            out = deck.ask_db(model, tok, args.prompt, k_loops=args.k, max_tokens=min(args.max_tokens, 96), sql_cart=getattr(args, "sql_cart", None))
            cart_lbl = out["sql_cart"] or (",".join(model.list_cartridges()) or "base")
            print(json.dumps(out, indent=2) if args.json else f"SQL: {out['sql']}\n{out['answer']}\n  [sqlite-analyst: {out['repaired_by']} | cart={cart_lbl} | {out['elapsed_ms']}ms]")
            return
        if deck is not None and getattr(args, "code_fn", None) and getattr(args, "code_test", None):
            out = deck.ask_code_reflex(model, tok, args.prompt, args.code_fn, list(args.code_test), chat_fmt=(format_chat_prompt if args.chat else None))
            print(json.dumps(out, indent=2) if args.json else f"{out['code']}\n  [sandbox-reflex: {'PASS @ ' + str(out['stage']) if out['passed'] else 'FAIL (' + str(out['error_type']) + ')'} | attempts={out['attempts']} | {out['elapsed_s']}s]")
            return
        ah_cfg = _make_halt_cfg(args)
        chat_stops = ("\nUser:", "\nUser :") if args.chat else ()
        rep_pen = (1.12 if args.chat else 1.0) if args.rep_penalty is None else float(args.rep_penalty)
        eff_prompt = format_chat_prompt([], args.prompt) if args.chat else args.prompt
        uq = args.prompt if args.chat else None
        if args.json:
            res: StreamResult | None = None
            for _, r in stream_generate_native(
                model, tok, eff_prompt, k_loops=args.k, max_tokens=args.max_tokens, temp=args.temp,
                adaptive_halt=ah_cfg, stop_strings=chat_stops, rep_penalty=rep_pen, coprocessors=deck, user_query=uq,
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
                "route_scores": dec.scores if dec is not None else None,
                "coproc_events": list(res.coproc_events), "donor_ram_bytes": 0,
            }, indent=2))
            return
        res = _stream_to_stdout(
            model, tok, eff_prompt, k_loops=args.k, max_tokens=args.max_tokens, temp=args.temp,
            adaptive_halt=ah_cfg, stop_strings=chat_stops, rep_penalty=rep_pen, coprocessors=deck, user_query=uq,
        )
        print(_fmt_meta_line(model, res, args.k, ah_cfg))
    finally:
        if deck is not None:
            deck.close()


def _cmd_native_console(args: argparse.Namespace) -> None:
    model, tok, avail = _load_runtime_and_carts(args)
    deck: SiliconCoprocessorDeck = getattr(model, "_silicon_deck", None) or SiliconCoprocessorDeck()
    rc_path, explicit_rc = getattr(model, "_bundle_router_cache_spec", (None, False))
    k_cur, temp_cur, max_cur, alpha_cur = args.k, args.temp, args.max_tokens, float(args.cart_alpha)
    ah_cfg = _make_halt_cfg(args)
    chat_stops = ("\nUser:", "\nUser :") if args.chat else ()
    rep_pen = (1.12 if args.chat else 1.0) if args.rep_penalty is None else float(args.rep_penalty)
    history: list[tuple[str, str]] = []
    keep_history = bool(args.chat)
    mode_lbl = "Chat" if args.chat else "Base"
    print(f"Loom Native {mode_lbl} | k={k_cur} ({4 + len(model.core) * k_cur}L) | alpha={alpha_cur:.2f} | carts={model.list_cartridges()} | cones={deck.active_cone_names()}")
    print("Type /help for slash commands (/pack, /packs, /mount, /k, /coprocs, /fact, /db, /exec, /compare, /quit).")
    m_packs = getattr(model, "_bundle_packs", None)
    mount_one = lambda nm, fp: mount_bundle_cartridge(model, nm, fp, alpha=alpha_cur, router_cache=rc_path, explicit_router_cache=explicit_rc)
    try:
      while True:
        try:
            line = input(f"\n[k={k_cur}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line: continue
        if line in ("/quit", "/exit"): break
        if line == "/help":
            print("/pack <name> | /packs | /mount <name|all|path> | /unmount <name|all> | /pull <id|pack:name> | /catalog [q] | /compat | /lineage <id> | /carts | /k <1..32> | /adaptive on|off | /alpha <f> [cart] | /mask <1111|off> | /coprocs | /fact <text> | /db <sqlite|off> | /exec [py] | /compare <prompt> | /status | /clear | /quit")
            continue
        if handle_pack_slash_command(line, model, avail, mount_one, manifest_packs=m_packs): continue
        if handle_registry_slash_command(line, model, avail, mount_one, core_abi=getattr(model, "_core_abi", resolve_core_abi(str(args.model))), loom_dir=args.models_dir): continue
        if handle_silicon_slash_command(line, model, tok, deck, history): continue
        if line == "/clear":
            history.clear(); deck.last_assistant_text = ""; print("Cleared chat history."); continue
        if line == "/status":
            fb_n = 0 if getattr(model, "_fact_bank", None) is None else int(model._fact_bank.keys.shape[-2])
            print(f"k={k_cur} | adaptive={ah_cfg is not None} | alpha={alpha_cur:.2f} | mask={model._cart_pass_mask} | carts={model.list_cartridges()} | cones={deck.active_cone_names()} | facts={fb_n} | db={deck.db_path or 'none'} | history={len(history)}t")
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
            try:
                n_f = model.mount_fact_bank(None if arg in ("off", "none") else Path(arg).expanduser())
                deck.fact_cache.clear()
                print(f"Mounted Memory B fact bank: {n_f} facts")
            except (OSError, ValueError) as exc:
                print(f"[error] {exc}")
            continue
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
                deck.last_assistant_text = r1.text
            else:
                deck.last_assistant_text = r0.text
            continue

        if deck.db_conn is not None:
            try:
                out = deck.ask_db(model, tok, line, k_loops=k_cur, max_tokens=min(max_cur, 96), sql_cart=getattr(args, "sql_cart", None))
                cart_lbl = out["sql_cart"] or (",".join(model.list_cartridges()) or "base")
                print(f"  SQL: {out['sql']}\n{out['answer']}\n  [sqlite-analyst: {out['repaired_by']} | cart={cart_lbl} | {out['elapsed_ms']}ms]")
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"[error] {exc}")
            continue
        eff_prompt = format_chat_prompt(history if keep_history else [], line) if args.chat else line
        res = _stream_to_stdout(
            model, tok, eff_prompt, k_loops=k_cur, max_tokens=max_cur, temp=temp_cur,
            adaptive_halt=ah_cfg, stop_strings=chat_stops, rep_penalty=rep_pen,
            coprocessors=deck, user_query=(line if args.chat else None),
        )
        print(_fmt_meta_line(model, res, k_cur, ah_cfg))
        deck.last_assistant_text = res.text
        if args.chat and keep_history:
            history.append((line, res.text))
    finally:
        deck.close()


def _add_common_native_args(p: argparse.ArgumentParser, *, chat_defaults: bool = False) -> None:
    p.add_argument("--model", type=str, default="Loom-Core-350M-v1.5", help="Model alias (v1.6, v1.5, v1.4, v1.3, v1.2, 150m), bundle dir, or .safetensors.")
    p.add_argument("--models-dir", type=Path, default=None, help="Optional LOOM_HOME directory (default: ~/.cache/loom).")
    p.add_argument("--pull", action="store_true", default=chat_defaults, help="Auto-download --model from Hugging Face Hub if missing.")
    p.add_argument("--tokenizer", type=Path, default=None, help="Optional path to tokenizer.json.")
    p.add_argument("--cart-dir", type=Path, default=None, help="Optional cartridge dir.")
    p.add_argument("--router-cache", type=Path, default=None, help="Optional explicit router_cache*.npz for cached Atlas16 routing.")
    p.add_argument("--cones-dir", type=Path, default=None, help="Optional Silicon Co-Processor cones dir.")
    p.add_argument("--no-coprocs", action="store_true", help="Disable auto-loaded Silicon Co-Processor cones.")
    p.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    p.add_argument("--geoq4", action="store_true", default=chat_defaults, help="Use compact GeoQ4 weights (default on `loom native chat`).")
    p.add_argument("--k", type=int, default=4, help="Core loop depth k.")
    p.add_argument("--adaptive-halt", action="store_true", help="Enable per-token dynamic looping.")
    p.add_argument("--halt-mode", choices=("self_confidence", "canonical", "hybrid"), default="self_confidence")
    p.add_argument("--pmax-thr", type=float, default=0.45)
    p.add_argument("--k-min", type=int, default=2); p.add_argument("--k-max", type=int, default=8); p.add_argument("--halt-tol", type=float, default=0.06)
    p.add_argument("--pack", type=str, default=None, help="Named cartridge pack (full, dev, stem, sql, chat, bare). Default on chat/serve: full.")
    p.add_argument("--bare", action="store_true", help="Start bare Core OS with 0 cartridges (alias for --pack bare).")
    p.add_argument("--mount", action="extend", nargs="+", default=[], help="Cartridge names, short aliases (sql, rust, bash, math, science, myth, chat), or paths.")
    p.add_argument("--pin", action="extend", nargs="+", default=[], help="Cartridges pinned always-active alongside routed skills.")
    p.add_argument("--mount-all", action="store_true", help="Mount all latest-version bundle cartridges (deduplicated by family).")
    p.set_defaults(_default_full=chat_defaults)
    p.add_argument("--cart-alpha", type=float, default=1.0, help="Cartridge gain dial (0.0=base, 0.25-0.50=diversity Pareto, 1.0=full).")
    p.add_argument("--pass-mask", type=str, default=None, help="Pass-selective cartridge write mask (e.g. '0011', '0111', or '0.5,0.5,0.5,0.5').")
    p.add_argument("--facts", type=Path, default=None, help="Optional v1.5 Memory B fact bank `.safetensors`.")
    p.add_argument("--fact", action="append", default=[], help="Hot-mount one or more <=32-token text facts into v1.5 Memory B (0 SGD).")
    p.add_argument("--facts-cache", type=Path, default=None, help="Optional Oracle Fact Cache `.jsonl` to load into Memory B.")
    p.add_argument("--db", type=str, default=None, help="Attach a read-only SQLite DB for live Organ 3+4 SQL analysis.")
    p.add_argument("--sql-cart", type=str, default=None, help="Explicit mounted SQL cartridge name for --db.")
    p.add_argument("--eos-dial", type=Path, default=None, help="Optional 1-row directional `<eos>` verbosity dial `.safetensors`.")
    p.add_argument("--eos-alpha", type=float, default=None, help="Override `<eos>` dial alpha (e.g. 1.5 concise, -1.0 expansive).")
    p.add_argument("--chat", action="store_true", default=chat_defaults, help="User/Assistant chat mode (default on `loom native chat`).")
    p.add_argument("--route-top-k", type=int, default=1); p.add_argument("--surge-threshold", type=float, default=0.25)
    p.add_argument("--no-route", action="store_true"); p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--rep-penalty", type=float, default=None); p.add_argument("--max-tokens", type=int, default=160)


def add_native_subcommands(sub: Any) -> None:
    p_nat = sub.add_parser("native", help="Run, shrinkwrap, compile & serve custom looped Loom-Core models (v1.1–v1.6)")
    nsub = p_nat.add_subparsers(dest="native_cmd", required=True)

    p_chat = nsub.add_parser("chat", help="Zero-friction streaming chat (auto GeoQ4, --pull, /compare, /k, /mount)")
    _add_common_native_args(p_chat, chat_defaults=True)
    p_chat.set_defaults(func=_cmd_native_console)

    p_gen = nsub.add_parser("generate", help="One-shot streaming generation (or --json for agents)")
    _add_common_native_args(p_gen)
    p_gen.add_argument("--prompt", type=str, required=True)
    p_gen.add_argument("--code-fn", type=str, default=None, help="Function name for Organ 4 Python sandbox reflex.")
    p_gen.add_argument("--code-test", action="append", default=[], help="Assert line(s) for --code-fn sandbox reflex.")
    p_gen.add_argument("--json", action="store_true")
    p_gen.set_defaults(func=_cmd_native_generate)

    p_con = nsub.add_parser("console", help="Interactive console (base mode by default; pass --chat for chat)")
    _add_common_native_args(p_con)
    p_con.set_defaults(func=_cmd_native_console)

    register_native_extra_commands(nsub, _add_common_native_args, _load_runtime_and_carts, _resolve_model_arg)
