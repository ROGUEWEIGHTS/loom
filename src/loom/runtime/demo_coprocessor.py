# Depends on: __future__, argparse, pathlib, sys, time, typing, loom.runtime.{catalog,demo_scenarios,demo_ui} (lazy loom.runtime.demo_backends).
# Provides: Human-paced `run_coprocessor_demo` orchestrator and `add_demo_subcommands` CLI wiring (`loom demo coprocessor --preset tiny|35b|headline|397b`) with `--cinema`, `--step`, `--fast`, and `--mock` modes.
"""Human-speed interactive & cinema orchestrator for `loom demo coprocessor`."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Sequence

from loom.runtime.catalog import HOST_SPECS
from loom.runtime.demo_scenarios import (
    DemoAct,
    DemoPreset,
    FINNISH_FALLBACK_ACT,
    check_expected,
    get_demo_preset,
)
from loom.runtime.demo_ui import (
    HudState,
    ScreenSession,
    StagePanel,
    TokenTrace,
    make_demo_theme,
    render_frame,
    render_receipt,
    terminal_width,
)


def _wait_step(prompt_msg: str, *, step_mode: bool, pause_s: float) -> bool:
    """Pause cleanly between beats; returns False if the user pressed Q/Ctrl-C to exit."""
    if step_mode and sys.stdin.isatty():
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            ch = sys.stdin.read(1)
            return ch not in ("q", "Q", "\x03")
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    if pause_s > 0.0:
        time.sleep(pause_s)
    return True


def _pick_first(candidates: Sequence[str], available: set[str]) -> str | None:
    for c in candidates:
        if c in available:
            return c
    return None


def _resolve_acts(preset: DemoPreset, available: set[str]) -> list[DemoAct]:
    out: list[DemoAct] = []
    for act in preset.acts:
        if act.id == "spec_welsh" and "welsh_vocab" not in available and "finnish_vocab" in available:
            out.append(FINNISH_FALLBACK_ACT)
        else:
            out.append(act)
    return out


def _build_engine(preset: DemoPreset, args: argparse.Namespace) -> Any:
    from loom.runtime.demo_backends import MockCoprocDemoEngine, Qwen4CoprocDemoEngine

    if args.mock:
        return MockCoprocDemoEngine(preset)
    if preset.arch == "qwen35":
        from loom.runtime.demo_backend_397b import Qwen35CoprocDemoEngine

        return Qwen35CoprocDemoEngine(
            models_dir=args.models_dir, core_dir=args.core, base_glue=args.base_glue,
            carts_dir=args.carts_dir, host_key=args.host or preset.default_host,
            host_path=args.host_path, bf16_host=args.bf16_host,
        )
    return Qwen4CoprocDemoEngine(
        models_dir=args.models_dir, core_dir=args.core, key_dir=args.key,
        base_glue=args.base_glue, carts_dir=args.carts_dir,
        host_key=args.host or preset.default_host, bf16_host=args.bf16_host,
        verify_sha=args.verify_sha,
    )


def run_coprocessor_demo(
    preset_name: str,
    *,
    engine: Any | None = None,
    args: argparse.Namespace | None = None,
    width: int | None = None,
    no_color: bool = False,
    use_alt_screen: bool = True,
    step_mode: bool = False,
    fast: bool = False,
    token_delay_s: float = 0.032,
    beat_pause_s: float = 1.6,
) -> list[dict[str, Any]]:
    """Run the full multi-act Co-Processor showcase and return structured receipt rows."""
    preset = get_demo_preset(preset_name)
    th = make_demo_theme(no_color=no_color)
    w = width or terminal_width(106)
    tok_delay = 0.0 if fast else float(token_delay_s)
    beat_s = 0.0 if fast else float(beat_pause_s)
    hint = "Press [Space/Enter] next · [Q] quit" if step_mode else "github.com/rogueweights/loom"

    if engine is None:
        assert args is not None
        if not args.mock:
            print(th.cyan(f"▸ Booting {preset.title} (loading intact host + LoomCore OS)..."), flush=True)
        engine = _build_engine(preset, args)

    acts = _resolve_acts(preset, set(engine.available_domains))
    act_names = tuple(a.short_name for a in acts)
    act_gb, pk_gb = engine.ram_gb()
    hud = HudState(
        preset_title=preset.title,
        host_label=engine.host_label,
        core_label=engine.core_label,
        donor_ratio_label=preset.donor_ratio_label,
        active_gb=act_gb,
        peak_gb=pk_gb,
        total_ram_gb=engine.total_ram_gb,
        total_experts=preset.total_experts,
        glue_label=preset.glue_label,
        glue_mounted=True,
        simulated=bool(getattr(engine, "simulated", False)),
    )

    receipt: list[dict[str, Any]] = []
    speeds: list[float] = []
    last_mounted_domain: str | None = None

    with ScreenSession(enabled=True, use_alt_screen=use_alt_screen) as screen:
        for idx, act in enumerate(acts, start=1):
            panel = StagePanel(
                act_index=idx, total_acts=len(acts), act_names=act_names,
                beat_headline=act.headline, beat_subline=act.subline,
                prompt_text=act.prompt, expected_hint=act.expected_label,
                footer_hint=hint,
            )

            # 1. Stream Unplugged Host Alone
            hud.mode_badge, hud.mode_tone = "HOST ALONE", "dim"
            hud.sha_status = "STANDBY"
            panel.left_verdict = "RUNNING"
            screen.draw(render_frame(hud, panel, th, width=w))

            h_stats: dict[str, Any] = {}
            for tr in engine.stream_host(act, stats_out=h_stats):
                panel.left_tokens.append(tr)
                hud.active_gb, hud.peak_gb = engine.ram_gb()
                hud.tok_s = float(h_stats.get("decode_tok_s", 0.0))
                hud.ttft_ms = float(h_stats.get("ttft_ms", 0.0))
                if hud.tok_s > 0:
                    hud.tok_s_history.append(hud.tok_s)
                screen.draw(render_frame(hud, panel, th, width=w))
                if tok_delay > 0:
                    time.sleep(tok_delay)
            h_text = str(h_stats.get("text", "")).strip()
            h_ok = check_expected(h_text, act.expected_patterns)
            panel.left_ok = h_ok
            panel.left_verdict = "PASS" if h_ok else "MISS"
            panel.left_footer = f"Expected: {act.expected_label}"
            screen.draw(render_frame(hud, panel, th, width=w))
            if beat_s > 0 and not step_mode:
                time.sleep(beat_s * 0.55)

            # 2. Optional Skeptic Disjoint Control Check (for specialist acts)
            ctrl_ok: bool | None = None
            if act.mode == "specialist":
                ctrl_dom = _pick_first(act.ctrl_candidates, set(engine.available_domains))
                if ctrl_dom:
                    hud.mode_badge, hud.mode_tone = "DISJOINT CTRL", "coral"
                    hud.active_cart_label, hud.active_cart_tone = f"! {ctrl_dom}", "coral"
                    panel.ctrl_line = f"mounting wrong cart ({ctrl_dom})..."
                    screen.draw(render_frame(hud, panel, th, width=w))
                    m_ctrl = engine.mount_domain(ctrl_dom, is_ctrl=True)
                    hud.active_experts = int(m_ctrl.get("union_k", 0))
                    hud.mount_ms = float(m_ctrl.get("mount_ms", 0.0))
                    hud.active_gb, hud.peak_gb = engine.ram_gb()
                    c_stats: dict[str, Any] = {}
                    for _ in engine.stream_coproc(act, is_ctrl=True, stats_out=c_stats):
                        pass
                    c_text = str(c_stats.get("text", "")).strip()
                    ctrl_ok = check_expected(c_text, act.expected_patterns)
                    panel.ctrl_ok = ctrl_ok
                    panel.ctrl_line = f"({ctrl_dom}) -> {c_text[:34]}"
                    screen.draw(render_frame(hud, panel, th, width=w))
                    if beat_s > 0 and not step_mode:
                        time.sleep(beat_s * 0.65)

            # 3. Matched Cartridge Co-Processor (or IQ baseline/retention)
            if act.mode == "iq_baseline":
                panel.right_title = "2. CO-PROCESSOR STATUS"
                panel.right_tokens = [TokenTrace(f"Host IQ verified ({h_text}). Next: snap in LoomCore + cartridges.")]
                panel.right_verdict, panel.right_ok = "READY", True
                l_text, l_ok, peak_kl = h_text, h_ok, 0.0
                screen.draw(render_frame(hud, panel, th, width=w))
            else:
                if act.mode == "specialist":
                    spec_dom = _pick_first(act.domain_candidates, set(engine.available_domains))
                    if spec_dom is None:
                        panel.right_verdict, panel.right_ok = "MISSING", False
                        panel.right_tokens = [TokenTrace(f"Missing cartridge {act.domain_candidates}. Pass --carts-dir or run `loom pull`.")]
                        l_text, l_ok, peak_kl = "(missing)", False, 0.0
                        screen.draw(render_frame(hud, panel, th, width=w))
                    else:
                        hud.mode_badge, hud.mode_tone = "HOT-SWAPPING", "gold"
                        hud.active_cart_label, hud.active_cart_tone = f"▸ {spec_dom}", "gold"
                        panel.right_title = f"2. + LOOMCORE ({spec_dom})"
                        panel.right_verdict = "MOUNTING"
                        screen.draw(render_frame(hud, panel, th, width=w))
                        m_info = engine.mount_domain(spec_dom, is_ctrl=False)
                        last_mounted_domain = spec_dom
                        hud.active_experts = int(m_info.get("union_k", 0))
                        hud.mount_ms = float(m_info.get("mount_ms", 0.0))
                        hud.active_gb, hud.peak_gb = engine.ram_gb()
                        hud.mode_badge, hud.mode_tone = "CO-PROC LIVE", "mint"
                        hud.active_cart_label, hud.active_cart_tone = f"● {spec_dom}", "mint"
                        panel.right_verdict = "STREAMING"
                        screen.draw(render_frame(hud, panel, th, width=w))
                        l_text, l_ok, peak_kl = _run_coproc_stream(engine, act, hud, panel, screen, th, w, tok_delay, speeds)
                else:
                    # iq_retention: keep specialist mounted and prove 0 regressions!
                    hud.mode_badge, hud.mode_tone = "IQ GUARD", "cyan"
                    panel.right_title = f"2. + STILL MOUNTED ({last_mounted_domain or 'cart'})"
                    panel.right_verdict = "VERIFYING"
                    screen.draw(render_frame(hud, panel, th, width=w))
                    l_text, l_ok, peak_kl = _run_coproc_stream(engine, act, hud, panel, screen, th, w, tok_delay, speeds)

            receipt.append({
                "id": act.id, "label": act.short_name,
                "host_text": h_text, "host_ok": h_ok,
                "ctrl_ok": ctrl_ok,
                "loom_text": l_text, "loom_ok": l_ok,
                "peak_kl": round(peak_kl, 2),
                "active_gb": hud.active_gb, "peak_gb": hud.peak_gb,
                "tok_s": hud.tok_s,
            })
            if not _wait_step(hint, step_mode=step_mode, pause_s=beat_s):
                break

        avg_spd = round(sum(speeds) / len(speeds), 1) if speeds else hud.tok_s
        card = render_receipt(
            preset_title=preset.title, host_label=hud.host_label, core_label=hud.core_label,
            donor_ratio_label=preset.donor_ratio_label, rows=receipt,
            peak_gb=hud.peak_gb, total_ram_gb=hud.total_ram_gb, avg_tok_s=avg_spd,
            simulated=hud.simulated, th=th, width=w,
        )
        screen.draw(card)
        if step_mode:
            _wait_step("Press any key to finish", step_mode=True, pause_s=0.0)
        elif beat_s > 0:
            time.sleep(beat_s * 1.4)

    # Always print the final receipt card cleanly to normal scrollback after exiting alt-screen
    if use_alt_screen and sys.stdout.isatty():
        print("\n" + card + "\n", flush=True)
    return receipt


def _run_coproc_stream(
    engine: Any, act: DemoAct, hud: HudState, panel: StagePanel,
    screen: ScreenSession, th: Any, width: int, tok_delay: float, speeds: list[float],
) -> tuple[str, bool, float]:
    l_stats: dict[str, Any] = {}
    peak_kl = 0.0
    for tr in engine.stream_coproc(act, is_ctrl=False, stats_out=l_stats):
        panel.right_tokens.append(tr)
        peak_kl = max(peak_kl, tr.kl_surge)
        hud.active_gb, hud.peak_gb = engine.ram_gb()
        hud.tok_s = float(l_stats.get("decode_tok_s", 0.0))
        hud.ttft_ms = float(l_stats.get("ttft_ms", 0.0))
        hud.sha_status = "PASS" if tr.sha_action != "page_in_or_fallback" else "GUARD"
        if hud.tok_s > 0:
            hud.tok_s_history.append(hud.tok_s)
        screen.draw(render_frame(hud, panel, th, width=width))
        if tok_delay > 0:
            time.sleep(tok_delay)
    l_text = str(l_stats.get("text", "")).strip()
    l_ok = check_expected(l_text, act.expected_patterns)
    if hud.tok_s > 0:
        speeds.append(hud.tok_s)
    panel.right_ok = l_ok
    panel.right_verdict = "VERIFIED" if l_ok else "MISS"
    screen.draw(render_frame(hud, panel, th, width=width))
    return l_text, l_ok, peak_kl


def _cmd_demo_coprocessor(args: argparse.Namespace) -> None:
    run_coprocessor_demo(
        args.preset, args=args, width=args.width, no_color=args.no_color,
        use_alt_screen=(not args.no_alt_screen), step_mode=args.step,
        fast=args.fast, token_delay_s=args.token_delay, beat_pause_s=args.pace,
    )


def add_demo_subcommands(sub: argparse._SubParsersAction) -> None:
    """Register `loom demo` interactive & cinema showpieces on the root CLI parser."""
    p_demo = sub.add_parser("demo", help="Flashy human-speed terminal demos showcasing Loom capabilities")
    dsub = p_demo.add_subparsers(dest="demo_cmd", required=True)

    pc = dsub.add_parser("coprocessor", help="Live Co-Processor X-Ray Showdown (Host fails -> Ctrl fails -> LoomCore nails it)")
    pc.add_argument("--preset", default="tiny", choices=("tiny", "35b", "headline", "397b"), help="tiny/35b (4B+35B OS) or headline/397b (Zero-Key 4B/9B+397B OS)")
    pc.add_argument("--host", default=None, choices=sorted(HOST_SPECS), help="Override host model spec (default: qwen35_4b)")
    pc.add_argument("--host-path", type=Path, default=None, help="Optional local MLX host directory (e.g. 9B-8bit for headline 397B)")
    pc.add_argument("--models-dir", type=Path, default=None, help="Root Loom assets directory (defaults to $LOOM_HOME or ~/.cache/loom)")
    pc.add_argument("--core", type=Path, default=None, help="Explicit LoomCore directory override")
    pc.add_argument("--key", type=Path, default=None, help="Explicit .loomkey directory override (for 35b preset)")
    pc.add_argument("--base-glue", type=Path, default=None, help="Explicit Base-Glue .loomcart directory override")
    pc.add_argument("--carts-dir", type=Path, default=None, help="Explicit directory containing specialist .loomcart packages")
    pc.add_argument("--bf16-host", action="store_true", help="Keep host model in BF16 instead of in-memory Q4")
    pc.add_argument("--verify-sha", action="store_true", help="Verify LoomCore SHA-256 digests on boot")
    pc.add_argument("--step", action="store_true", help="Pause after each act and wait for a keypress (great for live talks)")
    pc.add_argument("--fast", action="store_true", help="Disable human reading pauses and run at max speed")
    pc.add_argument("--pace", type=float, default=1.6, help="Seconds to pause after each act in cinema mode (default: 1.6)")
    pc.add_argument("--token-delay", type=float, default=0.032, help="Per-token visual pacing floor in seconds (default: 0.032)")
    pc.add_argument("--width", type=int, default=None, help="Fixed terminal frame width (default: auto 88..128, e.g. 106 for 16:9 capture)")
    pc.add_argument("--no-color", action="store_true", help="Disable ANSI color escapes")
    pc.add_argument("--no-alt-screen", action="store_true", help="Render inline to stdout instead of alternate screen buffer")
    pc.add_argument("--mock", action="store_true", help="Zero-GPU simulated preview (runs anywhere on CPU)")
    pc.set_defaults(func=_cmd_demo_coprocessor)
