# Depends on: __future__, dataclasses, os, sys, typing, loom.runtime.console_ui.
# Provides: Pure-CPU zero-dependency 24-bit ANSI hardware-oscilloscope TUI renderer (`DemoTheme`, `HudState`, `TokenTrace`, `StagePanel`, `render_frame`, `render_receipt`, `ScreenSession`) for `loom demo`.
"""Pure-CPU 24-bit ANSI cyberdeck TUI renderer for RogueWeights `loom demo`."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import sys
from typing import Any, Sequence

from loom.runtime.console_ui import char_width, display_width, pad_right, strip_ansi, truncate_width

_SPARK = "▁▂▃▄▅▆▇█"


def terminal_width(default: int = 106, min_w: int = 88, max_w: int = 128) -> int:
    try:
        return max(min_w, min(max_w, os.get_terminal_size().columns))
    except OSError:
        return default


def host_total_ram_gb() -> float:
    try:
        pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return round((pages * size) / (1024 ** 3), 1)
    except (AttributeError, OSError, ValueError):
        pass
    return 64.0


@dataclass(frozen=True)
class DemoTheme:
    enabled: bool = True

    def _s(self, seq: str, text: str) -> str:
        return f"\x1b[{seq}m{text}\x1b[0m" if self.enabled else text

    def border(self, t: str) -> str: return self._s("38;2;71;85;105", t)
    def dim(self, t: str) -> str: return self._s("38;2;148;163;184", t)
    def white(self, t: str) -> str: return self._s("1;38;2;248;250;252", t)
    def body(self, t: str) -> str: return self._s("38;2;226;232;240", t)
    def cyan(self, t: str) -> str: return self._s("1;38;2;34;211;238", t)
    def mint(self, t: str) -> str: return self._s("1;38;2;52;211;153", t)
    def gold(self, t: str) -> str: return self._s("1;38;2;251;191;36", t)
    def coral(self, t: str) -> str: return self._s("1;38;2;248;113;113", t)
    def violet(self, t: str) -> str: return self._s("1;38;2;192;132;252", t)
    def pill_mint(self, t: str) -> str: return self._s("1;38;2;15;23;42;48;2;52;211;153", t)
    def pill_cyan(self, t: str) -> str: return self._s("1;38;2;15;23;42;48;2;34;211;238", t)
    def pill_gold(self, t: str) -> str: return self._s("1;38;2;15;23;42;48;2;251;191;36", t)
    def pill_coral(self, t: str) -> str: return self._s("1;38;2;255;255;255;48;2;220;38;38", t)
    def pill_dim(self, t: str) -> str: return self._s("38;2;203;213;225;48;2;51;65;85", t)
    def xray_spike(self, t: str) -> str: return self._s("1;38;2;15;23;42;48;2;52;211;153", t)
    def xray_boost(self, t: str) -> str: return self._s("1;38;2;251;191;36", t)


def make_demo_theme(no_color: bool = False) -> DemoTheme:
    return DemoTheme(enabled=(not no_color) and (not os.environ.get("NO_COLOR")))


@dataclass
class TokenTrace:
    piece: str
    kl_surge: float = 0.0
    alpha_eff: float = 0.0
    sha_score: float = 0.0
    sha_action: str = "accept"
    host_p_max: float = 0.0
    overridden: bool = False
    bypassed: bool = False


@dataclass
class HudState:
    preset_title: str
    host_label: str
    core_label: str
    donor_ratio_label: str
    mode_badge: str = "READY"
    mode_tone: str = "cyan"
    active_gb: float = 0.0
    peak_gb: float = 0.0
    total_ram_gb: float = 64.0
    tok_s: float = 0.0
    ttft_ms: float = 0.0
    tok_s_history: list[float] = field(default_factory=list)
    active_experts: int = 0
    total_experts: int = 9216
    mount_ms: float = 0.0
    glue_label: str = "Base-Glue"
    glue_mounted: bool = False
    active_cart_label: str = "none"
    active_cart_tone: str = "dim"
    sha_status: str = "STANDBY"
    simulated: bool = False


@dataclass
class StagePanel:
    act_index: int
    total_acts: int
    act_names: tuple[str, ...]
    beat_headline: str
    beat_subline: str
    prompt_text: str
    expected_hint: str = ""
    left_title: str = "1. UNPLUGGED HOST ALONE"
    left_tokens: list[TokenTrace] = field(default_factory=list)
    left_verdict: str = ""
    left_ok: bool | None = None
    left_footer: str = ""
    ctrl_line: str = ""
    ctrl_ok: bool | None = None
    right_title: str = "2. + LOOMCORE CO-PROCESSOR"
    right_tokens: list[TokenTrace] = field(default_factory=list)
    right_verdict: str = ""
    right_ok: bool | None = None
    right_footer: str = ""
    footer_hint: str = ""


def render_sparkline(values: Sequence[float], width: int = 10) -> str:
    if not values:
        return "─" * width
    tail = list(values[-width:])
    lo, span = min(tail), max(max(tail) - min(tail), 1e-6)
    chars = [_SPARK[min(7, max(0, int(round((v - lo) / span * 7))))] for v in tail]
    return ("·" * max(0, width - len(chars))) + "".join(chars)


def render_ram_bar(used_gb: float, total_gb: float, bar_w: int, th: DemoTheme) -> str:
    frac = min(1.0, max(0.0, used_gb / max(total_gb, 1.0)))
    filled = int(round(frac * bar_w))
    col = th.mint if frac < 0.45 else (th.gold if frac < 0.70 else th.coral)
    return col("█" * filled) + th.border("░" * (bar_w - filled))


def render_kl_meter(kl_vals: Sequence[float], width: int, th: DemoTheme) -> str:
    if not kl_vals:
        return th.dim("·" * width)
    out = [
        (th.mint if v >= 1.8 else (th.gold if v >= 0.85 else th.dim))(_SPARK[min(7, max(0, int(round(min(v, 6.0) / 6.0 * 7))))])
        for v in kl_vals[-width:]
    ]
    return th.dim("·" * max(0, width - len(out))) + "".join(out)


def _wrap_tokens(tokens: Sequence[TokenTrace], col_w: int, max_lines: int, th: DemoTheme, *, xray: bool) -> list[str]:
    """Wrap TokenTrace streams while preserving exact ANSI X-ray coloring."""
    col_w = max(16, col_w)
    lines: list[str] = []
    cur: list[str] = []
    cur_w = 0

    def _style(tr: TokenTrace, seg: str) -> str:
        if not xray:
            return th.body(seg)
        if tr.overridden and tr.kl_surge >= 0.65:
            return th.xray_spike(seg)
        return th.xray_boost(seg) if (tr.overridden or tr.kl_surge >= 1.50) else th.body(seg)

    for tr in tokens:
        for pi, part in enumerate(tr.piece.replace("\r", "").split("\n")):
            if pi > 0:
                lines.append("".join(cur)); cur, cur_w = [], 0
            if not part:
                continue
            buf, buf_w = [], 0
            for ch in part:
                cw = char_width(ch)
                if cur_w + buf_w + cw > col_w and (cur or buf):
                    if buf:
                        cur.append(_style(tr, "".join(buf))); buf, buf_w = [], 0
                    lines.append("".join(cur)); cur, cur_w = [], 0
                buf.append(ch); buf_w += cw
            if buf:
                cur.append(_style(tr, "".join(buf))); cur_w += buf_w
    if cur or not lines:
        lines.append("".join(cur))
    lines = lines[-max_lines:]
    return lines + [""] * (max_lines - len(lines))


def _box_top(left_title: str, right_tag: str, width: int, th: DemoTheme, *, accent: str = "cyan") -> str:
    inner = width - 2
    rt = f" {right_tag} " if right_tag else ""
    lt = f" {truncate_width(left_title, max(8, inner - display_width(rt) - 5))} "
    rem = max(1, inner - display_width(lt) - display_width(rt) - 2)
    return th.border("╭─") + getattr(th, accent, th.cyan)(lt) + th.border("─" * rem) + (th.dim(rt) if rt else "") + th.border("─╮")


def _box_row(content: str, width: int, th: DemoTheme) -> str:
    inner = width - 4
    c = truncate_width(content, inner) if display_width(content) > inner else content
    return th.border("│ ") + pad_right(c, inner) + th.border(" │")


def _box_sep(width: int, th: DemoTheme, label: str = "") -> str:
    inner = width - 2
    if not label:
        return th.border("├" + "─" * inner + "┤")
    lb = f" {label} "
    return th.border("├─") + th.dim(lb) + th.border("─" * max(0, inner - display_width(lb) - 1) + "┤")


def _pill(label: str, tone: str, th: DemoTheme) -> str:
    return getattr(th, f"pill_{tone}", th.pill_dim)(f" {label} ")


def render_frame(hud: HudState, panel: StagePanel, th: DemoTheme, *, width: int = 106, body_lines: int = 5) -> str:
    """Render one complete flicker-free hardware oscilloscope frame."""
    width = max(88, width)
    inner = width - 4
    tag = "SIMULATED · MOCK" if hud.simulated else "LIVE · PURE MLX"
    lines = [_box_top(f"ROGUEWEIGHTS // {hud.preset_title}", tag, width, th, accent=hud.mode_tone)]

    # Row 1: Host + Core OS + Mode Badge
    badge = _pill(hud.mode_badge, hud.mode_tone, th)
    r1_l = (
        f"{th.dim('HOST')} {th.white(hud.host_label)} {th.border('│')} "
        f"{th.dim('CORE')} {th.cyan(hud.core_label)} {th.dim(f'({hud.donor_ratio_label})')}"
    )
    gap1 = max(1, inner - display_width(r1_l) - display_width(badge))
    lines.append(_box_row(r1_l + (" " * gap1) + badge, width, th))

    # Row 2: Live RAM bar + Speed Sparkline + TTFT
    bar = render_ram_bar(hud.active_gb, hud.total_ram_gb, 14 if width >= 100 else 10, th)
    spd_s = th.gold(f"{hud.tok_s:4.1f} tok/s") if hud.tok_s > 0 else th.dim("  -- tok/s")
    spark = th.cyan(render_sparkline(hud.tok_s_history, 8))
    ttft = f"{hud.ttft_ms:.0f}ms" if hud.ttft_ms > 0 else "—"
    r2 = (
        f"{th.dim('RAM')}  {bar} {th.white(f'{hud.active_gb:4.2f}')}{th.dim(f'/{hud.total_ram_gb:.0f} GB (pk {hud.peak_gb:.2f}G)')} "
        f"{th.border('│')} {th.dim('SPEED')} {spd_s} {spark} {th.dim(f'TTFT {ttft}')}"
    )
    lines.append(_box_row(r2, width, th))

    # Row 3: Cartridge Bay LEDs + Active Experts % + Swap Latency + Neural-Sha
    glue_pill = _pill(f"● {truncate_width(hud.glue_label, 14)}", "cyan", th) if hud.glue_mounted else _pill(f"○ {truncate_width(hud.glue_label, 14)}", "dim", th)
    cart_pill = _pill(truncate_width(hud.active_cart_label, 18), hud.active_cart_tone, th)
    exp_pct = (100.0 * hud.active_experts / max(1, hud.total_experts)) if hud.active_experts else 0.0
    exp_str = f"{hud.active_experts:,}/{hud.total_experts:,} ({exp_pct:.1f}%)"
    r3 = (
        f"{th.dim('BAY')}  {glue_pill} {cart_pill} {th.border('│')} "
        f"{th.dim('EXP')} {th.white(exp_str)} {th.border('│')} "
        f"{th.dim('SWAP')} {th.cyan(f'{hud.mount_ms:.0f}ms')} {th.border('│')} "
        f"{th.dim('SHA')} {th.mint(hud.sha_status) if hud.sha_status == 'PASS' else th.gold(hud.sha_status)}"
    )
    lines.append(_box_row(r3, width, th))

    # Row 4: Act Stepper + Beat Banner
    steps = [
        th.mint(f"● {n}") if i < panel.act_index else (th.gold(f"◉ {n}") if i == panel.act_index else th.dim(f"○ {n}"))
        for i, n in enumerate(panel.act_names, start=1)
    ]
    lines.append(_box_sep(width, th, f"ACT {panel.act_index}/{panel.total_acts}"))
    lines.append(_box_row("   ".join(steps), width, th))
    lines.append(_box_row(f"{th.white(panel.beat_headline)}  {th.dim('— ' + panel.beat_subline) if panel.beat_subline else ''}", width, th))

    # Prompt Strip
    lines.append(_box_sep(width, th, "ZERO-SHOT PROMPT"))
    p_prefix = th.gold("▸ ")
    p_lines = _wrap_tokens([TokenTrace(panel.prompt_text)], inner - 2, 2, th, xray=False)
    for pl in p_lines:
        if strip_ansi(pl).strip():
            lines.append(_box_row(p_prefix + pl, width, th))
            p_prefix = "  "

    # Two-Column Comparison Split Pane
    col_w = (inner - 3) // 2
    right_w = inner - 3 - col_w
    lines.append(th.border("├" + "─" * (col_w + 2) + "┬" + "─" * (right_w + 2) + "┤"))

    def _hdr_cell(title: str, verdict: str, ok: bool | None, w: int) -> str:
        v_s = ""
        if verdict:
            v_s = th.pill_mint(f" ✓ {verdict} ") if ok is True else (th.pill_coral(f" ✗ {verdict} ") if ok is False else th.pill_dim(f" {verdict} "))
        t_s = th.white(truncate_width(title, max(10, w - display_width(v_s) - 1)))
        return pad_right(t_s + (" " * max(1, w - display_width(t_s) - display_width(v_s))) + v_s, w)

    l_hdr = _hdr_cell(panel.left_title, panel.left_verdict, panel.left_ok, col_w)
    r_hdr = _hdr_cell(panel.right_title, panel.right_verdict, panel.right_ok, right_w)
    lines.append(th.border("│ ") + l_hdr + th.border(" │ ") + r_hdr + th.border(" │"))

    l_body = _wrap_tokens(panel.left_tokens, col_w, body_lines, th, xray=False)
    r_body = _wrap_tokens(panel.right_tokens, right_w, body_lines, th, xray=True)
    for lb, rb in zip(l_body, r_body):
        lines.append(th.border("│ ") + pad_right(lb, col_w) + th.border(" │ ") + pad_right(rb, right_w) + th.border(" │"))

    # Skeptic Control & X-Ray Telemetry Row
    ctrl_cell = ""
    if panel.ctrl_line:
        c_tag = th.coral("✗ CTRL") if panel.ctrl_ok is False else (th.mint("✓ CTRL") if panel.ctrl_ok is True else th.gold("… CTRL"))
        ctrl_cell = f"{c_tag} {th.dim(truncate_width(panel.ctrl_line, col_w - 8))}"
    elif panel.left_footer:
        ctrl_cell = th.dim(truncate_width(panel.left_footer, col_w))

    kl_vals = [t.kl_surge for t in panel.right_tokens if t.kl_surge > 0]
    n_tot = max(1, len(panel.right_tokens))
    n_ov = sum(1 for t in panel.right_tokens if t.overridden)
    peak_kl = max(kl_vals) if kl_vals else 0.0
    if panel.right_tokens:
        meter = render_kl_meter(kl_vals, 10, th)
        xray_cell = f"{th.dim('KL')} {meter} {th.mint(f'pk {peak_kl:.1f}n')} {th.dim(f'· {n_ov}/{n_tot} flips')}"
    else:
        xray_cell = th.dim(truncate_width(panel.right_footer or "waiting for cartridge mount...", right_w))

    lines.append(th.border("├" + "─" * (col_w + 2) + "┼" + "─" * (right_w + 2) + "┤"))
    lines.append(th.border("│ ") + pad_right(ctrl_cell, col_w) + th.border(" │ ") + pad_right(xray_cell, right_w) + th.border(" │"))
    lines.append(th.border("├" + "─" * (col_w + 2) + "┴" + "─" * (right_w + 2) + "┤"))

    legend = f"{th.dim('X-RAY:')} {th.body('■ Host')}  {th.xray_spike(' ■ LoomCore Override ')}  {th.xray_boost('■ High-KL Surge')}"
    hint = th.dim(panel.footer_hint) if panel.footer_hint else th.dim("github.com/rogueweights/loom")
    gap_f = max(1, inner - display_width(legend) - display_width(hint))
    lines.append(_box_row(legend + (" " * gap_f) + hint, width, th))
    lines.append(th.border("╰" + "─" * (width - 2) + "╯"))
    return "\n".join(lines)


def render_receipt(
    *, preset_title: str, host_label: str, core_label: str, donor_ratio_label: str,
    rows: Sequence[dict[str, Any]], peak_gb: float, total_ram_gb: float,
    avg_tok_s: float, simulated: bool, th: DemoTheme, width: int = 106,
) -> str:
    """Render a crisp screenshot-ready final receipt card."""
    width = max(88, width)
    inner = width - 4
    tag = "SIMULATED RECEIPT" if simulated else "LIVE VERIFIED RECEIPT"
    lines = [_box_top(f"ROGUEWEIGHTS // {preset_title} — RECEIPT", tag, width, th, accent="mint")]
    lines.append(_box_row(
        f"{th.dim('STACK')} {th.white(truncate_width(host_label, 20))} {th.dim('+')} {th.cyan(truncate_width(core_label, 26))} "
        f"{th.border('│')} {th.dim('RAM')} {th.mint(f'{peak_gb:.2f}/{total_ram_gb:.0f}G')} "
        f"{th.border('│')} {th.dim('SPEED')} {th.gold(f'{avg_tok_s:.1f} tok/s')}",
        width, th,
    ))
    lines.append(_box_row(f"{th.dim('RATIO')} {th.white(donor_ratio_label)} {th.border('│')} {th.dim('0 fine-tuning · 0 RAG · 0 full donor load')}", width, th))
    lines.append(_box_sep(width, th, "SUMMARY"))

    w_act, w_stat, w_kl = 15, 7, 8
    rem = max(24, inner - w_act - w_stat - w_kl - 12)
    w_h = rem * 44 // 100
    w_l = rem - w_h
    hdr = (
        f"{pad_right(th.dim('ACT / DOMAIN'), w_act)} {th.border('│')} "
        f"{pad_right(th.dim('HOST ALONE'), w_h)} {th.border('│')} "
        f"{pad_right(th.dim('+ LOOMCORE CO-PROC'), w_l)} {th.border('│')} "
        f"{pad_right(th.dim('CTRL'), w_stat)} {th.border('│')} {pad_right(th.dim('PEAK KL'), w_kl)}"
    )
    lines.append(_box_row(hdr, width, th))
    lines.append(_box_sep(width, th))

    for r in rows:
        act = pad_right(th.white(truncate_width(str(r["label"]), w_act)), w_act)
        h_mark = th.mint("✓") if r.get("host_ok") else th.coral("✗")
        l_mark = th.mint("✓") if r.get("loom_ok") else th.coral("✗")
        h_txt = pad_right(f"{h_mark} {th.dim(truncate_width(str(r['host_text']), w_h - 2))}", w_h)
        l_txt = pad_right(f"{l_mark} {th.mint(truncate_width(str(r['loom_text']), w_l - 2))}", w_l)
        c_raw = r.get("ctrl_ok")
        c_cell = pad_right(th.coral("✗ FAIL") if c_raw is False else (th.mint("✓ PASS") if c_raw is True else th.dim("  —")), w_stat)
        kl_val = float(r.get("peak_kl", 0.0))
        kl_s = pad_right(th.gold(f"{kl_val:4.1f} nat") if kl_val > 0 else th.dim("   —"), w_kl)
        lines.append(_box_row(f"{act} {th.border('│')} {h_txt} {th.border('│')} {l_txt} {th.border('│')} {c_cell} {th.border('│')} {kl_s}", width, th))

    lines.append(_box_sep(width, th))
    lines.append(_box_row(
        f"{th.cyan('pip install rogueweights-loom')}  {th.border('│')}  "
        f"{th.white('github.com/rogueweights/loom')}  {th.border('│')}  {th.dim('rogueweights.com')}",
        width, th,
    ))
    lines.append(th.border("╰" + "─" * (width - 2) + "╯"))
    return "\n".join(lines)


class ScreenSession:
    """Flicker-free alternate-screen terminal context with clean Ctrl-C restoration."""

    def __init__(self, *, enabled: bool = True, use_alt_screen: bool = True) -> None:
        self.use_alt_screen = bool(enabled and use_alt_screen and sys.stdout.isatty())
        self._entered = False

    def __enter__(self) -> "ScreenSession":
        if self.use_alt_screen:
            sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H"); sys.stdout.flush()
            self._entered = True
        return self

    def draw(self, frame: str) -> None:
        if self.use_alt_screen:
            sys.stdout.write("\x1b[H" + "\n".join(ln + "\x1b[K" for ln in frame.splitlines()) + "\x1b[J")
        else:
            sys.stdout.write("\n" + frame + "\n")
        sys.stdout.flush()

    def __exit__(self, *_exc: Any) -> None:
        if self._entered:
            sys.stdout.write("\x1b[?25h\x1b[?1049l"); sys.stdout.flush()
            self._entered = False
