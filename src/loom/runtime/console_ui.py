# Depends on: __future__, dataclasses, os, re, sys, unicodedata, typing, loom.runtime.catalog.
# Provides: Pure-Python CJK-aligned 24-bit ANSI terminal UI renderer for Loom Cartridge Console (hardware rack LEDs, RAM gauge bar, active discovery_mechanism display, comparison cards, and demo receipt).
"""CJK-safe, zero-dependency 24-bit ANSI hardware deck renderer for Loom Console."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
import sys
from typing import Any, Sequence
import unicodedata

from loom.runtime.catalog import CartridgeSlot, ShowcasePrompt

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
TOTAL_DONOR_EXPERTS = 9216


def strip_ansi(s: str) -> str:
    return _ANSI_RE.sub("", s)


def char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def display_width(s: str) -> int:
    return sum(char_width(c) for c in strip_ansi(s))


def truncate_width(s: str, max_w: int) -> str:
    if display_width(s) <= max_w:
        return s
    out: list[str] = []
    w, limit = 0, max(1, max_w - 1)
    for ch in s:
        cw = char_width(ch)
        if w + cw > limit:
            break
        out.append(ch)
        w += cw
    return "".join(out) + "…"


def pad_right(s: str, target_w: int) -> str:
    return s + (" " * max(0, target_w - display_width(s)))


def wrap_plain_lines(text: str, width: int) -> list[str]:
    width = max(10, width)
    out: list[str] = []
    for raw_line in text.split("\n"):
        if not raw_line:
            out.append("")
            continue
        cur: list[str] = []
        w = 0
        for ch in raw_line:
            cw = char_width(ch)
            if w + cw > width and cur:
                out.append("".join(cur))
                cur, w = [], 0
            cur.append(ch)
            w += cw
        out.append("".join(cur))
    return out or [""]


@dataclass(frozen=True)
class Theme:
    enabled: bool = True

    def _c(self, code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if self.enabled else text

    def bold(self, t: str) -> str: return self._c("1", t)
    def dim(self, t: str) -> str: return self._c("2;38;5;244", t)
    def border(self, t: str) -> str: return self._c("38;5;240", t)
    def cyan(self, t: str) -> str: return self._c("1;38;5;51", t)
    def mint(self, t: str) -> str: return self._c("1;38;5;48", t)
    def gold(self, t: str) -> str: return self._c("1;38;5;220", t)
    def magenta(self, t: str) -> str: return self._c("1;38;5;213", t)
    def red(self, t: str) -> str: return self._c("1;38;5;196", t)
    def white(self, t: str) -> str: return self._c("1;38;5;255", t)
    def pill_on(self, t: str) -> str: return self._c("1;38;5;16;48;5;48", t)
    def pill_ctrl(self, t: str) -> str: return self._c("1;38;5;255;48;5;196", t)
    def pill_off(self, t: str) -> str: return self._c("38;5;245;48;5;236", t)
    def pill_chimera(self, t: str) -> str: return self._c("1;38;5;16;48;5;213", t)


def make_theme(no_color: bool = False) -> Theme:
    return Theme(enabled=(not no_color) and (not os.environ.get("NO_COLOR")))


def box_top(title: str, width: int, th: Theme, *, accent: str = "cyan") -> str:
    inner = width - 2
    color_fn = getattr(th, accent, th.cyan)
    if not title:
        return th.border("╭" + "─" * inner + "╮")
    t_str = f" {title} "
    return th.border("╭─") + color_fn(t_str) + th.border("─" * max(0, inner - display_width(t_str) - 1) + "╮")


def box_line(content: str, width: int, th: Theme) -> str:
    inner = width - 4
    if display_width(content) > inner:
        content = truncate_width(strip_ansi(content), inner)
    return th.border("│ ") + pad_right(content, inner) + th.border(" │")


def box_sep(width: int, th: Theme, label: str = "") -> str:
    inner = width - 2
    if not label:
        return th.border("├" + "─" * inner + "┤")
    l_str = f" {label} "
    return th.border("├─") + th.dim(l_str) + th.border("─" * max(0, inner - display_width(l_str) - 1) + "┤")


def box_bottom(width: int, th: Theme) -> str:
    return th.border("╰" + "─" * (width - 2) + "╯")


def render_ram_gauge(used_gb: float, budget_gb: float = 16.0, bar_w: int = 12, th: Theme | None = None) -> str:
    th = th or Theme(False)
    filled = int(round(min(1.0, max(0.0, used_gb / max(0.1, budget_gb))) * bar_w))
    bar_color = th.mint if used_gb <= 8.0 else (th.gold if used_gb <= 11.0 else th.red)
    return bar_color("█" * filled) + th.dim("░" * (bar_w - filled)) + " " + th.white(f"{used_gb:.2f}") + th.dim(f"/{budget_gb:.0f} GB")


def _format_slot_pill(slot: CartridgeSlot, active: bool, ctrl_mode: bool, th: Theme, col_w: int) -> str:
    lbl = truncate_width(slot.label, max(5, col_w - 8))
    if not slot.available:
        return pad_right(th.dim(f"[{slot.key.upper()}]·{lbl}"), col_w)
    if active and ctrl_mode:
        return pad_right(th.pill_ctrl(f" [{slot.key.upper()}]! {lbl} "), col_w)
    if active:
        return pad_right(th.pill_on(f" [{slot.key.upper()}]● {lbl} "), col_w)
    return pad_right(th.pill_off(f" [{slot.key.upper()}]○ {lbl} "), col_w)


def render_deck(
    *,
    host_label: str,
    core_label: str,
    slots: Sequence[CartridgeSlot],
    active_keys: Sequence[str],
    ctrl_mode: bool,
    union_k: int,
    mounted_mb: float,
    mount_ms: float,
    active_gb: float,
    peak_gb: float,
    last_tok_s: float,
    last_ttft_ms: float,
    suggested: ShowcasePrompt,
    th: Theme,
    width: int = 92,
) -> str:
    width = max(76, width)
    aset = set(active_keys)
    n_on = len(aset)
    pct_donor = (100.0 * union_k / TOTAL_DONOR_EXPERTS) if union_k > 0 else 0.0
    mechs = sorted({s.discovery_mechanism for s in slots if s.key in aset and s.available})
    mech_str = "random_ctrl" if ctrl_mode else (",".join(mechs) if mechs else "none")

    if n_on == 0:
        badge, accent = th.dim(" UNPLUGGED "), "cyan"
    elif ctrl_mode:
        badge, accent = th.pill_ctrl(" ! RANDOM CTRL "), "red"
    elif n_on >= 2:
        badge, accent = th.pill_chimera(f" * CHIMERA x{n_on} "), "magenta"
    else:
        badge, accent = th.pill_on(" ● SNAPPED IN "), "mint"

    lines = [box_top("LOOM CARTRIDGE CONSOLE  ·  RogueWeights", width, th, accent=accent)]
    inner = width - 4
    badge_w = display_width(badge)
    core_short = truncate_width(core_label, max(12, inner - badge_w - len(host_label) - 18))
    left = f"{th.dim('HOST')} {th.white(host_label)} {th.dim('│')} {th.dim('CORE')} {th.cyan(core_short)}"
    lines.append(box_line(left + (" " * max(1, inner - display_width(left) - badge_w)) + badge, width, th))

    bar_w = 12 if width >= 92 else 8
    gauge = render_ram_gauge(active_gb, 16.0, bar_w, th)
    spd = th.gold(f"{last_tok_s:.1f} t/s") if last_tok_s > 0 else th.dim("ready")
    ttft = f"{last_ttft_ms:.0f}ms" if last_ttft_ms > 0 else "—"
    exp_s = f"{union_k}/{TOTAL_DONOR_EXPERTS} ({pct_donor:.0f}%)" if width >= 92 else f"{union_k} ({pct_donor:.0f}%)"
    telem = (
        f"{th.dim('RAM')} {gauge} {th.dim(f'(pk {peak_gb:.1f}G)')} {th.dim('│')} "
        f"{th.dim('EXP')} {th.white(exp_s)} {th.dim('│')} {th.dim('SWAP')} {th.cyan(f'{mount_ms:.0f}ms')} {th.dim('│')} {spd}"
    )
    lines.append(box_line(telem, width, th))

    lines.append(box_sep(width, th, f"CARTRIDGE BAY  (Q4 · {mounted_mb:.0f} MB · mech: {mech_str} · TTFT {ttft})"))
    col_w = inner // 5
    for row_start in (0, 5):
        cells = [_format_slot_pill(s, s.key in aset, ctrl_mode, th, col_w) for s in slots[row_start : row_start + 5]]
        lines.append(box_line("".join(cells), width, th))

    lines.append(box_sep(width, th, "CONTROLS"))
    ctrl_pill = th.pill_ctrl("[R] Ctrl:ON") if ctrl_mode else th.dim("[R] Ctrl:off")
    bar = (
        f"{th.white('[1-9,M]')} Slot {th.magenta('[A]')} 8-Chimera {th.white('[0]')} Clear "
        f"{ctrl_pill} {th.cyan('[P]')} Presets {th.gold('[T]')} Type {th.dim('[Q] Quit')}"
    )
    lines.append(box_line(bar, width, th))
    lines.append(box_line(f"{th.mint('[Enter]')} Run Next: {th.white(truncate_width(suggested.title, width - 26))}", width, th))
    lines.append(box_bottom(width, th))
    return "\n".join(lines)


def render_prompt_card(title: str, prompt: str, th: Theme, *, note: str = "", width: int = 92) -> str:
    width = max(76, width)
    lines = [box_top(f"PROMPT  ·  {truncate_width(title, width - 18)}", width, th, accent="gold")]
    for ln in wrap_plain_lines(prompt, width - 4):
        lines.append(box_line(th.white(ln), width, th))
    if note:
        lines.append(box_line(th.dim(truncate_width(note, width - 4)), width, th))
    lines.append(box_bottom(width, th))
    return "\n".join(lines)


def render_result_card(header: str, text: str, footer_stats: str, th: Theme, *, accent: str = "mint", width: int = 92) -> str:
    width = max(76, width)
    lines = [box_top(header, width, th, accent=accent)]
    body = text.strip() or "(empty)"
    color_fn = getattr(th, accent, th.white)
    for ln in wrap_plain_lines(body, width - 4):
        lines.append(box_line(color_fn(ln), width, th))
    lines.append(box_sep(width, th))
    lines.append(box_line(footer_stats, width, th))
    lines.append(box_bottom(width, th))
    return "\n".join(lines)


def render_demo_receipt(rows: Sequence[dict[str, Any]], peak_gb: float, th: Theme, *, width: int = 92) -> str:
    width = max(76, width)
    inner = width - 4
    w_tag = 22 if width >= 90 else 19
    w_spd, w_ram = 8, 5
    rem = max(20, inner - w_tag - w_spd - w_ram - 7)
    w_base = rem * 42 // 100
    w_loom = rem - w_base
    lines = [box_top("LOOM LIVE DEMO RECEIPT  ·  Zero 35B Loaded · Zero Distillation", width, th, accent="mint")]
    for r in rows:
        tag = truncate_width(r["act"], w_tag)
        base = truncate_width(r["base"].replace("\n", " / "), w_base)
        loom = truncate_width(r["loom"].replace("\n", " / "), w_loom)
        spd = f"{r['tok_s']:4.1f} t/s" if r["tok_s"] > 0 else f"{r['ttft_ms']:4.0f}ms"
        ram = f"{r['ram_gb']:.1f}G"
        row_s = (
            f"{th.white(pad_right(tag, w_tag))} {th.dim(pad_right(base, w_base))} → "
            f"{(th.red if r.get('is_ctrl') else th.mint)(pad_right(loom, w_loom))} "
            f"{th.gold(pad_right(spd, w_spd))} {th.cyan(ram)}"
        )
        lines.append(box_line(row_s, width, th))
    lines.append(box_sep(width, th))
    summary = (
        f"{th.mint('Peak RAM:')} {th.white(f'{peak_gb:.2f} GB')} "
        f"{th.dim('│')} {th.cyan('github.com/rogueweights/loom')} {th.dim('│')} {th.gold('rogueweights.com')}"
    )
    lines.append(box_line(summary, width, th))
    lines.append(box_bottom(width, th))
    return "\n".join(lines)


def terminal_width(default: int = 92) -> int:
    try:
        return max(76, min(116, os.get_terminal_size().columns))
    except OSError:
        return default


def clear_screen(th: Theme) -> None:
    if th.enabled and sys.stdout.isatty():
        sys.stdout.write("\x1b[2J\x1b[H")
        sys.stdout.flush()
