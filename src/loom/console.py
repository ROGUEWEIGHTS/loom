# Depends on: __future__, gc, os, sys, time, pathlib, typing, mlx.core, mlx_lm, loom.catalog, loom.console_ui, loom.quantize, loom.runtime, loom.streamer.
# Provides: LoomConsole — interactive hardware-style terminal Cartridge Deck + 45-second scripted 5-act showstopper (--demo) with zero hardcoded local paths.
"""Interactive Cartridge Console & 45-Second Scripted Showstopper for Loom."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import mlx.core as mx

from loom.catalog import CHIMERA_KEYS, SHOWCASE_PROMPTS, CartridgeSlot, ShowcasePrompt, discover_loom_assets, recommend_prompt
from loom.console_ui import clear_screen, make_theme, render_deck, render_demo_receipt, render_prompt_card, render_result_card, terminal_width
from loom.quantize import quantize_host_in_memory
from loom.runtime import LoomCoreRuntime
from loom.streamer import CrossFamilyStreamer, stream_host_alone_cached


def _resolve_local_hf_snapshot(repo: str) -> str | None:
    """Use cached local Hugging Face snapshot if present (avoids startup hub progress-bar spam)."""
    slug = "models--" + repo.replace("/", "--")
    hubs = [Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")).expanduser()]
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        hubs.insert(0, Path(hf_home).expanduser() / "hub")
    for hub in hubs:
        sdir = hub / slug / "snapshots"
        try:
            if sdir.is_dir():
                cands = sorted(p for p in sdir.glob("*") if (p / "config.json").is_file())
                if cands:
                    return str(cands[-1])
        except PermissionError:
            continue
    return None


def _read_single_key() -> str:
    if not sys.stdin.isatty():
        line = sys.stdin.readline()
        return line.strip()[:1] if line else "q"
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        return "q" if ch == "\x03" else ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


class LoomConsole:
    """Live Cartridge Console coupling a 1B Host + LoomCore v1.1 Lite + swappable Q4 .loomcart/s."""

    def __init__(
        self,
        *,
        loom_dir: Path | None = None,
        host_key: str = "olmo2_1b",
        core_override: Path | None = None,
        bf16_host: bool = False,
        no_color: bool = False,
        verify_sha: bool = False,
    ):
        self.th = make_theme(no_color=no_color)
        self.width = terminal_width(92)
        assets = discover_loom_assets(loom_dir, host_key=host_key, core_override=core_override)
        if assets["core_dir"] is None:
            raise FileNotFoundError(
                f"No LoomCore found in {assets['loom_dir']}. Run `loom pull --bundle chimera` first."
            )
        if assets["key_dir"] is None:
            raise FileNotFoundError(
                f"No .loomkey found for {host_key} in {assets['loom_dir']}. Run `loom pull --host {host_key}`."
            )

        self.assets = assets
        self.slots: list[CartridgeSlot] = assets["slots"]
        self.slot_by_key: dict[str, CartridgeSlot] = {s.key: s for s in self.slots}
        self.active_keys: list[str] = []
        self.ctrl_mode: bool = False
        self.mount_info: dict[str, Any] = {"union_k": 0, "mounted_mb": 0.0, "mount_ms": 0.0}
        self.last_tok_s: float = 0.0
        self.last_ttft_ms: float = 0.0

        hspec = assets["host"]
        use_q4_host = hspec.default_q4 and (not bf16_host)
        self.host_label = f"{hspec.display_name} ({'Q4' if use_q4_host else 'BF16'})"
        self.core_label = assets["core_dir"].name

        print(self.th.cyan(f"▸ Loading {self.core_label} + {self.host_label}..."), flush=True)
        self.rt = LoomCoreRuntime(assets["core_dir"], load_l00_forge=True, verify_sha=verify_sha)
        from mlx_lm import load as load_lm

        host_src = _resolve_local_hf_snapshot(hspec.repo) or hspec.repo
        self.host_m, self.host_tok = load_lm(host_src)
        if use_q4_host:
            quantize_host_in_memory(self.host_m, bits=4, group_size=64)
        mx.eval(self.host_m.parameters())
        self.streamer = CrossFamilyStreamer(self.rt, self.host_m, self.host_tok, assets["key_dir"], use_compact_key=True)

        _ = self.streamer.generate("Hi", max_tokens=2, stop_strings=("\n",))
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()

    def _ram_gb(self) -> tuple[float, float]:
        return round(mx.get_active_memory() / (1024 ** 3), 2), round(mx.get_peak_memory() / (1024 ** 3), 2)

    def _sync_mounts(self) -> dict[str, Any]:
        paths: list[Path] = []
        missing_ctrl: list[str] = []
        for k in self.active_keys:
            sl = self.slot_by_key.get(k)
            if sl is None or not sl.available:
                continue
            if self.ctrl_mode and not sl.has_ctrl:
                missing_ctrl.append(sl.domain_id)
                continue
            paths.append(sl.ctrl_dir if self.ctrl_mode else sl.cart_dir)
        if missing_ctrl:
            self.ctrl_mode = False
            raise RuntimeError(
                f"Random control (.ctrl) not installed for {', '.join(missing_ctrl)}. "
                f"Re-run `loom pull {' '.join(missing_ctrl)}` without --no-controls."
            )
        if not paths:
            self.rt.unmount(keep_l00_forge=True)
            self.mount_info = {"union_k": 0, "mounted_mb": 0.0, "mount_ms": 0.0}
        else:
            self.mount_info = self.rt.mount(*paths, use_control_map=self.ctrl_mode)
        return self.mount_info

    def set_slots(self, keys: Sequence[str], *, ctrl_mode: bool = False) -> dict[str, Any]:
        valid = [k.lower() for k in keys if k.lower() in self.slot_by_key and self.slot_by_key[k.lower()].available]
        self.active_keys = list(dict.fromkeys(valid))
        self.ctrl_mode = bool(ctrl_mode)
        return self._sync_mounts()

    def toggle_slot(self, key: str) -> dict[str, Any]:
        k = key.lower()
        sl = self.slot_by_key.get(k)
        if sl is None or not sl.available:
            return self.mount_info
        if k in self.active_keys:
            self.active_keys.remove(k)
        else:
            self.active_keys.append(k)
        return self._sync_mounts()

    def render_header(self, suggested: ShowcasePrompt | None = None) -> str:
        act_gb, pk_gb = self._ram_gb()
        return render_deck(
            host_label=self.host_label, core_label=self.core_label, slots=self.slots,
            active_keys=self.active_keys, ctrl_mode=self.ctrl_mode,
            union_k=int(self.mount_info.get("union_k", 0)),
            mounted_mb=float(self.mount_info.get("mounted_mb", 0.0)),
            mount_ms=float(self.mount_info.get("mount_ms", 0.0)),
            active_gb=act_gb, peak_gb=pk_gb, last_tok_s=self.last_tok_s, last_ttft_ms=self.last_ttft_ms,
            suggested=(suggested or recommend_prompt(self.active_keys)), th=self.th, width=self.width,
        )

    def run_comparison(self, title: str, prompt: str, *, max_tokens: int = 24, stop_nl: bool = True, note: str = "", stream_live: bool = True) -> dict[str, Any]:
        stops = ("\n",) if stop_nl else ()
        print("\n" + render_prompt_card(title, prompt, self.th, note=note, width=self.width), flush=True)

        b_stats: dict[str, Any] = {}
        if stream_live:
            sys.stdout.write(self.th.dim(f"  ○ UNPLUGGED {self.host_label}: "))
            sys.stdout.flush()
        b_pieces: list[str] = []
        for _, p in stream_host_alone_cached(self.host_m, self.host_tok, prompt, max_tokens=max_tokens, stop_strings=stops, stats_out=b_stats):
            b_pieces.append(p)
            if stream_live:
                sys.stdout.write(self.th.dim(p))
                sys.stdout.flush()
        if stream_live:
            sys.stdout.write("\n")
            sys.stdout.flush()
        base_text = b_stats.get("text", "".join(b_pieces)).strip()

        if not self.active_keys:
            print(render_result_card(
                f"UNPLUGGED  ·  {self.host_label} (No Cartridge Mounted)", base_text,
                self.th.dim("Snap in a cartridge [1-9, A] to inject skills without modifying host weights."),
                self.th, accent="dim", width=self.width,
            ), flush=True)
            act_gb, _ = self._ram_gb()
            return {"base": base_text, "loom": base_text, "tok_s": b_stats.get("decode_tok_s", 0.0), "ttft_ms": b_stats.get("ttft_ms", 0.0), "ram_gb": act_gb}

        names = [self.slot_by_key[k].label for k in self.active_keys]
        if self.ctrl_mode:
            tag, accent = f"⚠ RANDOM CONTROL ({' + '.join(names)})", "red"
        elif len(names) >= 2:
            tag, accent = f"⚡ LOOM CHIMERA ({len(names)} carts: {', '.join(names[:4])}{'…' if len(names) > 4 else ''})", "magenta"
        else:
            tag, accent = f"● LOOM SNAPPED-IN ({names[0]})", "mint"

        l_stats: dict[str, Any] = {}
        c_fn = getattr(self.th, accent, self.th.mint)
        if stream_live:
            sys.stdout.write(c_fn(f"  {tag}: "))
            sys.stdout.flush()
        l_pieces: list[str] = []
        for _, p in self.streamer.stream(prompt, max_tokens=max_tokens, stop_strings=stops, stats_out=l_stats):
            l_pieces.append(p)
            if stream_live:
                sys.stdout.write(c_fn(p))
                sys.stdout.flush()
        if stream_live:
            sys.stdout.write("\n\n")
            sys.stdout.flush()

        loom_text = l_stats.get("text", "".join(l_pieces)).strip()
        self.last_tok_s = float(l_stats.get("decode_tok_s", 0.0))
        self.last_ttft_ms = float(l_stats.get("ttft_ms", 0.0))
        act_gb, pk_gb = self._ram_gb()

        b_spd, b_ttft = float(b_stats.get("decode_tok_s", 0.0)), float(b_stats.get("ttft_ms", 0.0))
        m_ms, u_k = float(self.mount_info.get("mount_ms", 0.0)), int(self.mount_info.get("union_k", 0))
        print(render_result_card(
            f"UNPLUGGED  ·  {self.host_label} Alone", base_text,
            f"{self.th.dim('Host native weights only ·')} {self.th.white(f'{b_spd:.1f} tok/s')} {self.th.dim(f'(TTFT {b_ttft:.0f}ms)')}",
            self.th, accent="dim", width=self.width,
        ), flush=True)
        spd_str = f"{self.last_tok_s:.1f} t/s" if self.last_tok_s > 0 else "1-tok"
        print(render_result_card(
            tag, loom_text,
            f"{self.th.gold(spd_str)} {self.th.dim(f'(TTFT {self.last_ttft_ms:.0f}ms)')} {self.th.dim('│')} {self.th.cyan(f'RAM {act_gb:.2f}G')} {self.th.dim(f'(pk {pk_gb:.2f}G)')} {self.th.dim('│')} {self.th.dim(f'Swap {m_ms:.0f}ms · k={u_k}')}",
            self.th, accent=accent, width=self.width,
        ), flush=True)
        return {"base": base_text, "loom": loom_text, "tok_s": self.last_tok_s, "ttft_ms": self.last_ttft_ms, "ram_gb": act_gb, "is_ctrl": self.ctrl_mode}

    def run_demo(self, *, pace_s: float = 1.4) -> list[dict[str, Any]]:
        missing_slots = [self.slot_by_key[k].domain_id for k in CHIMERA_KEYS if not self.slot_by_key[k].available]
        sw_missing_ctrl = self.slot_by_key["1"].available and not self.slot_by_key["1"].has_ctrl
        if missing_slots or sw_missing_ctrl:
            msg = []
            if missing_slots:
                msg.append(f"missing Chimera demo cartridges: {', '.join(missing_slots)}")
            if sw_missing_ctrl:
                msg.append("missing swahili_vocab .ctrl random control")
            raise SystemExit(
                f"Cannot run full 5-act demo ({'; '.join(msg)}).\n"
                "Run `loom pull --bundle chimera` first, or use `loom console` interactively with your installed cartridges."
            )
        by_id = {p.id: p for p in SHOWCASE_PROMPTS}
        acts: list[tuple[str, Sequence[str], bool, ShowcasePrompt]] = [
            ("Act 1 · Snap Swahili", ("1",), False, by_id["swahili_fish"]),
            ("Act 2 · Random Ctrl", ("1",), True, by_id["swahili_fish"]),
            ("Act 3 · Swap Kanji", ("3",), False, by_id["kanji_library"]),
            ("Act 4 · Swap Music", ("6",), False, by_id["music_tritone"]),
            ("Act 5A · 8x Py+Swah", CHIMERA_KEYS, False, by_id["chimera_py_sw"]),
            ("Act 5B · 8x 4-Lang", CHIMERA_KEYS, False, by_id["chimera_4lang"]),
        ]
        receipt: list[dict[str, Any]] = []
        for act_name, keys, is_ctrl, pr in acts:
            clear_screen(self.th)
            self.set_slots(keys, ctrl_mode=is_ctrl)
            print(self.render_header(suggested=pr), flush=True)
            res = self.run_comparison(f"{act_name}  ({pr.title})", pr.prompt, max_tokens=pr.max_tokens, stop_nl=pr.stop_nl, note=pr.note)
            receipt.append({"act": act_name, **res})
            if pace_s > 0:
                time.sleep(pace_s)
        _, peak_gb = self._ram_gb()
        print("\n" + render_demo_receipt(receipt, peak_gb, self.th, width=self.width), flush=True)
        return receipt

    def run_interactive(self) -> None:
        self.set_slots(("1",), ctrl_mode=False)
        while True:
            clear_screen(self.th)
            sug = recommend_prompt(self.active_keys)
            print(self.render_header(suggested=sug), flush=True)
            sys.stdout.write(self.th.dim("\nPress key [1-9,M,A,0,R,P,T,Enter,Q]: "))
            sys.stdout.flush()
            ch = _read_single_key()
            low = ch.lower()
            if low == "q":
                print("\n" + self.th.cyan("Unmounting cartridges and exiting Loom Console."))
                self.rt.unmount(keep_l00_forge=True)
                return
            if ch in ("\r", "\n"):
                self.run_comparison(sug.title, sug.prompt, max_tokens=sug.max_tokens, stop_nl=sug.stop_nl, note=sug.note)
                sys.stdout.write(self.th.dim("\nPress any key to return to Cartridge Deck..."))
                sys.stdout.flush()
                _read_single_key()
            elif low in self.slot_by_key:
                self.toggle_slot(low)
            elif low == "a":
                self.set_slots(CHIMERA_KEYS, ctrl_mode=False)
            elif low == "0":
                self.set_slots((), ctrl_mode=False)
            elif low == "r":
                self.ctrl_mode = not self.ctrl_mode
                try:
                    self._sync_mounts()
                except RuntimeError as exc:
                    print("\n" + self.th.red(f"⚠ {exc}"), flush=True)
                    time.sleep(1.8)
            elif low == "p":
                self._preset_menu()
            elif low == "t":
                self._custom_prompt_flow()

    def _preset_menu(self) -> None:
        print("\n" + self.th.cyan("Showcase Presets:"))
        for i, p in enumerate(SHOWCASE_PROMPTS, start=1):
            req = ",".join(k.upper() for k in p.required_keys)
            print(f"  {self.th.white(f'[{i:2d}]')} {p.title} {self.th.dim(f'(slots: {req})')}")
        try:
            raw = input(self.th.gold("Pick preset # (blank cancels): ")).strip()
        except EOFError:
            return
        if raw.isdigit() and 1 <= int(raw) <= len(SHOWCASE_PROMPTS):
            pr = SHOWCASE_PROMPTS[int(raw) - 1]
            if not set(pr.required_keys).issubset(set(self.active_keys)):
                self.set_slots(pr.required_keys, ctrl_mode=self.ctrl_mode)
            self.run_comparison(pr.title, pr.prompt, max_tokens=pr.max_tokens, stop_nl=pr.stop_nl, note=pr.note)
            input(self.th.dim("\nPress Enter to return to Cartridge Deck..."))

    def _custom_prompt_flow(self) -> None:
        print("\n" + self.th.gold("Type prompt (use \\n for newlines; blank cancels):"))
        try:
            raw = input("> ")
        except EOFError:
            return
        if raw.strip():
            self.run_comparison("Custom Prompt", raw.replace("\\n", "\n"), max_tokens=32, stop_nl=False)
            input(self.th.dim("\nPress Enter to return to Cartridge Deck..."))
