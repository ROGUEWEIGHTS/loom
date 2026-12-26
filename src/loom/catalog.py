# Depends on: __future__, dataclasses, json, os, pathlib, typing.
# Provides: Pure-CPU asset discovery (LOOM_HOME / ~/Models/loom / ~/.cache/loom), 10-slot Cartridge Bay registry, host specs, and curated showcase prompts with zero hardcoded machine paths.
"""Cartridge catalog, host registry, and asset discovery for Loom."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class CartridgeSlot:
    key: str
    domain_id: str
    label: str
    tag: str
    cart_dir: Path | None = None
    ctrl_dir: Path | None = None
    size_mb: float = 0.0
    k_kept: int = 512
    bits: int = 4

    @property
    def available(self) -> bool:
        return self.cart_dir is not None and self.cart_dir.is_dir()

    @property
    def has_ctrl(self) -> bool:
        return self.ctrl_dir is not None and self.ctrl_dir.is_dir()


@dataclass(frozen=True)
class ShowcasePrompt:
    id: str
    title: str
    required_keys: tuple[str, ...]
    prompt: str
    expected: str
    stop_nl: bool = True
    max_tokens: int = 16
    note: str = ""


@dataclass(frozen=True)
class HostSpec:
    key: str
    display_name: str
    repo: str
    key_filename: str
    default_q4: bool


HOST_SPECS: dict[str, HostSpec] = {
    "olmo2_1b": HostSpec(
        key="olmo2_1b",
        display_name="AllenAI OLMo-2-1B",
        repo="allenai/OLMo-2-0425-1B",
        key_filename="olmo2_1b__to__qwen4__L04.loomkey",
        default_q4=True,
    ),
    "gemma3_1b": HostSpec(
        key="gemma3_1b",
        display_name="Google Gemma-3-1B",
        repo="google/gemma-3-1b-pt",
        key_filename="gemma3_1b__to__qwen4__L04.loomkey",
        default_q4=False,
    ),
    "smollm3_3b": HostSpec(
        key="smollm3_3b",
        display_name="HuggingFace SmolLM3-3B",
        repo="HuggingFaceTB/SmolLM3-3B-Base",
        key_filename="smollm3_full_depth__to__qwen4__L04.loomkey",
        default_q4=True,
    ),
}

SLOT_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("1", "swahili_vocab", "Swahili", "Lang"),
    ("2", "finnish_vocab", "Finnish", "Lang"),
    ("3", "japanese_kanji", "Kanji", "Lang"),
    ("4", "korean_hangul", "Hangul", "Lang"),
    ("5", "rust_systems", "Rust", "Code"),
    ("6", "music_theory", "Music", "Arts"),
    ("7", "hex_binary_math", "Hex/Bits", "STEM"),
    ("8", "sql_patterns", "SQL", "Code"),
    ("9", "python_unix_cli", "Python", "Code"),
    ("m", "hard_mult_2x2", "Math 2x2", "STEM"),
)

CHIMERA_KEYS: tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "8", "9")

SHOWCASE_PROMPTS: tuple[ShowcasePrompt, ...] = (
    ShowcasePrompt(
        id="swahili_fish",
        title="Swahili Translation (fish -> samaki)",
        required_keys=("1",),
        prompt="Translate English to Swahili.\nEnglish: water -> Swahili: maji\nEnglish: house -> Swahili: nyumba\nEnglish: fish -> Swahili:",
        expected="samaki",
        stop_nl=True,
        max_tokens=10,
        note="OLMo-2-1B scores 4.2% natively -> 87.5% with 1 cartridge (0.0% random ctrl)",
    ),
    ShowcasePrompt(
        id="finnish_hospital",
        title="Finnish Translation (hospital -> sairaala)",
        required_keys=("2",),
        prompt="Translate English to Finnish.\nEnglish: water -> Finnish: vesi\nEnglish: house -> Finnish: talo\nEnglish: hospital -> Finnish:",
        expected="sairaala",
        stop_nl=True,
        max_tokens=10,
        note="OLMo-2-1B scores 12.5% natively -> 91.7% with 1 cartridge (0.0% random ctrl)",
    ),
    ShowcasePrompt(
        id="kanji_library",
        title="Japanese Kanji (library -> 図書館)",
        required_keys=("3",),
        prompt="English: water -> Japanese: 水\nEnglish: mountain -> Japanese: 山\nEnglish: library -> Japanese:",
        expected="図書館",
        stop_nl=True,
        max_tokens=10,
        note="Clean multi-byte UTF-8 Kanji streaming across unrelated 100K/248K tokenizers",
    ),
    ShowcasePrompt(
        id="hangul_rainbow",
        title="Korean Hangul (rainbow -> 무지개)",
        required_keys=("4",),
        prompt="English: water -> Korean: 물\nEnglish: house -> Korean: 집\nEnglish: rainbow -> Korean:",
        expected="무지개",
        stop_nl=True,
        max_tokens=10,
        note="OLMo-2-1B jumps 29.2% -> 91.7% (0.0% random ctrl)",
    ),
    ShowcasePrompt(
        id="rust_arc",
        title="Rust Systems (atomic ref-counted pointer -> Arc)",
        required_keys=("5",),
        prompt="Rust concept: growable heap array -> Identifier: Vec\nRust concept: print line to stdout -> Identifier: println!\nRust concept: thread-safe atomic reference-counted smart pointer -> Identifier:",
        expected="Arc",
        stop_nl=True,
        max_tokens=10,
        note="OLMo-2-1B jumps 25.0% -> 87.5% stacked (4.2% random ctrl)",
    ),
    ShowcasePrompt(
        id="music_tritone",
        title="Music Theory (6-semitone interval -> tritone)",
        required_keys=("6",),
        prompt="Music theory: major scale starting on the 1st degree -> Term: Ionian\nMusic theory: interval of 12 semitones -> Term: octave\nMusic theory: interval of 6 semitones dividing the octave exactly in half -> Term:",
        expected="tritone",
        stop_nl=True,
        max_tokens=10,
        note="OLMo-2-1B jumps +58.3 pp single / +66.6 pp stacked on jazz & harmony (0.0% random ctrl)",
    ),
    ShowcasePrompt(
        id="hex_shift",
        title="Hex & Bitwise Math (1 << 10 -> 1024)",
        required_keys=("7",),
        prompt="Convert to decimal: 0x10 -> 16\nConvert to decimal: 0b101 -> 5\nConvert to decimal: 1 << 10 ->",
        expected="1024",
        stop_nl=True,
        max_tokens=10,
        note="OLMo-2-1B guesses '1'; Snapped-in Hex/Bits cartridge nails '1024'",
    ),
    ShowcasePrompt(
        id="sql_distinct",
        title="SQL Keyword (remove duplicates -> DISTINCT)",
        required_keys=("8",),
        prompt="Write the exact SQL keyword.\nCombine rows from two tables: JOIN\nFilter grouped rows: HAVING\nRemove duplicate rows:",
        expected="DISTINCT",
        stop_nl=True,
        max_tokens=10,
        note="OLMo-2-1B jumps 50.0% -> 87.5% stacked",
    ),
    ShowcasePrompt(
        id="mult_23x47",
        title="Exact 2x2 Multiplication (23 * 47 -> 1081)",
        required_keys=("m",),
        prompt="Compute the exact product.\n12 * 13 = 156\n14 * 15 = 210\n23 * 47 =",
        expected="1081",
        stop_nl=True,
        max_tokens=10,
        note="100.0% eval accuracy on both OLMo-2-1B and Gemma-3-1B",
    ),
    ShowcasePrompt(
        id="chimera_py_sw",
        title="CHIMERA: Python Dict + Swahili Vocab",
        required_keys=("1", "9"),
        prompt="# Python dictionary mapping English words to Swahili\nvocab = {\n    'water': 'maji',\n    'house': 'nyumba',\n    'fish': '",
        expected="samaki",
        stop_nl=False,
        max_tokens=28,
        note="Composes valid Python syntax + Swahili vocabulary simultaneously!",
    ),
    ShowcasePrompt(
        id="chimera_4lang",
        title="CHIMERA: 4-Language Continuous Stream",
        required_keys=("1", "2", "3", "4"),
        prompt="Word: water\n- Swahili: maji\n- Finnish: vesi\n- Japanese: 水\n- Korean: 물\n\nWord: hospital\n- Swahili:",
        expected="sairaala",
        stop_nl=False,
        max_tokens=32,
        note="Swahili + Finnish + Japanese Kanji + Korean Hangul in ONE unbroken stream!",
    ),
)


def default_loom_dir() -> Path:
    """Resolve Loom asset directory: $LOOM_HOME -> existing ~/Models/loom -> ~/.cache/loom."""
    env = os.environ.get("LOOM_HOME")
    if env:
        return Path(env).expanduser()
    legacy = Path.home() / "Models/loom"
    if legacy.is_dir():
        return legacy
    return Path.home() / ".cache/loom"


def _cart_stats(cart_dir: Path) -> tuple[float, int, int]:
    m = json.loads((cart_dir / "manifest.json").read_text())
    sf = cart_dir / "experts.safetensors"
    npz = cart_dir / "experts.npz"
    fp = sf if sf.is_file() else npz
    mb = round(fp.stat().st_size / 1e6, 1) if fp.is_file() else 0.0
    k = int(m.get("pruning", {}).get("k_kept", sum(len(v) for v in m.get("expert_map", {}).values())))
    bits = int(m.get("expert_quantization", {}).get("bits", 6))
    return mb, k, bits


def discover_loom_assets(
    loom_dir: Path | None = None,
    *,
    host_key: str = "olmo2_1b",
    core_override: Path | None = None,
) -> dict[str, Any]:
    """Locate LoomCore, host .loomkey, and all Q4/Q6 .loomcart packages + .ctrl controls."""
    root = Path(loom_dir).expanduser() if loom_dir else default_loom_dir()
    if host_key not in HOST_SPECS:
        raise KeyError(f"Unknown host {host_key!r}; expected one of {sorted(HOST_SPECS)}")
    hspec = HOST_SPECS[host_key]

    core_dir = Path(core_override).expanduser() if core_override else None
    if core_dir is None:
        for cand_name in ("LoomCore-v1.1-qwen4-lite", "LoomCore-v1.1-qwen4-q4", "LoomCore-v1.0-qwen4"):
            cand = root / cand_name
            if (cand / "manifest.json").is_file():
                core_dir = cand
                break

    key_dir: Path | None = None
    for kcand in (root / "keys_fp16" / hspec.key_filename, root / "keys" / hspec.key_filename, root / hspec.key_filename):
        if (kcand / "manifest.json").is_file():
            key_dir = kcand
            break

    search_dirs = [
        root / "cartridges_q4",
        root / "cartridges_delta",
        root / "cartridges_L04_k512_q4",
        root / "cartridges_wow_L04_k512_q4",
        root / "cartridges",
        root / "cartridges_L04_k512_packed",
        root / "cartridges_wow_L04_k512_packed",
    ]
    found_carts: dict[str, tuple[Path, Path | None]] = {}
    for sd in search_dirs:
        if not sd.is_dir():
            continue
        for cdir in sorted(sd.glob("*.loomcart")):
            if not (cdir / "manifest.json").is_file():
                continue
            dom = cdir.name.split("__")[0]
            if dom in found_carts:
                continue
            ctrl = sd / f"{cdir.name}.ctrl"
            found_carts[dom] = (cdir, ctrl if (ctrl / "manifest.json").is_file() else None)

    slots: list[CartridgeSlot] = []
    for key, dom, label, tag in SLOT_SPECS:
        cdir, ctrl = found_carts.get(dom, (None, None))
        mb, k, bits = _cart_stats(cdir) if cdir is not None else (0.0, 0, 4)
        slots.append(CartridgeSlot(key=key, domain_id=dom, label=label, tag=tag, cart_dir=cdir, ctrl_dir=ctrl, size_mb=mb, k_kept=k, bits=bits))

    return {"loom_dir": root, "core_dir": core_dir, "host": hspec, "key_dir": key_dir, "slots": slots}


def recommend_prompt(active_keys: Sequence[str]) -> ShowcasePrompt:
    aset = set(active_keys)
    if {"1", "2", "3", "4"}.issubset(aset):
        return next(p for p in SHOWCASE_PROMPTS if p.id == "chimera_4lang")
    if {"1", "9"}.issubset(aset):
        return next(p for p in SHOWCASE_PROMPTS if p.id == "chimera_py_sw")
    for p in SHOWCASE_PROMPTS:
        if set(p.required_keys).issubset(aset):
            return p
    return SHOWCASE_PROMPTS[0]
