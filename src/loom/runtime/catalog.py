# Depends on: __future__, dataclasses, json, os, pathlib, typing, numpy.
# Provides: Configurable LOOM_HOME (~/.cache/loom) cartridge/key/core discovery displaying discovery_mechanism truthfully, host specs, zero-shot showcase prompts, and pure-CPU audit helpers (zero-shot scorer & 4-way dissociation summary).
"""Cartridge catalog, LOOM_HOME asset discovery, and pure-CPU audit helpers for Loom."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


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
    discovery_mechanism: str = "unlabeled"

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
    max_tokens: int = 24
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
    "qwen35_4b": HostSpec(
        key="qwen35_4b",
        display_name="Alibaba Qwen3.5-4B",
        repo="Qwen/Qwen3.5-4B",
        key_filename="qwen35_4b__to__qwen4__L04.loomkey",
        default_q4=True,
    ),
    "dory2_4b": HostSpec(
        key="dory2_4b",
        display_name="NVIDIA Dory 2.0 4B (4-Loop)",
        repo="nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
        key_filename="dory2_4b__to__qwen4__L04.loomkey",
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
    ("7", "arabic_vocab", "Arabic", "Lang"),
    ("8", "sql_patterns", "SQL", "Code"),
    ("9", "python_unix_cli", "Python", "Code"),
    ("m", "hard_mult_2x2", "Math 2x2", "STEM"),
)

CHIMERA_KEYS: tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "8", "9")

SHOWCASE_PROMPTS: tuple[ShowcasePrompt, ...] = (
    ShowcasePrompt(
        id="zs_swahili_fish",
        title="Zero-Shot Swahili (fish -> samaki)",
        required_keys=("1",),
        prompt="Translate the English word 'fish' into Swahili in one short sentence:\nAnswer:",
        expected="samaki",
        stop_nl=True,
        max_tokens=24,
        note="True zero-shot (0 few-shot templates)",
    ),
    ShowcasePrompt(
        id="zs_finnish_hospital",
        title="Zero-Shot Finnish (hospital -> sairaala)",
        required_keys=("2",),
        prompt="In Finnish, what is the exact word for 'hospital'?\nAnswer:",
        expected="sairaala",
        stop_nl=True,
        max_tokens=24,
        note="manifold_scry_3d + static Base-Glue beats prompt_rms on zero-shot Finnish",
    ),
    ShowcasePrompt(
        id="kanji_library",
        title="Japanese Kanji (library -> 図書館)",
        required_keys=("3",),
        prompt="What is the Japanese Kanji word for 'library'?\nAnswer:",
        expected="図書館",
        stop_nl=True,
        max_tokens=16,
        note="Clean multi-byte UTF-8 Kanji streaming across unrelated 100K/248K tokenizers",
    ),
    ShowcasePrompt(
        id="hangul_rainbow",
        title="Korean Hangul (rainbow -> 무지개)",
        required_keys=("4",),
        prompt="What is the Korean Hangul word for 'rainbow'?\nAnswer:",
        expected="무지개",
        stop_nl=True,
        max_tokens=16,
        note="Cross-tokenizer Hangul streaming (0.0% random ctrl)",
    ),
    ShowcasePrompt(
        id="zs_rust_arc",
        title="Zero-Shot Rust (Arc<Mutex<T>> vs Rc<RefCell<T>>)",
        required_keys=("5",),
        prompt="In Rust, why should you use Arc<Mutex<T>> instead of Rc<RefCell<T>> when sharing mutable state across threads?\nAnswer:",
        expected="thread",
        stop_nl=False,
        max_tokens=48,
        note="True zero-shot systems explanation",
    ),
    ShowcasePrompt(
        id="zs_music_tritone",
        title="Zero-Shot Music Theory (6 semitones -> tritone)",
        required_keys=("6",),
        prompt="What musical interval spans exactly six semitones and divides the octave in half?\nAnswer:",
        expected="tritone",
        stop_nl=True,
        max_tokens=24,
        note="True zero-shot music theory recall",
    ),
    ShowcasePrompt(
        id="zs_sql_distinct",
        title="Zero-Shot SQL (unique city names -> SELECT DISTINCT)",
        required_keys=("8",),
        prompt="Write a single SQL SELECT query that returns unique city names from a table named customers:\nSELECT",
        expected="DISTINCT",
        stop_nl=True,
        max_tokens=24,
        note="True zero-shot SQL synthesis",
    ),
    ShowcasePrompt(
        id="mult_23x47",
        title="Exact 2x2 Multiplication (23 * 47 -> 1081)",
        required_keys=("m",),
        prompt="Compute the exact product.\n23 * 47 =",
        expected="1081",
        stop_nl=True,
        max_tokens=12,
        note="manifold_scry_3d hits 87.5% vs 25.0% router-only baseline (+62.5 pp)",
    ),
    ShowcasePrompt(
        id="zs_chimera_polyglot",
        title="CHIMERA: Zero-Shot Polyglot Stream",
        required_keys=("1", "2", "3", "4"),
        prompt="Give the translation of 'water' in Swahili, Finnish, Japanese, and Korean on separate bullet points:\n- Swahili:",
        expected="sairaala",
        stop_nl=False,
        max_tokens=40,
        note="Associative union stack across unrelated scripts & families",
    ),
)


def default_loom_dir() -> Path:
    """Resolve Loom asset directory from $LOOM_HOME (default: ~/.cache/loom)."""
    env = os.environ.get("LOOM_HOME")
    return Path(env).expanduser() if env else (Path.home() / ".cache" / "loom")


def _cart_stats(cart_dir: Path) -> tuple[float, int, int, str]:
    m = json.loads((cart_dir / "manifest.json").read_text())
    sf = cart_dir / "experts.safetensors"
    npz = cart_dir / "experts.npz"
    fp = sf if sf.is_file() else npz
    mb = round(fp.stat().st_size / 1e6, 1) if fp.is_file() else 0.0
    k = int(m.get("pruning", {}).get("k_kept", sum(len(v) for v in m.get("expert_map", {}).values())))
    bits = int(m.get("expert_quantization", {}).get("bits", 4))
    mech = str(m.get("discovery_mechanism") or m.get("pruning", {}).get("discovery_mechanism") or "legacy/unlabeled")
    return mb, k, bits, mech


def discover_loom_assets(
    loom_dir: Path | None = None,
    *,
    host_key: str = "olmo2_1b",
    core_override: Path | None = None,
) -> dict[str, Any]:
    """Locate LoomCore, host .loomkey, and all .loomcart packages + .ctrl controls under LOOM_HOME."""
    root = Path(loom_dir).expanduser() if loom_dir else default_loom_dir()
    if host_key not in HOST_SPECS:
        raise KeyError(f"Unknown host {host_key!r}; expected one of {sorted(HOST_SPECS)}")
    hspec = HOST_SPECS[host_key]

    core_dir = Path(core_override).expanduser() if core_override else None
    if core_dir is None:
        for cand_name in ("LoomCore-v1.1-qwen4-lite", "LoomCore-v1.1-qwen4-q4", "LoomCore-v1.0-qwen4", "LoomCore"):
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
        root / "cartridges_scry_q4",
        root / "cartridges_q4",
        root / "cartridges_delta",
        root / "cartridges",
        root / "cartridges_L04_k512_q4",
        root / "cartridges_wow_L04_k512_q4",
    ]
    for extra in sorted(root.glob("cartridges*_q4")):
        if extra.is_dir() and extra not in search_dirs:
            search_dirs.append(extra)
    found_carts: dict[str, tuple[Path, Path | None]] = {}
    all_discovered: list[dict[str, Any]] = []
    for sd in search_dirs:
        if not sd.is_dir():
            continue
        for cdir in sorted(sd.glob("*.loomcart")):
            if not (cdir / "manifest.json").is_file():
                continue
            mb, k, bits, mech = _cart_stats(cdir)
            m = json.loads((cdir / "manifest.json").read_text())
            dom = str(m.get("domain_id") or cdir.name.split("__")[0])
            ctrl = sd / f"{cdir.name}.ctrl"
            has_ctrl = (ctrl / "manifest.json").is_file()
            all_discovered.append({
                "name": cdir.name, "domain_id": dom, "path": str(cdir),
                "size_mb": mb, "k_kept": k, "bits": bits,
                "discovery_mechanism": mech, "has_ctrl": has_ctrl,
            })
            if dom not in found_carts:
                found_carts[dom] = (cdir, ctrl if has_ctrl else None)

    slots: list[CartridgeSlot] = []
    for key, dom, label, tag in SLOT_SPECS:
        cdir, ctrl = found_carts.get(dom, (None, None))
        if cdir is None and key == "7" and "hex_binary_math" in found_carts:
            dom, label, tag = "hex_binary_math", "Hex/Bits", "STEM"
            cdir, ctrl = found_carts[dom]
        mb, k, bits, mech = _cart_stats(cdir) if cdir is not None else (0.0, 0, 4, "not_installed")
        slots.append(CartridgeSlot(
            key=key, domain_id=dom, label=label, tag=tag,
            cart_dir=cdir, ctrl_dir=ctrl, size_mb=mb, k_kept=k, bits=bits, discovery_mechanism=mech,
        ))
    return {
        "loom_dir": root, "core_dir": core_dir, "host": hspec,
        "key_dir": key_dir, "slots": slots, "all_cartridges": all_discovered,
    }


def recommend_prompt(active_keys: Sequence[str]) -> ShowcasePrompt:
    aset = set(active_keys)
    if {"1", "2", "3", "4"}.issubset(aset):
        return next(p for p in SHOWCASE_PROMPTS if p.id == "zs_chimera_polyglot")
    for p in SHOWCASE_PROMPTS:
        if set(p.required_keys).issubset(aset):
            return p
    return SHOWCASE_PROMPTS[0]


def score_zeroshot_item(text: str, must_contain: Sequence[str]) -> dict[str, Any]:
    """Pure-logic scorer checking case-insensitive keyword hits on zero-shot generations."""
    low = text.lower()
    hits = {kw: (kw.lower() in low) for kw in must_contain}
    return {"all_hit": all(hits.values()), "n_hits": sum(hits.values()), "n_req": len(hits), "hits": hits}


def summarize_dissociation(
    host_alone: Mapping[str, float],
    native_loomcore: Mapping[str, float],
    host_plus_loomcore: Mapping[str, float],
    random_ctrl: Mapping[str, float],
) -> dict[str, Any]:
    """Pure-logic 4-way dissociation summary comparing Host Alone, Native LoomCore, Combined, and Random Ctrl."""
    domains = sorted(set(host_alone) & set(native_loomcore) & set(host_plus_loomcore))
    rows = []
    for d in domains:
        h, n, hl, rc = host_alone[d], native_loomcore[d], host_plus_loomcore[d], random_ctrl.get(d, 0.0)
        rows.append({
            "domain": d,
            "host_alone": round(h, 4),
            "native_loomcore_no_host": round(n, 4),
            "host_plus_loomcore": round(hl, 4),
            "random_ctrl": round(rc, 4),
            "lift_over_host": round(hl - h, 4),
            "lift_over_native": round(hl - n, 4),
            "beats_both": bool(hl > h and hl > n),
        })
    avg = lambda k: round(float(np.mean([r[k] for r in rows])), 4) if rows else 0.0
    return {
        "n_domains": len(rows),
        "n_beats_both": sum(1 for r in rows if r["beats_both"]),
        "mean_host_alone": avg("host_alone"),
        "mean_native_loomcore_no_host": avg("native_loomcore_no_host"),
        "mean_host_plus_loomcore": avg("host_plus_loomcore"),
        "mean_random_ctrl": avg("random_ctrl"),
        "rows": rows,
    }
