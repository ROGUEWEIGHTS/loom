# Depends on: __future__, argparse, dataclasses, json, typing.
# Provides: Pure-CPU Host × Core × Mode × Cartridge compatibility matrix (`HOST_PROFILES`, `CORE_PROFILES`, `assess_combo`, `render_compatibility_table`, `add_compat_subcommand`) for `loom compat` and `/v1/loom/cartridges`.
"""Pure-CPU compatibility matrix for Loom Host, Core, Mode, and Cartridge combinations."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from typing import Any


@dataclass(frozen=True)
class HostProfile:
    key: str
    vocab_family: str
    vocab_size: int
    multilingual_prose: bool
    recommended_mode: str
    summary: str


@dataclass(frozen=True)
class CoreProfile:
    arch: str
    donor: str
    vocab_family: str
    vocab_size: int
    core_gb: float
    supported_modes: tuple[str, ...]


HOST_PROFILES: dict[str, HostProfile] = {
    "qwen35_4b": HostProfile(
        key="qwen35_4b", vocab_family="qwen248k", vocab_size=248320, multilingual_prose=True,
        recommended_mode="coprocessor",
        summary="Intact multilingual Instruct host; shared 248K vocab with Qwen4 & Qwen3.5-397B (best all-around chat + math + multilingual).",
    ),
    "dory2_4b": HostProfile(
        key="dory2_4b", vocab_family="dory131k", vocab_size=131072, multilingual_prose=False,
        recommended_mode="coprocessor",
        summary="4-loop recurrent English reasoning host (131K vocab); cross-tokenizer static W_U write-back (great for English facts/STEM/code, term-only for non-English).",
    ),
    "olmo2_1b": HostProfile(
        key="olmo2_1b", vocab_family="olmo100k", vocab_size=100278, multilingual_prose=False,
        recommended_mode="one_way",
        summary="Tiny 0.85 GB Q4 host driving LoomCore one-way; Qwen4's 248K head generates all scripts fluently (4.5-7.3 GB RAM, pruned math).",
    ),
    "gemma3_1b": HostProfile(
        key="gemma3_1b", vocab_family="gemma262k", vocab_size=262144, multilingual_prose=True,
        recommended_mode="one_way",
        summary="BF16 1B host (avoid naive Q4 due to outliers) driving LoomCore one-way across all scripts.",
    ),
    "smollm3_3b": HostProfile(
        key="smollm3_3b", vocab_family="llama128k", vocab_size=128256, multilingual_prose=False,
        recommended_mode="one_way",
        summary="3B host driving LoomCore one-way via full-depth Plato's Key.",
    ),
}

CORE_PROFILES: dict[str, CoreProfile] = {
    "qwen4": CoreProfile(
        arch="qwen4", donor="Qwen4-35B-A3B", vocab_family="qwen248k", vocab_size=248320,
        core_gb=2.84, supported_modes=("one_way", "coprocessor"),
    ),
    "qwen35": CoreProfile(
        arch="qwen35", donor="Qwen3.5-397B-A17B", vocab_family="qwen248k", vocab_size=248320,
        core_gb=5.52, supported_modes=("one_way", "nvme_paged"),
    ),
}

_NON_ENGLISH_TAGS = (
    "swahili", "finnish", "arabic", "kanji", "japanese", "hangul", "korean",
    "greek", "hebrew", "sanskrit", "devanagari", "hindi", "chinese", "french",
    "spanish", "german", "russian", "turkish", "vietnamese", "thai",
)
_CODE_MATH_TAGS = ("python", "rust", "sql", "linux", "x86", "arm", "assembly", "hex", "binary", "mult", "math", "crypto")


def classify_cartridge_domain(domain_id: str) -> str:
    """Classify a cartridge domain into `non_english_language`, `code_math`, or `english_factual`."""
    low = domain_id.lower()
    if any(t in low for t in _NON_ENGLISH_TAGS):
        return "non_english_language"
    if any(t in low for t in _CODE_MATH_TAGS):
        return "code_math"
    return "english_factual"


def assess_combo(
    host_key: str,
    core_arch: str,
    mode: str,
    domain_id: str = "tarot_arcana",
) -> dict[str, Any]:
    """Deterministically evaluate compatibility for a (host, core, mode, cartridge domain) tuple."""
    if host_key not in HOST_PROFILES:
        return {"tier": "unknown", "mechanism": "unknown", "note": f"Unregistered host {host_key!r}."}
    if core_arch not in CORE_PROFILES:
        return {"tier": "unknown", "mechanism": "unknown", "note": f"Unregistered core {core_arch!r}."}

    hp, cp = HOST_PROFILES[host_key], CORE_PROFILES[core_arch]
    dclass = classify_cartridge_domain(domain_id)

    if mode == "one_way":
        tier = "domain_only" if dclass == "code_math" else "full"
        return {
            "tier": tier,
            "mechanism": "one_way_core_head",
            "domain_class": dclass,
            "note": f"Core's own {cp.vocab_size:,}-token head writes output (all scripts fluent; pruned MoE general math/code limited outside mounted domain).",
        }

    if mode == "coprocessor":
        if core_arch != "qwen4":
            return {
                "tier": "experimental",
                "mechanism": "shared_vocab_zero_key_logit" if hp.vocab_family == cp.vocab_family else "unsupported",
                "domain_class": dclass,
                "note": "397B co-processor is research-verified (Qwen3.5-4B zero-key Tarot 0/6->3/6) but not yet default in `loom serve`.",
            }
        if hp.vocab_family == cp.vocab_family:
            return {
                "tier": "full",
                "mechanism": "shared_vocab_contrastive_logit",
                "domain_class": dclass,
                "note": "100% shared 248K vocabulary: full contrastive logit-delta transfer for facts, STEM, code, and multilingual prose.",
            }
        if dclass == "non_english_language" and not hp.multilingual_prose:
            return {
                "tier": "term_only",
                "mechanism": "cross_vocab_static_wu_residual",
                "domain_class": dclass,
                "note": (
                    f"Cross-tokenizer ({hp.vocab_size:,}<->{cp.vocab_size:,}) English-centric host: static W_U write-back "
                    "injects isolated foreign words/terms, not fluent foreign paragraphs. Use --host-model qwen35_4b (coprocessor) or olmo2_1b (one-way) for full foreign prose."
                ),
            }
        return {
            "tier": "full",
            "mechanism": "cross_vocab_static_wu_residual",
            "domain_class": dclass,
            "note": f"Cross-tokenizer ({hp.vocab_size:,}<->{cp.vocab_size:,}) zero-data static W_U residual write-back: strong factual/STEM/code injection with 100% intact host IQ.",
        }

    return {"tier": "unknown", "mechanism": mode, "domain_class": dclass, "note": f"Unknown mode {mode!r}."}


def render_compatibility_table(host_filter: str | None = None) -> str:
    """Render a concise terminal compatibility matrix across supported Host × Core × Mode combos."""
    lines = [
        "Loom Compatibility Matrix (Host × Core × Mode × Cartridge Class)",
        "=" * 94,
        f"{'Host':11s} | {'Core':7s} | {'Mode':11s} | {'Eng/STEM':9s} | {'Code/Math':9s} | {'Foreign Prose':13s} | Mechanism",
        "-" * 94,
    ]
    combos = (
        ("qwen35_4b", "qwen4", "coprocessor"),
        ("dory2_4b", "qwen4", "coprocessor"),
        ("olmo2_1b", "qwen4", "one_way"),
        ("gemma3_1b", "qwen4", "one_way"),
        ("smollm3_3b", "qwen4", "one_way"),
        ("olmo2_1b", "qwen35", "one_way"),
    )
    for hk, ca, md in combos:
        if host_filter and hk != host_filter:
            continue
        r_en = assess_combo(hk, ca, md, "tarot_arcana")
        r_cm = assess_combo(hk, ca, md, "python_unix_cli")
        r_fl = assess_combo(hk, ca, md, "swahili_vocab")
        lines.append(
            f"{hk:11s} | {ca:7s} | {md:11s} | {r_en['tier']:9s} | {r_cm['tier']:9s} | {r_fl['tier']:13s} | {r_en['mechanism']}"
        )
    lines.append("-" * 94)
    lines.append("Rules:")
    lines.append("  1. Cartridges are donor-bound: qwen4 carts mount on LoomCore-v1.1-qwen4-lite; 397B carts mount on LoomCore-Qwen3.5-397B.")
    lines.append("  2. One-way mode uses the Core's own 248K head (all scripts fluent, low RAM, pruned MoE general math).")
    lines.append("  3. Co-processor mode keeps 100% of Host IQ; full foreign prose requires a shared-vocab/multilingual Host (qwen35_4b).")
    return "\n".join(lines)


def add_compat_subcommand(sub: argparse._SubParsersAction) -> None:
    """Register `loom compat` on the root CLI parser."""
    p = sub.add_parser("compat", help="Show Host × Core × Mode × Cartridge compatibility matrix")
    p.add_argument("--host", default=None, choices=sorted(HOST_PROFILES))
    p.add_argument("--domain", default=None, help="Check a specific cartridge domain (e.g. swahili_vocab, tarot_arcana)")
    p.add_argument("--mode", default="coprocessor", choices=("coprocessor", "one_way"))
    p.add_argument("--core-arch", default="qwen4", choices=sorted(CORE_PROFILES))
    p.add_argument("--json", action="store_true")

    def _run(args: argparse.Namespace) -> None:
        if args.domain and args.host:
            res = assess_combo(args.host, args.core_arch, args.mode, args.domain)
            print(json.dumps(res, indent=2) if args.json else f"{args.host} + {args.core_arch} ({args.mode}) + {args.domain} -> {res['tier']} [{res['mechanism']}]\n  {res['note']}")
            return
        if args.json:
            out = {
                "hosts": {k: v.__dict__ for k, v in HOST_PROFILES.items()},
                "cores": {k: v.__dict__ for k, v in CORE_PROFILES.items()},
            }
            print(json.dumps(out, indent=2))
            return
        print(render_compatibility_table(host_filter=args.host))

    p.set_defaults(func=_run)
