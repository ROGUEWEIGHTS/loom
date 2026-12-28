# Depends on: __future__, dataclasses, re, typing.
# Provides: Pure-CPU Charter-compliant zero-shot scenario specs (`DemoAct`, `DemoPreset`, `TINY_35B_PRESET`, `HEADLINE_397B_PRESET`, `get_demo_preset`, `check_expected`, `build_mock_traces`) for both Tiny (4B + 35B OS) and Headline (4B/9B + 397B OS) `loom demo coprocessor` reels.
"""Zero-shot, Charter-compliant scenario specs and pure-CPU verification for `loom demo coprocessor`."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from loom.runtime.demo_ui import TokenTrace


@dataclass(frozen=True)
class DemoAct:
    id: str
    short_name: str
    headline: str
    subline: str
    domain_candidates: tuple[str, ...]
    ctrl_candidates: tuple[str, ...]
    prompt: str
    expected_patterns: tuple[str, ...]
    expected_label: str
    mode: str = "specialist"  # "iq_baseline" | "specialist" | "iq_retention"
    use_chat_template: bool = True
    max_tokens: int = 28
    mock_host: str = ""
    mock_ctrl: str = ""
    mock_loom: str = ""
    mock_spike_words: tuple[str, ...] = ()
    mock_peak_kl: float = 3.8


@dataclass(frozen=True)
class DemoPreset:
    key: str
    aliases: tuple[str, ...]
    title: str
    arch: str  # "qwen4" | "qwen35"
    default_host: str
    donor_label: str
    donor_ratio_label: str
    total_experts: int
    glue_label: str
    acts: tuple[DemoAct, ...]


TINY_35B_PRESET = DemoPreset(
    key="35b",
    aliases=("tiny", "35b", "qwen4"),
    title="LOOM CO-PROCESSOR · 4B + 35B OS",
    arch="qwen4",
    default_host="qwen35_4b",
    donor_label="Qwen4-35B-A3B",
    donor_ratio_label="2.84 GB = 6.3% of 35B MoE",
    total_experts=9216,
    glue_label="Base-Glue",
    acts=(
        DemoAct(
            id="iq_baseline",
            short_name="Host IQ",
            headline="ACT 1 · INTACT 4B HOST BASELINE",
            subline="Small local model handles general arithmetic cleanly on its own",
            domain_candidates=(),
            ctrl_candidates=(),
            prompt="What is 47 * 83? Reply with only the integer.",
            expected_patterns=(r"\b3901\b",),
            expected_label="3901",
            mode="iq_baseline",
            use_chat_template=True,
            max_tokens=16,
            mock_host="3901",
            mock_loom="3901",
            mock_peak_kl=0.3,
        ),
        DemoAct(
            id="spec_swahili",
            short_name="Swahili",
            headline="ACT 2 · UNPLUGGED FAILS → SWAHILI CARTRIDGE NAILS IT",
            subline="Zero fine-tuning, zero RAG — watch the exact KL-surge override",
            domain_candidates=("swahili_vocab",),
            ctrl_candidates=("tarot_arcana", "rna_codons", "finnish_vocab", "welsh_vocab"),
            prompt="What is the Swahili word for 'elephant'? Reply with ONLY the single word.",
            expected_patterns=(r"\b(ndovu|tembo)\b",),
            expected_label="ndovu / tembo",
            mode="specialist",
            use_chat_template=True,
            max_tokens=16,
            mock_host="paka",
            mock_ctrl="paka",
            mock_loom="ndovu",
            mock_spike_words=("ndovu",),
            mock_peak_kl=4.12,
        ),
        DemoAct(
            id="spec_welsh",
            short_name="Welsh Swap",
            headline="ACT 3 · LIVE HOT-SWAP → WELSH CARTRIDGE",
            subline="Zero host reload — swap domain circuits in milliseconds",
            domain_candidates=("welsh_vocab", "finnish_vocab"),
            ctrl_candidates=("rna_codons", "tarot_arcana", "swahili_vocab"),
            prompt="In Welsh, what is the exact word for 'hospital'? Reply with just the word.",
            expected_patterns=(r"\bysbyty\b",),
            expected_label="ysbyty",
            mode="specialist",
            use_chat_template=True,
            max_tokens=16,
            mock_host="hosbital",
            mock_ctrl="hosbital",
            mock_loom="ysbyty",
            mock_spike_words=("ysbyty",),
            mock_peak_kl=3.45,
        ),
        DemoAct(
            id="iq_retention",
            short_name="0 Regressions",
            headline="ACT 4 · ZERO CATASTROPHIC FORGETTING CHECK",
            subline="Cart stays mounted — Aitchison gate preserves host math",
            domain_candidates=(),
            ctrl_candidates=(),
            prompt="What is 17 * 23? Reply with only the integer.",
            expected_patterns=(r"\b391\b",),
            expected_label="391",
            mode="iq_retention",
            use_chat_template=True,
            max_tokens=16,
            mock_host="391",
            mock_loom="391",
            mock_peak_kl=0.28,
        ),
    ),
)

# Alternate Finnish Act 3 used automatically when `welsh_vocab` is absent (e.g. `loom pull --bundle scry`)
FINNISH_FALLBACK_ACT = DemoAct(
    id="spec_finnish",
    short_name="Finnish Swap",
    headline="ACT 3 · LIVE HOT-SWAP → FINNISH CARTRIDGE",
    subline="Zero host reload — swap domain circuits in milliseconds",
    domain_candidates=("finnish_vocab",),
    ctrl_candidates=("swahili_vocab", "sql_patterns", "arabic_vocab"),
    prompt="In Finnish, what is the exact word for 'hospital'? Reply with just the word.",
    expected_patterns=(r"\bsairaala\b",),
    expected_label="sairaala",
    mode="specialist",
    use_chat_template=True,
    max_tokens=16,
    mock_host="hospitaali",
    mock_ctrl="hospitaali",
    mock_loom="sairaala",
    mock_spike_words=("sairaala",),
    mock_peak_kl=2.95,
)


HEADLINE_397B_PRESET = DemoPreset(
    key="397b",
    aliases=("headline", "397b", "qwen35"),
    title="LOOM CO-PROCESSOR · 4B + 397B FRONTIER OS",
    arch="qwen35",
    default_host="qwen35_4b",
    donor_label="Qwen3.5-397B-A17B",
    donor_ratio_label="5.52 GB = 2.5% of 224 GB 397B",
    total_experts=28672,
    glue_label="Hodge H¹ Glue",
    acts=(
        DemoAct(
            id="iq_baseline",
            short_name="Host IQ",
            headline="ACT 1 · INTACT 4B HOST BASELINE (ZERO PLATO'S KEY)",
            subline="Shared 248K vocab — small local host stays in charge of general reasoning",
            domain_candidates=(),
            ctrl_candidates=(),
            prompt="What is 47 * 83? Reply with only the integer.",
            expected_patterns=(r"\b3901\b",),
            expected_label="3901",
            mode="iq_baseline",
            use_chat_template=True,
            max_tokens=16,
            mock_host="3901",
            mock_loom="3901",
            mock_peak_kl=0.25,
        ),
        DemoAct(
            id="spec_397b_orgchem",
            short_name="397B OrgChem",
            headline="ACT 2 · 397B FRONTIER ORGANIC CHEMISTRY (1.78% EXPERTS)",
            subline="Host fails → Wrong 397B cart still fails → Matched 397B cart fires live",
            domain_candidates=("obscure_pharma_orgchem",),
            ctrl_candidates=("linux_kernel_ebpf_internals", "frontier_ml_math"),
            prompt="The palladium-catalyzed cross-coupling of an aryl halide with an organoboronic acid in the presence of base is the",
            expected_patterns=(r"suzuki",),
            expected_label="Suzuki-Miyaura coupling",
            mode="specialist",
            use_chat_template=False,
            max_tokens=16,
            mock_host="most common method for the synthesis of biaryls in organic chemistry.",
            mock_ctrl="most common method for the synthesis of biaryls in organic chemistry.",
            mock_loom="Suzuki-Miyaura reaction. This reaction is widely used for biaryl synthesis.",
            mock_spike_words=("Suzuki", "Miyaura", "reaction"),
            mock_peak_kl=5.91,
        ),
        DemoAct(
            id="spec_397b_mlmath",
            short_name="397B ML Math",
            headline="ACT 3 · LIVE HOT-SWAP → 397B FRONTIER ML MATH",
            subline="Hodge H¹ Base-Glue stays pinned — hot-swap 512 frontier experts live",
            domain_candidates=("frontier_ml_math",),
            ctrl_candidates=("obscure_pharma_orgchem", "linux_kernel_ebpf_internals"),
            prompt="Expressing the k-th eigenvalue of a symmetric matrix as a min-max of Rayleigh quotients over subspaces is the",
            expected_patterns=(r"courant[- ]fischer",),
            expected_label="Courant-Fischer theorem",
            mode="specialist",
            use_chat_template=False,
            max_tokens=20,
            mock_host="standard approach. However, this formulation is not always optimal for large matrices.",
            mock_ctrl="standard approach. However, this formulation is not always optimal for large matrices.",
            mock_loom="Courant-Fischer theorem. The Courant-Fischer min-max principle characterizes eigenvalues.",
            mock_spike_words=("Courant", "-Fischer", "theorem"),
            mock_peak_kl=4.88,
        ),
        DemoAct(
            id="spec_397b_linux",
            short_name="397B Linux",
            headline="ACT 4 · LIVE HOT-SWAP → 397B LINUX KERNEL / eBPF",
            subline="Third frontier domain on the same 5.52 GB OS — zero full 224 GB download",
            domain_candidates=("linux_kernel_ebpf_internals",),
            ctrl_candidates=("obscure_pharma_orgchem", "frontier_ml_math"),
            prompt="Linux user-space programs monitor filesystem directory and file modification events asynchronously via the kernel API",
            expected_patterns=(r"\binotify\b",),
            expected_label="inotify",
            mode="specialist",
            use_chat_template=False,
            max_tokens=20,
            mock_host=". The kernel API is a set of kernel functions that manage system resources.",
            mock_ctrl=". The kernel API is a set of kernel functions that manage system resources.",
            mock_loom=" `inotify`. The inotify subsystem is a kernel mechanism for filesystem events.",
            mock_spike_words=("inotify",),
            mock_peak_kl=4.35,
        ),
        DemoAct(
            id="iq_retention",
            short_name="0 Regressions",
            headline="ACT 5 · ZERO CATASTROPHIC FORGETTING CHECK",
            subline="397B cart stays mounted — host math stays 100% intact",
            domain_candidates=(),
            ctrl_candidates=(),
            prompt="What is 17 * 23? Reply with only the integer.",
            expected_patterns=(r"\b391\b",),
            expected_label="391",
            mode="iq_retention",
            use_chat_template=True,
            max_tokens=16,
            mock_host="391",
            mock_loom="391",
            mock_peak_kl=0.22,
        ),
    ),
)

DEMO_PRESETS: dict[str, DemoPreset] = {}
for _p in (TINY_35B_PRESET, HEADLINE_397B_PRESET):
    for _alias in _p.aliases:
        DEMO_PRESETS[_alias] = _p


def get_demo_preset(name: str) -> DemoPreset:
    key = name.strip().lower()
    if key not in DEMO_PRESETS:
        raise KeyError(f"Unknown demo preset {name!r}; expected one of: tiny, 35b, headline, 397b")
    return DEMO_PRESETS[key]


def check_expected(text: str, patterns: Sequence[str]) -> bool:
    if not patterns:
        return bool(text.strip())
    low = text.strip().lower()
    return any(re.search(pat, low, flags=re.IGNORECASE) for pat in patterns)


def build_mock_traces(text: str, *, spike_words: Sequence[str] = (), peak_kl: float = 3.5) -> list[TokenTrace]:
    """Split text into word-like token chunks with realistic simulated X-ray telemetry for `--mock`."""
    chunks = re.findall(r"\S+\s*", text) or [text]
    spikes = [w.lower() for w in spike_words if w]
    out: list[TokenTrace] = []
    for ch in chunks:
        low = ch.lower()
        is_hit = any(sw in low for sw in spikes)
        kl = round(peak_kl if is_hit else 0.22, 2)
        out.append(TokenTrace(
            piece=ch,
            kl_surge=kl,
            alpha_eff=0.72 if is_hit else 0.05,
            sha_score=0.04 if is_hit else 0.12,
            sha_action="accept",
            host_p_max=0.18 if is_hit else 0.94,
            overridden=is_hit,
            bypassed=not is_hit,
        ))
    return out
