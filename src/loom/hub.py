# Depends on: __future__, os, pathlib, typing, huggingface_hub, catalog.py, schema.py.
# Provides: Auto-pull of LoomCore, .loomkey host adapters, and Q4 .loomcart cartridges (plus .ctrl controls) from Hugging Face Hub (rogueweights/*) into LOOM_HOME with mandatory SHA-256 verification.
"""Hugging Face Hub auto-pull and SHA-256 verification for Loom packages."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

from loom.catalog import HOST_SPECS, SLOT_SPECS, default_loom_dir
from loom.schema import validate_loomcore, validate_package

DEFAULT_HF_ORG = os.environ.get("LOOM_HF_ORG", "RogueWeights")
HF_REPOS = {
    "core_lite": f"{DEFAULT_HF_ORG}/loom-core-qwen4-lite",
    "core_q4": f"{DEFAULT_HF_ORG}/loom-core-qwen4-q4",
    "keys": f"{DEFAULT_HF_ORG}/loom-keys-qwen4",
    "cartridges": f"{DEFAULT_HF_ORG}/loom-cartridges-qwen4-q4",
}

CART_FILENAME_TEMPLATE = "{domain_id}__qwen4_35b_biq4triq2__L04__k512.loomcart"

# Convenient starter bundles for `loom pull --bundle ...`
BUNDLES: dict[str, tuple[str, ...]] = {
    "starter": ("swahili_vocab",),
    "polyglot": ("swahili_vocab", "finnish_vocab", "japanese_kanji", "korean_hangul"),
    "chimera": (
        "swahili_vocab", "finnish_vocab", "japanese_kanji", "korean_hangul",
        "rust_systems", "music_theory", "sql_patterns", "python_unix_cli",
    ),
    "all": tuple(dom for _, dom, _, _ in SLOT_SPECS),
}


def resolve_cartridge_names(items: Sequence[str]) -> list[str]:
    """Expand bundle names ('starter', 'chimera', 'all') or slot keys ('1', 'swahili') into domain IDs."""
    by_key = {k: dom for k, dom, _, _ in SLOT_SPECS}
    by_label = {lbl.lower(): dom for _, dom, lbl, _ in SLOT_SPECS}
    aliases = {"hex": "hex_binary_math", "math": "hard_mult_2x2"}
    valid_doms = {dom for _, dom, _, _ in SLOT_SPECS}

    out: list[str] = []
    for raw in items:
        tok = raw.strip().lower()
        if tok in BUNDLES:
            out.extend(BUNDLES[tok])
        elif tok in by_key:
            out.append(by_key[tok])
        elif tok in by_label:
            out.append(by_label[tok])
        elif tok in aliases:
            out.append(aliases[tok])
        elif tok in valid_doms:
            out.append(tok)
        else:
            raise KeyError(f"Unknown cartridge or bundle {raw!r}; bundles={sorted(BUNDLES)}, domains={sorted(valid_doms)}")
    return list(dict.fromkeys(out))


def pull_core(
    *,
    variant: str = "lite",
    loom_dir: Path | None = None,
    hf_org: str = DEFAULT_HF_ORG,
    verify_sha: bool = True,
) -> Path:
    """Download LoomCore from Hugging Face Hub into LOOM_HOME and verify SHA-256 digests."""
    from huggingface_hub import snapshot_download

    if variant not in ("lite", "q4"):
        raise ValueError(f"Unknown LoomCore variant {variant!r}; expected 'lite' or 'q4'")
    root = Path(loom_dir).expanduser() if loom_dir else default_loom_dir()
    repo_id = f"{hf_org}/loom-core-qwen4-{variant}"
    dst = root / f"LoomCore-v1.1-qwen4-{variant}"
    dst.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=str(dst))
    if verify_sha:
        validate_loomcore(dst)
    return dst


def pull_key(
    host_key: str = "olmo2_1b",
    *,
    loom_dir: Path | None = None,
    hf_org: str = DEFAULT_HF_ORG,
    verify_sha: bool = True,
) -> Path:
    """Download a compact scaled-FP16 .loomkey/ adapter from Hugging Face Hub and verify SHA-256."""
    from huggingface_hub import snapshot_download

    if host_key not in HOST_SPECS:
        raise KeyError(f"Unknown host {host_key!r}; supported={sorted(HOST_SPECS)}")
    hspec = HOST_SPECS[host_key]
    root = Path(loom_dir).expanduser() if loom_dir else default_loom_dir()
    keys_root = root / "keys_fp16"
    keys_root.mkdir(parents=True, exist_ok=True)
    repo_id = f"{hf_org}/loom-keys-qwen4"
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(keys_root),
        allow_patterns=[f"{hspec.key_filename}/*"],
    )
    dst = keys_root / hspec.key_filename
    if verify_sha:
        validate_package(dst)
    return dst


def pull_cartridges(
    names: Sequence[str],
    *,
    include_controls: bool = True,
    loom_dir: Path | None = None,
    hf_org: str = DEFAULT_HF_ORG,
    verify_sha: bool = True,
) -> list[Path]:
    """Download one or more Q4 .loomcart/ packages (and optional disjoint .ctrl controls) and verify SHA-256."""
    from huggingface_hub import snapshot_download

    doms = resolve_cartridge_names(names)
    root = Path(loom_dir).expanduser() if loom_dir else default_loom_dir()
    carts_root = root / "cartridges_q4"
    carts_root.mkdir(parents=True, exist_ok=True)
    repo_id = f"{hf_org}/loom-cartridges-qwen4-q4"

    patterns: list[str] = []
    out_paths: list[Path] = []
    for dom in doms:
        cname = CART_FILENAME_TEMPLATE.format(domain_id=dom)
        patterns.append(f"{cname}/*")
        out_paths.append(carts_root / cname)
        if include_controls:
            patterns.append(f"{cname}.ctrl/*")

    snapshot_download(repo_id=repo_id, local_dir=str(carts_root), allow_patterns=patterns)
    if verify_sha:
        for cp in out_paths:
            validate_package(cp)
            ctrl = cp.parent / f"{cp.name}.ctrl"
            if include_controls and ctrl.is_dir():
                validate_package(ctrl)
    return out_paths


def ensure_ready(
    *,
    host_key: str = "olmo2_1b",
    bundle: str = "starter",
    loom_dir: Path | None = None,
    hf_org: str = DEFAULT_HF_ORG,
    include_controls: bool = True,
) -> dict[str, Any]:
    """Pull missing LoomCore + host .loomkey + cartridge bundle in one clean call."""
    core_p = pull_core(variant="lite", loom_dir=loom_dir, hf_org=hf_org)
    key_p = pull_key(host_key, loom_dir=loom_dir, hf_org=hf_org)
    carts_p = pull_cartridges([bundle], include_controls=include_controls, loom_dir=loom_dir, hf_org=hf_org)
    return {"core_dir": core_p, "key_dir": key_p, "cart_dirs": carts_p}
