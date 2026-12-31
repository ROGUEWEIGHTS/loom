# Depends on: __future__, argparse, dataclasses, os, pathlib, typing, loom.pack.schema, loom.runtime.catalog (lazy huggingface_hub).
# Provides: Hugging Face Hub pull for LoomCore, .loomkey host adapters, and scry + legacy Q4 .loomcart cartridges (plus .ctrl controls) with SHA-256 verification and `loom pull` CLI wiring.
"""Hugging Face Hub download and SHA-256 verification for RogueWeights Loom packages."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Sequence

from loom.pack.schema import validate_loomcore, validate_package
from loom.runtime.catalog import HOST_SPECS, SLOT_SPECS, default_loom_dir

DEFAULT_HF_ORG = os.environ.get("LOOM_HF_ORG", "RogueWeights")

LEGACY_CART_TEMPLATE = "{domain_id}__qwen4_35b_biq4triq2__L04__k512.loomcart"

# Published scry cartridges (strict discovery_mechanism: static_scry_3d* / manifold_scry_3d)
SCRY_CARTRIDGE_DIRS: dict[str, str] = {
    "static_base_glue_dc_rwcf": "static_base_glue_dc_rwcf__qwen4_L04.loomcart",
    "swahili_vocab": "swahili_vocab__manifold_scry_3d__L04__k512.loomcart",
    "finnish_vocab": "finnish_vocab__manifold_scry_3d__L04__k512.loomcart",
    "arabic_vocab": "arabic_vocab__manifold_scry_3d__L04__k512.loomcart",
    "python_unix_cli": "python_unix_cli__manifold_scry_3d__L04__k512.loomcart",
    "sql_patterns": "sql_patterns__manifold_scry_3d__L04__k512.loomcart",
    "hard_mult_2x2": "hard_mult_2x2__manifold_scry_3d__L04__k512.loomcart",
    "ai_mech_interp_transformers": "ai_mech_interp_transformers__manifold_scry_3d__L04__k512.loomcart",
    "ml_math_spectral_stats": "ml_math_spectral_stats__manifold_scry_3d__L04__k512.loomcart",
    "gpu_kernels_mlx_triton": "gpu_kernels_mlx_triton__manifold_scry_3d__L04__k512.loomcart",
    "cybersec_exploit_appsec": "cybersec_exploit_appsec__manifold_scry_3d__L04__k512.loomcart",
    "quantum_info_physics": "quantum_info_physics__manifold_scry_3d__L04__k512.loomcart",
    "blind_c16_law_econ_gov": "blind_c16_law_econ_gov__static_scry_3d.loomcart",
    "blind_c10_biochem_bio_med": "blind_c10_biochem_bio_med__static_scry_3d.loomcart",
    "blind_c23_prob_stats_math": "blind_c23_prob_stats_math__static_scry_3d_blind.loomcart",
    "blind_c26_engineering_physics": "blind_c26_engineering_physics__static_scry_3d_blind.loomcart",
    "blind_c18_fiction_film_games": "blind_c18_fiction_film_games__static_scry_3d_blind.loomcart",
}

# Published prompt_rms_baseline comparator cartridges (ship with disjoint .ctrl controls for live [R] toggle)
COMPARATOR_CARTRIDGE_DOMAINS: tuple[str, ...] = (
    "swahili_vocab",
    "finnish_vocab",
    "japanese_kanji",
    "korean_hangul",
    "rust_systems",
    "music_theory",
    "hex_binary_math",
    "sql_patterns",
    "python_unix_cli",
    "hard_mult_2x2",
)
LEGACY_CARTRIDGE_DOMAINS = COMPARATOR_CARTRIDGE_DOMAINS

BUNDLES: dict[str, tuple[str, ...]] = {
    "starter": ("static_base_glue_dc_rwcf", "swahili_vocab"),
    "polyglot": ("swahili_vocab", "finnish_vocab", "japanese_kanji", "korean_hangul"),
    "chimera": (
        "swahili_vocab", "finnish_vocab", "japanese_kanji", "korean_hangul",
        "rust_systems", "music_theory", "sql_patterns", "python_unix_cli",
    ),
    "comparators": COMPARATOR_CARTRIDGE_DOMAINS,
    "all": COMPARATOR_CARTRIDGE_DOMAINS,
    "scry-starter": ("static_base_glue_dc_rwcf", "swahili_vocab"),
    "scry": (
        "static_base_glue_dc_rwcf", "swahili_vocab", "finnish_vocab",
        "arabic_vocab", "python_unix_cli", "sql_patterns", "hard_mult_2x2",
    ),
    "ai-research": (
        "static_base_glue_dc_rwcf", "ai_mech_interp_transformers",
        "ml_math_spectral_stats", "gpu_kernels_mlx_triton",
    ),
    "stem-demos": (
        "static_base_glue_dc_rwcf", "ai_mech_interp_transformers",
        "ml_math_spectral_stats", "gpu_kernels_mlx_triton",
        "cybersec_exploit_appsec", "quantum_info_physics",
    ),
    "blind": (
        "static_base_glue_dc_rwcf", "blind_c16_law_econ_gov",
        "blind_c10_biochem_bio_med", "blind_c23_prob_stats_math",
        "blind_c26_engineering_physics", "blind_c18_fiction_film_games",
    ),
}

_SCRY_ONLY_BUNDLES = frozenset({"starter", "scry-starter", "scry", "ai-research", "stem-demos", "blind"})

_ALIASES: dict[str, str] = {
    "hex": "hex_binary_math",
    "math": "hard_mult_2x2",
    "math 2x2": "hard_mult_2x2",
    "base-glue": "static_base_glue_dc_rwcf",
    "base_glue": "static_base_glue_dc_rwcf",
    "glue": "static_base_glue_dc_rwcf",
    "ai-interp": "ai_mech_interp_transformers",
    "mech-interp": "ai_mech_interp_transformers",
    "ml-math": "ml_math_spectral_stats",
    "gpu-kernels": "gpu_kernels_mlx_triton",
    "triton": "gpu_kernels_mlx_triton",
    "cybersec": "cybersec_exploit_appsec",
    "security": "cybersec_exploit_appsec",
    "quantum": "quantum_info_physics",
    "blind_c16": "blind_c16_law_econ_gov",
    "blind-c16": "blind_c16_law_econ_gov",
    "blind_c10": "blind_c10_biochem_bio_med",
    "blind-c10": "blind_c10_biochem_bio_med",
    "blind_c23": "blind_c23_prob_stats_math",
    "blind-c23": "blind_c23_prob_stats_math",
    "blind_c26": "blind_c26_engineering_physics",
    "blind-c26": "blind_c26_engineering_physics",
    "blind_c18": "blind_c18_fiction_film_games",
    "blind-c18": "blind_c18_fiction_film_games",
}


@dataclass(frozen=True)
class CartridgePullSpec:
    domain_id: str
    remote_dir: str
    local_subdir: str
    is_scry: bool
    has_ctrl: bool


def _resolve_token_domains(items: Sequence[str]) -> tuple[list[str], bool]:
    by_key = {k.lower(): dom for k, dom, _, _ in SLOT_SPECS}
    by_label = {lbl.lower(): dom for _, dom, lbl, _ in SLOT_SPECS}
    valid = set(LEGACY_CARTRIDGE_DOMAINS) | set(SCRY_CARTRIDGE_DIRS)

    domains: list[str] = []
    force_scry = False
    for raw in items:
        tok = raw.strip().lower()
        if tok in BUNDLES:
            domains.extend(BUNDLES[tok])
            if tok in _SCRY_ONLY_BUNDLES:
                force_scry = True
        elif tok in by_key:
            domains.append(by_key[tok])
        elif tok in by_label:
            domains.append(by_label[tok])
        elif tok in _ALIASES:
            domains.append(_ALIASES[tok])
        elif tok in valid:
            domains.append(tok)
        else:
            raise KeyError(
                f"Unknown cartridge or bundle {raw!r}; bundles={sorted(BUNDLES)}, "
                f"domains={sorted(valid)}"
            )
    return list(dict.fromkeys(domains)), force_scry


def resolve_cartridge_specs(items: Sequence[str], *, prefer_scry: bool = False) -> list[CartridgePullSpec]:
    """Expand cartridge names, slot keys, or bundle names into concrete HF pull specs."""
    domains, bundle_scry = _resolve_token_domains(items)
    use_scry = prefer_scry or bundle_scry
    legacy_set = set(LEGACY_CARTRIDGE_DOMAINS)
    specs: list[CartridgePullSpec] = []
    for dom in domains:
        in_scry = dom in SCRY_CARTRIDGE_DIRS
        in_legacy = dom in legacy_set
        if in_scry and (use_scry or not in_legacy):
            specs.append(CartridgePullSpec(
                domain_id=dom,
                remote_dir=SCRY_CARTRIDGE_DIRS[dom],
                local_subdir="cartridges_scry_q4",
                is_scry=True,
                has_ctrl=False,
            ))
        else:
            specs.append(CartridgePullSpec(
                domain_id=dom,
                remote_dir=LEGACY_CART_TEMPLATE.format(domain_id=dom),
                local_subdir="cartridges_q4",
                is_scry=False,
                has_ctrl=True,
            ))
    return specs


def pull_core(
    *,
    variant: str = "lite",
    loom_dir: Path | None = None,
    hf_org: str = DEFAULT_HF_ORG,
    verify_sha: bool = True,
) -> Path:
    """Download LoomCore from Hugging Face Hub into LOOM_HOME and verify SHA-256 digests."""
    from huggingface_hub import snapshot_download

    if variant != "lite":
        raise ValueError(f"Unknown LoomCore variant {variant!r}; supported published variants: ('lite',)")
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
    prefer_scry: bool = False,
    include_controls: bool = True,
    loom_dir: Path | None = None,
    hf_org: str = DEFAULT_HF_ORG,
    verify_sha: bool = True,
) -> list[Path]:
    """Download Q4 .loomcart/ packages (and optional disjoint .ctrl controls) and verify SHA-256."""
    from huggingface_hub import snapshot_download

    specs = resolve_cartridge_specs(names, prefer_scry=prefer_scry)
    root = Path(loom_dir).expanduser() if loom_dir else default_loom_dir()
    repo_id = f"{hf_org}/loom-cartridges-qwen4-q4"

    by_subdir: dict[str, list[CartridgePullSpec]] = {}
    for sp in specs:
        by_subdir.setdefault(sp.local_subdir, []).append(sp)

    out_paths: list[Path] = []
    for subdir, group in by_subdir.items():
        dst_root = root / subdir
        dst_root.mkdir(parents=True, exist_ok=True)
        patterns: list[str] = []
        for sp in group:
            patterns.append(f"{sp.remote_dir}/*")
            if include_controls and sp.has_ctrl:
                patterns.append(f"{sp.remote_dir}.ctrl/*")
        snapshot_download(repo_id=repo_id, local_dir=str(dst_root), allow_patterns=patterns)

        for sp in group:
            cp = dst_root / sp.remote_dir
            if verify_sha:
                validate_package(cp, strict_mechanism=True)
                ctrl = dst_root / f"{sp.remote_dir}.ctrl"
                if include_controls and sp.has_ctrl and ctrl.is_dir():
                    validate_package(ctrl, strict_mechanism=True)
            out_paths.append(cp)
    return out_paths


def ensure_ready(
    *,
    host_key: str = "olmo2_1b",
    bundle: str = "starter",
    prefer_scry: bool = False,
    loom_dir: Path | None = None,
    hf_org: str = DEFAULT_HF_ORG,
    include_controls: bool = True,
) -> dict[str, Any]:
    """Pull missing LoomCore + host .loomkey + cartridge bundle in one call."""
    core_p = pull_core(variant="lite", loom_dir=loom_dir, hf_org=hf_org)
    key_p = pull_key(host_key, loom_dir=loom_dir, hf_org=hf_org)
    carts_p = pull_cartridges(
        [bundle],
        prefer_scry=prefer_scry,
        include_controls=include_controls,
        loom_dir=loom_dir,
        hf_org=hf_org,
    )
    return {"core_dir": core_p, "key_dir": key_p, "cart_dirs": carts_p}


def _cmd_pull(args: argparse.Namespace) -> None:
    import json

    root = args.models_dir or args.loom_dir
    verify = not args.no_verify
    if args.cartridges and all(":" in str(t) for t in args.cartridges):
        from loom.native.registry_schema import resolve_core_abi
        from loom.native.registry_store import pull_registry_item, pull_registry_pack

        abi = resolve_core_abi(getattr(args, "abi", None) or args.model)
        reg = getattr(args, "registry", None)
        out_rows = [
            pull_registry_pack(t.split(":", 1)[1], core_abi=abi, registry=reg, loom_dir=root, hf_org=args.hf_org, verify_sha=verify)
            if t.startswith("pack:")
            else pull_registry_item(t.split(":", 1)[1], core_abi=abi, registry=reg, loom_dir=root, hf_org=args.hf_org, verify_sha=verify)
            for t in args.cartridges
        ]
        if args.json:
            print(json.dumps(out_rows if len(out_rows) > 1 else out_rows[0], indent=2))
        else:
            for r in out_rows:
                lbl = f"pack:{r['pack_id']} ({r['n_files']} files)" if "pack_id" in r else f"{r['id']} ({len(r['files'])} files)"
                print(f"[OK] Registry [{abi}] pulled {lbl} -> {r['registry_dir']}")
        return
    if args.model:
        from loom.native.bundle import discover_native_cartridges, pull_native_model, resolve_native_model_spec

        local_name, repo_id = resolve_native_model_spec(args.model, hf_org=args.hf_org)
        dst = pull_native_model(
            args.model, loom_dir=root, hf_org=args.hf_org, geoq4_only=args.geoq4, verify_sha=verify,
        )
        carts = sorted(discover_native_cartridges(dst / "cartridges").keys())
        if args.json:
            print(json.dumps({
                "model": local_name, "repo_id": repo_id, "path": str(dst),
                "geoq4_only": bool(args.geoq4), "sha256_verified": bool(verify), "cartridges": carts,
            }, indent=2))
            return
        q_note = " (GeoQ4 + cartridges)" if args.geoq4 else " (Full FP32 + GeoQ4 + cartridges)"
        print(f"[OK] Native model {local_name}{q_note} verified at {dst}")
        if carts:
            print(f"[OK] Cartridges ({len(carts)}): {', '.join(carts)}")
        flag = " --geoq4" if args.geoq4 else ""
        print(f"Next: loom native chat --model {local_name}{flag}")
        return

    if not args.skip_core:
        p = pull_core(variant=args.core_variant, loom_dir=root, hf_org=args.hf_org, verify_sha=verify)
        print(f"[OK] LoomCore verified at {p}")
    if not args.skip_key:
        kp = pull_key(args.host, loom_dir=root, hf_org=args.hf_org, verify_sha=verify)
        print(f"[OK] Host .loomkey verified at {kp}")
    targets = list(args.cartridges) if args.cartridges else [args.bundle]
    paths = pull_cartridges(
        targets,
        prefer_scry=args.scry,
        include_controls=not args.no_controls,
        loom_dir=root,
        hf_org=args.hf_org,
        verify_sha=verify,
    )
    for cp in paths:
        note = "scry" if cp.parent.name == "cartridges_scry_q4" else "prompt_rms_baseline comparator"
        print(f"[OK] Cartridge verified ({note}) at {cp}")


def add_pull_subcommand(sub: Any) -> None:
    """Register `loom pull` on the unified CLI subparser."""
    p = sub.add_parser("pull", help="Download Loom-Core-350M-v1.5/v1.6 (--model) or LoomCore/key/cartridge packs from HF Hub")
    p.add_argument("cartridges", nargs="*", help="Cartridge names/slots or bundles (starter, scry, ai-research, stem-demos, blind, polyglot, chimera, comparators)")
    p.add_argument("--model", type=str, default=None, help="Pull a standalone custom native model bundle (e.g. Loom-Core-350M-v1.6, v1.6, v1.5, 350m, v1.4, v1.3, v1.2, or 150m)")
    p.add_argument("--abi", type=str, default=None, help="Target Core ABI for registry pulls (e.g. v1.6, loom-v1.6-asymrad-d1536)")
    p.add_argument("--registry", type=str, default=None, help="Override registry HF repo ID or local mirror directory")
    p.add_argument("--geoq4", action="store_true", help="With --model, download only the compact GeoQ4 weights + cartridges (skip full FP32)")
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON output for agents/scripts")
    p.add_argument("--bundle", default="starter", choices=sorted(BUNDLES))
    p.add_argument("--host", default="olmo2_1b", choices=sorted(HOST_SPECS))
    p.add_argument("--core-variant", default="lite", choices=("lite",))
    p.add_argument("--models-dir", type=Path, default=None, help="Target LOOM_HOME directory (default: ~/.cache/loom)")
    p.add_argument("--loom-dir", type=Path, default=None, help="Alias for --models-dir")
    p.add_argument("--hf-org", default=DEFAULT_HF_ORG)
    p.add_argument("--scry", action="store_true", help="Prefer static_scry_3d/manifold_scry_3d cartridges when available")
    p.add_argument("--skip-core", action="store_true")
    p.add_argument("--skip-key", action="store_true")
    p.add_argument("--no-controls", action="store_true")
    p.add_argument("--no-verify", action="store_true")
    p.set_defaults(func=_cmd_pull)
