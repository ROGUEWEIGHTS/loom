# Depends on: __future__, hashlib, json, pathlib, typing.
# Provides: Pure-CPU manifest schema, SHA-256 verification, cartridge discovery, and asset resolution for custom looped `LoomVResLoopPlus` release bundles (e.g. `Loom-Core-150M-v1`).
"""Pure-CPU bundle manifest, SHA-256 verification, and asset discovery for Loom native models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

NATIVE_SCHEMA_VERSION = "1.0"
DEFAULT_HF_NATIVE_REPO = "RogueWeights/Loom-Core-150M-v1"


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def discover_native_cartridges(cart_dir: Path | None) -> dict[str, Path]:
    """Discover zero-FLOP folded native cartridges (`cart_<name>_folded.safetensors`) in a directory."""
    if cart_dir is None or not cart_dir.is_dir():
        return {}
    out: dict[str, Path] = {}
    for p in sorted(cart_dir.glob("cart_*_folded.safetensors")):
        name = p.stem.removeprefix("cart_").removesuffix("_folded")
        out[name] = p
    return out


def resolve_native_bundle(
    model_path: Path,
    *,
    tokenizer_path: Path | None = None,
    cart_dir: Path | None = None,
    use_geoq4: bool = False,
) -> dict[str, Any]:
    """Resolve weights, config, tokenizer, and cartridge dir from either a bundle dir or raw checkpoint."""
    p = Path(model_path).expanduser()
    resolved_weights = p
    resolved_cfg: Path | None = None
    resolved_tok = Path(tokenizer_path).expanduser() if tokenizer_path is not None else None
    resolved_carts = Path(cart_dir).expanduser() if cart_dir is not None else None

    if p.is_dir():
        if (p / "config_geoq4.json").is_file():
            resolved_weights = p
            resolved_cfg = p / "config_geoq4.json"
        elif use_geoq4 and (p / "geoq4" / "config_geoq4.json").is_file():
            resolved_weights = p / "geoq4"
            resolved_cfg = p / "geoq4" / "config_geoq4.json"
        elif (p / "weights_fp32.safetensors").is_file():
            resolved_weights = p / "weights_fp32.safetensors"
            resolved_cfg = (p / "config.json") if (p / "config.json").is_file() else None
        elif (p / "geoq4" / "config_geoq4.json").is_file():
            resolved_weights = p / "geoq4"
            resolved_cfg = p / "geoq4" / "config_geoq4.json"
        else:
            sfs = sorted(p.glob("*.safetensors"))
            if sfs:
                resolved_weights = sfs[0]
            if (p / "config.json").is_file():
                resolved_cfg = p / "config.json"

        if resolved_tok is None:
            for cand in (p / "tokenizer.json", p.parent / "tokenizer.json"):
                if cand.is_file():
                    resolved_tok = cand
                    break
        if resolved_carts is None:
            for cand in (p / "cartridges", p / "carts", p.parent / "cartridges", p.parent / "carts"):
                if cand.is_dir() and discover_native_cartridges(cand):
                    resolved_carts = cand
                    break
    else:
        if resolved_cfg is None and (p.parent / "config.json").is_file():
            resolved_cfg = p.parent / "config.json"
        if resolved_tok is None:
            for cand in (p.parent / "tokenizer.json", p.parent.parent / "tokenizer.json"):
                if cand.is_file():
                    resolved_tok = cand
                    break
        if resolved_carts is None:
            for cand in (p.parent / "cartridges", p.parent / "carts", p.parent.parent / "carts"):
                if cand.is_dir() and discover_native_cartridges(cand):
                    resolved_carts = cand
                    break

    return {
        "weights_path": resolved_weights,
        "config_path": resolved_cfg,
        "tokenizer_path": resolved_tok,
        "cart_dir": resolved_carts,
        "cartridges": discover_native_cartridges(resolved_carts),
        "is_geoq4": resolved_weights.is_dir() and (resolved_weights / "config_geoq4.json").is_file(),
    }


def write_native_bundle_manifest(
    bundle_dir: Path,
    *,
    model_id: str,
    architecture: str = "LoomVResLoopPlus",
    arch_config: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Hash all bundle files and write `manifest.json` (`kind='loom_native'`, `schema_version='1.0'`)."""
    root = Path(bundle_dir)
    files_meta: dict[str, dict[str, Any]] = {}
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or fp.name == "manifest.json" or fp.name.startswith("."):
            continue
        rel = fp.relative_to(root).as_posix()
        files_meta[rel] = {"bytes": int(fp.stat().st_size), "sha256": sha256_file(fp)}

    carts = discover_native_cartridges(root / "cartridges")
    manifest: dict[str, Any] = {
        "schema_version": NATIVE_SCHEMA_VERSION,
        "kind": "loom_native",
        "model_id": model_id,
        "architecture": architecture,
        "config": arch_config,
        "cartridges": sorted(carts.keys()),
        "metrics": metrics or {},
        "files": files_meta,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def validate_native_bundle(bundle_dir: Path, *, verify_sha: bool = True) -> dict[str, Any]:
    """Validate a `loom_native` release bundle's schema, required assets, and SHA-256 digests."""
    root = Path(bundle_dir)
    mpath = root / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {root}")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    if m.get("kind") != "loom_native":
        raise ValueError(f"Expected kind='loom_native', got {m.get('kind')!r}")
    if str(m.get("schema_version")) != NATIVE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version {m.get('schema_version')!r}")
    files = m.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Manifest contains no files")

    for rel, info in files.items():
        fp = root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing bundle file: {rel}")
        actual_bytes = int(fp.stat().st_size)
        if actual_bytes != int(info["bytes"]):
            raise ValueError(f"Byte mismatch for {rel}: expected {info['bytes']}, got {actual_bytes}")
        if verify_sha:
            digest = sha256_file(fp)
            if digest != str(info["sha256"]):
                raise ValueError(f"SHA-256 mismatch for {rel}: expected {info['sha256']}, got {digest}")
    return m
