# Depends on: __future__, hashlib, json, pathlib, typing.
# Provides: Pure-CPU manifest schema, SHA-256 verification, cartridge discovery, and asset resolution for custom looped `LoomVResLoop` v1.1–v1.6 release bundles (`Loom-Core-350M-v1.6`, `v1.5`, `v1.4`, `v1.3`, `v1.2`, `150M-v1`).
"""Pure-CPU bundle manifest, SHA-256 verification, and asset discovery for Loom native models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

NATIVE_SCHEMA_VERSION = "1.0"
DEFAULT_HF_NATIVE_REPO = "RogueWeights/Loom-Core-350M-v1.5"
_PACKED_CARTRIDGE_KINDS = frozenset({"dense_fp32", "dense_balsort", "tucker_swiglu", "tucker_1leg", "shared_read_atlas"})

NATIVE_MODEL_ALIASES: dict[str, tuple[str, str]] = {
    "loom-core-350m-v1.6": ("Loom-Core-350M-v1.6", "RogueWeights/Loom-Core-350M-v1.6"),
    "v1.6": ("Loom-Core-350M-v1.6", "RogueWeights/Loom-Core-350M-v1.6"),
    "loom-core-350m-v1.5": ("Loom-Core-350M-v1.5", "RogueWeights/Loom-Core-350M-v1.5"),
    "v1.5": ("Loom-Core-350M-v1.5", "RogueWeights/Loom-Core-350M-v1.5"),
    "loom-core-350m": ("Loom-Core-350M-v1.5", "RogueWeights/Loom-Core-350M-v1.5"),
    "flagship-350m": ("Loom-Core-350M-v1.5", "RogueWeights/Loom-Core-350M-v1.5"),
    "flagship_350m": ("Loom-Core-350M-v1.5", "RogueWeights/Loom-Core-350M-v1.5"),
    "350m": ("Loom-Core-350M-v1.5", "RogueWeights/Loom-Core-350M-v1.5"),
    "loom-core-350m-v1.4": ("Loom-Core-350M-v1.4", "RogueWeights/Loom-Core-350M-v1.4"),
    "v1.4": ("Loom-Core-350M-v1.4", "RogueWeights/Loom-Core-350M-v1.4"),
    "loom-core-350m-v1.3": ("Loom-Core-350M-v1.3", "RogueWeights/Loom-Core-350M-v1.3"),
    "v1.3": ("Loom-Core-350M-v1.3", "RogueWeights/Loom-Core-350M-v1.3"),
    "loom-core-350m-v1.2": ("Loom-Core-350M-v1.2", "RogueWeights/Loom-Core-350M-v1.2"),
    "v1.2": ("Loom-Core-350M-v1.2", "RogueWeights/Loom-Core-350M-v1.2"),
    "loom-core-150m-v1": ("Loom-Core-150M-v1", "RogueWeights/Loom-Core-150M-v1"),
    "loom-core-150m": ("Loom-Core-150M-v1", "RogueWeights/Loom-Core-150M-v1"),
    "flagship-150m": ("Loom-Core-150M-v1", "RogueWeights/Loom-Core-150M-v1"),
    "flagship_150m": ("Loom-Core-150M-v1", "RogueWeights/Loom-Core-150M-v1"),
    "150m": ("Loom-Core-150M-v1", "RogueWeights/Loom-Core-150M-v1"),
}


def resolve_native_model_spec(model_ref: str, *, hf_org: str = "RogueWeights") -> tuple[str, str]:
    """Resolve a short alias (`Loom-Core-150M-v1`, `150m`) or HF repo ID into `(local_name, repo_id)`."""
    raw = str(model_ref).strip()
    key = raw.lower()
    if key in NATIVE_MODEL_ALIASES:
        local_name, default_repo = NATIVE_MODEL_ALIASES[key]
        repo_name = default_repo.split("/", 1)[-1]
        return local_name, f"{hf_org}/{repo_name}"
    if "/" in raw:
        return raw.rsplit("/", 1)[-1], raw
    return raw, f"{hf_org}/{raw}"


def default_native_model_dir(model_ref: str, *, loom_dir: Path | None = None, hf_org: str = "RogueWeights") -> Path:
    """Return canonical `<LOOM_HOME>/native/<model_name>` cache path for a native model alias or repo."""
    from loom.runtime.catalog import default_loom_dir

    local_name, _ = resolve_native_model_spec(model_ref, hf_org=hf_org)
    root = Path(loom_dir).expanduser() if loom_dir is not None else default_loom_dir()
    return root / "native" / local_name


def pull_native_model(
    model_ref: str = "Loom-Core-350M-v1.5",
    *,
    loom_dir: Path | None = None,
    hf_org: str = "RogueWeights",
    geoq4_only: bool = False,
    verify_sha: bool = True,
) -> Path:
    """Download a `loom_native` model bundle (e.g. `Loom-Core-350M-v1.5`) from HF Hub and verify SHA-256."""
    from huggingface_hub import snapshot_download

    _, repo_id = resolve_native_model_spec(model_ref, hf_org=hf_org)
    dst = default_native_model_dir(model_ref, loom_dir=loom_dir, hf_org=hf_org)
    dst.mkdir(parents=True, exist_ok=True)
    ignore = ["weights_fp32.safetensors"] if geoq4_only else None
    snapshot_download(repo_id=repo_id, local_dir=str(dst), ignore_patterns=ignore)
    if verify_sha:
        if not (dst / "manifest.json").is_file():
            raise FileNotFoundError(
                f"Downloaded native bundle {dst} is missing manifest.json; cannot verify SHA-256"
            )
        validate_native_bundle(dst, verify_sha=True, ignore_missing=tuple(ignore or ()))
    return dst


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
    """Discover folded (`cart_*_folded.safetensors`) and packed (sidecar `.json`) native cartridges."""
    if cart_dir is None or not cart_dir.is_dir():
        return {}
    out: dict[str, Path] = {}
    for p in sorted(cart_dir.glob("cart_*_folded.safetensors")):
        name = p.stem.removeprefix("cart_").removesuffix("_folded")
        out[name] = p
    for p in sorted(cart_dir.glob("*.safetensors")):
        meta_p = p.with_suffix(".json")
        if not meta_p.is_file():
            continue
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict) or str(meta.get("kind", "")) not in _PACKED_CARTRIDGE_KINDS:
            continue
        name = p.stem.removeprefix("cart_").removesuffix("_folded")
        out.setdefault(name, p)
    return out


_KNOWN_CONE_KEYS = frozenset({"alu", "logic", "util", "science", "fact"})


def discover_silicon_cone_files(cone_dir: Path | None) -> list[tuple[str, Path]]:
    """Discover all calibrated silicon cone `.npz` files without collapsing duplicate keys."""
    if cone_dir is None or not cone_dir.is_dir():
        return []
    out: list[tuple[str, Path]] = []
    for p in sorted(cone_dir.glob("silicon_*_cone*.npz")):
        key = p.stem.removeprefix("silicon_").split("_cone", 1)[0].strip().lower()
        if key in _KNOWN_CONE_KEYS:
            out.append((key, p))
    return out


def discover_silicon_cones(cone_dir: Path | None) -> dict[str, Path]:
    """Discover calibrated zero-weight loop-0 Silicon Co-Processor cone `.npz` files."""
    return {k: p for k, p in discover_silicon_cone_files(cone_dir)}


def resolve_native_bundle(
    model_path: Path,
    *,
    tokenizer_path: Path | None = None,
    cart_dir: Path | None = None,
    cone_dir: Path | None = None,
    use_geoq4: bool = False,
) -> dict[str, Any]:
    """Resolve weights, config, tokenizer, cartridges, and silicon cones from a bundle or checkpoint."""
    p = Path(model_path).expanduser()
    resolved_weights = p
    resolved_cfg: Path | None = None
    resolved_tok = Path(tokenizer_path).expanduser() if tokenizer_path is not None else None
    resolved_carts = Path(cart_dir).expanduser() if cart_dir is not None else None
    resolved_cones = Path(cone_dir).expanduser() if cone_dir is not None else None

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
        if resolved_cones is None:
            for cand in (p / "cones", p.parent / "cones"):
                if cand.is_dir() and discover_silicon_cones(cand):
                    resolved_cones = cand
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
        if resolved_cones is None:
            for cand in (p.parent / "cones", p.parent.parent / "cones"):
                if cand.is_dir() and discover_silicon_cones(cand):
                    resolved_cones = cand
                    break

    router_cache: Path | None = None
    router_caches: list[Path] = []
    if resolved_carts is not None and resolved_carts.is_dir():
        router_caches = sorted(resolved_carts.glob("router_cache*.npz"))
        if len(router_caches) == 1:
            router_cache = router_caches[0]

    manifest_packs: dict[str, Any] | None = None
    for cand_m in (p / "manifest.json", p.parent / "manifest.json"):
        if cand_m.is_file():
            try:
                m_raw = json.loads(cand_m.read_text(encoding="utf-8"))
                if isinstance(m_raw, dict) and isinstance(m_raw.get("packs"), dict):
                    manifest_packs = m_raw["packs"]
            except (OSError, ValueError):
                pass
            break

    return {
        "weights_path": resolved_weights,
        "config_path": resolved_cfg,
        "tokenizer_path": resolved_tok,
        "cart_dir": resolved_carts,
        "cartridges": discover_native_cartridges(resolved_carts),
        "manifest_packs": manifest_packs,
        "cone_dir": resolved_cones,
        "cones": discover_silicon_cones(resolved_cones),
        "cone_files": discover_silicon_cone_files(resolved_cones),
        "router_cache": router_cache,
        "router_cache_ambiguous": len(router_caches) > 1,
        "is_geoq4": resolved_weights.is_dir() and (resolved_weights / "config_geoq4.json").is_file(),
    }


def write_native_bundle_manifest(
    bundle_dir: Path,
    *,
    model_id: str,
    architecture: str = "LoomVResLoopPlus",
    arch_config: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    packs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Hash all bundle files and write `manifest.json` (`kind='loom_native'`, `schema_version='1.0'`)."""
    root = Path(bundle_dir)
    files_meta: dict[str, dict[str, Any]] = {}
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or fp.name == "manifest.json" or fp.name.startswith("."):
            continue
        rel = fp.relative_to(root).as_posix()
        files_meta[rel] = {"bytes": int(fp.stat().st_size), "sha256": sha256_file(fp)}

    carts = discover_native_cartridges(root / "cartridges") or discover_native_cartridges(root / "carts")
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
    if packs:
        manifest["packs"] = packs
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def validate_native_bundle(
    bundle_dir: Path,
    *,
    verify_sha: bool = True,
    ignore_missing: tuple[str, ...] = (),
) -> dict[str, Any]:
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

    ignored = set(ignore_missing)
    for rel, info in files.items():
        fp = root / rel
        if not fp.is_file():
            if rel in ignored:
                continue
            raise FileNotFoundError(f"Missing bundle file: {rel}")
        actual_bytes = int(fp.stat().st_size)
        if actual_bytes != int(info["bytes"]):
            raise ValueError(f"Byte mismatch for {rel}: expected {info['bytes']}, got {actual_bytes}")
        if verify_sha:
            digest = sha256_file(fp)
            if digest != str(info["sha256"]):
                raise ValueError(f"SHA-256 mismatch for {rel}: expected {info['sha256']}, got {digest}")
    return m
