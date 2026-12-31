# Depends on: __future__, json, os, pathlib, shutil, typing, loom.native.{bundle,registry_schema,rkey}, loom.runtime.catalog (lazy huggingface_hub).
# Provides: Relocatable per-Core-ABI local registry store (`default_registry_dir`, `load_local_registry_index`, `discover_installed_registry`, `pull_registry_index`, `pull_registry_item`, `pull_registry_pack`, `resolve_rkeys_for_paths`, `merge_bundle_and_registry_assets`) with SHA-256 verification and offline local-source mirroring for `loom pull` and `loom native`.
"""Relocatable per-Core-ABI local store & HF/local pull for Loom plug-ins and 4-organ packs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

from loom.native.bundle import discover_native_cartridges, discover_silicon_cones, sha256_file
from loom.native.registry_schema import (
    DEFAULT_CORE_ABI,
    default_registry_repo,
    pack_v2_to_legacy_entry,
    resolve_core_abi,
    validate_registry_index,
)
from loom.native.rkey import RKeyRecord, extract_cartridge_sketch_np, load_rkey
from loom.runtime.catalog import default_loom_dir


def default_registry_dir(core_abi: str | None = None, *, loom_dir: Path | None = None) -> Path:
    """Return canonical `<LOOM_HOME>/registries/<core_abi>` path (relocatable via $LOOM_HOME)."""
    abi = resolve_core_abi(core_abi)
    root = Path(loom_dir).expanduser() if loom_dir is not None else default_loom_dir()
    return root / "registries" / abi


def default_donor_atlas_path(*, loom_dir: Path | None = None) -> Path:
    """Return canonical `<LOOM_HOME>/donor_atlas/donor_organ_index.json` path."""
    root = Path(loom_dir).expanduser() if loom_dir is not None else default_loom_dir()
    return root / "donor_atlas" / "donor_organ_index.json"


def resolve_registry_source(
    core_abi: str | None = None,
    *,
    registry: str | Path | None = None,
    hf_org: str = "RogueWeights",
) -> str:
    """Resolve remote HF repo ID or local directory path for an ABI registry."""
    if registry is not None and str(registry).strip():
        return str(registry).strip()
    env_reg = os.environ.get("LOOM_REGISTRY_REPO", "").strip()
    if env_reg:
        return env_reg
    return default_registry_repo(core_abi, hf_org=hf_org)


def load_local_registry_index(core_abi: str | None = None, *, loom_dir: Path | None = None) -> dict[str, Any] | None:
    """Load and validate `<LOOM_HOME>/registries/<core_abi>/registry.json` if present."""
    p = default_registry_dir(core_abi, loom_dir=loom_dir) / "registry.json"
    if not p.is_file():
        return None
    return validate_registry_index(json.loads(p.read_text(encoding="utf-8")))


def _fetch_rel_file(source: str, rel_path: str, dst_root: Path, *, expected_sha: str | None = None) -> Path:
    """Fetch one relative file from a local directory mirror or HF Hub repo and verify SHA-256."""
    dst = dst_root / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_path = Path(source).expanduser()
    if src_path.is_dir():
        cand = src_path / rel_path
        if not cand.is_file():
            raise FileNotFoundError(f"Registry source {src_path} missing file {rel_path}")
        if cand.resolve() != dst.resolve():
            shutil.copy2(cand, dst)
    else:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(repo_id=source, filename=rel_path, local_dir=str(dst_root))
        if Path(cached).resolve() != dst.resolve():
            shutil.copy2(cached, dst)
    if expected_sha:
        actual = sha256_file(dst)
        if actual != str(expected_sha):
            raise ValueError(f"SHA-256 mismatch for {rel_path}: expected {expected_sha}, got {actual}")
    return dst


def pull_registry_index(
    core_abi: str | None = None,
    *,
    registry: str | Path | None = None,
    loom_dir: Path | None = None,
    hf_org: str = "RogueWeights",
) -> tuple[dict[str, Any], Path]:
    """Download/sync `registry.json` for `core_abi` into `<LOOM_HOME>/registries/<core_abi>/`."""
    abi = resolve_core_abi(core_abi)
    src = resolve_registry_source(abi, registry=registry, hf_org=hf_org)
    dst_root = default_registry_dir(abi, loom_dir=loom_dir)
    idx_path = _fetch_rel_file(src, "registry.json", dst_root)
    idx = validate_registry_index(json.loads(idx_path.read_text(encoding="utf-8")))
    if idx.get("core_abi") != abi:
        raise ValueError(f"Registry ABI mismatch: requested {abi!r}, index declares {idx.get('core_abi')!r}")
    return idx, dst_root


def _item_rel_files(item_id: str, item: Mapping[str, Any]) -> list[str]:
    files = list(item.get("files") or ())
    if files:
        return [str(f) for f in files]
    organ = str(item.get("organ", "memory_a"))
    if organ == "memory_a":
        return [f"carts/{item_id}.safetensors", f"carts/{item_id}.json"]
    if organ in ("memory_b", "memory_w"):
        return [f"facts/{item_id}.facts.jsonl"]
    if organ == "silicon":
        return [f"cones/silicon_{item_id}_cone.npz"]
    return []


def pull_registry_item(
    item_id: str,
    *,
    core_abi: str | None = None,
    registry: str | Path | None = None,
    loom_dir: Path | None = None,
    hf_org: str = "RogueWeights",
    verify_sha: bool = True,
    include_companion_facts: bool = True,
) -> dict[str, Any]:
    """Pull one plug-in (cart, fact bank, cone, sensory bridge, or overlay) + SHA-256 verify."""
    abi = resolve_core_abi(core_abi)
    src = resolve_registry_source(abi, registry=registry, hf_org=hf_org)
    idx, dst_root = pull_registry_index(abi, registry=src, loom_dir=loom_dir, hf_org=hf_org)
    key = str(item_id).strip()
    if key not in idx["items"]:
        raise KeyError(f"Item {key!r} not found in {abi} registry (available: {sorted(idx['items'])})")
    item = idx["items"][key]
    file_hashes = idx.get("files") or {}
    fetched: list[str] = []
    for rel in _item_rel_files(key, item):
        sha = (file_hashes.get(rel) or {}).get("sha256") if verify_sha else None
        _fetch_rel_file(src, rel, dst_root, expected_sha=sha)
        fetched.append(rel)
    if include_companion_facts:
        comp_fb = ((item.get("lineage") or {}).get("hop3_ir") or {}).get("companion_fact_bank")
        if comp_fb and str(comp_fb) in idx["items"]:
            fb_id = str(comp_fb)
            for rel in _item_rel_files(fb_id, idx["items"][fb_id]):
                sha = (file_hashes.get(rel) or {}).get("sha256") if verify_sha else None
                _fetch_rel_file(src, rel, dst_root, expected_sha=sha)
                fetched.append(rel)
    return {
        "id": key,
        "core_abi": abi,
        "organ": item.get("organ"),
        "species": item.get("species"),
        "registry_dir": str(dst_root),
        "files": fetched,
        "sha256_verified": bool(verify_sha),
    }


def pull_registry_pack(
    pack_id: str,
    *,
    core_abi: str | None = None,
    registry: str | Path | None = None,
    loom_dir: Path | None = None,
    hf_org: str = "RogueWeights",
    verify_sha: bool = True,
) -> dict[str, Any]:
    """Pull a curated 4-Organ Pack (driver + Memory A carts + Memory B fact banks + Silicon cones) atomically."""
    abi = resolve_core_abi(core_abi)
    src = resolve_registry_source(abi, registry=registry, hf_org=hf_org)
    idx, dst_root = pull_registry_index(abi, registry=src, loom_dir=loom_dir, hf_org=hf_org)
    pkey = str(pack_id).strip().lower()
    if pkey not in idx["packs"]:
        raise KeyError(f"Pack {pkey!r} not found in {abi} registry (available: {sorted(idx['packs'])})")
    pack = idx["packs"][pkey]
    file_hashes = idx.get("files") or {}
    pack_rel = f"packs/{pkey}.pack.json"
    if pack_rel in file_hashes:
        _fetch_rel_file(src, pack_rel, dst_root, expected_sha=(file_hashes[pack_rel].get("sha256") if verify_sha else None))

    needed_ids: list[str] = []
    drv = pack.get("driver")
    if isinstance(drv, Mapping) and drv.get("id"):
        needed_ids.append(str(drv["id"]))
    for entry in pack.get("memory_a", ()):
        cid = str(entry["id"]) if isinstance(entry, Mapping) else str(entry)
        if cid not in needed_ids:
            needed_ids.append(cid)
    for fb in pack.get("memory_b", ()):
        if str(fb) in idx["items"] and str(fb) not in needed_ids:
            needed_ids.append(str(fb))
    for sc in pack.get("silicon", ()):
        cone_id = sc if sc in idx["items"] else f"silicon_{sc}"
        if cone_id in idx["items"] and cone_id not in needed_ids:
            needed_ids.append(cone_id)
    for sn in pack.get("sensory", ()):
        if str(sn) in idx["items"] and str(sn) not in needed_ids:
            needed_ids.append(str(sn))

    fetched_files: list[str] = []
    for iid in needed_ids:
        if iid not in idx["items"]:
            continue
        for rel in _item_rel_files(iid, idx["items"][iid]):
            sha = (file_hashes.get(rel) or {}).get("sha256") if verify_sha else None
            _fetch_rel_file(src, rel, dst_root, expected_sha=sha)
            fetched_files.append(rel)

    return {
        "pack_id": pkey,
        "core_abi": abi,
        "registry_dir": str(dst_root),
        "items_pulled": needed_ids,
        "n_files": len(fetched_files),
        "sha256_verified": bool(verify_sha),
    }


def discover_installed_registry(core_abi: str | None = None, *, loom_dir: Path | None = None) -> dict[str, Any]:
    """Discover all locally installed plug-ins, `.rkey.npz` keys, fact banks, cones, and packs for `core_abi`."""
    abi = resolve_core_abi(core_abi)
    root = default_registry_dir(abi, loom_dir=loom_dir)
    idx = load_local_registry_index(abi, loom_dir=loom_dir)
    carts = discover_native_cartridges(root / "carts")
    rkeys = {p.name.removesuffix(".rkey.npz"): p for p in sorted((root / "carts").glob("*.rkey.npz"))} if (root / "carts").is_dir() else {}
    facts: dict[str, Path] = {}
    if (root / "facts").is_dir():
        for p in sorted((root / "facts").glob("*.jsonl")):
            facts[p.name.removesuffix(".facts.jsonl").removesuffix(".jsonl")] = p
    cones = discover_silicon_cones(root / "cones")
    packs: dict[str, dict[str, Any]] = {}
    if idx is not None:
        for pk, pv in (idx.get("packs") or {}).items():
            packs[str(pk).lower()] = dict(pv)
    if (root / "packs").is_dir():
        for pf in sorted((root / "packs").glob("*.pack.json")):
            try:
                pv = json.loads(pf.read_text(encoding="utf-8"))
                packs[str(pv.get("id") or pf.name.removesuffix(".pack.json")).lower()] = pv
            except (OSError, ValueError):
                continue
    return {
        "core_abi": abi,
        "root": root,
        "index": idx,
        "cartridges": carts,
        "rkeys": rkeys,
        "facts": facts,
        "cones": cones,
        "packs": packs,
    }


def infer_core_abi_for_model(model_ref: str | Path, model_path: Path | None = None) -> str:
    """Resolve canonical `core_abi` from a model alias, repo ID, or local bundle `manifest.json`."""
    ref_s = str(model_ref).strip()
    p = Path(model_path).expanduser() if model_path is not None else Path(ref_s).expanduser()
    if p.exists():
        for cand in (p / "manifest.json", p.parent / "manifest.json"):
            if cand.is_file():
                try:
                    m = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(m, dict) and m.get("model_id"):
                        return resolve_core_abi(str(m["model_id"]))
                except (OSError, ValueError):
                    pass
    return resolve_core_abi(ref_s)


def load_pack_fact_banks(deck: Any, model: Any, tok: Any, pack_entry: Mapping[str, Any] | None, facts_map: Mapping[str, Path]) -> int:
    """Load & merge one or more companion Memory B `.facts.jsonl` files declared by a Pack v2 recipe."""
    if not isinstance(pack_entry, Mapping):
        return 0
    fb_paths = [facts_map[str(fid)] for fid in (pack_entry.get("memory_b") or ()) if str(fid) in facts_map]
    if not fb_paths:
        return 0
    from loom.native.silicon_runtime import encode_memory_b_texts

    for fbp in fb_paths:
        for line in fbp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            fact_txt = str(row.get("fact") or row.get("text") or "").strip()
            if fact_txt:
                key = str(row.get("key") or f"{fbp.stem}_{len(deck.fact_cache) + 1}")
                deck.fact_cache.upsert(key, fact_txt, source=str(row.get("source") or fbp.stem))
    bk = encode_memory_b_texts(model, tok, deck.facts, truncate=True)
    return int(model.mount_fact_bank(bk)) if bk is not None else 0


def merge_bundle_and_registry_assets(
    bundle_info: Mapping[str, Any],
    *,
    core_abi: str | None = None,
    loom_dir: Path | None = None,
) -> dict[str, Any]:
    """Merge locally pulled ABI-registry plug-ins and 4-organ packs seamlessly with a native model bundle."""
    reg = discover_installed_registry(core_abi, loom_dir=loom_dir)
    carts = dict(bundle_info.get("cartridges") or {})
    carts.update(reg["cartridges"])
    cones = dict(bundle_info.get("cones") or {})
    cones.update(reg["cones"])
    packs: dict[str, Any] = dict(bundle_info.get("manifest_packs") or {})
    for pk, pv in reg["packs"].items():
        packs[pk] = pack_v2_to_legacy_entry(pv) if int(pv.get("schema", 0)) == 2 else pv
    return {
        "core_abi": reg["core_abi"],
        "registry_root": reg["root"],
        "cartridges": carts,
        "rkeys": reg["rkeys"],
        "facts": reg["facts"],
        "cones": cones,
        "packs": packs,
        "packs_v2": reg["packs"],
        "index": reg["index"],
    }


def resolve_rkeys_for_paths(
    cart_paths: Mapping[str, Path],
    *,
    rkey_paths: Mapping[str, Path] | None = None,
    default_abi: str = DEFAULT_CORE_ABI,
    r_sketch: int = 16,
) -> list[RKeyRecord]:
    """Load `.rkey.npz` descriptors (or derive pure-CPU sketches on the fly if missing) for compatibility checks."""
    rk_map = rkey_paths or {}
    out: list[RKeyRecord] = []
    for name, cpath in sorted(cart_paths.items()):
        rk_p = rk_map.get(name) or cpath.with_name(f"{cpath.stem}.rkey.npz")
        if rk_p.is_file():
            out.append(load_rkey(rk_p))
            continue
        sk = extract_cartridge_sketch_np(cpath, r_sketch=r_sketch)
        card = None
        if cpath.with_suffix(".json").is_file():
            raw_m = json.loads(cpath.with_suffix(".json").read_text(encoding="utf-8"))
            card = raw_m.get("card") if isinstance(raw_m, dict) else None
        abi = str((card or {}).get("core_abi") or default_abi)
        anchor = str((card or {}).get("chassis_anchor_sha256") or "")
        species = str((card or {}).get("species") or ("driver" if name.startswith("chat") else "skill"))
        style = str(((card or {}).get("routing") or {}).get("corpus_style") or "unspecified")
        out.append(RKeyRecord(
            name=name, core_abi=abi, chassis_anchor_sha256=anchor, species=species, corpus_style=style,
            u_read=sk["u_read"], s_read=sk["s_read"], u_write=sk["u_write"], s_write=sk["s_write"],
        ))
    return out
