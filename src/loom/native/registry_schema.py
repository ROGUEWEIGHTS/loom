# Depends on: __future__, json, pathlib, typing.
# Provides: Pure-CPU canonical Loom nomenclature, Core ABI registry map, Cartridge Card v2 (4-hop cryptographic lineage + C1-C4 completeness + Charter mechanism validation), 4-Organ Pack v2 recipes, and per-Core-ABI Registry schema (`CORE_ABI_SPECS`, `build_cartridge_card`, `validate_cartridge_card`, `read_cartridge_card`, `format_lineage_tree`, `build_pack_recipe`, `validate_pack_recipe`, `build_registry_index`, `validate_registry_index`, `search_registry`).
"""Pure-CPU Cartridge Card v2 (4-hop lineage), 4-Organ Pack v2, and per-Core-ABI Registry schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

CARD_SCHEMA_VERSION = 2
PACK_SCHEMA_VERSION = 2
REGISTRY_SCHEMA_VERSION = 1

ORGAN_KINDS: frozenset[str] = frozenset({"sensory", "memory_b", "memory_w", "memory_a", "silicon", "overlay"})
MEMORY_A_SPECIES: frozenset[str] = frozenset({"driver", "skill", "knowledge", "broad", "atlas"})

# Canonical Core OS ABI map: model alias -> immutable core_abi + default HF registry repo
CORE_ABI_SPECS: dict[str, dict[str, Any]] = {
    "loom-v1.6-asymrad-d1536": {
        "model_alias": "v1.6",
        "model_repo": "RogueWeights/Loom-Core-350M-v1.6",
        "registry_repo": "RogueWeights/loom-registry-v1.6",
        "architecture": "LoomVResLoopV15AsymRad",
        "d_model": 1536,
        "vocab_size": 32768,
        "default_pack": "full",
    },
    "loom-v1.5-asymrad-d1536": {
        "model_alias": "v1.5",
        "model_repo": "RogueWeights/Loom-Core-350M-v1.5",
        "registry_repo": "RogueWeights/loom-registry-v1.5",
        "architecture": "LoomVResLoopV15AsymRad",
        "d_model": 1536,
        "vocab_size": 32768,
        "default_pack": "full",
    },
}

DEFAULT_CORE_ABI = "loom-v1.6-asymrad-d1536"

_ALIAS_TO_ABI: dict[str, str] = {
    "v1.6": "loom-v1.6-asymrad-d1536",
    "loom-core-350m-v1.6": "loom-v1.6-asymrad-d1536",
    "rogueweights/loom-core-350m-v1.6": "loom-v1.6-asymrad-d1536",
    "loom-v1.6-asymrad-d1536": "loom-v1.6-asymrad-d1536",
    "v1.5": "loom-v1.5-asymrad-d1536",
    "loom-core-350m-v1.5": "loom-v1.5-asymrad-d1536",
    "rogueweights/loom-core-350m-v1.5": "loom-v1.5-asymrad-d1536",
    "loom-v1.5-asymrad-d1536": "loom-v1.5-asymrad-d1536",
}

VALID_DISCOVERY_MECHANISMS: frozenset[str] = frozenset({
    "static_scry_3d_dc",
    "static_scry_3d_blind",
    "static_scry_3d_sparse_blind",
    "manifold_scry_3d",
    "wavefront_v2_bf16",
    "wavefront_v2_bf16+hodge_h1",
    "wavefront_v2_q4+http_engram",
    "wavefront_v2_mxfp4",
    "execution_verified_corpus",
    "execution_verified_distillation",
    "curated_chat_sft",
    "synthetic_benchmark_corpus",
    "behavioral_ir_distill",
    "zero_sgd_ridge",
    "zero_sgd_fact_encode",
    "zero_weight_silicon_cone",
    "scry_surgical_overlay",
    "prompt_rms_baseline",
})


def resolve_core_abi(ref: str | None = None) -> str:
    """Resolve a model alias, HF repo ID, or ABI string to a canonical `core_abi` identifier."""
    if not ref:
        return DEFAULT_CORE_ABI
    key = str(ref).strip().lower()
    if key in _ALIAS_TO_ABI:
        return _ALIAS_TO_ABI[key]
    return str(ref).strip()


def default_registry_repo(core_abi: str | None = None, *, hf_org: str = "RogueWeights") -> str:
    """Return the canonical single HF registry repository ID for a given `core_abi`."""
    abi = resolve_core_abi(core_abi)
    spec = CORE_ABI_SPECS.get(abi)
    if spec is not None:
        slug = spec["registry_repo"].split("/", 1)[-1]
        return f"{hf_org}/{slug}"
    return f"{hf_org}/loom-registry-{abi}"


def build_cartridge_card(
    *,
    cart_id: str,
    organ: str,
    species: str,
    core_abi: str,
    chassis_anchor_sha256: str,
    description: str,
    tags: Sequence[str] = (),
    routing: Mapping[str, Any] | None = None,
    hop1_donor: Mapping[str, Any] | None = None,
    hop2_organ: Mapping[str, Any] | None = None,
    hop3_ir: Mapping[str, Any] | None = None,
    hop4_build: Mapping[str, Any] | None = None,
    completeness: Mapping[str, Any] | None = None,
    verification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a validated Cartridge Card v2 payload with 4-hop cryptographic lineage & C1-C4 scorecard."""
    card: dict[str, Any] = {
        "schema": CARD_SCHEMA_VERSION,
        "id": str(cart_id).strip(),
        "organ": str(organ).strip(),
        "species": str(species).strip(),
        "core_abi": resolve_core_abi(core_abi),
        "chassis_anchor_sha256": str(chassis_anchor_sha256).strip(),
        "description": str(description).strip(),
        "tags": sorted({str(t).strip().lower() for t in tags if str(t).strip()}),
        "routing": dict(routing or {}),
        "lineage": {
            "hop1_donor": dict(hop1_donor) if hop1_donor else None,
            "hop2_organ": dict(hop2_organ) if hop2_organ else None,
            "hop3_ir": dict(hop3_ir) if hop3_ir else None,
            "hop4_build": dict(hop4_build or {}),
        },
        "completeness": dict(completeness) if completeness else None,
        "verification": dict(verification or {}),
    }
    validate_cartridge_card(card)
    return card


def validate_cartridge_card(card: Mapping[str, Any], *, strict_mechanism: bool = True) -> dict[str, Any]:
    """Strictly validate a Cartridge Card v2 dictionary (enforcing Charter Truth-in-Naming)."""
    if int(card.get("schema", 0)) != CARD_SCHEMA_VERSION:
        raise ValueError(f"Expected card schema={CARD_SCHEMA_VERSION}, got {card.get('schema')!r}")
    cid = str(card.get("id", "")).strip()
    if not cid:
        raise ValueError("Cartridge card missing non-empty 'id'")
    organ = str(card.get("organ", "")).strip()
    if organ not in ORGAN_KINDS:
        raise ValueError(f"Invalid organ {organ!r} for {cid!r}; expected one of {sorted(ORGAN_KINDS)}")
    species = str(card.get("species", "")).strip()
    if organ == "memory_a" and species not in MEMORY_A_SPECIES:
        raise ValueError(f"Invalid memory_a species {species!r} for {cid!r}; expected {sorted(MEMORY_A_SPECIES)}")
    if not str(card.get("core_abi", "")).strip():
        raise ValueError(f"Cartridge card {cid!r} missing 'core_abi'")
    lineage = card.get("lineage")
    if not isinstance(lineage, Mapping):
        raise ValueError(f"Cartridge card {cid!r} missing 'lineage' mapping")
    hop2 = lineage.get("hop2_organ")
    if isinstance(hop2, Mapping) and strict_mechanism:
        mech = str(hop2.get("mechanism", "")).strip()
        if mech and mech not in VALID_DISCOVERY_MECHANISMS:
            raise ValueError(f"Unrecognized hop2_organ mechanism {mech!r} for {cid!r}")
    if species == "knowledge" and not lineage.get("hop1_donor"):
        raise ValueError(f"Knowledge Cart {cid!r} must record lineage.hop1_donor")
    return dict(card)


def read_cartridge_card(sidecar_path: Path | str) -> dict[str, Any] | None:
    """Read a Cartridge Card v2 from a sidecar `.json` (returning None if legacy sidecar without `card`)."""
    raw = json.loads(Path(sidecar_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("card"), dict):
        return validate_cartridge_card(raw["card"], strict_mechanism=False)
    if isinstance(raw, dict) and raw.get("schema") == CARD_SCHEMA_VERSION and "lineage" in raw:
        return validate_cartridge_card(raw, strict_mechanism=False)
    return None


def attach_card_to_sidecar(sidecar_path: Path | str, card: Mapping[str, Any]) -> dict[str, Any]:
    """Attach a validated Cartridge Card v2 into an existing packed `.json` sidecar without breaking legacy fields."""
    p = Path(sidecar_path)
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["card"] = validate_cartridge_card(card)
    p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_pack_recipe(
    *,
    pack_id: str,
    core_abi: str,
    description: str,
    driver: Mapping[str, Any] | str | None = None,
    memory_a: Sequence[Mapping[str, Any] | str] = (),
    memory_b: Sequence[str] = (),
    silicon: Sequence[str] = (),
    sensory: Sequence[str] = (),
    overlays: Sequence[Mapping[str, Any] | str] = (),
    tags: Sequence[str] = (),
    scry_cert: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a validated 4-Organ Pack v2 composition recipe."""
    drv = None
    if isinstance(driver, str) and driver.strip():
        drv = {"id": driver.strip(), "pinned": True, "pass_mask": "1100", "alpha": 1.0}
    elif isinstance(driver, Mapping) and str(driver.get("id", "")).strip():
        drv = {
            "id": str(driver["id"]).strip(),
            "pinned": bool(driver.get("pinned", True)),
            "pass_mask": str(driver.get("pass_mask", "1100")),
            "alpha": float(driver.get("alpha", 1.0)),
        }
    ma_list: list[dict[str, Any]] = []
    for item in memory_a:
        if isinstance(item, str) and item.strip():
            ma_list.append({"id": item.strip(), "alpha": 1.0, "pinned": False})
        elif isinstance(item, Mapping) and str(item.get("id", "")).strip():
            ma_list.append({
                "id": str(item["id"]).strip(),
                "alpha": float(item.get("alpha", 1.0)),
                "pinned": bool(item.get("pinned", False)),
                **({"pass_mask": str(item["pass_mask"])} if item.get("pass_mask") else {}),
            })
    pack = {
        "schema": PACK_SCHEMA_VERSION,
        "id": str(pack_id).strip().lower(),
        "core_abi": resolve_core_abi(core_abi),
        "description": str(description).strip(),
        "tags": sorted({str(t).strip().lower() for t in tags if str(t).strip()}),
        "driver": drv,
        "memory_a": ma_list,
        "memory_b": [str(x).strip() for x in memory_b if str(x).strip()],
        "silicon": sorted({str(x).strip().lower() for x in silicon if str(x).strip()}),
        "sensory": [str(x).strip() for x in sensory if str(x).strip()],
        "overlays": [dict(x) if isinstance(x, Mapping) else {"id": str(x).strip()} for x in overlays],
        "scry_cert": dict(scry_cert or {}),
    }
    validate_pack_recipe(pack)
    return pack


def validate_pack_recipe(pack: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a 4-Organ Pack v2 recipe and check for duplicate Memory A IDs."""
    if int(pack.get("schema", 0)) != PACK_SCHEMA_VERSION:
        raise ValueError(f"Expected pack schema={PACK_SCHEMA_VERSION}, got {pack.get('schema')!r}")
    pid = str(pack.get("id", "")).strip()
    if not pid:
        raise ValueError("Pack recipe missing non-empty 'id'")
    if not str(pack.get("core_abi", "")).strip():
        raise ValueError(f"Pack {pid!r} missing 'core_abi'")
    seen: set[str] = set()
    drv = pack.get("driver")
    if isinstance(drv, Mapping) and drv.get("id"):
        seen.add(str(drv["id"]))
    for entry in pack.get("memory_a", ()):
        cid = str(entry.get("id", "")) if isinstance(entry, Mapping) else str(entry)
        if not cid:
            raise ValueError(f"Pack {pid!r} contains empty memory_a entry")
        if cid in seen:
            raise ValueError(f"Pack {pid!r} lists duplicate cartridge {cid!r}")
        seen.add(cid)
    return dict(pack)


def pack_v2_to_legacy_entry(pack: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a 4-Organ Pack v2 recipe to legacy `{cartridges, pinned, description, ...}` while preserving organs."""
    carts: list[str] = []
    pinned: list[str] = []
    drv = pack.get("driver")
    if isinstance(drv, Mapping) and drv.get("id"):
        did = str(drv["id"])
        carts.append(did)
        if drv.get("pinned", True):
            pinned.append(did)
    for entry in pack.get("memory_a", ()):
        cid = str(entry["id"]) if isinstance(entry, Mapping) else str(entry)
        if cid not in carts:
            carts.append(cid)
        if isinstance(entry, Mapping) and entry.get("pinned") and cid not in pinned:
            pinned.append(cid)
    return {
        "cartridges": carts,
        "pinned": pinned,
        "description": str(pack.get("description", "")),
        "memory_b": list(pack.get("memory_b") or ()),
        "silicon": list(pack.get("silicon") or ()),
        "sensory": list(pack.get("sensory") or ()),
        "scry_cert": dict(pack.get("scry_cert") or {}),
    }


def build_registry_index(
    *,
    core_abi: str,
    model_repo: str,
    chassis_anchor_sha256: str,
    registry_repo: str | None = None,
    items: Mapping[str, Mapping[str, Any]],
    packs: Mapping[str, Mapping[str, Any]],
    donor_atlas_ref: str | None = None,
    files: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble a canonical per-Core-ABI `registry.json` master index."""
    abi = resolve_core_abi(core_abi)
    idx = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "kind": "loom_abi_registry",
        "core_abi": abi,
        "model_repo": str(model_repo),
        "registry_repo": str(registry_repo or default_registry_repo(abi)),
        "chassis_anchor_sha256": str(chassis_anchor_sha256),
        "donor_atlas_ref": donor_atlas_ref,
        "n_items": len(items),
        "n_packs": len(packs),
        "items": {k: dict(v) for k, v in sorted(items.items())},
        "packs": {k: dict(v) for k, v in sorted(packs.items())},
        "files": {k: dict(v) for k, v in sorted((files or {}).items())},
    }
    validate_registry_index(idx)
    return idx


def validate_registry_index(idx: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a per-Core-ABI `registry.json` index."""
    if idx.get("kind") != "loom_abi_registry":
        raise ValueError(f"Expected kind='loom_abi_registry', got {idx.get('kind')!r}")
    if int(idx.get("schema_version", 0)) != REGISTRY_SCHEMA_VERSION:
        raise ValueError(f"Unsupported registry schema_version {idx.get('schema_version')!r}")
    if not str(idx.get("core_abi", "")).strip():
        raise ValueError("Registry index missing core_abi")
    if not isinstance(idx.get("items"), Mapping) or not isinstance(idx.get("packs"), Mapping):
        raise ValueError("Registry index must contain 'items' and 'packs' mappings")
    return dict(idx)


def search_registry(
    idx: Mapping[str, Any],
    query: str = "",
    *,
    organ: str | None = None,
    species: str | None = None,
    donor: str | None = None,
) -> list[dict[str, Any]]:
    """Pure-CPU search across plug-ins in a per-Core-ABI registry index."""
    terms = [t.strip().lower() for t in str(query).split() if t.strip()]
    out: list[tuple[float, dict[str, Any]]] = []
    for item_id, item in sorted(idx.get("items", {}).items()):
        if organ and str(item.get("organ", "")).lower() != organ.lower():
            continue
        if species and str(item.get("species", "")).lower() != species.lower():
            continue
        lin_donor = ((item.get("lineage") or {}).get("hop1_donor") or {}).get("model_id", "")
        if donor and donor.lower() not in str(lin_donor).lower():
            continue
        hay = " ".join([
            str(item_id),
            str(item.get("description", "")),
            str(item.get("organ", "")),
            str(item.get("species", "")),
            str(lin_donor),
            " ".join(str(t) for t in item.get("tags", ())),
        ]).lower()
        if not terms:
            out.append((1.0, {"id": item_id, **dict(item)}))
            continue
        score = sum(3.0 if t in str(item_id).lower() else (1.5 if t in hay else 0.0) for t in terms)
        if score > 0.0:
            out.append((score, {"id": item_id, **dict(item)}))
    out.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
    return [row for _, row in out]


def format_lineage_tree(card: Mapping[str, Any]) -> str:
    """Render a human-readable 4-hop lineage & C1-C4 completeness tree for a Cartridge Card v2."""
    lin = card.get("lineage") or {}
    h1, h2, h3, h4 = lin.get("hop1_donor"), lin.get("hop2_organ"), lin.get("hop3_ir"), lin.get("hop4_build") or {}
    comp = card.get("completeness") or {}
    ver = card.get("verification") or {}
    lines = [
        f"Cartridge: {card.get('id')}  [{card.get('organ')}/{card.get('species')}]  ABI={card.get('core_abi')}",
        f"  Summary : {card.get('description', '')}",
        f"  Hop 1 (Donor)   : {(h1 or {}).get('model_id', 'native_corpus_no_donor')} ({(h1 or {}).get('architecture', 'n/a')})",
        f"  Hop 2 (Organ)   : mech={(h2 or {}).get('mechanism', 'n/a')} | drawers={(h2 or {}).get('atlas_drawer_ids', [])} | k={(h2 or {}).get('k_experts', 'n/a')}",
        f"  Hop 3 (IR)      : n_items={(h3 or {}).get('n_facts') or (h3 or {}).get('n_examples', 'n/a')} | style={(h3 or {}).get('corpus_style', 'n/a')} | fact_bank={(h3 or {}).get('companion_fact_bank', 'none')}",
        f"  Hop 4 (Build)   : codec={h4.get('codec', 'n/a')} | packed={str(h4.get('packed_sha256', ''))[:12]} | drift={ver.get('chassis_drift', 'n/a')} | WT2={ver.get('causal_wt2_delta_pct', 'n/a')}%",
    ]
    if comp:
        lines.append(
            f"  Completeness    : C1={comp.get('c1_atlas_subcone_coverage')} | C2={comp.get('c2_donor_organ_dissoc')} "
            f"| C3_exE={comp.get('c3_exercised_expert_frac')} C3_wCov={comp.get('c3_write_subspace_coverage')} "
            f"| C4_fid={comp.get('c4_transplant_fidelity')}"
        )
        if comp.get("c3_dark_residual_tokens"):
            lines.append(f"  Dark Residual   : {', '.join(comp['c3_dark_residual_tokens'][:8])}")
    if ver.get("headline_metric"):
        lines.append(f"  Verified Result : {ver['headline_metric']} ({ver.get('result_card', 'local')})")
    return "\n".join(lines)
