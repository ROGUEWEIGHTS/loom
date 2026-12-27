# Depends on: __future__, collections, json, shutil, struct, pathlib, typing, loom.pack.schema.
# Provides: Pure-CPU overlap analyzer, lossless raw-byte BF16/U32/F16 Base-Glue + Delta `.loomcart/` packer preserving strict discovery_mechanism provenance, and exact `delta_of` / `base_expert_map` resolver.
"""Base-Glue factoring, lossless Delta `.loomcart/` packing, and dependency resolution (pure CPU)."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import struct
from typing import Any, Callable, Mapping, Sequence

from loom.pack.schema import SCHEMA_VERSION, VALID_DISCOVERY_MECHANISMS, sha256_file, validate_discovery_mechanism

PROJS = ("gate_proj", "up_proj", "down_proj")
ATTRS = ("weight", "scales", "biases")


def _ordered_expert_map(raw: Mapping[Any, Sequence[int]]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for k, v in raw.items():
        ids = [int(e) for e in v]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate expert IDs in layer {k}: {ids}")
        if ids:
            out[int(k)] = ids
    return out


def _normalize_expert_map(raw: Mapping[Any, Sequence[int]]) -> dict[int, list[int]]:
    return {li: sorted(ids) for li, ids in sorted(_ordered_expert_map(raw).items())}


def _to_pair_set(emap: Mapping[int, Sequence[int]]) -> set[tuple[int, int]]:
    return {(int(li), int(e)) for li, eids in emap.items() for e in eids}


def _pairs_to_map(pairs: set[tuple[int, int]]) -> dict[int, list[int]]:
    by_l: dict[int, list[int]] = defaultdict(list)
    for li, e in sorted(pairs):
        by_l[li].append(e)
    return dict(sorted(by_l.items()))


def analyze_cartridge_overlap(
    expert_maps: Mapping[str, Mapping[Any, Sequence[int]]],
    *,
    thresholds: Sequence[int] = (2, 3, 4, 5, 6, 8, 10),
    mb_per_expert: float = 1.77,
    layer_band_size: int = 8,
    band_threshold: int = 4,
) -> dict[str, Any]:
    """Pure-logic overlap audit across N domain cartridges and Base-Glue/Delta savings table."""
    norm = {dom: _to_pair_set(_normalize_expert_map(m)) for dom, m in sorted(expert_maps.items())}
    n_carts = len(norm)
    raw_slots = sum(len(s) for s in norm.values())
    freq: Counter[tuple[int, int]] = Counter(p for s in norm.values() for p in s)
    unique_union = len(freq)
    dup_pct = 0.0 if raw_slots == 0 else round(100.0 * (1.0 - unique_union / raw_slots), 2)

    sweep = []
    for th in thresholds:
        if th > n_carts:
            continue
        base = {p for p, c in freq.items() if c >= th}
        deltas = [len(s - base) for s in norm.values()]
        avg_d = (sum(deltas) / n_carts) if n_carts else 0.0
        raw_mb = raw_slots * mb_per_expert
        factored_mb = (len(base) + sum(deltas)) * mb_per_expert
        sweep.append({
            "min_freq": int(th),
            "base_k": len(base),
            "base_mb_est": round(len(base) * mb_per_expert, 1),
            "avg_delta_k": round(avg_d, 1),
            "avg_delta_mb_est": round(avg_d * mb_per_expert, 1),
            "min_delta_k": min(deltas) if deltas else 0,
            "max_delta_k": max(deltas) if deltas else 0,
            "raw_library_gb_est": round(raw_mb / 1000.0, 2),
            "factored_library_gb_est": round(factored_mb / 1000.0, 2),
            "savings_pct": 0.0 if raw_mb == 0 else round(100.0 * (1.0 - factored_mb / raw_mb), 2),
        })

    bands: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for (li, _), c in freq.items():
        b0 = (li // layer_band_size) * layer_band_size
        label = f"L{b0:02d}-L{b0 + layer_band_size - 1:02d}"
        bands[label][1] += 1
        if c >= band_threshold:
            bands[label][0] += 1
    return {
        "n_cartridges": n_carts,
        "raw_slots": raw_slots,
        "unique_union": unique_union,
        "duplication_pct": dup_pct,
        "thresholds": sweep,
        "layer_bands": {
            b: {"shared": sh, "unique": tot, "shared_pct": round(100.0 * sh / tot, 1) if tot else 0.0}
            for b, (sh, tot) in sorted(bands.items())
        },
    }


def compute_base_and_deltas(
    expert_maps: Mapping[str, Mapping[Any, Sequence[int]]],
    *,
    min_freq: int = 3,
    fixed_base_map: Mapping[Any, Sequence[int]] | None = None,
) -> tuple[dict[int, list[int]], dict[str, dict[int, list[int]]], dict[str, dict[int, list[int]]]]:
    """Partition domain expert maps into (base_map, base_refs_by_dom, delta_maps_by_dom)."""
    norm = {dom: _to_pair_set(_normalize_expert_map(m)) for dom, m in sorted(expert_maps.items())}
    if fixed_base_map is not None:
        base_pairs = _to_pair_set(_normalize_expert_map(fixed_base_map))
    else:
        freq: Counter[tuple[int, int]] = Counter(p for s in norm.values() for p in s)
        base_pairs = {p for p, c in freq.items() if c >= min_freq}
    base_refs = {dom: _pairs_to_map(pairs & base_pairs) for dom, pairs in norm.items()}
    delta_maps = {dom: _pairs_to_map(pairs - base_pairs) for dom, pairs in norm.items()}
    return _pairs_to_map(base_pairs), base_refs, delta_maps


def resolve_delta_dependencies(
    cart_dirs: Sequence[Path],
    *,
    manifest_loader: Callable[[Path], Mapping[str, Any]] | None = None,
) -> tuple[list[tuple[Path, dict[int, set[int]] | None]], list[Path]]:
    """Expand delta cartridges into exact (cart_dir, allowed_ids_by_layer) load entries."""
    load_m = manifest_loader or (lambda p: json.loads((p / "manifest.json").read_text()))
    base_allowed: dict[Path, dict[int, set[int]] | None] = {}
    base_order: list[Path] = []
    direct_entries: list[tuple[Path, dict[int, set[int]] | None]] = []
    seen_direct: set[Path] = set()
    visiting: set[Path] = set()

    def _merge_allowed(target: Path, subset: Mapping[Any, Sequence[int]] | None) -> None:
        if target not in base_allowed:
            base_order.append(target)
            base_allowed[target] = None if subset is None else {int(k): {int(e) for e in v} for k, v in subset.items()}
            return
        if base_allowed[target] is None or subset is None:
            base_allowed[target] = None
            return
        cur = base_allowed[target]
        assert cur is not None
        for k, v in subset.items():
            cur.setdefault(int(k), set()).update(int(e) for e in v)

    def _visit(cd: Path) -> None:
        rp = cd.resolve()
        if rp in visiting:
            raise ValueError(f"Cyclic delta_of cartridge dependency detected at {cd}")
        visiting.add(rp)
        m = load_m(cd)
        parent_ref = m.get("delta_of")
        if parent_ref:
            pref = Path(str(parent_ref))
            parent_dir = pref if pref.is_absolute() else (cd.parent / pref)
            if not (parent_dir / "manifest.json").is_file():
                raise FileNotFoundError(f"Delta cartridge {cd.name} requires missing base_glue {parent_dir}")
            want_sha = m.get("delta_base_sha256")
            if want_sha and sha256_file(parent_dir / "manifest.json") != str(want_sha):
                raise ValueError(f"Delta {cd.name} delta_base_sha256 mismatch against {parent_dir / 'manifest.json'}")
            parent_m = load_m(parent_dir)
            if m.get("base_expert_map"):
                pmap = _normalize_expert_map(parent_m.get("expert_map", {}))
                for l_k, eids in _normalize_expert_map(m["base_expert_map"]).items():
                    if not set(eids).issubset(set(pmap.get(l_k, []))):
                        raise ValueError(f"Delta {cd.name} references L{l_k} experts missing from {parent_dir.name}")
            _visit(parent_dir)
            _merge_allowed(parent_dir.resolve(), m.get("base_expert_map"))
        visiting.remove(rp)

    for cd in cart_dirs:
        cd_p = Path(cd)
        rp = cd_p.resolve()
        _visit(cd_p)
        if rp not in seen_direct:
            seen_direct.add(rp)
            direct_entries.append((cd_p, None))

    plan: list[tuple[Path, dict[int, set[int]] | None]] = []
    resolved_bases: list[Path] = []
    direct_by_rp = {p.resolve(): p for p, _ in direct_entries}
    for brp in base_order:
        if brp in direct_by_rp:
            base_allowed[brp] = None
        plan.append((brp, base_allowed[brp]))
        resolved_bases.append(brp)
    for cd_p, allowed in direct_entries:
        if cd_p.resolve() not in base_allowed:
            plan.append((cd_p, allowed))
    return plan, resolved_bases


def _read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def _slice_safetensors_rows(
    path: Path, hdr: Mapping[str, Any], data_start: int, tensor_key: str, row_indices: Sequence[int]
) -> tuple[str, list[int], bytes]:
    meta = hdr[tensor_key]
    shape = list(meta["shape"])
    start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    row_bytes = (end - start) // int(shape[0])
    chunks = []
    with path.open("rb") as f:
        for idx in row_indices:
            f.seek(data_start + start + int(idx) * row_bytes)
            chunks.append(f.read(row_bytes))
    return str(meta["dtype"]), [len(row_indices), *shape[1:]], b"".join(chunks)


def _write_safetensors_raw(out_path: Path, tensors: Mapping[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    ordered_keys = sorted(tensors.keys())
    for k in ordered_keys:
        dtype, shape, raw = tensors[k]
        header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_bytes += b" " * ((-len(hdr_bytes)) % 8)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for k in ordered_keys:
            f.write(tensors[k][2])


def _extract_raw_slices(
    cart_dir: Path, manifest: Mapping[str, Any], keep_map: Mapping[int, Sequence[int]]
) -> dict[str, tuple[str, list[int], bytes]]:
    sf_path = cart_dir / "experts.safetensors"
    if not sf_path.is_file():
        raise FileNotFoundError(f"Expected experts.safetensors in {cart_dir}")
    hdr, data_start = _read_safetensors_header(sf_path)
    src_emap = _ordered_expert_map(manifest["expert_map"])
    out: dict[str, tuple[str, list[int], bytes]] = {}
    for li, target_ids in sorted(keep_map.items()):
        pos_by_id = {eid: pos for pos, eid in enumerate(src_emap[li])}
        row_idxs = [pos_by_id[eid] for eid in target_ids]
        for proj in PROJS:
            for attr in ATTRS:
                tk = f"L{li}_{proj}_{attr}"
                if tk in hdr:
                    out[tk] = _slice_safetensors_rows(sf_path, hdr, data_start, tk, row_idxs)
    return out


def _concat_layer_slices(
    sources: Sequence[tuple[Path, Mapping[str, Any], Mapping[int, list[int]]]],
    target_map: Mapping[int, Sequence[int]],
) -> dict[str, tuple[str, list[int], bytes]]:
    owners: dict[tuple[int, int], list[tuple[Path, int]]] = defaultdict(list)
    for cdir, _, emap in sources:
        for li, eids in emap.items():
            for pos, eid in enumerate(eids):
                owners[(li, eid)].append((cdir, pos))
    hdr_cache: dict[Path, tuple[dict[str, Any], int]] = {}
    out: dict[str, tuple[str, list[int], bytes]] = {}
    for li, eids in sorted(target_map.items()):
        for proj in PROJS:
            for attr in ATTRS:
                tk = f"L{li}_{proj}_{attr}"
                chunks, dtype_out, tail_shape = [], None, None
                for eid in eids:
                    ref: tuple[str, list[int], bytes] | None = None
                    for cdir, pos in owners[(li, eid)]:
                        sf = cdir / "experts.safetensors"
                        if sf not in hdr_cache:
                            hdr_cache[sf] = _read_safetensors_header(sf)
                        hdr, dstart = hdr_cache[sf]
                        if tk not in hdr:
                            if ref is not None:
                                raise ValueError(f"Tensor {tk} missing in {cdir.name} for shared expert {eid}")
                            continue
                        row = _slice_safetensors_rows(sf, hdr, dstart, tk, [pos])
                        if ref is None:
                            ref = row
                        elif row != ref:
                            raise ValueError(f"Byte mismatch on shared expert L{li}E{eid} ({tk}) in {cdir.name}")
                    if ref is not None:
                        dtype_out, tail_shape = ref[0], ref[1][1:]
                        chunks.append(ref[2])
                if chunks and dtype_out is not None and tail_shape is not None:
                    out[tk] = (dtype_out, [len(chunks), *tail_shape], b"".join(chunks))
    return out


def pack_base_and_delta_cartridges(
    cart_dirs: Sequence[Path],
    out_dir: Path,
    *,
    min_freq: int = 3,
    base_glue_cart: Path | None = None,
    base_name: str = "base_glue__qwen4_L04.loomcart",
    base_mechanism: str | None = None,
) -> dict[str, Any]:
    """Factor packed Q4 safetensors cartridges into one shared base_glue + lossless per-domain deltas."""
    if not cart_dirs:
        raise ValueError("pack_base_and_delta_cartridges requires at least one cartridge directory")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources: list[tuple[Path, dict[str, Any], dict[int, list[int]]]] = []
    expert_maps: dict[str, dict[int, list[int]]] = {}
    _unset = object()
    q_spec: Any = _unset
    donor_ref: Any = _unset

    for cd in sorted(Path(p) for p in cart_dirs):
        m = json.loads((cd / "manifest.json").read_text())
        if not m.get("weights_included", False):
            raise ValueError(f"Cartridge {cd} has no weights_included")
        validate_discovery_mechanism(m)
        dom_id = str(m["domain_id"])
        if dom_id in expert_maps:
            raise ValueError(f"Duplicate domain_id {dom_id!r} in pack_base_and_delta_cartridges")
        eq, dnr = m.get("expert_quantization"), m.get("donor")
        if q_spec is _unset:
            q_spec, donor_ref = eq, dnr
        elif q_spec != eq or donor_ref != dnr:
            raise ValueError(f"Mixed donor or expert_quantization across cartridges in {cd.name}")
        raw_emap = _ordered_expert_map(m["expert_map"])
        sources.append((cd, m, raw_emap))
        expert_maps[dom_id] = {li: sorted(ids) for li, ids in sorted(raw_emap.items())}

    if base_glue_cart is not None:
        bg_dir = Path(base_glue_cart)
        bg_m = json.loads((bg_dir / "manifest.json").read_text())
        validate_discovery_mechanism(bg_m)
        if bg_m.get("expert_quantization") != q_spec or bg_m.get("donor") != donor_ref:
            raise ValueError("base_glue_cart donor or expert_quantization does not match source cartridges")
        fixed_base_raw = _ordered_expert_map(bg_m["expert_map"])
        fixed_base_map = {li: sorted(ids) for li, ids in sorted(fixed_base_raw.items())}
        base_map, base_refs, delta_maps = compute_base_and_deltas(expert_maps, fixed_base_map=fixed_base_map)
        # Verify byte-identical shared rows between fixed base_glue_cart and all source cartridges.
        _concat_layer_slices([(bg_dir, bg_m, fixed_base_raw), *sources], base_map)
        base_name = bg_dir.name
        base_dir = out_dir / base_name
        if not base_dir.exists():
            shutil.copytree(bg_dir, base_dir)
        base_sf, base_man_path = base_dir / "experts.safetensors", base_dir / "manifest.json"
        base_k = sum(len(v) for v in base_map.values())
    else:
        base_map, base_refs, delta_maps = compute_base_and_deltas(expert_maps, min_freq=min_freq)
        base_dir = out_dir / base_name
        base_dir.mkdir(parents=True, exist_ok=True)
        base_sf = base_dir / "experts.safetensors"
        _write_safetensors_raw(base_sf, _concat_layer_slices(sources, base_map))
        base_k = sum(len(v) for v in base_map.values())
        bg_mech = base_mechanism or str(sources[0][1]["discovery_mechanism"])
        if bg_mech not in VALID_DISCOVERY_MECHANISMS:
            raise ValueError(f"Invalid base_mechanism={bg_mech!r}")
        base_manifest = {
            "schema_version": SCHEMA_VERSION, "kind": "loomcart", "cartridge_role": "base_glue",
            "domain_id": "base_glue", "discovery_mechanism": bg_mech, "category": "shared_glue",
            "description": f"Shared experts occurring in >= {min_freq} of {len(sources)} cartridges",
            "donor": donor_ref, "routing_policy": str(sources[0][1].get("routing_policy", "zero_masked")),
            "expert_quantization": q_spec, "weights_included": True,
            "pruning": {"discovery_mechanism": bg_mech, "min_freq": int(min_freq), "k_kept": base_k},
            "expert_map": {str(k): v for k, v in base_map.items()}, "control_map": {},
            "leakage_audit": {"status": "unmeasured", "zero_leakage_checked": False},
            "files": {"experts.safetensors": {"sha256": sha256_file(base_sf), "bytes": int(base_sf.stat().st_size)}},
        }
        base_man_path = base_dir / "manifest.json"
        base_man_path.write_text(json.dumps(base_manifest, indent=2) + "\n")

    base_man_sha = sha256_file(base_man_path)
    delta_summaries = {}
    for cdir, man, _ in sources:
        dom = str(man["domain_id"])
        dmap, bref = delta_maps[dom], base_refs[dom]
        d_dir = out_dir / cdir.name
        d_dir.mkdir(parents=True, exist_ok=True)
        d_sf = d_dir / "experts.safetensors"
        _write_safetensors_raw(d_sf, _extract_raw_slices(cdir, man, dmap))
        d_k, b_ref_k = sum(len(v) for v in dmap.values()), sum(len(v) for v in bref.values())
        d_man = {
            **man, "schema_version": SCHEMA_VERSION, "cartridge_role": "delta",
            "delta_of": base_name, "delta_base_sha256": base_man_sha,
            "base_expert_map": {str(k): v for k, v in bref.items()},
            "expert_map": {str(k): v for k, v in dmap.items()},
            "pruning": {**dict(man.get("pruning", {})), "delta_k_kept": d_k, "base_k_ref": b_ref_k, "base_k_shared": base_k},
            "files": {"experts.safetensors": {"sha256": sha256_file(d_sf), "bytes": int(d_sf.stat().st_size)}},
        }
        (d_dir / "manifest.json").write_text(json.dumps(d_man, indent=2) + "\n")
        delta_summaries[dom] = {
            "delta_k": d_k, "base_ref_k": b_ref_k,
            "src_mb": round((cdir / "experts.safetensors").stat().st_size / 1e6, 1),
            "delta_mb": round(d_sf.stat().st_size / 1e6, 1),
        }
    return {"min_freq": int(min_freq), "base_name": base_name, "base_k": base_k, "base_mb": round(base_sf.stat().st_size / 1e6, 1), "deltas": delta_summaries}
