# Depends on: __future__, hashlib, json, pathlib, typing, numpy.
# Provides: Pure-CPU .loomcore/.loomkey/.loomcart v1.0 schema validation with strict discovery_mechanism enum enforcement (rejecting legacy misleading 'dual_phase_scry'), SHA-256 verification, associative union merge, and scaled FP16 .loomkey save/load.
"""Pure-CPU package schema, strict discovery_mechanism enforcement, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_VERSIONS = ("0.1", "0.2", "1.0", "1.1")
VALID_MODES = ("split_bus", "all4_native")
VALID_ROUTING_POLICIES = ("zero_masked", "renorm_if_hit", "kept_mass", "shrinkage_renorm")
VALID_DISCOVERY_MECHANISMS = (
    "static_scry_3d_dc",
    "static_scry_3d",
    "static_scry_3d_blind",
    "manifold_scry_3d",
    "wavefront_scry_3d",
    "unstructured_router_only_baseline",
    "prompt_rms_baseline",
    "random_ctrl",
)
FORBIDDEN_LEGACY_MECHANISMS = ("dual_phase_scry", "scry_dual_phase")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_expert_map(pairs: Sequence[tuple[int, int]]) -> dict[str, list[int]]:
    by_l: dict[int, set[int]] = {}
    for l_idx, e_idx in pairs:
        by_l.setdefault(int(l_idx), set()).add(int(e_idx))
    return {str(l): sorted(es) for l, es in sorted(by_l.items())}


def expert_map_to_pairs(emap: Mapping[str, Sequence[int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for l_idx, es in sorted(((int(k), v) for k, v in emap.items()), key=lambda x: x[0]):
        for e in sorted({int(x) for x in es}):
            out.append((l_idx, e))
    return out


def merge_expert_maps(emaps: Sequence[Mapping[str, Sequence[int]]]) -> dict[str, list[int]]:
    """Associative set union of multiple cartridges' sparse expert sets for zero_masked stacking."""
    merged: dict[int, set[int]] = {}
    for em in emaps:
        for l_str, es in em.items():
            merged.setdefault(int(l_str), set()).update(int(e) for e in es)
    return {str(l): sorted(es) for l, es in sorted(merged.items())}


def validate_discovery_mechanism(manifest: Mapping[str, Any]) -> str:
    """Enforce explicit truthful discovery_mechanism enum on every .loomcart manifest."""
    pruning = manifest.get("pruning") if isinstance(manifest.get("pruning"), Mapping) else {}
    for field_name, raw in (
        ("discovery_mechanism", manifest.get("discovery_mechanism")),
        ("pruning.discovery_mechanism", pruning.get("discovery_mechanism")),
        ("pruning.method", pruning.get("method")),
    ):
        if raw is not None and str(raw) in FORBIDDEN_LEGACY_MECHANISMS:
            raise ValueError(
                f"Rejected legacy misleading mechanism {raw!r} in {field_name}: "
                f"must declare exact mechanism from {VALID_DISCOVERY_MECHANISMS}"
            )
    mech = manifest.get("discovery_mechanism")
    if mech is None:
        raise ValueError(
            f"Missing required top-level 'discovery_mechanism' in .loomcart manifest; "
            f"expected one of {VALID_DISCOVERY_MECHANISMS}"
        )
    mech_s = str(mech)
    if mech_s not in VALID_DISCOVERY_MECHANISMS:
        raise ValueError(
            f"Invalid discovery_mechanism={mech_s!r}; expected one of {VALID_DISCOVERY_MECHANISMS}"
        )
    p_mech = pruning.get("discovery_mechanism")
    if p_mech is not None and str(p_mech) != mech_s:
        raise ValueError(
            f"Conflicting discovery_mechanism: top-level={mech_s!r} != pruning.discovery_mechanism={p_mech!r}"
        )
    return mech_s


def _verify_files(pkg_dir: Path, files_meta: Mapping[str, Mapping[str, Any]]) -> None:
    root_res = pkg_dir.resolve()
    for fn, meta in files_meta.items():
        if Path(fn).is_absolute():
            raise ValueError(f"Manifest file path must be relative, got {fn!r}")
        fp = (pkg_dir / fn).resolve()
        if root_res not in fp.parents and fp != root_res:
            raise ValueError(f"Manifest file path escapes package directory: {fn!r}")
        if not fp.is_file():
            raise FileNotFoundError(f"Manifest references missing file {fp}")
        if int(fp.stat().st_size) != int(meta["bytes"]):
            raise ValueError(f"Byte-size mismatch for {fn}: disk={fp.stat().st_size} != manifest={meta['bytes']}")
        actual = sha256_file(fp)
        if actual != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {fn}: disk={actual[:12]} != manifest={meta['sha256'][:12]}")


def validate_loomcore(core_dir: Path) -> dict[str, Any]:
    """Verify LoomCore manifest schema, byte sizes, and SHA-256 digests."""
    core_dir = Path(core_dir)
    mpath = core_dir / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {core_dir}")
    m = json.loads(mpath.read_text())
    if m.get("kind") != "loomcore":
        raise ValueError(f"Expected kind='loomcore', got {m.get('kind')!r}")
    if "schema_version" in m and m.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"Unsupported schema_version={m.get('schema_version')!r}")
    files = m.get("files")
    if not isinstance(files, Mapping) or not any(fn.endswith((".safetensors", ".npz")) for fn in files):
        raise ValueError("LoomCore manifest must declare at least one verified weight file (.safetensors or .npz)")
    _verify_files(core_dir, files)
    return m


def validate_package(pkg_dir: Path, *, strict_mechanism: bool = True) -> dict[str, Any]:
    """Verify schema invariants, strict discovery_mechanism, and SHA-256 digests for any Loom package."""
    pkg_dir = Path(pkg_dir)
    mpath = pkg_dir / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {pkg_dir}")
    m = json.loads(mpath.read_text())
    kind = m.get("kind")
    if kind == "loomcore":
        return validate_loomcore(pkg_dir)
    if kind not in ("loomkey", "loomcart"):
        raise ValueError(f"Unknown package kind={kind!r}")
    if m.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"Unsupported schema_version={m.get('schema_version')!r}")

    if kind == "loomkey":
        if m.get("mode") not in VALID_MODES:
            raise ValueError(f"Invalid mode={m.get('mode')!r}")
        for req in ("host", "donor", "calibration", "fit_metrics", "tensor_shapes", "files"):
            if req not in m:
                raise ValueError(f"Missing required .loomkey field {req!r}")
        if "bridge.npz" not in m["files"]:
            raise ValueError(".loomkey must include bridge.npz")
    else:
        if m.get("routing_policy") not in VALID_ROUTING_POLICIES:
            raise ValueError(f"Invalid routing_policy={m.get('routing_policy')!r}")
        for req in ("domain_id", "donor", "pruning", "expert_map", "files"):
            if req not in m:
                raise ValueError(f"Missing required .loomcart field {req!r}")
        if m.get("weights_included", True):
            files_m = m.get("files")
            if not isinstance(files_m, Mapping) or not any(fn.endswith((".safetensors", ".npz")) for fn in files_m):
                raise ValueError(".loomcart with weights_included=True must declare a verified weight file in files")
        if strict_mechanism:
            validate_discovery_mechanism(m)
        leak = m.get("leakage_audit")
        if isinstance(leak, Mapping):
            ov = leak.get("probe_eval_overlap")
            if leak.get("status") == "unmeasured":
                if leak.get("zero_leakage_checked") is True or (ov is not None and int(ov) != 0):
                    raise ValueError("Contradictory unmeasured leakage_audit")
            elif ov is not None and int(ov) != 0:
                raise ValueError("Leakage check failed: probe_eval_overlap != 0")
        cmap = m.get("control_map") or {}
        if set(expert_map_to_pairs(m["expert_map"])) & set(expert_map_to_pairs(cmap)):
            raise ValueError("Invalid .loomcart: expert_map overlaps control_map")

    _verify_files(pkg_dir, m["files"])
    return m


def _record_files(pkg_dir: Path, filenames: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for fn in filenames:
        fp = pkg_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing package file {fp}")
        out[fn] = {"sha256": sha256_file(fp), "bytes": int(fp.stat().st_size)}
    return out


def save_loomkey(
    out_dir: Path,
    *,
    mode: str,
    host: Mapping[str, Any],
    donor: Mapping[str, Any],
    calibration: Mapping[str, Any],
    fit_metrics: Mapping[str, Any],
    W_key: np.ndarray,
    bus_names: Sequence[str],
    per_bus_lam: Mapping[str, float],
    readout_W: np.ndarray | None = None,
    dtype: str = "float16",
) -> dict[str, Any]:
    """Write a sealed, SHA-256-verified .loomkey/ directory (scaled float16 default or float32)."""
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")
    if dtype not in ("float32", "float16"):
        raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float16' or 'float32'")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bridge_path = out_dir / "bridge.npz"
    w_f32 = np.asarray(W_key, dtype=np.float32)

    if dtype == "float16":
        max_abs = float(np.max(np.abs(w_f32))) if w_f32.size else 1.0
        w_scale = np.float32(max_abs / 16384.0) if max_abs > 0.0 else np.float32(1.0)
        np.savez(
            bridge_path,
            W_key=(w_f32 / float(w_scale)).astype(np.float16),
            W_scale=np.asarray([w_scale], dtype=np.float32),
            bus_names=np.asarray(list(bus_names)),
            per_bus_lam=np.asarray([float(per_bus_lam[b]) for b in bus_names], dtype=np.float64),
        )
    else:
        np.savez(
            bridge_path,
            W_key=w_f32,
            bus_names=np.asarray(list(bus_names)),
            per_bus_lam=np.asarray([float(per_bus_lam[b]) for b in bus_names], dtype=np.float64),
        )

    tracked = ["bridge.npz"]
    if readout_W is not None:
        r_f32 = np.asarray(readout_W, dtype=np.float32)
        if dtype == "float16":
            rmax = float(np.max(np.abs(r_f32))) if r_f32.size else 1.0
            rscale = np.float32(rmax / 16384.0) if rmax > 0.0 else np.float32(1.0)
            np.savez(
                out_dir / "readout_map.npz",
                W_readout=(r_f32 / float(rscale)).astype(np.float16),
                W_scale=np.asarray([rscale], dtype=np.float32),
            )
        else:
            np.savez(out_dir / "readout_map.npz", W_readout=r_f32)
        tracked.append("readout_map.npz")

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "loomkey",
        "mode": mode,
        "host": dict(host),
        "donor": dict(donor),
        "calibration": dict(calibration),
        "fit_metrics": dict(fit_metrics),
        "tensor_shapes": {"W_key": list(w_f32.shape), "bus_names": list(bus_names), "dtype": dtype},
        "files": _record_files(out_dir, tracked),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate_package(out_dir)
    return manifest


def load_loomkey(
    pkg_dir: Path,
    *,
    preserve_compact: bool = False,
    verify_sha: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load a .loomkey/ package (no pickle; unscales compact FP16 unless preserve_compact=True)."""
    pkg_dir = Path(pkg_dir)
    m = validate_package(pkg_dir) if verify_sha else json.loads((pkg_dir / "manifest.json").read_text())
    if m.get("kind") != "loomkey":
        raise ValueError(f"Expected kind='loomkey', got {m.get('kind')!r}")
    arrays: dict[str, np.ndarray] = {}
    with np.load(pkg_dir / "bridge.npz", allow_pickle=False) as z:
        for k in z.files:
            arrays[k] = z[k]
    if not preserve_compact:
        if "W_key" in arrays and "W_scale" in arrays and arrays["W_key"].dtype == np.float16:
            arrays["W_key"] = arrays["W_key"].astype(np.float32) * float(arrays["W_scale"].reshape(-1)[0])
        if "U_r" in arrays and "Vt_r" in arrays:
            if "U_scale" in arrays and arrays["U_r"].dtype == np.float16:
                arrays["U_r"] = arrays["U_r"].astype(np.float32) * float(arrays["U_scale"].reshape(-1)[0])
            if "Vt_scale" in arrays and arrays["Vt_r"].dtype == np.float16:
                arrays["Vt_r"] = arrays["Vt_r"].astype(np.float32) * float(arrays["Vt_scale"].reshape(-1)[0])
            if "W_key" not in arrays:
                arrays["W_key"] = (arrays["U_r"].astype(np.float32) @ arrays["Vt_r"].astype(np.float32)).astype(np.float32)
    rm = pkg_dir / "readout_map.npz"
    if rm.is_file():
        with np.load(rm, allow_pickle=False) as z:
            wr = z["W_readout"]
            if not preserve_compact and "W_scale" in z.files and wr.dtype == np.float16:
                wr = wr.astype(np.float32) * float(z["W_scale"].reshape(-1)[0])
            arrays["W_readout"] = wr
    return m, arrays


def convert_loomkey_fp16(src_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Convert an FP32 .loomkey/ into a 2x-smaller scaled FP16 .loomkey/ with fresh SHA-256 digests."""
    m, arrs = load_loomkey(Path(src_dir), preserve_compact=False, verify_sha=True)
    bus_names = [str(b) for b in arrs["bus_names"].tolist()]
    lams = {b: float(v) for b, v in zip(bus_names, arrs["per_bus_lam"].tolist())}
    return save_loomkey(
        Path(out_dir),
        mode=m["mode"],
        host=m["host"],
        donor=m["donor"],
        calibration=m["calibration"],
        fit_metrics=m["fit_metrics"],
        W_key=arrs["W_key"],
        bus_names=bus_names,
        per_bus_lam=lams,
        readout_W=arrs.get("W_readout"),
        dtype="float16",
    )
