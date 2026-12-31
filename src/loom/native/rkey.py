# Depends on: __future__, dataclasses, json, math, pathlib, typing, numpy, safetensors.numpy.
# Provides: Pure-CPU self-routing key & scry 3D compatibility sketch builder/loader (`RKeyRecord`, `extract_cartridge_sketch_np`, `save_rkey`, `load_rkey`, `check_native_stack_compatibility`, `format_compat_report`) enabling <10 ms zero-weight-load pre-flight Regulator, R7 sibling collision, ABI, and Corpus-Style Symmetry audits for arbitrary native cartridge combinations.
"""Pure-CPU self-routing keys (.rkey.npz) & <10ms scry pre-flight stack compatibility checks."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from safetensors.numpy import load_file as load_st_np

from loom.native.packs import parse_cartridge_family

RKEY_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RKeyRecord:
    """Compact self-routing + scry compatibility descriptor (~4-24 KiB on disk) for one native cartridge."""

    name: str
    core_abi: str
    chassis_anchor_sha256: str
    species: str
    corpus_style: str
    u_read: np.ndarray        # (D, r_r) orthonormal FP32/FP64 columns
    s_read: np.ndarray        # (r_r,) singular values
    u_write: np.ndarray       # (D, r_w) orthonormal columns
    s_write: np.ndarray       # (r_w,) singular values
    energy_mean: float = 0.0
    energy_p95: float = 0.0
    pca_key: np.ndarray | None = None  # optional (d_key, r_key) FP16 compact neutral-PCA key
    prompt_null_mean: float = 0.0
    prompt_null_std: float = 1.0


def _dequantize_mlx_affine_np(
    w_packed: np.ndarray, scales: np.ndarray, biases: np.ndarray, *, bits: int, group_size: int = 64,
) -> np.ndarray:
    """Pure-CPU exact inverse of MLX uint32-packed affine quantization for 2/3/4/6/8-bit weights."""
    rows, packed_cols = w_packed.shape
    n_groups = scales.shape[1]
    cols = n_groups * int(group_size)
    mask = (1 << int(bits)) - 1
    if bits in (2, 4, 8):
        per_u32 = 32 // int(bits)
        shifts = np.arange(per_u32, dtype=np.uint32) * np.uint32(bits)
        unpacked = ((w_packed[:, :, None] >> shifts[None, None, :]) & np.uint32(mask)).reshape(rows, packed_cols * per_u32)[:, :cols]
    else:
        # Bitstream unpack for 3-bit or 6-bit packed uint32 words (LSB-first across words)
        raw_bytes = np.ascontiguousarray(w_packed, dtype="<u4").view(np.uint8)
        bit_arr = np.unpackbits(raw_bytes, axis=1, bitorder="little")[:, : cols * int(bits)]
        bit_arr = bit_arr.reshape(rows, cols, int(bits))
        weights = (1 << np.arange(int(bits), dtype=np.uint32))[None, None, :]
        unpacked = np.sum(bit_arr.astype(np.uint32) * weights, axis=2)
    q = unpacked.astype(np.float32).reshape(rows, n_groups, int(group_size))
    sc = scales.astype(np.float32)[:, :, None]
    bi = biases.astype(np.float32)[:, :, None]
    return (q * sc + bi).reshape(rows, cols)


def _load_linear_np(raw: Mapping[str, np.ndarray], prefix: str, *, bits: int, group_size: int) -> np.ndarray:
    wk = f"{prefix}.weight"
    sk = f"{prefix}.scales"
    bk = f"{prefix}.biases"
    if sk in raw and bk in raw:
        return _dequantize_mlx_affine_np(raw[wk], raw[sk], raw[bk], bits=bits, group_size=group_size)
    return np.asarray(raw[wk], dtype=np.float32)


def _top_orthonormal_sketch(mat_rows: np.ndarray, r_sketch: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-r right singular vectors (D, r) and singular values (r,) of rows (N, D) in FP64."""
    m = np.asarray(mat_rows, dtype=np.float64)
    if m.ndim != 2 or m.size == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    n, d = m.shape
    r = min(int(r_sketch), n, d)
    if n <= d:
        g = m @ m.T
        ev, u = np.linalg.eigh(0.5 * (g + g.T))
        ord_i = np.argsort(-ev)[:r]
        ev = np.maximum(ev[ord_i], 0.0)
        keep = ev > 1e-18 * max(float(ev[0]), 1.0)
        if not np.any(keep):
            return np.zeros((d, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        ev, u = ev[keep], u[:, ord_i[keep]]
        sv = np.sqrt(ev)
        v = (m.T @ u) / sv[None, :]
        return np.ascontiguousarray(v, dtype=np.float32), np.ascontiguousarray(sv, dtype=np.float32)
    g = m.T @ m
    ev, v = np.linalg.eigh(0.5 * (g + g.T))
    ord_i = np.argsort(-ev)[:r]
    ev = np.maximum(ev[ord_i], 0.0)
    keep = ev > 1e-18 * max(float(ev[0]), 1.0)
    if not np.any(keep):
        return np.zeros((d, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.ascontiguousarray(v[:, ord_i[keep]], dtype=np.float32), np.ascontiguousarray(np.sqrt(ev[keep]), dtype=np.float32)


def extract_cartridge_sketch_np(
    safetensors_path: Path | str,
    sidecar_meta: Mapping[str, Any] | None = None,
    *,
    r_sketch: int = 16,
) -> dict[str, Any]:
    """Extract low-rank scry read/write compatibility sketches (D, r) on pure CPU from any packed or raw cartridge."""
    p = Path(safetensors_path)
    meta = dict(sidecar_meta) if sidecar_meta is not None else (
        json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) if p.with_suffix(".json").is_file() else {}
    )
    raw = load_st_np(str(p))
    kind = str(meta.get("kind", "dense_fp32"))
    gs = int(meta.get("group_size") or 64)

    if kind in ("tucker_swiglu", "tucker_1leg"):
        bb = int(meta.get("bits_basis") or meta.get("bits") or 4)
        bc = int(meta.get("bits_core") or meta.get("bits") or 4)
        q_in = _load_linear_np(raw, "q_in", bits=bb, group_size=gs)     # (r_in, D)
        a_g = _load_linear_np(raw, "a_g", bits=bc, group_size=gs)       # (d_ff, r_in)
        a_d = _load_linear_np(raw, "a_d", bits=bc, group_size=gs)       # (r_out, d_ff)
        q_out = _load_linear_np(raw, "q_out", bits=bb, group_size=gs)   # (D, r_out)
        if kind == "tucker_swiglu" and ("a_u.weight" in raw):
            a_u = _load_linear_np(raw, "a_u", bits=bc, group_size=gs)
            # Energy-weighted read rows in r_in space: [a_g; a_u] @ q_in -> project via Gram of [a_g; a_u]
            gu_r = np.vstack([a_g, a_u]).astype(np.float64)
            u_r_sub, s_r_sub = _top_orthonormal_sketch(gu_r, r_sketch)
            read_rows = (u_r_sub * s_r_sub[None, :]).T @ q_in.astype(np.float64)
        else:
            u_r_sub, s_r_sub = _top_orthonormal_sketch(a_g.astype(np.float64), r_sketch)
            read_rows = (u_r_sub * s_r_sub[None, :]).T @ q_in.astype(np.float64)
        u_w_sub, s_w_sub = _top_orthonormal_sketch(a_d.T.astype(np.float64), r_sketch)
        write_rows = (u_w_sub * s_w_sub[None, :]).T @ q_out.T.astype(np.float64)
    else:
        bits = int(meta.get("bits") or 4)
        wg = _load_linear_np(raw, "gate_proj", bits=bits, group_size=gs)
        wu = _load_linear_np(raw, "up_proj", bits=bits, group_size=gs)
        wd = _load_linear_np(raw, "down_proj", bits=bits, group_size=gs)
        read_rows = np.vstack([wg, wu])
        write_rows = wd.T

    u_read, s_read = _top_orthonormal_sketch(read_rows, r_sketch)
    u_write, s_write = _top_orthonormal_sketch(write_rows, r_sketch)
    return {
        "d_model": int(u_read.shape[0]),
        "u_read": u_read,
        "s_read": s_read,
        "u_write": u_write,
        "s_write": s_write,
        "kind": kind,
    }


def save_rkey(path: Path | str, rec: RKeyRecord) -> dict[str, Any]:
    """Serialize an `RKeyRecord` to a compact `.rkey.npz` file (~16-24 KiB in FP16)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps({
        "schema": RKEY_SCHEMA_VERSION,
        "name": rec.name,
        "core_abi": rec.core_abi,
        "chassis_anchor_sha256": rec.chassis_anchor_sha256,
        "species": rec.species,
        "corpus_style": rec.corpus_style,
        "energy_mean": float(rec.energy_mean),
        "energy_p95": float(rec.energy_p95),
        "prompt_null_mean": float(rec.prompt_null_mean),
        "prompt_null_std": float(rec.prompt_null_std),
    })
    payload: dict[str, np.ndarray] = {
        "meta_bytes": np.frombuffer(meta_json.encode("utf-8"), dtype=np.uint8),
        "u_read": np.ascontiguousarray(rec.u_read, dtype=np.float16),
        "s_read": np.ascontiguousarray(rec.s_read, dtype=np.float32),
        "u_write": np.ascontiguousarray(rec.u_write, dtype=np.float16),
        "s_write": np.ascontiguousarray(rec.s_write, dtype=np.float32),
    }
    if rec.pca_key is not None and rec.pca_key.size > 0:
        payload["pca_key"] = np.ascontiguousarray(rec.pca_key, dtype=np.float16)
    np.savez_compressed(str(p), **payload)
    return {"path": str(p), "bytes": int(p.stat().st_size)}


def load_rkey(path: Path | str) -> RKeyRecord:
    """Load and validate an `RKeyRecord` from `.rkey.npz` (`allow_pickle=False`)."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta_bytes"].tolist()).decode("utf-8"))
        if int(meta.get("schema", 0)) != RKEY_SCHEMA_VERSION:
            raise ValueError(f"Unsupported rkey schema {meta.get('schema')!r} in {p.name}")
        pca_k = np.asarray(z["pca_key"], dtype=np.float16) if "pca_key" in z.files else None
        return RKeyRecord(
            name=str(meta["name"]),
            core_abi=str(meta["core_abi"]),
            chassis_anchor_sha256=str(meta.get("chassis_anchor_sha256", "")),
            species=str(meta.get("species", "skill")),
            corpus_style=str(meta.get("corpus_style", "unspecified")),
            u_read=np.asarray(z["u_read"], dtype=np.float32),
            s_read=np.asarray(z["s_read"], dtype=np.float32),
            u_write=np.asarray(z["u_write"], dtype=np.float32),
            s_write=np.asarray(z["s_write"], dtype=np.float32),
            energy_mean=float(meta.get("energy_mean", 0.0)),
            energy_p95=float(meta.get("energy_p95", 0.0)),
            pca_key=pca_k,
            prompt_null_mean=float(meta.get("prompt_null_mean", 0.0)),
            prompt_null_std=float(meta.get("prompt_null_std", 1.0)),
        )


def _sketch_gram_cos(u1: np.ndarray, s1: np.ndarray, u2: np.ndarray, s2: np.ndarray) -> float:
    """Exact Frobenius cosine between weighted covariance sketches U1 diag(s1^2) U1^T and U2 diag(s2^2) U2^T."""
    if u1.size == 0 or u2.size == 0:
        return 0.0
    a = np.asarray(u1, dtype=np.float64) * np.asarray(s1, dtype=np.float64)[None, :]
    b = np.asarray(u2, dtype=np.float64) * np.asarray(s2, dtype=np.float64)[None, :]
    c11 = float(np.sum((a.T @ a) ** 2))
    c22 = float(np.sum((b.T @ b) ** 2))
    if c11 <= 1e-30 or c22 <= 1e-30:
        return 0.0
    c12 = float(np.sum((a.T @ b) ** 2))
    return float(np.clip(c12 / math.sqrt(c11 * c22), 0.0, 1.0))


def _regulator_from_gram(g: np.ndarray) -> float:
    if g.shape[0] == 0:
        return 1.0
    ev = np.maximum(np.linalg.eigvalsh(0.5 * (g + g.T)), 1e-18)
    return round(float(math.exp(float(np.mean(np.log(ev))))), 5)


def check_native_stack_compatibility(
    records: Sequence[RKeyRecord],
    *,
    expected_abi: str | None = None,
    expected_anchor: str | None = None,
    r7_warn_threshold: float = 0.25,
) -> dict[str, Any]:
    """<10ms pure-CPU pre-flight scry compatibility audit over arbitrary native cartridges."""
    recs = list(records)
    names = [r.name for r in recs]
    m = len(recs)
    errors: list[str] = []
    warnings: list[str] = []

    # 1. ABI & chassis anchor consistency
    abis = {r.core_abi for r in recs if r.core_abi}
    if expected_abi and any(r.core_abi != expected_abi for r in recs):
        bad = [r.name for r in recs if r.core_abi != expected_abi]
        errors.append(f"ABI mismatch (expected {expected_abi}): {bad}")
    elif len(abis) > 1:
        errors.append(f"Mixed Core ABIs in one stack: {sorted(abis)}")
    if expected_anchor:
        bad_a = [r.name for r in recs if r.chassis_anchor_sha256 and r.chassis_anchor_sha256 != expected_anchor]
        if bad_a:
            warnings.append(f"Chassis anchor differs from active core on: {bad_a}")

    # 2. Same-family sibling version collision check (e.g. sql_analyst_v1 + sql_analyst_v2)
    by_family: dict[str, list[str]] = {}
    for r in recs:
        fam, _ = parse_cartridge_family(r.name)
        by_family.setdefault(fam, []).append(r.name)
    for fam, members in sorted(by_family.items()):
        if len(members) > 1:
            warnings.append(f"Sibling version collision in family '{fam}': {sorted(members)}")

    # 3. Corpus-Style Symmetry Guard (prevent bilingual-vs-native language hijack)
    lang_styles = {r.corpus_style for r in recs if r.corpus_style in ("bilingual_en_x", "native_script")}
    if len(lang_styles) > 1:
        warnings.append(f"Corpus-Style Symmetry violation: mixed {sorted(lang_styles)} language cartridges")

    # 4. Read/Write Gram Regulators & R7 pairwise overlap
    g_read = np.eye(m, dtype=np.float64)
    g_write = np.eye(m, dtype=np.float64)
    g_3d = np.eye(m, dtype=np.float64)
    max_pair: dict[str, Any] | None = None
    max_r7 = -1.0
    for i in range(m):
        for j in range(i + 1, m):
            rc = _sketch_gram_cos(recs[i].u_read, recs[i].s_read, recs[j].u_read, recs[j].s_read)
            wc = _sketch_gram_cos(recs[i].u_write, recs[i].s_write, recs[j].u_write, recs[j].s_write)
            c3 = math.sqrt(rc * wc)
            g_read[i, j] = g_read[j, i] = rc
            g_write[i, j] = g_write[j, i] = wc
            g_3d[i, j] = g_3d[j, i] = c3
            if c3 > max_r7:
                max_r7 = c3
                max_pair = {"pair": [names[i], names[j]], "read_cos": round(rc, 4), "write_cos": round(wc, 4), "r7_joint": round(c3, 4)}
            if c3 >= float(r7_warn_threshold):
                warnings.append(f"High R7 subspace overlap ({c3:.3f}): {names[i]} <-> {names[j]}")

    read_reg = _regulator_from_gram(g_read)
    write_reg = _regulator_from_gram(g_write)
    reg_3d = _regulator_from_gram(g_3d)
    if errors:
        verdict = "incompatible"
    elif warnings or reg_3d < 0.85:
        verdict = "warn"
    else:
        verdict = "clean"

    return {
        "verdict": verdict,
        "n_cartridges": m,
        "names": names,
        "read_regulator": read_reg,
        "write_regulator": write_reg,
        "sketch_3d_regulator": reg_3d,
        "max_pair": max_pair,
        "warnings": warnings,
        "errors": errors,
    }


def format_compat_report(rep: Mapping[str, Any]) -> str:
    """Format a pre-flight native stack compatibility audit for terminal or REPL `/compat`."""
    mp = rep.get("max_pair")
    pair_s = f"{mp['pair'][0]} <-> {mp['pair'][1]} (r7={mp['r7_joint']:.4f}, R={mp['read_cos']:.3f}, W={mp['write_cos']:.3f})" if mp else "n/a"
    lines = [
        f"Native Stack Compatibility: {str(rep.get('verdict', 'unknown')).upper()} ({rep.get('n_cartridges', 0)} carts)",
        f"  Regulators : sketch_3d={rep.get('sketch_3d_regulator')} | write={rep.get('write_regulator')} | read={rep.get('read_regulator')}",
        f"  Max Pair   : {pair_s}",
    ]
    for e in rep.get("errors", ()):
        lines.append(f"  [ERROR] {e}")
    for w in rep.get("warnings", ()):
        lines.append(f"  [WARN]  {w}")
    return "\n".join(lines)
