# Depends on: __future__, gc, json, shutil, time, pathlib, typing, numpy, mlx.core, mlx.nn, loom.schema.
# Provides: Fast Q4/Lite re-quantization for LoomCore, Q4 safetensors .loomcart/ compression, and optional in-memory Q4 quantization for small host models.
"""Compression utilities for LoomCore structural OS, L00 forge, and .loomcart/ packs."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from loom.schema import sha256_file, validate_loomcore


def _requantize_triplet(
    w: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    src_bits: int,
    src_group_size: int,
    src_mode: str = "affine",
    dst_bits: int = 4,
    dst_group_size: int = 64,
    dst_mode: str = "affine",
) -> tuple[mx.array, mx.array, mx.array | None]:
    fp = mx.dequantize(w, scales, biases, group_size=src_group_size, bits=src_bits, mode=src_mode).astype(mx.bfloat16)
    res = mx.quantize(fp, group_size=dst_group_size, bits=dst_bits, mode=dst_mode)
    return (res[0], res[1], res[2]) if len(res) == 3 else (res[0], res[1], None)


def _target_bits(mod_path: str, *, bits: int, embed_bits: int | None, hc_bits: int | None, shared_bits: int | None) -> int:
    if embed_bits is not None and (mod_path == "lm_head" or mod_path.endswith("embed_tokens")):
        return int(embed_bits)
    if hc_bits is not None and "hyper_connection" in mod_path:
        return int(hc_bits)
    if shared_bits is not None and "shared_expert" in mod_path:
        return int(shared_bits)
    return int(bits)


def quantize_loomcore(
    src_core_dir: Path,
    out_dir: Path,
    *,
    bits: int = 6,
    group_size: int = 64,
    embed_bits: int | None = 6,
    hc_bits: int | None = 8,
    shared_bits: int | None = 6,
    l00_bits: int = 4,
    l00_group_size: int = 64,
) -> dict[str, Any]:
    """Re-quantize an extracted LoomCore package (default: Lite Q6 OS + Q8 HC + Q4 L00 = 2.84 GB)."""
    t0 = time.perf_counter()
    src_core_dir, out_dir = Path(src_core_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_cfg = json.loads((src_core_dir / "config.json").read_text())
    src_q = src_cfg.get("quantization", {})
    def_sb, def_sgs, def_sm = int(src_q.get("bits", 6)), int(src_q.get("group_size", 64)), str(src_q.get("mode", "affine"))

    raw = mx.load(str(src_core_dir / "loomcore.safetensors"))
    q_prefixes = sorted({k[: -len(".scales")] for k in raw if k.endswith(".scales")})
    q_keys = {f"{p}.{suf}" for p in q_prefixes for suf in ("weight", "scales", "biases")}

    out_tensors: dict[str, mx.array] = {k: v for k, v in raw.items() if k not in q_keys}
    new_q: dict[str, Any] = {"bits": int(bits), "group_size": int(group_size), "mode": "affine"}

    for p in q_prefixes:
        ov = src_q.get(p) if isinstance(src_q.get(p), dict) else {}
        s_b, s_gs, s_m = int(ov.get("bits", def_sb)), int(ov.get("group_size", def_sgs)), str(ov.get("mode", def_sm))
        d_b = _target_bits(p, bits=bits, embed_bits=embed_bits, hc_bits=hc_bits, shared_bits=shared_bits)
        w_in, sc_in, bi_in = raw[f"{p}.weight"], raw[f"{p}.scales"], raw.get(f"{p}.biases")
        in_dim = int(sc_in.shape[-1]) * s_gs
        d_gs = int(group_size) if (in_dim % group_size == 0) else s_gs
        if d_b == s_b and d_gs == s_gs and s_m == "affine":
            qw, qsc, qbi = w_in, sc_in, bi_in
        else:
            qw, qsc, qbi = _requantize_triplet(w_in, sc_in, bi_in, src_bits=s_b, src_group_size=s_gs, src_mode=s_m, dst_bits=d_b, dst_group_size=d_gs)
            mx.eval(qw, qsc, *([qbi] if qbi is not None else []))
        out_tensors[f"{p}.weight"], out_tensors[f"{p}.scales"] = qw, qsc
        if qbi is not None:
            out_tensors[f"{p}.biases"] = qbi
        if d_b != bits or d_gs != group_size:
            new_q[p] = {"bits": d_b, "group_size": d_gs, "mode": "affine"}

    weights_path = out_dir / "loomcore.safetensors"
    mx.save_safetensors(str(weights_path), out_tensors)
    core_bytes, n_tensors = sum(int(v.nbytes) for v in out_tensors.values()), len(out_tensors)
    del raw, out_tensors
    gc.collect()
    mx.clear_cache()

    src_l00, l00_path = src_core_dir / "l00_forge_experts.safetensors", out_dir / "l00_forge_experts.safetensors"
    l00_bytes = 0
    if src_l00.is_file():
        src_eq = src_cfg.get("l00_quantization", src_cfg.get("expert_quantization", {}))
        s_eb, s_egs, s_em = int(src_eq.get("bits", 6)), int(src_eq.get("group_size", 64)), str(src_eq.get("mode", "affine"))
        l00_raw = mx.load(str(src_l00))
        l00_out: dict[str, mx.array] = {}
        for p in sorted({k[: -len(".scales")] for k in l00_raw if k.endswith(".scales")}):
            qw, qsc, qbi = _requantize_triplet(
                l00_raw[f"{p}.weight"], l00_raw[f"{p}.scales"], l00_raw.get(f"{p}.biases"),
                src_bits=s_eb, src_group_size=s_egs, src_mode=s_em, dst_bits=l00_bits, dst_group_size=l00_group_size,
            )
            mx.eval(qw, qsc, *([qbi] if qbi is not None else []))
            l00_out[f"{p}.weight"], l00_out[f"{p}.scales"] = qw, qsc
            if qbi is not None:
                l00_out[f"{p}.biases"] = qbi
        mx.save_safetensors(str(l00_path), l00_out)
        l00_bytes = sum(int(v.nbytes) for v in l00_out.values())
        del l00_raw, l00_out
        gc.collect()
        mx.clear_cache()

    out_cfg = {k: v for k, v in src_cfg.items() if k != "donor_path"}
    out_cfg["loomcore_version"] = "1.1"
    out_cfg["quantization"] = new_q
    out_cfg["l00_quantization"] = {"bits": int(l00_bits), "group_size": int(l00_group_size), "mode": "affine"}
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(out_cfg, indent=2) + "\n")

    copied = []
    for fp in sorted(src_core_dir.iterdir()):
        if fp.is_file() and fp.name not in ("loomcore.safetensors", "l00_forge_experts.safetensors", "config.json", "manifest.json"):
            shutil.copy2(fp, out_dir / fp.name)
            copied.append(fp.name)

    src_m = {k: v for k, v in json.loads((src_core_dir / "manifest.json").read_text()).items() if k != "donor_source"}
    files = {
        "loomcore.safetensors": {"sha256": sha256_file(weights_path), "bytes": int(weights_path.stat().st_size)},
        "config.json": {"sha256": sha256_file(cfg_path), "bytes": int(cfg_path.stat().st_size)},
    }
    if l00_bytes > 0:
        files["l00_forge_experts.safetensors"] = {"sha256": sha256_file(l00_path), "bytes": int(l00_path.stat().st_size)}

    manifest = {
        **src_m,
        "schema_version": "1.1",
        "n_tensors": n_tensors,
        "tensor_bytes": core_bytes,
        "disk_gb": round(weights_path.stat().st_size / 1e9, 4),
        "l00_disk_gb": round(l00_path.stat().st_size / 1e9, 4) if l00_bytes > 0 else 0.0,
        "quant_summary": {"core_bits": bits, "group_size": group_size, "embed_bits": embed_bits or bits, "hc_bits": hc_bits or bits, "l00_bits": l00_bits},
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tokenizer_files": copied,
        "files": files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate_loomcore(out_dir)
    return manifest


def _load_cart_raw_arrays(cart_dir: Path) -> dict[str, mx.array]:
    sf = cart_dir / "experts.safetensors"
    if sf.is_file():
        return mx.load(str(sf))
    npz = cart_dir / "experts.npz"
    if not npz.is_file():
        raise FileNotFoundError(f"No experts.safetensors or experts.npz in {cart_dir}")
    out: dict[str, mx.array] = {}
    with np.load(npz, allow_pickle=False) as z:
        for k in z.files:
            arr = z[k]
            out[k] = mx.array(arr, dtype=mx.uint16).view(mx.bfloat16) if (k.endswith(("_scales", "_biases")) and arr.dtype == np.uint16) else mx.array(arr)
    return out


def compress_cartridge_q4(
    src_cart_dir: Path,
    out_dir: Path,
    *,
    bits: int = 4,
    group_size: int = 64,
    src_bits: int | None = None,
    src_group_size: int | None = None,
) -> dict[str, Any]:
    """Re-quantize a packed .loomcart/ to Q4 and seal fast-loading experts.safetensors."""
    src_cart_dir, out_dir = Path(src_cart_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads((src_cart_dir / "manifest.json").read_text())
    src_eq = m.get("expert_quantization", {})
    s_b = int(src_bits if src_bits is not None else src_eq.get("bits", 6))
    s_gs = int(src_group_size if src_group_size is not None else src_eq.get("group_size", 64))
    s_m = str(src_eq.get("mode", "affine"))

    raw = _load_cart_raw_arrays(src_cart_dir)
    out_tensors: dict[str, mx.array] = {}
    for p in sorted({k[: -len("_scales")] for k in raw if k.endswith("_scales")}):
        qw, qsc, qbi = _requantize_triplet(raw[f"{p}_weight"], raw[f"{p}_scales"], raw.get(f"{p}_biases"), src_bits=s_b, src_group_size=s_gs, src_mode=s_m, dst_bits=bits, dst_group_size=group_size)
        mx.eval(qw, qsc, *([qbi] if qbi is not None else []))
        out_tensors[f"{p}_weight"], out_tensors[f"{p}_scales"] = qw, qsc
        if qbi is not None:
            out_tensors[f"{p}_biases"] = qbi

    sf_path = out_dir / "experts.safetensors"
    mx.save_safetensors(str(sf_path), out_tensors)
    del raw, out_tensors
    gc.collect()
    mx.clear_cache()

    files = {"experts.safetensors": {"sha256": sha256_file(sf_path), "bytes": int(sf_path.stat().st_size)}}
    sg_src = src_cart_dir / "silence_gate.npz"
    if sg_src.is_file():
        sg_dst = out_dir / "silence_gate.npz"
        shutil.copy2(sg_src, sg_dst)
        files["silence_gate.npz"] = {"sha256": sha256_file(sg_dst), "bytes": int(sg_dst.stat().st_size)}

    out_m = {**m, "weights_included": True, "weights_format": "safetensors", "expert_quantization": {"bits": int(bits), "group_size": int(group_size), "mode": "affine"}, "files": files}
    (out_dir / "manifest.json").write_text(json.dumps(out_m, indent=2) + "\n")
    return out_m


def quantize_host_in_memory(host_m: nn.Module, *, bits: int = 4, group_size: int = 64) -> nn.Module:
    """Quantize a loaded mlx_lm host model in-place to Q4 (~0.85 GB for 1B models)."""
    nn.quantize(host_m, group_size=int(group_size), bits=int(bits))
    mx.eval(host_m.parameters())
    gc.collect()
    mx.clear_cache()
    return host_m
