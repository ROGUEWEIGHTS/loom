# Depends on: __future__, gc, json, shutil, time, pathlib, typing, numpy, mlx.core, mlx.nn, loom.pack.schema.
# Provides: MLX Q4 safetensors .loomcart/ quantizer, LoomCore Lite/Q4 compressor, and in-memory Q4 host quantizer (zero hardcoded user paths).
"""MLX quantization utilities for LoomCore, .loomcart/ packs, and in-memory 1B hosts."""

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

from loom.pack.opt_mse import balsort_swiglu_expert_np, quantize_opt_mse_affine_np
from loom.pack.schema import sha256_file, validate_discovery_mechanism, validate_loomcore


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


def _target_bits_for_module(
    mod_path: str, *, bits: int, embed_bits: int | None, hc_bits: int | None, shared_bits: int | None
) -> int:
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
    """Re-quantize an extracted LoomCore package (default: Lite = Q6 OS + Q8 HC + Q4 L00)."""
    t0 = time.perf_counter()
    src_core_dir, out_dir = Path(src_core_dir).expanduser(), Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    src_cfg = json.loads((src_core_dir / "config.json").read_text())
    src_q = src_cfg.get("quantization", {})
    def_src_bits, def_src_gs, def_src_mode = int(src_q.get("bits", 6)), int(src_q.get("group_size", 64)), str(src_q.get("mode", "affine"))

    raw = mx.load(str(src_core_dir / "loomcore.safetensors"))
    quant_prefixes = sorted({k[: -len(".scales")] for k in raw if k.endswith(".scales")})
    quant_keys = {f"{p}.{a}" for p in quant_prefixes for a in ("weight", "scales", "biases")}
    out_tensors: dict[str, mx.array] = {k: v for k, v in raw.items() if k not in quant_keys}
    new_q: dict[str, Any] = {"bits": int(bits), "group_size": int(group_size), "mode": "affine"}

    for p in quant_prefixes:
        ov = src_q.get(p) if isinstance(src_q.get(p), dict) else {}
        s_bits, s_gs, s_mode = int(ov.get("bits", def_src_bits)), int(ov.get("group_size", def_src_gs)), str(ov.get("mode", def_src_mode))
        d_bits = _target_bits_for_module(p, bits=bits, embed_bits=embed_bits, hc_bits=hc_bits, shared_bits=shared_bits)
        w_in, sc_in, bi_in = raw[f"{p}.weight"], raw[f"{p}.scales"], raw.get(f"{p}.biases")
        in_dim = int(sc_in.shape[-1]) * s_gs
        d_gs = int(group_size) if (in_dim % group_size == 0) else s_gs
        if d_bits == s_bits and d_gs == s_gs and s_mode == "affine":
            qw, qsc, qbi = w_in, sc_in, bi_in
        else:
            qw, qsc, qbi = _requantize_triplet(w_in, sc_in, bi_in, src_bits=s_bits, src_group_size=s_gs, src_mode=s_mode, dst_bits=d_bits, dst_group_size=d_gs)
            mx.eval(qw, qsc, *([qbi] if qbi is not None else []))
        out_tensors[f"{p}.weight"], out_tensors[f"{p}.scales"] = qw, qsc
        if qbi is not None:
            out_tensors[f"{p}.biases"] = qbi
        if d_bits != bits or d_gs != group_size:
            new_q[p] = {"bits": d_bits, "group_size": d_gs, "mode": "affine"}

    weights_path = out_dir / "loomcore.safetensors"
    mx.save_safetensors(str(weights_path), out_tensors)
    core_bytes, n_tensors = sum(int(v.nbytes) for v in out_tensors.values()), len(out_tensors)
    del raw, out_tensors
    gc.collect()
    mx.clear_cache()

    src_l00, l00_path, l00_bytes = src_core_dir / "l00_forge_experts.safetensors", out_dir / "l00_forge_experts.safetensors", 0
    if src_l00.is_file():
        src_eq = src_cfg.get("l00_quantization", src_cfg.get("expert_quantization", {}))
        l00_raw = mx.load(str(src_l00))
        l00_out: dict[str, mx.array] = {}
        for p in sorted({k[: -len(".scales")] for k in l00_raw if k.endswith(".scales")}):
            qw, qsc, qbi = _requantize_triplet(
                l00_raw[f"{p}.weight"], l00_raw[f"{p}.scales"], l00_raw.get(f"{p}.biases"),
                src_bits=int(src_eq.get("bits", 6)), src_group_size=int(src_eq.get("group_size", 64)),
                src_mode=str(src_eq.get("mode", "affine")), dst_bits=l00_bits, dst_group_size=l00_group_size,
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

    out_cfg = {**src_cfg, "loomcore_version": "1.0", "quantization": new_q, "l00_quantization": {"bits": int(l00_bits), "group_size": int(l00_group_size), "mode": "affine"}}
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(out_cfg, indent=2) + "\n")
    copied = []
    for fp in sorted(src_core_dir.iterdir()):
        if fp.is_file() and fp.name not in ("loomcore.safetensors", "l00_forge_experts.safetensors", "config.json", "manifest.json"):
            shutil.copy2(fp, out_dir / fp.name)
            copied.append(fp.name)

    src_m = json.loads((src_core_dir / "manifest.json").read_text())
    files: dict[str, dict[str, Any]] = {
        "loomcore.safetensors": {"sha256": sha256_file(weights_path), "bytes": int(weights_path.stat().st_size)},
        "config.json": {"sha256": sha256_file(cfg_path), "bytes": int(cfg_path.stat().st_size)},
    }
    if l00_bytes > 0:
        files["l00_forge_experts.safetensors"] = {"sha256": sha256_file(l00_path), "bytes": int(l00_path.stat().st_size)}
    manifest = {
        **src_m, "schema_version": "1.0", "n_tensors": n_tensors, "tensor_bytes": core_bytes,
        "disk_gb": round(weights_path.stat().st_size / 1e9, 4),
        "l00_disk_gb": round(l00_path.stat().st_size / 1e9, 4) if l00_bytes > 0 else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2), "tokenizer_files": copied, "files": files,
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
            out[k] = mx.array(arr, dtype=mx.uint16).view(mx.bfloat16) if ((k.endswith("_scales") or k.endswith("_biases")) and arr.dtype == np.uint16) else mx.array(arr)
    return out


def _gauge_balance_swiglu_mx(
    w_up: mx.array,
    w_down: mx.array,
    *,
    metric: str = "l2",
    clip_scale: float = 1e4,
) -> tuple[mx.array, mx.array]:
    """Exact function-preserving monomial balancing W_up' = D W_up, W_down' = W_down D^{-1} per expert."""
    wu = w_up.astype(mx.float32)    # (E, d_ff, D) or (d_ff, D)
    wd = w_down.astype(mx.float32)  # (E, D, d_ff) or (D, d_ff)
    if metric == "l2":
        n_up = mx.sqrt(mx.sum(wu * wu, axis=-1))
        n_down = mx.sqrt(mx.sum(wd * wd, axis=-2))
    elif metric == "linf":
        n_up = mx.max(mx.abs(wu), axis=-1)
        n_down = mx.max(mx.abs(wd), axis=-2)
    else:
        raise ValueError(f"Unsupported gauge-balance metric {metric!r}; expected 'l2' or 'linf'")
    valid = (n_up > 1e-12) & (n_down > 1e-12)
    ratio = mx.where(valid, n_down / mx.maximum(n_up, 1e-12), mx.ones_like(n_up))
    scales = mx.clip(mx.sqrt(ratio), 1.0 / float(clip_scale), float(clip_scale))
    wu_bal = (wu * scales[..., None]).astype(mx.bfloat16)
    wd_bal = (wd / scales[..., None, :]).astype(mx.bfloat16)
    return wu_bal, wd_bal


def _quantize_mat_mx(
    mat_bf16: mx.array, *, bits: int, group_size: int, opt_mse: bool = False, n_lloyd_iters: int = 3
) -> tuple[mx.array, mx.array, mx.array | None]:
    if opt_mse and int(bits) in (2, 3):
        pw, psc, pbi = quantize_opt_mse_affine_np(
            np.asarray(mat_bf16.astype(mx.float32)), bits=int(bits), group_size=int(group_size), n_lloyd_iters=n_lloyd_iters,
        )
        return mx.array(pw, dtype=mx.uint32), mx.array(psc, dtype=mx.float32).astype(mx.bfloat16), mx.array(pbi, dtype=mx.float32).astype(mx.bfloat16)
    res = mx.quantize(mat_bf16, group_size=int(group_size), bits=int(bits), mode="affine")
    return (res[0], res[1], res[2]) if len(res) == 3 else (res[0], res[1], None)


def compress_cartridge_q4(
    src_cart_dir: Path,
    out_dir: Path,
    *,
    bits: int = 4,
    group_size: int = 64,
    src_bits: int | None = None,
    src_group_size: int | None = None,
    gauge_balance: bool = False,
    sort_neurons: bool = False,
    opt_mse: bool = False,
    balance_metric: str = "l2",
) -> dict[str, Any]:
    """Re-quantize a packed .loomcart/ (optionally with exact Bal+Sort SwiGLU gauge & Lloyd-Max OptMSE)."""
    src_cart_dir, out_dir = Path(src_cart_dir).expanduser(), Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads((src_cart_dir / "manifest.json").read_text())
    validate_discovery_mechanism(m)
    src_eq = m.get("expert_quantization", {})
    s_bits = int(src_bits if src_bits is not None else src_eq.get("bits", 6))
    s_gs = int(src_group_size if src_group_size is not None else src_eq.get("group_size", 64))
    s_mode = str(src_eq.get("mode", "affine"))

    raw = _load_cart_raw_arrays(src_cart_dir)
    out_tensors: dict[str, mx.array] = {}
    prefixes = sorted({k[: -len("_scales")] for k in raw if k.endswith("_scales")})
    if not prefixes:
        raise ValueError(f"No quantized *_scales tensors found in {src_cart_dir}; cannot re-quantize unquantized cartridge via compress_cartridge_q4")
    handled: set[str] = set()
    if gauge_balance or sort_neurons:
        layer_tags = sorted({p[: -len("_up_proj")] for p in prefixes if p.endswith("_up_proj") and f"{p[: -len('_up_proj')]}_down_proj" in prefixes})
        for tag in layer_tags:
            pg, pu, pd = f"{tag}_gate_proj", f"{tag}_up_proj", f"{tag}_down_proj"
            fp_u = mx.dequantize(raw[f"{pu}_weight"], raw[f"{pu}_scales"], raw.get(f"{pu}_biases"), group_size=s_gs, bits=s_bits, mode=s_mode)
            fp_d = mx.dequantize(raw[f"{pd}_weight"], raw[f"{pd}_scales"], raw.get(f"{pd}_biases"), group_size=s_gs, bits=s_bits, mode=s_mode)
            if sort_neurons and pg in prefixes:
                fp_g = mx.dequantize(raw[f"{pg}_weight"], raw[f"{pg}_scales"], raw.get(f"{pg}_biases"), group_size=s_gs, bits=s_bits, mode=s_mode)
                g_np, u_np, d_np = np.asarray(fp_g.astype(mx.float32)), np.asarray(fp_u.astype(mx.float32)), np.asarray(fp_d.astype(mx.float32))
                tg, tu, td = [], [], []
                for j in range(g_np.shape[0]):
                    gj, uj, dj = balsort_swiglu_expert_np(g_np[j], u_np[j], d_np[j], monomial_balance=gauge_balance, sort_neurons=True)
                    tg.append(gj); tu.append(uj); td.append(dj)
                triplets = ((pg, mx.array(np.stack(tg)).astype(mx.bfloat16)), (pu, mx.array(np.stack(tu)).astype(mx.bfloat16)), (pd, mx.array(np.stack(td)).astype(mx.bfloat16)))
            else:
                wu_b, wd_b = _gauge_balance_swiglu_mx(fp_u, fp_d, metric=balance_metric)
                triplets = ((pu, wu_b), (pd, wd_b))
            for p_name, fp_bal in triplets:
                qw, qsc, qbi = _quantize_mat_mx(fp_bal, bits=bits, group_size=group_size, opt_mse=opt_mse)
                mx.eval(qw, qsc, *([qbi] if qbi is not None else []))
                out_tensors[f"{p_name}_weight"], out_tensors[f"{p_name}_scales"] = qw, qsc
                if qbi is not None:
                    out_tensors[f"{p_name}_biases"] = qbi
                handled.add(p_name)

    for p in prefixes:
        if p in handled:
            continue
        fp = mx.dequantize(raw[f"{p}_weight"], raw[f"{p}_scales"], raw.get(f"{p}_biases"), group_size=s_gs, bits=s_bits, mode=s_mode).astype(mx.bfloat16)
        qw, qsc, qbi = _quantize_mat_mx(fp, bits=bits, group_size=group_size, opt_mse=opt_mse)
        mx.eval(qw, qsc, *([qbi] if qbi is not None else []))
        out_tensors[f"{p}_weight"], out_tensors[f"{p}_scales"] = qw, qsc
        if qbi is not None:
            out_tensors[f"{p}_biases"] = qbi

    sf_path = out_dir / "experts.safetensors"
    mx.save_safetensors(str(sf_path), out_tensors)
    del raw, out_tensors
    gc.collect()
    mx.clear_cache()

    out_m = {
        **m, "weights_included": True, "weights_format": "safetensors",
        "expert_quantization": {
            "bits": int(bits), "group_size": int(group_size), "mode": "affine",
            **({"gauge_balanced": balance_metric} if gauge_balance else {}),
            **({"sort_neurons": True} if sort_neurons else {}),
            **({"opt_mse": True} if opt_mse else {}),
        },
        "files": {"experts.safetensors": {"sha256": sha256_file(sf_path), "bytes": int(sf_path.stat().st_size)}},
    }
    (out_dir / "manifest.json").write_text(json.dumps(out_m, indent=2) + "\n")
    return out_m


def quantize_host_in_memory(host_m: nn.Module, *, bits: int = 4, group_size: int = 64) -> nn.Module:
    """Quantize a loaded mlx_lm host model in-place to Q4 (~0.85 GB for 1B models)."""
    nn.quantize(host_m, group_size=int(group_size), bits=int(bits))
    mx.eval(host_m.parameters())
    gc.collect()
    mx.clear_cache()
    return host_m
