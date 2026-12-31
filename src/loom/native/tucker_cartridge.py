# Depends on: __future__, json, pathlib, typing, mlx.core, mlx.nn, numpy, safetensors.numpy, loom.native.blocks (lazy scry.{cartridge_codec,cartridge_mri} for compression only).
# Provides: Directly-executable quantized pure-MLX compressed cartridge modules (`TuckerSwiGLUCartridgeMLX`, `SharedReadAtlasMLX`, `HybridHeadTuckerCartridgeMLX`) plus exact Bal+Sort Q4/Q3 packing (`compress_dense_cartridge_mlx`, `compress_tucker_cartridge_mlx`, `compress_shared_read_atlas_mlx`, `save_packed_cartridge`, `load_packed_cartridge`, `measure_packed_bytes`) for native `LoomVResLoop` models.
"""Executable quantized Tucker-SwiGLU micro-cartridges & Unified Shared-Read Knowledge Atlas in pure MLX."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors.numpy import load_file as load_st_np

from loom.native.blocks import KnowledgeCartridgeMLX


def _orthogonal_gauge(n: int) -> np.ndarray:
    """Exact orthogonal Walsh-Hadamard matrix (if power-of-2) or deterministic Haar-orthogonal equalizer (n, n)."""
    if n <= 1:
        return np.ones((n, n), dtype=np.float64)
    if (n & (n - 1)) == 0:
        h = np.array([[1.0]], dtype=np.float64)
        while h.shape[0] < n:
            h = np.block([[h, h], [h, -h]])
        return h / np.sqrt(float(n))
    rng = np.random.default_rng(20261229 + n)
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s[None, :]


def _quantize_linear_if_div(lin: nn.Linear, bits: int, group_size: int = 64) -> nn.Module:
    in_dim = int(lin.weight.shape[-1])
    gs = group_size if (in_dim % group_size == 0) else (32 if (in_dim % 32 == 0) else 0)
    if bits in (2, 3, 4, 6, 8) and gs > 0:
        return nn.QuantizedLinear.from_linear(lin, group_size=gs, bits=bits)
    lin.weight = lin.weight.astype(mx.float16)
    return lin


class TuckerSwiGLUCartridgeMLX(nn.Module):
    """Subspace-factored SwiGLU (or 1-leg SiLU-Square when `one_leg=True`) executing natively in Q4/Q3."""

    def __init__(self, d_model: int, r_in: int, r_out: int, d_ff: int, *, one_leg: bool = False) -> None:
        super().__init__()
        self.d_model, self.r_in, self.r_out, self.d_ff = int(d_model), int(r_in), int(r_out), int(d_ff)
        self.one_leg = bool(one_leg)
        self.q_in: nn.Module = nn.Linear(d_model, r_in, bias=False)
        self.a_g: nn.Module = nn.Linear(r_in, d_ff, bias=False)
        self.a_u: nn.Module | None = None if self.one_leg else nn.Linear(r_in, d_ff, bias=False)
        self.a_d: nn.Module = nn.Linear(d_ff, r_out, bias=False)
        self.q_out: nn.Module = nn.Linear(r_out, d_model, bias=False)
        self.router = nn.Linear(d_model, 1, bias=True)
        self.write_s0_s2 = mx.array([0.8, 0.8], dtype=mx.float32)

    def __call__(self, h: mx.array) -> tuple[mx.array, mx.array]:
        hx = h.astype(mx.float16)
        g = mx.sigmoid(self.router(hx).astype(mx.float32)).astype(mx.float16)
        q = self.q_in(hx)
        gq = self.a_g(q)
        z = (nn.silu(gq) * gq) if self.one_leg else (nn.silu(gq) * self.a_u(q))
        y = (g * self.q_out(self.a_d(z))).astype(h.dtype)
        return self.write_s0_s2[0].astype(h.dtype) * y, self.write_s0_s2[1].astype(h.dtype) * y


class HybridHeadTuckerCartridgeMLX(nn.Module):
    """Broad-skill hybrid: `n_head` protected full-D Q4 neurons + Composite-Tucker residual on remaining neurons."""

    def __init__(self, d_model: int, n_head: int, r_in: int, r_out: int, d_ff_res: int) -> None:
        super().__init__()
        self.d_model, self.n_head = int(d_model), int(n_head)
        self.r_in, self.r_out, self.d_ff_res = int(r_in), int(r_out), int(d_ff_res)
        self.h_gate: nn.Module = nn.Linear(d_model, n_head, bias=False)
        self.h_up: nn.Module = nn.Linear(d_model, n_head, bias=False)
        self.h_down: nn.Module = nn.Linear(n_head, d_model, bias=False)
        self.q_in: nn.Module = nn.Linear(d_model, r_in, bias=False)
        self.a_g: nn.Module = nn.Linear(r_in, d_ff_res, bias=False)
        self.a_u: nn.Module = nn.Linear(r_in, d_ff_res, bias=False)
        self.a_d: nn.Module = nn.Linear(d_ff_res, r_out, bias=False)
        self.q_out: nn.Module = nn.Linear(r_out, d_model, bias=False)
        self.router = nn.Linear(d_model, 1, bias=True)
        self.write_s0_s2 = mx.array([0.8, 0.8], dtype=mx.float32)

    def __call__(self, h: mx.array) -> tuple[mx.array, mx.array]:
        hx = h.astype(mx.float16)
        g = mx.sigmoid(self.router(hx).astype(mx.float32)).astype(mx.float16)
        y_head = self.h_down(nn.silu(self.h_gate(hx)) * self.h_up(hx))
        q = self.q_in(hx)
        y_res = self.q_out(self.a_d(nn.silu(self.a_g(q)) * self.a_u(q)))
        y = (g * (y_head + y_res)).astype(h.dtype)
        return self.write_s0_s2[0].astype(h.dtype) * y, self.write_s0_s2[1].astype(h.dtype) * y


class _AtlasSkillExpertMLX(nn.Module):
    """One private micro-expert inside a `SharedReadAtlasMLX`."""

    def __init__(self, d_model: int, r_shared: int, r_priv: int, r_out: int, d_ff: int) -> None:
        super().__init__()
        self.r_priv = int(r_priv)
        r_tot = int(r_shared) + int(r_priv)
        self.p_in: nn.Module | None = nn.Linear(d_model, r_priv, bias=False) if r_priv > 0 else None
        self.a_g: nn.Module = nn.Linear(r_tot, d_ff, bias=False)
        self.a_u: nn.Module = nn.Linear(r_tot, d_ff, bias=False)
        self.a_d: nn.Module = nn.Linear(d_ff, r_out, bias=False)
        self.v_out: nn.Module = nn.Linear(r_out, d_model, bias=False)
        self.router = nn.Linear(d_model, 1, bias=True)
        self.write_s0_s2 = mx.array([0.8, 0.8], dtype=mx.float32)

    def forward_with_shared(self, hx: mx.array, q_shared: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        g_scalar = mx.sigmoid(self.router(hx).astype(mx.float32))
        q = q_shared if self.p_in is None else mx.concatenate([q_shared, self.p_in(hx)], axis=-1)
        z = nn.silu(self.a_g(q)) * self.a_u(q)
        y = g_scalar.astype(mx.float16) * self.v_out(self.a_d(z))
        w_avg = (0.5 * (self.write_s0_s2[0] + self.write_s0_s2[1])).astype(mx.float16)
        return w_avg * y, g_scalar, y


class SharedReadAtlasMLX(nn.Module):
    """Unified multi-skill Knowledge Atlas: ONE shared read projection Q_0 + M private micro-experts."""

    def __init__(self, d_model: int, r_shared_in: int, skill_specs: Mapping[str, tuple[int, int, int]], *, top_k: int | None = None) -> None:
        super().__init__()
        self.d_model, self.r_shared_in = int(d_model), int(r_shared_in)
        self.top_k = top_k
        self.q_shared_in: nn.Module = nn.Linear(d_model, r_shared_in, bias=False)
        self.skill_names = sorted(skill_specs.keys())
        self.experts = [
            _AtlasSkillExpertMLX(d_model, r_shared_in, int(skill_specs[nm][0]), int(skill_specs[nm][1]), int(skill_specs[nm][2]))
            for nm in self.skill_names
        ]
        self.active_indices: list[int] | None = None

    def set_active_skills(self, names: list[str] | None) -> None:
        self.active_indices = None if names is None else sorted({self.skill_names.index(n) for n in names if n in self.skill_names})

    def __call__(self, h: mx.array) -> tuple[mx.array, mx.array]:
        hx = h.astype(mx.float16)
        q_sh = self.q_shared_in(hx)
        idxs = list(range(len(self.experts))) if self.active_indices is None else self.active_indices
        if not idxs:
            z = mx.zeros_like(h)
            return z, z
        if self.top_k is not None and int(self.top_k) < len(idxs):
            scores = mx.concatenate([mx.sigmoid(self.experts[i].router(hx).astype(mx.float32)) for i in idxs], axis=-1)
            k = max(1, int(self.top_k))
            # Deterministic exact top-k selection (breaks exact ties by lowest expert index, Astra P2-04)
            order = mx.argsort(-scores, axis=-1)[..., :k]
            total = mx.zeros_like(hx)
            for pos, ei in enumerate(idxs):
                sel = mx.any(order == pos, axis=-1, keepdims=True).astype(mx.float16)
                yi, _, _ = self.experts[ei].forward_with_shared(hx, q_sh)
                total = total + yi * sel
        else:
            total = mx.zeros_like(hx)
            for ei in idxs:
                yi, _, _ = self.experts[ei].forward_with_shared(hx, q_sh)
                total = total + yi
        out = total.astype(h.dtype)
        return out, out


def compress_dense_cartridge_mlx(safetensors_path: Path | str, *, bits: int = 4, group_size: int = 64, keep_neurons: int | None = None) -> tuple[nn.Module, dict[str, Any]]:
    """Canonical Bal+Sort + real MLX affine Q4/Q3/Q2 packing of a dense `KnowledgeCartridgeMLX`."""
    from scry.cartridge_mri import canonical_balance_cartridge

    raw = load_st_np(str(safetensors_path))
    bal = canonical_balance_cartridge(raw["gate_proj.weight"], raw["up_proj.weight"], raw["down_proj.weight"], sort_by_energy=True)
    wg, wu, wd = bal["w_gate"], bal["w_up"], bal["w_down"]
    if keep_neurons is not None and int(keep_neurons) < wg.shape[0]:
        k = max(group_size, int(keep_neurons))
        wg, wu, wd = wg[:k], wu[:k], wd[:, :k]
    d_ff, d_model = wg.shape
    cart = KnowledgeCartridgeMLX(d_model, d_ff)
    cart.gate_proj.weight = mx.array(wg.astype(np.float16))
    cart.up_proj.weight = mx.array(wu.astype(np.float16))
    cart.down_proj.weight = mx.array(wd.astype(np.float16))
    cart.router.weight = mx.array(raw["router.weight"].astype(np.float16))
    cart.router.bias = mx.array(raw["router.bias"].astype(np.float16))
    cart.write_s0_s2 = mx.array(raw["write_s0_s2"].astype(np.float32))
    if bits in (2, 3, 4, 6, 8):
        cart.gate_proj = _quantize_linear_if_div(cart.gate_proj, bits, group_size)
        cart.up_proj = _quantize_linear_if_div(cart.up_proj, bits, group_size)
        cart.down_proj = _quantize_linear_if_div(cart.down_proj, bits, group_size)
    mx.eval(cart.parameters())
    return cart, {"kind": "dense_balsort", "d_model": d_model, "d_ff": d_ff, "bits": bits, "group_size": group_size}


def compress_tucker_cartridge_mlx(
    safetensors_path: Path | str, *, r_in: int = 128, r_out: int = 64, keep_neurons: int | None = None,
    method: str = "composite_als", one_leg: bool = False, bits_basis: int = 4, bits_core: int = 4,
    group_size: int = 64, n_als_iter: int = 3,
) -> tuple[TuckerSwiGLUCartridgeMLX, dict[str, Any]]:
    """Build a directly-executable quantized `TuckerSwiGLUCartridgeMLX`."""
    from scry.cartridge_codec import composite_tucker_factors

    raw = load_st_np(str(safetensors_path))
    wg_raw = np.asarray(raw["gate_proj.weight"], dtype=np.float64)
    wu_raw = np.asarray(raw["up_proj.weight"], dtype=np.float64)
    wd_raw = np.asarray(raw["down_proj.weight"], dtype=np.float64)
    if one_leg:
        gn2 = np.maximum(np.sum(wg_raw * wg_raw, axis=1), 1e-30)
        alpha = np.sum(wu_raw * wg_raw, axis=1) / gn2
        wu_raw = wg_raw.copy()
        wd_raw = wd_raw * alpha[None, :]
    fac = composite_tucker_factors(wg_raw, wu_raw, wd_raw, r_in=r_in, r_out=r_out, method=method, n_als_iter=n_als_iter, keep_neurons=keep_neurons)
    d_model, d_ff = int(wg_raw.shape[1]), int(fac["d_ff"])
    h_in, h_out = _orthogonal_gauge(fac["r_in"]), _orthogonal_gauge(fac["r_out"])
    mod = TuckerSwiGLUCartridgeMLX(d_model, fac["r_in"], fac["r_out"], d_ff, one_leg=one_leg)
    mod.q_in.weight = mx.array((fac["q_in"] @ h_in).T.astype(np.float16))
    mod.a_g.weight = mx.array((fac["a_g"] @ h_in).astype(np.float16))
    ad_eq = h_out.T @ fac["a_d"]
    if not one_leg and mod.a_u is not None:
        mod.a_u.weight = mx.array((fac["a_u"] @ h_in).astype(np.float16))
    else:
        bal_s = np.linalg.norm(fac["a_u"], axis=1) / np.maximum(np.linalg.norm(fac["a_g"], axis=1), 1e-30)
        ad_eq = h_out.T @ (fac["a_d"] * bal_s[None, :])
    mod.a_d.weight = mx.array(ad_eq.astype(np.float16))
    mod.q_out.weight = mx.array((fac["q_out"] @ h_out).astype(np.float16))
    mod.router.weight = mx.array(raw["router.weight"].astype(np.float16))
    mod.router.bias = mx.array(raw["router.bias"].astype(np.float16))
    mod.write_s0_s2 = mx.array(raw["write_s0_s2"].astype(np.float32))
    if bits_basis in (2, 3, 4, 6, 8):
        mod.q_in = _quantize_linear_if_div(mod.q_in, bits_basis, group_size)
        mod.q_out = _quantize_linear_if_div(mod.q_out, bits_basis, group_size)
    if bits_core in (2, 3, 4, 6, 8):
        mod.a_g = _quantize_linear_if_div(mod.a_g, bits_core, group_size)
        if not one_leg and mod.a_u is not None:
            mod.a_u = _quantize_linear_if_div(mod.a_u, bits_core, group_size)
        mod.a_d = _quantize_linear_if_div(mod.a_d, bits_core, group_size)
    mx.eval(mod.parameters())
    meta = {"kind": "tucker_1leg" if one_leg else "tucker_swiglu", "method": method, "d_model": d_model, "r_in": fac["r_in"], "r_out": fac["r_out"], "d_ff": d_ff, "bits_basis": bits_basis, "bits_core": bits_core, "group_size": group_size, "tensor_rel_err": fac["tensor_rel_err"]}
    return mod, meta


def compress_shared_read_atlas_mlx(
    cart_paths: Mapping[str, Path | str], *, r_shared_in: int = 64, r_priv_in: int = 32, r_out: int = 32,
    keep_neurons: int | None = None, bits_basis: int = 4, bits_core: int = 4, group_size: int = 64, top_k: int | None = None,
) -> tuple[SharedReadAtlasMLX, dict[str, Any]]:
    """Build ONE unified quantized `SharedReadAtlasMLX` holding M skills with shared Q_0 + private micro-experts."""
    from scry.cartridge_codec import build_shared_read_atlas_factors
    from scry.cartridge_mri import canonical_balance_cartridge

    raws = {}
    for nm, p in sorted(cart_paths.items()):
        r = load_st_np(str(p))
        if keep_neurons is not None and int(r["gate_proj.weight"].shape[0]) > int(keep_neurons):
            bal = canonical_balance_cartridge(r["gate_proj.weight"], r["up_proj.weight"], r["down_proj.weight"], sort_by_energy=True)
            k = max(group_size, int(keep_neurons))
            r = {**r, "gate_proj.weight": bal["w_gate"][:k], "up_proj.weight": bal["w_up"][:k], "down_proj.weight": bal["w_down"][:, :k]}
        raws[nm] = r
    fac = build_shared_read_atlas_factors(raws, r_shared_in=r_shared_in, r_priv_in=r_priv_in, r_out=r_out, n_als_iter=2)
    d_model = int(fac["q_shared_in"].shape[0])
    specs = {nm: (r_priv_in, r_out, int(raws[nm]["gate_proj.weight"].shape[0])) for nm in sorted(raws.keys())}
    atlas = SharedReadAtlasMLX(d_model, r_shared_in, specs, top_k=top_k)
    h_sh = _orthogonal_gauge(r_shared_in)
    atlas.q_shared_in.weight = mx.array((fac["q_shared_in"] @ h_sh).T.astype(np.float16))
    if bits_basis in (2, 3, 4, 6, 8):
        atlas.q_shared_in = _quantize_linear_if_div(atlas.q_shared_in, bits_basis, group_size)
    h_pr = _orthogonal_gauge(r_priv_in) if r_priv_in > 0 else None
    h_out = _orthogonal_gauge(r_out)
    t_errs = {}
    for idx, nm in enumerate(atlas.skill_names):
        sk, ex, raw = fac["skills"][nm], atlas.experts[idx], raws[nm]
        t_errs[nm] = sk["tensor_rel_err"]
        if ex.p_in is not None and h_pr is not None:
            ex.p_in.weight = mx.array((sk["p_in"] @ h_pr).T.astype(np.float16))
            if bits_basis in (2, 3, 4, 6, 8):
                ex.p_in = _quantize_linear_if_div(ex.p_in, bits_basis, group_size)
            ag_eq = np.hstack([sk["a_g"][:, :r_shared_in] @ h_sh, sk["a_g"][:, r_shared_in:] @ h_pr])
            au_eq = np.hstack([sk["a_u"][:, :r_shared_in] @ h_sh, sk["a_u"][:, r_shared_in:] @ h_pr])
        else:
            ag_eq, au_eq = sk["a_g"] @ h_sh, sk["a_u"] @ h_sh
        ex.a_g.weight = mx.array(ag_eq.astype(np.float16))
        ex.a_u.weight = mx.array(au_eq.astype(np.float16))
        ex.a_d.weight = mx.array((h_out.T @ sk["a_d"]).astype(np.float16))
        ex.v_out.weight = mx.array((sk["v_out"] @ h_out).astype(np.float16))
        ex.router.weight = mx.array(raw["router.weight"].astype(np.float16))
        ex.router.bias = mx.array(raw["router.bias"].astype(np.float16))
        ex.write_s0_s2 = mx.array(raw["write_s0_s2"].astype(np.float32))
        if bits_core in (2, 3, 4, 6, 8):
            ex.a_g = _quantize_linear_if_div(ex.a_g, bits_core, group_size)
            ex.a_u = _quantize_linear_if_div(ex.a_u, bits_core, group_size)
            ex.a_d = _quantize_linear_if_div(ex.a_d, bits_core, group_size)
        if bits_basis in (2, 3, 4, 6, 8):
            ex.v_out = _quantize_linear_if_div(ex.v_out, bits_basis, group_size)
    mx.eval(atlas.parameters())
    meta = {"kind": "shared_read_atlas", "d_model": d_model, "skills": atlas.skill_names, "skill_d_ff": {nm: int(specs[nm][2]) for nm in atlas.skill_names}, "r_shared_in": r_shared_in, "r_priv_in": r_priv_in, "r_out": r_out, "bits_basis": bits_basis, "bits_core": bits_core, "group_size": group_size, "top_k": top_k, "tensor_rel_errs": t_errs}
    return atlas, meta


def save_packed_cartridge(module: nn.Module, meta: Mapping[str, Any], out_path: Path | str) -> dict[str, Any]:
    """Serialize any quantized dense, Tucker, or SharedReadAtlas module to `.safetensors` + `.json` sidecar."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    flat = dict(nn.utils.tree_flatten(module.parameters()))
    mx.save_safetensors(str(out_p), flat)
    res_bytes = sum(int(v.nbytes) for v in flat.values())
    disk_bytes = int(out_p.stat().st_size)
    full_meta = {**dict(meta), "resident_bytes": res_bytes, "disk_bytes": disk_bytes}
    out_p.with_suffix(".json").write_text(json.dumps(full_meta, indent=2) + "\n", encoding="utf-8")
    return {"path": str(out_p), "size_bytes": disk_bytes, "resident_bytes": res_bytes, "kind": full_meta.get("kind")}


def load_packed_cartridge(path: Path | str) -> tuple[nn.Module, dict[str, Any]]:
    """Cold-load a serialized dense_fp32, Bal+Sort dense, Tucker, or SharedReadAtlas module in <50 ms."""
    p = Path(path)
    meta_p = p.with_suffix(".json")
    if not meta_p.is_file():
        raise FileNotFoundError(f"Missing packed cartridge metadata sidecar {meta_p}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    raw = mx.load(str(p))
    kind = str(meta.get("kind", ""))
    d_model = int(meta["d_model"])
    gs = int(meta.get("group_size") or 64)
    has_q = lambda key: f"{key}.scales" in raw
    if kind in ("dense_fp32", "dense_balsort"):
        d_ff = int(meta.get("d_ff") or raw["gate_proj.weight"].shape[0])
        bits = int(meta.get("bits") or 4)
        mod: nn.Module = KnowledgeCartridgeMLX(d_model, d_ff)
        if has_q("gate_proj"):
            mod.gate_proj = _quantize_linear_if_div(mod.gate_proj, bits, gs)
            mod.up_proj = _quantize_linear_if_div(mod.up_proj, bits, gs)
            mod.down_proj = _quantize_linear_if_div(mod.down_proj, bits, gs)
    elif kind in ("tucker_swiglu", "tucker_1leg"):
        one_leg = kind == "tucker_1leg"
        bb = int(meta.get("bits_basis") or meta.get("bits") or 4)
        bc = int(meta.get("bits_core") or meta.get("bits") or 4)
        mod = TuckerSwiGLUCartridgeMLX(d_model, int(meta["r_in"]), int(meta["r_out"]), int(meta["d_ff"]), one_leg=one_leg)
        if has_q("q_in"): mod.q_in = _quantize_linear_if_div(mod.q_in, bb, gs)
        if has_q("q_out"): mod.q_out = _quantize_linear_if_div(mod.q_out, bb, gs)
        if has_q("a_g"): mod.a_g = _quantize_linear_if_div(mod.a_g, bc, gs)
        if (not one_leg) and mod.a_u is not None and has_q("a_u"): mod.a_u = _quantize_linear_if_div(mod.a_u, bc, gs)
        if has_q("a_d"): mod.a_d = _quantize_linear_if_div(mod.a_d, bc, gs)
    elif kind == "shared_read_atlas":
        r_sh = int(meta.get("r_shared_in") if meta.get("r_shared_in") is not None else meta.get("r_shared", 64))
        r_pr = int(meta.get("r_priv_in") if meta.get("r_priv_in") is not None else meta.get("r_priv", 32))
        r_out = int(meta["r_out"])
        bb = int(meta.get("bits_basis") or meta.get("bits") or 4)
        bc = int(meta.get("bits_core") or meta.get("bits") or 4)
        skills = sorted(str(s) for s in meta["skills"])
        dff_map = meta.get("skill_d_ff") or {}
        def_dff = int(meta.get("keep_neurons") or meta.get("d_ff") or 256)
        specs = {nm: (r_pr, r_out, int(dff_map.get(nm, def_dff))) for nm in skills}
        mod = SharedReadAtlasMLX(d_model, r_sh, specs, top_k=meta.get("top_k"))
        if has_q("q_shared_in"):
            mod.q_shared_in = _quantize_linear_if_div(mod.q_shared_in, bb, gs)
        for idx, ex in enumerate(mod.experts):
            pfx = f"experts.{idx}"
            if ex.p_in is not None and has_q(f"{pfx}.p_in"): ex.p_in = _quantize_linear_if_div(ex.p_in, bb, gs)
            if has_q(f"{pfx}.a_g"): ex.a_g = _quantize_linear_if_div(ex.a_g, bc, gs)
            if has_q(f"{pfx}.a_u"): ex.a_u = _quantize_linear_if_div(ex.a_u, bc, gs)
            if has_q(f"{pfx}.a_d"): ex.a_d = _quantize_linear_if_div(ex.a_d, bc, gs)
            if has_q(f"{pfx}.v_out"): ex.v_out = _quantize_linear_if_div(ex.v_out, bb, gs)
    else:
        raise ValueError(f"Unsupported packed cartridge kind {kind!r} in {meta_p}")
    mod.load_weights(list(raw.items()), strict=True)
    mx.eval(mod.parameters())
    return mod, meta


def measure_packed_bytes(module: nn.Module, out_path: Path | None = None, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Measure exact resident parameter bytes and optional serialized `.safetensors` file size."""
    flat = dict(nn.utils.tree_flatten(module.parameters()))
    res_bytes = sum(int(v.nbytes) for v in flat.values())
    disk_bytes = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(out_path), flat)
        disk_bytes = int(out_path.stat().st_size)
        if meta is not None:
            out_path.with_suffix(".json").write_text(json.dumps({**meta, "resident_bytes": res_bytes, "disk_bytes": disk_bytes}, indent=2) + "\n")
    return {"resident_bytes": res_bytes, "resident_kb": round(res_bytes / 1024.0, 1), "disk_bytes": disk_bytes, "disk_kb": round(disk_bytes / 1024.0, 1) if disk_bytes else None}
