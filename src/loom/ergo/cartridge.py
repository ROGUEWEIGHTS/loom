# Depends on: __future__, json, math, pathlib, typing, mlx.core, numpy, loom.ergo.backbone, loom.ergo.graft.
# Provides: Native-MXFP4 & Bal+Sort affine Ergo-1.1T cartridge loader (`ErgoMXFP4Cartridge`), zero-copy heterogeneous multi-cartridge stack (`ErgoCartridgeStack`), hit-only Metal `gather_qmm` evaluator, and KV-cached `forward_ergo_with_cartridge`.
"""Native-MXFP4 & Bal+Sort affine cartridge runtime + heterogeneous stack for LoomCore-Ergo-1.1T."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import mlx.core as mx
import numpy as np

from loom.ergo.backbone import StandaloneErgoCore, ergo_residual_gate, make_causal_mask, rms_norm
from loom.ergo.graft import eval_ergo_graft_layer


class ErgoMXFP4Cartridge:
    """Mounted native-MXFP4 or Bal+Sort affine Ergo-1.1T cartridge supporting fast Metal `gather_qmm`."""

    def __init__(self, cart_dir: Path) -> None:
        self.cart_dir = Path(cart_dir)
        self.manifest = json.loads((self.cart_dir / "manifest.json").read_text(encoding="utf-8"))
        self.name = str(self.manifest.get("name", self.cart_dir.name))
        self.quant_mode = str(self.manifest.get("quant_mode", "mxfp4"))
        self.bits_up = int(self.manifest.get("bits_up", 4))
        self.bits_dn = int(self.manifest.get("bits_dn", 4))
        self.group_size = int(self.manifest.get("group_size", 32 if self.quant_mode == "mxfp4" else 64))
        raw = mx.load(str(self.cart_dir / "cartridge.safetensors"))
        self.layers: dict[int, dict[str, Any]] = {}
        for li_str, eids in self.manifest["layer_to_eids"].items():
            li = int(li_str)
            lut = np.full((256,), -1, dtype=np.int32)
            for slot, ei in enumerate(eids):
                lut[int(ei)] = int(slot)
            row: dict[str, Any] = {
                "quant_mode": self.quant_mode, "bits_up": self.bits_up, "bits_dn": self.bits_dn,
                "group_size": self.group_size,
                "up_w": raw[f"L{li}.up_w"], "up_s": raw[f"L{li}.up_s"],
                "dn_w": raw[f"L{li}.dn_w"], "dn_s": raw[f"L{li}.dn_s"],
                "out_norm": raw[f"L{li}.out_norm"].astype(mx.float32),
                "expert_ids": [int(e) for e in eids],
                "slot_lut": mx.array(lut, dtype=mx.int32),
            }
            if f"L{li}.up_b" in raw:
                row["up_b"] = raw[f"L{li}.up_b"]
                row["dn_b"] = raw[f"L{li}.dn_b"]
            self.layers[li] = row
        mx.eval([tuple(v for v in b.values() if isinstance(v, mx.array)) for b in self.layers.values()])


def eval_ergo_mxfp4_layer(
    hf: mx.array,
    router_probs: mx.array,
    router_bias: mx.array,
    bank: Mapping[str, Any],
    *,
    routed_scale: float,
    eps: float = 1e-12,
    layer_idx: int = 0,
    global_expert_scale: float = 1.0,
    expert_scale_overrides: Mapping[tuple[int, int], float] | None = None,
) -> tuple[mx.array, mx.array]:
    """Hit-only Metal `gather_qmm` evaluation for mounted Ergo routed experts at one MoE layer."""
    bsz, seqlen, d_model = hf.shape
    n_tok = bsz * seqlen
    sel = router_probs + router_bias[None, None, :]
    top8_i = mx.argpartition(sel, kth=-8, axis=-1)[..., -8:]
    top8_w = mx.take_along_axis(router_probs, top8_i, axis=-1)
    top8_w = top8_w / mx.maximum(mx.sum(top8_w, axis=-1, keepdims=True), 1e-12)

    slots = mx.take(bank["slot_lut"], top8_i, axis=0)
    hit_mask = slots >= 0
    kept_mass = mx.sum(mx.where(hit_mask, top8_w, 0.0), axis=-1, keepdims=True)

    slots_np = np.array(slots.reshape(n_tok, 8), dtype=np.int32)
    hit_tok, hit_k = np.nonzero(slots_np >= 0)
    if hit_tok.size == 0:
        return mx.zeros((bsz, seqlen, d_model), dtype=mx.float32), kept_mass

    hit_slots = slots_np[hit_tok, hit_k].astype(np.uint32)
    top8_w_np = np.array(top8_w.reshape(n_tok, 8), dtype=np.float32)
    hit_w = top8_w_np[hit_tok, hit_k] * float(routed_scale) * float(global_expert_scale)
    if expert_scale_overrides:
        eids = bank["expert_ids"]
        for idx_h in range(hit_slots.size):
            ov = expert_scale_overrides.get((int(layer_idx), int(eids[int(hit_slots[idx_h])])))
            if ov is not None:
                hit_w[idx_h] *= float(ov)

    hf_flat = hf.reshape(n_tok, d_model).astype(mx.bfloat16)
    x_h = hf_flat[mx.array(hit_tok, dtype=mx.int32)][:, None, None, :]
    s_h = mx.array(hit_slots, dtype=mx.uint32)[:, None]

    qmode = str(bank.get("quant_mode", "mxfp4"))
    gs = int(bank.get("group_size", 32 if qmode == "mxfp4" else 64))
    bu, bd = int(bank.get("bits_up", 4)), int(bank.get("bits_dn", 4))
    up_kw: dict[str, Any] = {"scales": bank["up_s"], "rhs_indices": s_h, "transpose": True, "group_size": gs, "bits": bu, "mode": qmode, "sorted_indices": False}
    dn_kw: dict[str, Any] = {"scales": bank["dn_s"], "rhs_indices": s_h, "transpose": True, "group_size": gs, "bits": bd, "mode": qmode, "sorted_indices": False}
    if "up_b" in bank:
        up_kw["biases"] = bank["up_b"]
        dn_kw["biases"] = bank["dn_b"]

    u_h = mx.maximum(mx.gather_qmm(x_h, bank["up_w"], **up_kw), 0.0)
    y_h = mx.gather_qmm(u_h * u_h, bank["dn_w"], **dn_kw).reshape(hit_slots.size, d_model)
    en_h = bank["out_norm"][mx.array(hit_slots, dtype=mx.int32)]
    y_norm = rms_norm(y_h, en_h, eps) * mx.array(hit_w, dtype=mx.float32)[:, None]

    out_flat = mx.zeros((n_tok, d_model), dtype=mx.float32)
    out_flat = out_flat.at[mx.array(hit_tok, dtype=mx.int32)].add(y_norm)
    return out_flat.reshape(bsz, seqlen, d_model), mx.minimum(kept_mass, 1.0)


class ErgoCartridgeStack:
    """Zero-copy heterogeneous stack of Ergo cartridges (mix MXFP4 + Bal+Sort Q2/Q3/Q4) with exact dedup."""

    def __init__(self, carts: Sequence[ErgoMXFP4Cartridge]) -> None:
        self.carts = list(carts)
        self.name = "+".join(c.name for c in self.carts) if self.carts else "empty"
        self.layers: dict[int, list[dict[str, Any]]] = {}
        seen: set[tuple[int, int]] = set()
        raw_total = 0
        for c in self.carts:
            for li, bank in c.layers.items():
                eids = bank["expert_ids"]
                raw_total += len(eids)
                lut = np.array(bank["slot_lut"], dtype=np.int32, copy=True)
                kept_any = False
                for eid in eids:
                    key = (int(li), int(eid))
                    if key in seen:
                        lut[int(eid)] = -1
                    else:
                        seen.add(key)
                        kept_any = True
                if kept_any:
                    view = dict(bank)
                    view["slot_lut"] = mx.array(lut, dtype=mx.int32)
                    self.layers.setdefault(int(li), []).append(view)
        self.n_unique_experts = len(seen)
        self.n_raw_experts = raw_total
        self.n_deduped = raw_total - len(seen)

    def eval_layer(
        self, hf: mx.array, router_probs: mx.array, router_bias: mx.array, layer_idx: int,
        *, routed_scale: float, eps: float, global_expert_scale: float = 1.0,
        expert_scale_overrides: Mapping[tuple[int, int], float] | None = None,
    ) -> tuple[mx.array, mx.array]:
        banks = self.layers[layer_idx]
        y_tot, km_tot = eval_ergo_mxfp4_layer(
            hf, router_probs, router_bias, banks[0], routed_scale=routed_scale, eps=eps,
            layer_idx=layer_idx, global_expert_scale=global_expert_scale, expert_scale_overrides=expert_scale_overrides,
        )
        for bank in banks[1:]:
            y_i, km_i = eval_ergo_mxfp4_layer(
                hf, router_probs, router_bias, bank, routed_scale=routed_scale, eps=eps,
                layer_idx=layer_idx, global_expert_scale=global_expert_scale, expert_scale_overrides=expert_scale_overrides,
            )
            y_tot = y_tot + y_i
            km_tot = km_tot + km_i
        return y_tot, mx.minimum(km_tot, 1.0)


def forward_ergo_with_cartridge(
    core: StandaloneErgoCore,
    ids: mx.array,
    graft_params: Sequence[Mapping[str, Any]] | None,
    *,
    mode: str = "router_moe",
    top_k_graft: int = 2,
    gamma: float = 2.5,
    graft_scale: float = 1.0,
    cartridge: ErgoMXFP4Cartridge | ErgoCartridgeStack | None = None,
    active_layers: set[int] | None = None,
    global_expert_scale: float = 1.0,
    expert_scale_overrides: Mapping[tuple[int, int], float] | None = None,
    cache: list[tuple[mx.array, mx.array] | None] | None = None,
    record_router_mass: np.ndarray | None = None,
) -> tuple[mx.array, list[tuple[mx.array, mx.array] | None], dict[str, float]]:
    """Fast KV-cached inference for LoomCore-Ergo-1.1T + Hermit Crab graft + single or stacked cartridges."""
    if cache is None:
        cache = core.make_cache()
    bsz, seqlen = ids.shape
    offset = 0 if cache[0] is None else int(cache[0][0].shape[2])
    x = core.embed_tokens(ids)
    q_dim, kv_dim = core.n_heads * core.head_dim, core.n_kv * core.head_dim
    mg = make_causal_mask(seqlen, offset + seqlen, offset, None) if seqlen > 1 else None
    ml = make_causal_mask(seqlen, offset + seqlen, offset, core.window) if (seqlen > 1 or offset >= core.window) else None
    routed_scale = float(core.cfg.get("moe_routed_scaling_factor", math.sqrt(8.0)))

    km_sum, km_layers = 0.0, 0
    for li, ld in enumerate(core.layers):
        h = rms_norm(x, ld["attn_norm"], core.eps)
        qkv = ld["wqkv"](h)
        q = qkv[..., :q_dim].reshape(bsz, seqlen, core.n_heads, core.head_dim).transpose(0, 2, 1, 3)
        k = qkv[..., q_dim : q_dim + kv_dim].reshape(bsz, seqlen, core.n_kv, core.head_dim).transpose(0, 2, 1, 3)
        v = qkv[..., q_dim + kv_dim :].reshape(bsz, seqlen, core.n_kv, core.head_dim).transpose(0, 2, 1, 3)
        q = rms_norm(q, ld["q_norm"], core.eps).astype(mx.bfloat16)
        k = rms_norm(k, ld["k_norm"], core.eps).astype(mx.bfloat16)
        v = v.astype(mx.bfloat16)
        if not ld["is_global"]:
            q, k = core.rope(q, offset=offset), core.rope(k, offset=offset)
        if cache[li] is not None:
            pk, pv = cache[li]
            k, v = mx.concatenate([pk, k], axis=2), mx.concatenate([pv, v], axis=2)
        cache[li] = (k, v)
        ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=core.attn_scale, mask=(mg if ld["is_global"] else ml))
        oo = rms_norm(ld["wo"](ao.transpose(0, 2, 1, 3).reshape(bsz, seqlen, q_dim)), ld["post_attn_norm"], core.eps)
        x = ergo_residual_gate(x, oo, ld["post_attn_res"])

        hf = rms_norm(x, ld["ffn_norm"], core.eps)
        if li == 0:
            u = mx.maximum(ld["up"](hf), 0.0)
            ffn_out = ld["down"](u * u)
        else:
            u = mx.maximum(ld["shared_up"](hf), 0.0)
            ffn_out = rms_norm(ld["shared_down"](u * u), ld["shared_out_norm"], core.eps)
            use_cart = cartridge is not None and li in cartridge.layers and (active_layers is None or li in active_layers)
            need_router = (mode == "router_moe" and graft_params is not None) or use_cart or (record_router_mass is not None)
            r_probs = None
            comp_w: mx.array | float = float(graft_scale)
            if need_router:
                r_probs = mx.sigmoid((hf.astype(mx.bfloat16) @ ld["router"]).astype(mx.float32))
                if record_router_mass is not None:
                    sel = r_probs + ld["router_bias"][None, None, :]
                    t8_i = np.array(mx.argpartition(sel, kth=-8, axis=-1)[..., -8:].reshape(-1, 8), dtype=np.int32)
                    t8_w = np.array(mx.take_along_axis(r_probs, mx.array(t8_i.reshape(bsz, seqlen, 8)), axis=-1).reshape(-1, 8), dtype=np.float32)
                    t8_w /= np.maximum(t8_w.sum(axis=-1, keepdims=True), 1e-12)
                    np.add.at(record_router_mass[li - 1], t8_i.reshape(-1), t8_w.reshape(-1))
            if use_cart and r_probs is not None:
                if hasattr(cartridge, "eval_layer"):
                    routed_y, kept_mass = cartridge.eval_layer(
                        hf, r_probs, ld["router_bias"], li, routed_scale=routed_scale, eps=core.eps,
                        global_expert_scale=global_expert_scale, expert_scale_overrides=expert_scale_overrides,
                    )
                else:
                    routed_y, kept_mass = eval_ergo_mxfp4_layer(
                        hf, r_probs, ld["router_bias"], cartridge.layers[li], routed_scale=routed_scale, eps=core.eps,
                        layer_idx=li, global_expert_scale=global_expert_scale, expert_scale_overrides=expert_scale_overrides,
                    )
                ffn_out = ffn_out + routed_y
                comp_w = mx.power(mx.maximum(1.0 - kept_mass, 0.0), float(gamma)) * float(graft_scale)
                km_sum += float(mx.mean(kept_mass).item())
                km_layers += 1
            if graft_params is not None:
                ffn_out = ffn_out + eval_ergo_graft_layer(
                    hf.astype(mx.bfloat16), graft_params[li - 1], mode=mode, top_k_graft=top_k_graft,
                    router_probs=r_probs, comp_weight=comp_w,
                )
        ffn_out = rms_norm(ffn_out, ld["post_ffn_norm"], core.eps)
        x = ergo_residual_gate(x, ffn_out, ld["post_ffn_res"])

    xo = rms_norm(x, core.final_norm, core.eps)
    logits = core.output(xo).astype(mx.float32)
    return logits, cache, {"mean_kept_mass_active_layers": km_sum / max(km_layers, 1), "n_active_layers": float(km_layers)}
