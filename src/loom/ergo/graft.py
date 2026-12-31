# Depends on: __future__, json, pathlib, typing, mlx.core.
# Provides: Pure-MLX ReLU^2 Hermit Crab graft loader (BF16 & pre-quantized Q4), quantizer, and frozen-router-conditioned `router_moe` (`v4_centered_selbal` + legacy) layer evaluator for LoomCore-Ergo-1.1T.
"""Hermit Crab ReLU^2 graft loader, quantizer, and router_moe evaluator for LoomCore-Ergo-1.1T."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import mlx.core as mx


def load_ergo_graft(graft_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a Hermit Crab graft (BF16 or pre-quantized affine Q4 safetensors)."""
    graft_dir = Path(graft_dir)
    cfg = json.loads((graft_dir / "graft_config.json").read_text(encoding="utf-8"))
    raw = mx.load(str(graft_dir / "graft.safetensors"))
    layer_sched = cfg.get("layer_schedule")
    router_ver = str(cfg.get("router_version", "v2_raw"))
    act_clamp = float(cfg.get("act_clamp", 0.0))
    q_mode = cfg.get("quantized_mode")
    q_bu, q_bd, q_gs = int(cfg.get("bits_up", 4)), int(cfg.get("bits_dn", 4)), int(cfg.get("group_size", 64))

    params: list[dict[str, Any]] = []
    for li in range(int(cfg["n_moe_layers"])):
        if layer_sched is not None and li < len(layer_sched) and layer_sched[li].get("skipped"):
            params.append({"skipped": True})
            continue
        if q_mode == "affine" and f"L{li}_wu.weight" in raw:
            row: dict[str, Any] = {
                "wu": (raw[f"L{li}_wu.weight"], raw[f"L{li}_wu.scales"], raw[f"L{li}_wu.biases"]),
                "wd": (raw[f"L{li}_wd.weight"], raw[f"L{li}_wd.scales"], raw[f"L{li}_wd.biases"]),
                "q_bits": q_bu, "q_bits_up": q_bu, "q_bits_dn": q_bd, "q_group_size": q_gs,
                "router_version": router_ver, "act_clamp": act_clamp,
            }
        else:
            row = {"wu": raw[f"L{li}_wu"], "wd": raw[f"L{li}_wd"], "router_version": router_ver, "act_clamp": act_clamp}
        if f"L{li}_g_gate" in raw:
            row["g_gate"] = raw[f"L{li}_g_gate"]
        if f"L{li}_mr" in raw:
            row["mr"], row["br"] = raw[f"L{li}_mr"], raw[f"L{li}_br"]
        if f"L{li}_br_bal" in raw:
            row["br_bal"] = raw[f"L{li}_br_bal"].astype(mx.float32)
        if layer_sched is not None and li < len(layer_sched):
            row["top_k_graft"] = int(layer_sched[li].get("top_k", cfg.get("top_k_graft", 2)))
            row["g_cap"] = float(layer_sched[li].get("g_cap", 10.0))
        params.append(row)
    mx.eval([tuple(v for v in p.values() if isinstance(v, (mx.array, tuple))) for p in params])
    return cfg, params


def quantize_ergo_graft(
    params: Sequence[Mapping[str, Any]],
    *,
    bits: int = 4,
    bits_up: int | None = None,
    bits_dn: int | None = None,
    group_size: int = 64,
) -> list[dict[str, Any]]:
    """Quantize BF16 Hermit Crab graft weights to Q2/Q3/Q4 (no-op for pre-quantized or skipped layers)."""
    bu = int(bits if bits_up is None else bits_up)
    bd = int(bits if bits_dn is None else bits_dn)
    out: list[dict[str, Any]] = []
    for p in params:
        if p.get("skipped") or isinstance(p["wu"], (tuple, list)):
            out.append(dict(p))
            continue
        row: dict[str, Any] = {"q_bits": bu, "q_bits_up": bu, "q_bits_dn": bd, "q_group_size": int(group_size)}
        row["wu"] = mx.quantize(p["wu"].astype(mx.bfloat16), group_size=int(group_size), bits=bu, mode="affine")
        row["wd"] = mx.quantize(p["wd"].astype(mx.bfloat16), group_size=int(group_size), bits=bd, mode="affine")
        for k in ("g_gate", "mr", "br", "br_bal", "router_version", "act_clamp", "top_k_graft", "g_cap"):
            if k in p:
                row[k] = p[k]
        out.append(row)
    mx.eval([tuple(v for v in r.values() if isinstance(v, (mx.array, tuple))) for r in out if not r.get("skipped")])
    return out


def eval_ergo_graft_layer(
    hf_bf16: mx.array,
    p: Mapping[str, Any],
    *,
    mode: str = "router_moe",
    top_k_graft: int = 2,
    router_probs: mx.array | None = None,
    comp_weight: mx.array | float = 1.0,
) -> mx.array:
    """Evaluate one ReLU^2 Hermit Crab graft layer inside Ergo's MoE block (BF16 or Q2/Q3/Q4 `gather_qmm`)."""
    if p.get("skipped"):
        return mx.zeros(hf_bf16.shape, dtype=mx.float32)
    is_q = isinstance(p["wu"], (tuple, list))
    bu = int(p.get("q_bits_up", p.get("q_bits", 4)))
    bd = int(p.get("q_bits_dn", p.get("q_bits", 4)))
    if mode == "dense":
        if is_q:
            gs = int(p["q_group_size"])
            u = mx.maximum(mx.quantized_matmul(hf_bf16, *p["wu"], transpose=True, group_size=gs, bits=bu, mode="affine"), 0.0)
            y = mx.quantized_matmul(u * u, *p["wd"], transpose=True, group_size=gs, bits=bd, mode="affine")
        else:
            u = mx.maximum(hf_bf16 @ p["wu"].astype(mx.bfloat16).T, 0.0)
            y = (u * u) @ p["wd"].astype(mx.bfloat16).T
    elif mode == "router_moe":
        if router_probs is None:
            raise ValueError("router_moe requires frozen router_probs")
        if p.get("router_version") == "v4_centered_selbal":
            rp32 = router_probs.astype(mx.float32)
            r_c = rp32 - mx.mean(rp32, axis=-1, keepdims=True)
            r_hat = r_c / mx.maximum(mx.sqrt(mx.mean(r_c * r_c, axis=-1, keepdims=True)), 1e-4)
            logits = r_hat @ p["mr"].astype(mx.float32) + p["br"].astype(mx.float32)
            sel_logits = logits + p["br_bal"].astype(mx.float32) if "br_bal" in p else logits
        else:
            logits = (router_probs.astype(mx.bfloat16) @ p["mr"].astype(mx.bfloat16) + p["br"].astype(mx.bfloat16)).astype(mx.float32)
            sel_logits = logits
        ne = int(logits.shape[-1])
        k_eff = min(int(p.get("top_k_graft", top_k_graft)), ne)
        top_i = mx.argpartition(sel_logits, kth=-k_eff, axis=-1)[..., -k_eff:]
        top_v = mx.take_along_axis(logits, top_i, axis=-1)
        top_w = mx.softmax(top_v, axis=-1)
        clamp_v = float(p.get("act_clamp", 0.0))
        if is_q:
            gs = int(p["q_group_size"])
            x_in = mx.expand_dims(hf_bf16, (-2, -3))
            u_k = mx.maximum(mx.gather_qmm(x_in, *p["wu"], rhs_indices=top_i, transpose=True, group_size=gs, bits=bu, mode="affine", sorted_indices=False), 0.0)
            if clamp_v > 0.0:
                u_k = mx.minimum(u_k, clamp_v)
            y_k = mx.gather_qmm(u_k * u_k, *p["wd"], rhs_indices=top_i, transpose=True, group_size=gs, bits=bd, mode="affine", sorted_indices=False).squeeze(-2)
            y = (y_k * top_w.astype(y_k.dtype)[..., None]).sum(axis=-2)
        else:
            wu, wd = p["wu"].astype(mx.bfloat16), p["wd"].astype(mx.bfloat16)
            w_sp = (mx.eye(ne, dtype=mx.float32)[top_i] * top_w[..., None]).sum(axis=-2) if k_eff < ne else mx.softmax(logits, axis=-1)
            u_all = mx.maximum(mx.einsum("...d,erd->...er", hf_bf16, wu), 0.0)
            if clamp_v > 0.0:
                u_all = mx.minimum(u_all, clamp_v)
            y_all = mx.einsum("...er,edr->...ed", u_all * u_all, wd)
            y = (y_all * w_sp.astype(mx.bfloat16)[..., None]).sum(axis=-2)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    g = p["g_gate"].astype(mx.float32) if "g_gate" in p else mx.array(1.0, dtype=mx.float32)
    if "g_cap" in p:
        g = mx.clip(g, 0.0, float(p["g_cap"]))
    return y.astype(mx.float32) * g * comp_weight
