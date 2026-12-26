# Depends on: __future__, contextlib, typing, mlx.core, numpy.
# Provides: Step 8 reversible surgical OS compilations for standalone LoomCore (static scalar shared_expert gates by default; opt-in pointwise zero-recurrence compilation).
"""Reversible Step 8 OS compilation hooks for standalone LoomCore."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import mlx.core as mx
import numpy as np

DEFAULT_SHARED_GATE_SCALAR = 0.5


def compile_static_shared_gates(layers: Any, *, calibration_scales: dict[int, float] | None = None) -> dict[str, Any]:
    """Freeze dynamic shared_expert_gate sigmoids to static scalars (reversible)."""
    applied = {}
    for li, layer in enumerate(layers):
        sc = DEFAULT_SHARED_GATE_SCALAR if calibration_scales is None else float(calibration_scales.get(li, DEFAULT_SHARED_GATE_SCALAR))
        if hasattr(layer.mlp, "set_const_shared_scale"):
            layer.mlp.set_const_shared_scale(sc)
            applied[li] = round(sc, 4)
    return {"surgery": "S_shared_const", "n_layers": len(applied), "default_scale": DEFAULT_SHARED_GATE_SCALAR}


def calibrate_shared_gate_scalars(runtime: Any, sample_texts: list[str]) -> dict[int, float]:
    """Measure per-layer mean sigmoid(shared_expert_gate(x)) on short neutral prose."""
    sums = {li: 0.0 for li in range(len(runtime.layers))}
    cnts = {li: 0 for li in range(len(runtime.layers))}
    orig_fns = {}

    for li, layer in enumerate(runtime.layers):
        mlp = layer.mlp
        orig = mlp._shared_expert_scale
        orig_fns[li] = (mlp, orig)

        def _mk(orig_fn, idx):
            def _wrapped(x):
                s = orig_fn(x)
                v = mx.mean(s.astype(mx.float32))
                mx.eval(v)
                sums[idx] += float(v.item())
                cnts[idx] += 1
                return s
            return _wrapped

        mlp._shared_expert_scale = _mk(orig, li)

    try:
        for txt in sample_texts:
            ids = runtime.tokenizer.encode(txt, add_special_tokens=False)
            if ids:
                mx.eval(runtime.forward_native(mx.array([ids], dtype=mx.int32)))
    finally:
        for _, (mlp, orig) in orig_fns.items():
            mlp._shared_expert_scale = orig
        mx.clear_cache()

    return {li: (sums[li] / max(1, cnts[li])) for li in range(len(runtime.layers))}


def restore_dynamic_shared_gates(layers: Any) -> None:
    for layer in layers:
        if hasattr(layer.mlp, "set_const_shared_scale"):
            layer.mlp.set_const_shared_scale(None)


def compile_pointwise_zero_rec(layers: Any, *, threshold_hl: float = 0.5) -> dict[str, Any]:
    """Opt-in: strip recurrence (dt_bias -> +20) on pointwise DeltaNet heads with half-life < threshold_hl."""
    saved: dict[int, mx.array] = {}
    compiled_heads: dict[int, list[int]] = {}
    total_compiled = 0
    for li, layer in enumerate(layers):
        if not getattr(layer, "is_linear", False):
            continue
        attn = layer.linear_attn
        if not (hasattr(attn, "A_log") and hasattr(attn, "dt_bias")):
            continue
        a_log = np.asarray(attn.A_log.astype(mx.float32))
        dt_b = np.asarray(attn.dt_bias.astype(mx.float32))
        hl = np.log(2.0) / np.maximum(np.exp(a_log) * np.log1p(np.exp(np.clip(dt_b, -20.0, 20.0))), 1e-9)
        pt_idx = [int(i) for i in range(len(hl)) if hl[i] < threshold_hl]
        if pt_idx:
            saved[li] = mx.array(attn.dt_bias)
            new_dt = dt_b.copy()
            for h in pt_idx:
                new_dt[h] = 20.0
            attn.dt_bias = mx.array(new_dt, dtype=attn.dt_bias.dtype)
            mx.eval(attn.dt_bias)
            compiled_heads[li] = pt_idx
            total_compiled += len(pt_idx)
    return {
        "surgery": "S_pt_zero_rec",
        "threshold_hl": threshold_hl,
        "n_heads_compiled": total_compiled,
        "n_layers": len(compiled_heads),
        "saved_dt_bias": saved,
    }


def restore_pointwise_rec(layers: Any, saved_dt_bias: dict[int, mx.array]) -> None:
    for li, orig in saved_dt_bias.items():
        layers[li].linear_attn.dt_bias = orig
        mx.eval(layers[li].linear_attn.dt_bias)


@contextmanager
def compiled_os_context(
    runtime: Any,
    *,
    sample_texts: list[str] | None = None,
    enable_pointwise_zero_rec: bool = False,
    threshold_hl: float = 0.5,
):
    """Apply Step 8 reversible OS compilations (static shared gates; opt-in pointwise zero-rec)."""
    scales = calibrate_shared_gate_scalars(runtime, sample_texts) if sample_texts else None
    s_sh = compile_static_shared_gates(runtime.layers, calibration_scales=scales)
    s_pt = compile_pointwise_zero_rec(runtime.layers, threshold_hl=threshold_hl) if enable_pointwise_zero_rec else None
    info: dict[str, Any] = {"shared_const": s_sh}
    if s_pt is not None:
        info["pointwise_zero_rec"] = {k: v for k, v in s_pt.items() if k != "saved_dt_bias"}
    try:
        yield info
    finally:
        restore_dynamic_shared_gates(runtime.layers)
        if s_pt is not None:
            restore_pointwise_rec(runtime.layers, s_pt["saved_dt_bias"])
        mx.clear_cache()
