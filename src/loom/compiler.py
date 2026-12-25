# Depends on: __future__, contextlib, typing, numpy, mlx.core.
# Provides: Opt-in reversible Step 8 surgical OS optimizations for LoomCore (static shared_expert scalar gates and pointwise zero-recurrence heads).
"""Opt-in reversible Step 8 surgical OS compilation hooks for LoomCore."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import mlx.core as mx
import numpy as np

DEFAULT_SHARED_GATE_SCALAR = 0.5


def compile_static_shared_gates(layers, *, calibration_scales: dict[int, float] | None = None) -> dict[str, Any]:
    applied = {}
    for li, layer in enumerate(layers):
        sc = DEFAULT_SHARED_GATE_SCALAR if calibration_scales is None else float(calibration_scales.get(li, DEFAULT_SHARED_GATE_SCALAR))
        if hasattr(layer.mlp, "set_const_shared_scale"):
            layer.mlp.set_const_shared_scale(sc)
            applied[li] = round(sc, 4)
    return {"surgery": "S_shared_const", "n_layers": len(applied)}


def restore_dynamic_shared_gates(layers) -> None:
    for layer in layers:
        if hasattr(layer.mlp, "set_const_shared_scale"):
            layer.mlp.set_const_shared_scale(None)


def compile_pointwise_zero_rec(layers, *, threshold_hl: float = 0.5) -> dict[str, Any]:
    saved: dict[int, mx.array] = {}
    total = 0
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
            total += len(pt_idx)
    return {"surgery": "S_pt_zero_rec", "n_heads_compiled": total, "saved_dt_bias": saved}


def restore_pointwise_rec(layers, saved_dt_bias: dict[int, mx.array]) -> None:
    for li, orig in saved_dt_bias.items():
        layers[li].linear_attn.dt_bias = orig
        mx.eval(layers[li].linear_attn.dt_bias)


@contextmanager
def compiled_os_context(runtime, *, threshold_hl: float = 0.5):
    """Apply reversible Step 8 compilation (recommended for native standalone mode, opt-in for cross-family L04)."""
    s_sh = compile_static_shared_gates(runtime.layers)
    s_pt = compile_pointwise_zero_rec(runtime.layers, threshold_hl=threshold_hl)
    try:
        yield {"shared_const": s_sh, "pointwise_zero_rec": {k: v for k, v in s_pt.items() if k != "saved_dt_bias"}}
    finally:
        restore_dynamic_shared_gates(runtime.layers)
        restore_pointwise_rec(runtime.layers, s_pt["saved_dt_bias"])
        mx.clear_cache()
