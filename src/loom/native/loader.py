# Depends on: __future__, dataclasses, json, pathlib, typing, mlx.core, mlx.nn, loom.native.{bundle,vresloop}.
# Provides: Checkpoint config inference, exit-protected GeoQ4 export/load, and unified FP32/BF16/GeoQ4 loader (`_cfg_from_dict`, `_infer_cfg_from_raw`, `_cfg_from_json`, `_geoq4_predicate`, `export_geoq4`, `load_geoq4`, `load_native_model`) for Loom-Core v1.1 through v1.5 (AsymRad + Memory B + KeyShift).
"""Config inference, GeoQ4 export/load, and unified model loader for LoomVResLoop v1.1–v1.5."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from loom.native.bundle import resolve_native_bundle


def _cfg_from_dict(d: dict[str, Any]) -> Any:
    from loom.native.vresloop import VResLoopMLXConfig

    return VResLoopMLXConfig(**{k: d[k] for k in VResLoopMLXConfig.__dataclass_fields__ if k in d})


def _infer_cfg_from_raw(raw: dict[str, mx.array]) -> Any:
    from loom.native.vresloop import VResLoopMLXConfig

    vocab_size, d_model = int(raw["embed.weight"].shape[0]), int(raw["embed.weight"].shape[1])
    head_dim = int(raw["prelude.0.attn.q_norm.weight"].shape[0])
    n_heads, n_kv_heads = d_model // head_dim, int(raw["prelude.0.attn.k_proj.weight"].shape[0]) // head_dim
    core_layers = sum(1 for k in raw if k.startswith("core.") and k.endswith(".attn.q_proj.weight"))
    d_ff = int(raw["prelude.0.mlp.gate_proj.weight"].shape[0])
    d_ff_core = int(raw["core.0.mlp.gate_proj.weight"].shape[0])
    nope_w = int(raw["prelude.1.attn.nope_tap.nope_tap_k"].shape[1]) + 1 if "prelude.1.attn.nope_tap.nope_tap_k" in raw else 1
    use_v15 = "gate.rad_proj.weight" in raw
    use_v14 = ("gate.w_chan" in raw) and (not use_v15)
    v13_b0 = use_v15 or use_v14 or (nope_w >= 2 and "gate.du_proj.weight" in raw)
    use_hh = ("gate.du_proj.weight" in raw) and (not v13_b0)
    n_pairs = int(raw["gate.du_proj.weight"].shape[0]) // d_model if use_hh else 1
    use_mem_b = "mem_b.w_p.weight" in raw
    mem_b_dk = int(raw["mem_b.w_p.weight"].shape[0]) if use_mem_b else 128
    mem_b_dv = int(raw["mem_b.w_o.weight"].shape[1]) if use_mem_b else 256
    use_k_shift = "core.0.attn.k_shift.k_shift_logit" in raw
    return VResLoopMLXConfig(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads,
        core_layers=core_layers, d_ff=d_ff, d_ff_core=d_ff_core,
        use_householder=use_hh, n_householder_pairs=n_pairs,
        v13_block_v0=v13_b0, nope_gram_w=nope_w, use_v14_so2=use_v14,
        use_v15_asym_rad=use_v15, use_memory_b=use_mem_b,
        mem_b_d_key=mem_b_dk, mem_b_d_val=mem_b_dv, use_k_shift=use_k_shift,
    )


def _cfg_from_json(path: Path | None, raw: dict[str, mx.array] | None = None) -> Any:
    from loom.native.vresloop import VResLoopMLXConfig

    if path is None or not path.is_file():
        return _infer_cfg_from_raw(raw) if raw is not None else VResLoopMLXConfig()
    data = json.loads(path.read_text(encoding="utf-8"))
    return _cfg_from_dict(data.get("cfg", data.get("config", data)))


def _geoq4_predicate(path: str, module: nn.Module, *, protect_exit: bool = False, group_size: int = 64) -> bool:
    if not isinstance(module, (nn.Linear, nn.Embedding)):
        return False
    if (
        "gate." in path
        or "mem_b." in path
        or path.endswith("g_proj")
        or path.endswith("router")
        or (protect_exit and path.startswith("exit_layers."))
    ):
        return False
    return int(module.weight.shape[-1]) % int(group_size) == 0


def export_geoq4(
    model: Any, out_dir: Path | str, group_size: int = 64, bits: int = 4, protect_exit: bool | None = None,
) -> dict[str, Any]:
    """Quantize LoomVResLoopMLX via GeoQ4 (default protect_exit=True on v1.3/v1.4/v1.5, protecting mem_b & gates)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    p_exit = bool(model.cfg.v13_block_v0 or model.cfg.use_v14_so2 or model.cfg.use_v15_asym_rad) if protect_exit is None else bool(protect_exit)
    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=lambda p, m: _geoq4_predicate(p, m, protect_exit=p_exit, group_size=group_size))
    mx.eval(model.parameters())
    w_path = out_p / "weights_geoq4.safetensors"
    mx.save_safetensors(str(w_path), dict(nn.utils.tree_flatten(model.parameters())))
    meta = {
        "cfg": asdict(model.cfg),
        "geoq4": {"bits": bits, "group_size": group_size, "protect_exit": p_exit},
        "size_mb": round(w_path.stat().st_size / 1e6, 2),
    }
    (out_p / "config_geoq4.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_geoq4(geoq4_dir: Path | str) -> Any:
    from loom.native.vresloop import LoomVResLoopMLX

    d = Path(geoq4_dir)
    meta = json.loads((d / "config_geoq4.json").read_text(encoding="utf-8"))
    model, q = LoomVResLoopMLX(_cfg_from_dict(meta["cfg"])), meta["geoq4"]
    p_exit, gs = bool(q.get("protect_exit", False)), int(q["group_size"])
    nn.quantize(model, group_size=gs, bits=int(q["bits"]), class_predicate=lambda p, m: _geoq4_predicate(p, m, protect_exit=p_exit, group_size=gs))
    model.load_weights(list(mx.load(str(d / "weights_geoq4.safetensors")).items()), strict=True)
    mx.eval(model.parameters())
    return model


def load_native_model(
    model_path: Path | str, *, precision: str = "fp32", use_geoq4: bool = False, cfg: Any | None = None,
) -> Any:
    """Load a LoomVResLoop v1.1–v1.5 bundle dir, GeoQ4 dir, or raw FP32/BF16 `.safetensors`."""
    from loom.native.vresloop import LoomVResLoopMLX

    info = resolve_native_bundle(Path(model_path), use_geoq4=use_geoq4)
    w_path: Path = info["weights_path"]
    if info["is_geoq4"]:
        return load_geoq4(w_path)
    raw = mx.load(str(w_path))
    model = LoomVResLoopMLX(cfg if cfg is not None else _cfg_from_json(info["config_path"], raw=raw))
    cast_dt = {"fp32": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16}[precision]
    fp32_tags = ("norm", "v_lambda", "sink_logit", "prelude_mix", "gate.", "nope_tap", "k_shift", "mem_b.")
    weights = [(k, v.astype(mx.float32 if any(t in k for t in fp32_tags) else cast_dt)) for k, v in raw.items() if k != "lm_head.weight"]
    model.load_weights(weights, strict=True)
    mx.eval(model.parameters())
    return model
