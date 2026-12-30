# Depends on: __future__, dataclasses, json, math, pathlib, typing, mlx.core, mlx.nn, loom.native.{adaptive_halt,blocks,bundle,mlx_hooks,router}.
# Provides: Pure-MLX `LoomVResLoop` (v1.1 Plus, v1.2 Cartan-Householder, v1.3 Block-V0+NoPE Induction, v1.4 SO(2) Pythagorean) runtime with live `k`-knob, zero-FLOP cartridge hot-swap, diversity alpha dial, pinned+routed inline routing, cached exit-probe adaptive halting, and exit-protected GeoQ4 export/load.
"""Pure-MLX LoomVResLoop v1.1–v1.4 runtime with live k-knob, cartridge hot-swap, and GeoQ4 export."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from loom.native.adaptive_halt import AdaptiveHaltConfig, AdaptiveHaltTrace
from loom.native.blocks import (
    BlockV0CartanGateMLX,
    CartanHouseholderGateMLX,
    CausalSphericalNoPETapMLX,
    ContractiveGateMLX,
    KnowledgeCartridgeMLX,
    PythagoreanBlockV0GateMLX,
    RMSNormMLX,
    SwiGLUMLX,
    VResLoopKVCacheMLX,
    apply_hybrid_rope_mlx,
    rope_tables_mlx,
)
from loom.native.bundle import resolve_native_bundle
from loom.native.mlx_hooks import calibrate_router_mlx, route_loop0_mlx, run_adaptive_core_loop_mlx
from loom.native.router import NativeCartridgeRouter, NativeRouteDecision


@dataclass(frozen=True)
class VResLoopMLXConfig:
    vocab_size: int = 32768; d_model: int = 1024; n_heads: int = 16; n_kv_heads: int = 4
    core_layers: int = 3; d_ff: int = 4096; d_ff_core: int = 4096; max_len: int = 4096
    rope_base: float = 100_000.0; logit_softcap: float = 30.0; k_eval_loops: int = 4
    v11_plus: bool = True; frozen_kv: bool = False; sandwich_norm: bool = True; gated_attn: bool = True
    use_softmax1: bool = True; use_reset_s1: bool = True; use_householder: bool = False; n_householder_pairs: int = 1
    v13_block_v0: bool = False; n_v13_blocks: int = 2; contrastive_delta: bool = True
    shared_v_kv: bool = False; nope_gram_w: int = 1; use_v14_so2: bool = False


class VResAttentionMLX(nn.Module):
    """HybridRoPE, QK-Norm, GQA/crossed L0, head-wise g_proj, V0 Split-RAM v_lambda, Softmax1, and NoPE Gram."""

    def __init__(
        self, d_model: int, n_heads: int, n_kv_heads: int, use_gate: bool = True,
        use_v_res: bool = False, crossed_gqa: bool = False, use_softmax1: bool = False, nope_gram_w: int = 1,
    ):
        super().__init__()
        self.d_model, self.n_heads, self.n_kv_heads = d_model, n_heads, n_kv_heads
        self.n_rep, self.head_dim = n_heads // n_kv_heads, d_model // n_heads
        self.use_gate, self.use_v_res, self.crossed_gqa, self.use_softmax1 = use_gate, use_v_res, crossed_gqa, use_softmax1
        self.nope_gram_w = max(1, int(nope_gram_w))
        kv_dim = n_kv_heads * self.head_dim
        self.q_proj, self.o_proj = nn.Linear(d_model, d_model, bias=False), nn.Linear(d_model, d_model, bias=False)
        self.k_proj, self.v_proj = nn.Linear(d_model, kv_dim, bias=False), nn.Linear(d_model, kv_dim, bias=False)
        self.q_norm, self.k_norm = RMSNormMLX(self.head_dim), RMSNormMLX(self.head_dim)
        self.nope_tap = (
            CausalSphericalNoPETapMLX(n_heads, n_kv_heads, self.head_dim, window=self.nope_gram_w)
            if self.nope_gram_w >= 2 else None
        )
        if use_gate: self.g_proj = nn.Linear(d_model, n_heads, bias=False)
        if use_v_res: self.v_lambda = mx.array(-2.0, dtype=mx.float32)
        if use_softmax1: self.sink_logit = mx.zeros((1, n_heads, 1, 1), dtype=mx.float32)

    def _split(self, x: mx.array, heads: int) -> mx.array:
        b, t, _ = x.shape
        return x.reshape(b, t, heads, self.head_dim).transpose(0, 2, 1, 3)

    def _expand_kv(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        if self.n_rep == 1:
            return k, v
        k_e = mx.repeat(k, self.n_rep, axis=1)
        if self.crossed_gqa:
            idx = mx.array([h % self.n_kv_heads for h in range(self.n_heads)], dtype=mx.int32)
            v_e = mx.take(v, idx, axis=1)
        else:
            v_e = mx.repeat(v, self.n_rep, axis=1)
        return k_e, v_e

    def __call__(
        self, x: mx.array, cos: mx.array, sin: mx.array, offset: int,
        v0: mx.array | None = None, kv_state: tuple[Any, ...] | None = None,
    ) -> tuple[mx.array, mx.array, tuple[Any, ...]]:
        b, t_q, _ = x.shape
        q_raw, k_raw = self._split(self.q_proj(x), self.n_heads), self._split(self.k_proj(x), self.n_kv_heads)
        qh_in, kh_in = (kv_state[2], kv_state[3]) if (kv_state is not None and len(kv_state) >= 4) else (None, None)
        qh_out, kh_out = (None, None)
        if self.nope_tap is not None:
            q_raw, qh_out = self.nope_tap.apply_q(q_raw, hist=qh_in)
            k_raw, kh_out = self.nope_tap.apply_k(k_raw, hist=kh_in)
        q = apply_hybrid_rope_mlx(self.q_norm(q_raw), cos, sin, offset=offset)
        k = apply_hybrid_rope_mlx(self.k_norm(k_raw), cos, sin, offset=offset)
        v_raw = self._split(self.v_proj(x), self.n_kv_heads)
        v = v_raw
        if self.use_v_res and v0 is not None:
            lam = mx.sigmoid(self.v_lambda).astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        k_full = mx.concatenate([kv_state[0], k], axis=2) if kv_state is not None else k
        v_full = mx.concatenate([kv_state[1], v], axis=2) if kv_state is not None else v
        new_kv: tuple[Any, ...] = (k_full, v_full) if qh_out is None else (k_full, v_full, qh_out, kh_out)
        k_e, v_e = self._expand_kv(k_full, v_full)
        scores = (q.astype(mx.float32) @ k_e.astype(mx.float32).swapaxes(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if t_q > 1:
            q_pos, k_pos = mx.arange(offset, offset + t_q)[:, None], mx.arange(0, k_full.shape[2])[None, :]
            scores = scores + mx.where(k_pos <= q_pos, 0.0, -1e9)[None, None, :, :]
        if self.use_softmax1:
            sink = mx.broadcast_to(self.sink_logit.astype(mx.float32), (b, self.n_heads, t_q, 1))
            attn = mx.softmax(mx.concatenate([scores, sink], axis=-1), axis=-1, precise=True)[:, :, :, :-1]
        else:
            attn = mx.softmax(scores, axis=-1, precise=True)
        y = (attn @ v_e.astype(mx.float32)).astype(x.dtype)
        if self.use_gate:
            y = y * mx.sigmoid(self.g_proj(x).transpose(0, 2, 1)[:, :, :, None])
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(b, t_q, self.d_model)), v_raw, new_kv


class VResBlockMLX(nn.Module):
    def __init__(
        self, cfg: VResLoopMLXConfig, layer_idx: int, d_ff: int,
        use_v_res: bool, crossed_gqa: bool = False, use_softmax1: bool = False, nope_gram_w: int = 1,
    ):
        super().__init__()
        self.sandwich = cfg.sandwich_norm
        self.attn_norm = RMSNormMLX(cfg.d_model)
        self.attn = VResAttentionMLX(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, use_gate=cfg.gated_attn,
            use_v_res=(use_v_res and layer_idx > 0), crossed_gqa=crossed_gqa,
            use_softmax1=use_softmax1, nope_gram_w=nope_gram_w,
        )
        if cfg.sandwich_norm:
            self.post_attn_norm, self.post_mlp_norm = RMSNormMLX(cfg.d_model), RMSNormMLX(cfg.d_model)
        self.mlp_norm, self.mlp = RMSNormMLX(cfg.d_model), SwiGLUMLX(cfg.d_model, d_ff)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, offset: int,
                 v0: mx.array | None, kv_state: tuple[Any, ...] | None = None):
        h_a, v_raw, new_kv = self.attn(self.attn_norm(x), cos, sin, offset, v0=v0, kv_state=kv_state)
        x = x + (self.post_attn_norm(h_a) if self.sandwich else h_a)
        h_m = self.mlp(self.mlp_norm(x))
        x = x + (self.post_mlp_norm(h_m) if self.sandwich else h_m)
        return x, (v_raw if v0 is None else v0), new_kv


class LoomVResLoopMLX(nn.Module):
    """Pure-MLX LoomVResLoop v1.1–v1.4 runtime with live k-knob, cartridge hot-swap, routing, and adaptive halt."""

    def __init__(self, cfg: VResLoopMLXConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = [VResBlockMLX(cfg, i, cfg.d_ff, use_v_res=(i > 0), crossed_gqa=(i == 0), nope_gram_w=(cfg.nope_gram_w if i == 1 else 1)) for i in range(2)]
        self.core = [VResBlockMLX(cfg, i + 2, cfg.d_ff_core, use_v_res=True, use_softmax1=(cfg.use_softmax1 if cfg.v11_plus else False), nope_gram_w=(cfg.nope_gram_w if (i % 2 == 0) else 1)) for i in range(cfg.core_layers)]
        self.cart_norm, self.prelude_mix = RMSNormMLX(cfg.d_model), mx.array(0.05, dtype=mx.float32)
        g_max = 0.92 if cfg.v11_plus else 0.85
        if cfg.use_v14_so2: self.gate: nn.Module = PythagoreanBlockV0GateMLX(cfg.d_model, g_max=g_max, n_blocks=cfg.n_v13_blocks)
        elif cfg.v13_block_v0: self.gate = BlockV0CartanGateMLX(cfg.d_model, g_max=g_max, n_blocks=cfg.n_v13_blocks, contrastive_delta=cfg.contrastive_delta)
        elif cfg.use_householder: self.gate = CartanHouseholderGateMLX(cfg.d_model, g_max=g_max, n_pairs=cfg.n_householder_pairs)
        else: self.gate = ContractiveGateMLX(cfg.d_model, g_max=g_max, use_reset=(cfg.use_reset_s1 if cfg.v11_plus else False))
        if cfg.use_v14_so2:
            for blk in (*self.prelude, *self.core):
                if blk.attn.nope_tap is not None: blk.attn.nope_tap.max_gain = 1.0
        self.exit_layers = [VResBlockMLX(cfg, i + 4, cfg.d_ff, use_v_res=True) for i in range(2)]
        self.final_norm = RMSNormMLX(cfg.d_model)
        self._cartridges: dict[str, KnowledgeCartridgeMLX] = {}
        self._cart_base_writes: dict[str, mx.array] = {}
        self._cart_router: NativeCartridgeRouter | None = None
        self._router_tok: Any = None
        self._neutral_hc0: list[mx.array] | None = None
        self._routed_names: tuple[str, ...] | None = None
        self._cached_adaptive_exit: Any = None
        self.last_halt_trace: AdaptiveHaltTrace | None = None
        self._cos, self._sin = rope_tables_mlx(cfg.max_len, cfg.d_model // cfg.n_heads, cfg.rope_base)

    def enable_cartridge_router(
        self, tok: Any, *, max_active: int = 1, surge_threshold: float = 0.25,
        secondary_ratio: float = 0.55, pinned: tuple[str, ...] = (),
    ) -> None:
        self._cart_router = NativeCartridgeRouter(
            max_active=max_active, surge_threshold=surge_threshold,
            secondary_ratio=secondary_ratio, pinned=pinned,
        )
        self._router_tok = tok
        self._neutral_hc0 = calibrate_router_mlx(self._cart_router, self, tok, self._neutral_hc0)
        self._routed_names = None

    def disable_cartridge_router(self) -> None:
        self._cart_router = None
        self._routed_names = None

    @property
    def last_route_decision(self) -> NativeRouteDecision | None:
        return None if self._cart_router is None else self._cart_router.last_decision

    def mount_cartridge(self, name: str, safetensors_path: Path | str, *, alpha: float = 1.0) -> None:
        raw = mx.load(str(safetensors_path))
        cart = KnowledgeCartridgeMLX(self.cfg.d_model, int(raw["gate_proj.weight"].shape[0]))
        cart.load_weights(list(raw.items()), strict=True)
        mx.eval(cart.parameters())
        self._cart_base_writes[name] = mx.array(cart.write_s0_s2)
        self._cartridges[name], self._routed_names = cart, None
        if float(alpha) != 1.0:
            self.set_cartridge_alpha(name, alpha)
        if self._cart_router is not None:
            self._cart_router.baselines.pop(name, None)
            self._neutral_hc0 = calibrate_router_mlx(self._cart_router, self, self._router_tok, self._neutral_hc0)

    def set_cartridge_alpha(self, name: str | None, alpha: float) -> None:
        """Dial mounted cartridge gain (`0.0`=base, `0.5`=high-diversity Pareto, `1.0`=full)."""
        targets = list(self._cartridges) if name is None else ([name] if name in self._cartridges else [])
        for nm in targets:
            bw = self._cart_base_writes.setdefault(nm, mx.array(self._cartridges[nm].write_s0_s2))
            self._cartridges[nm].write_s0_s2 = bw * float(alpha)
            mx.eval(self._cartridges[nm].write_s0_s2)

    def unmount_cartridge(self, name: str) -> bool:
        self._routed_names = None
        self._cart_base_writes.pop(name, None)
        if self._cart_router is not None:
            self._cart_router.baselines.pop(name, None)
        return self._cartridges.pop(name, None) is not None

    def list_cartridges(self) -> list[str]:
        return sorted(self._cartridges.keys())

    def _project_logits(self, out: mx.array) -> mx.array:
        logits = self.embed.as_linear(out) if hasattr(self.embed, "as_linear") else (out @ self.embed.weight.T)
        if self.cfg.logit_softcap > 0.0:
            cap = self.cfg.logit_softcap
            logits = cap * mx.tanh(logits / cap)
        return logits

    def forward_with_taps(
        self, ids: mx.array, k_loops: int | None = None,
        cache: VResLoopKVCacheMLX | None = None, post_norm_delta: mx.array | None = None,
        adaptive_halt: AdaptiveHaltConfig | None = None,
    ) -> tuple[mx.array, dict[str, mx.array]]:
        k_steps = self.cfg.k_eval_loops if k_loops is None else int(k_loops)
        offset = 0 if cache is None else cache.offset
        x0 = self.embed(ids)
        x, v0 = x0, None
        for pi, layer in enumerate(self.prelude):
            x, v0, new_kv = layer(x, self._cos, self._sin, offset, v0, None if cache is None else cache.prelude[pi])
            if cache is not None: cache.prelude[pi] = new_kv

        x_pre = x
        use_router = self._cart_router is not None and len(self._cartridges) > 1
        active_carts = (
            [self._cartridges[n] for n in (self._routed_names or ()) if n in self._cartridges]
            if (use_router and offset > 0) else list(self._cartridges.values())
        )
        self._cached_adaptive_exit = None
        if adaptive_halt is not None:
            x, v0, self.last_halt_trace = run_adaptive_core_loop_mlx(
                self, x, x_pre, v0, offset, cache, active_carts, use_router, adaptive_halt,
            )
        else:
            self.last_halt_trace = None
            for li in range(k_steps):
                h = x + self.prelude_mix * (x_pre - x)
                for ci, layer in enumerate(self.core):
                    h, v0, new_kv = layer(h, self._cos, self._sin, offset, v0, None if cache is None else cache.core[li][ci])
                    if cache is not None: cache.core[li][ci] = new_kv
                if use_router and offset == 0 and li == 0 and self._cart_router is not None:
                    dec, ys = route_loop0_mlx(self._cart_router, self.cart_norm(h), self._cartridges)
                    self._routed_names = dec.active_names
                    active_carts = [self._cartridges[n] for n in dec.active_names if n in self._cartridges]
                    for cname in dec.active_names: h = h + ys[cname]
                elif active_carts:
                    hc = self.cart_norm(h)
                    for cart in active_carts:
                        c0, c2 = cart(hc)
                        h = h + 0.5 * (c0 + c2)
                x = self.gate(x, h - x, v0_ref=x_pre) if (self.cfg.v13_block_v0 or self.cfg.use_v14_so2) else self.gate(x, h - x)
        x_core = x

        cached_exit, self._cached_adaptive_exit = self._cached_adaptive_exit, None
        if cached_exit is not None:
            out, logits, exit_kvs = cached_exit
            if cache is not None:
                cache.exit_layers[:], cache.offset = exit_kvs, offset + int(ids.shape[1])
            if post_norm_delta is not None:
                out = out + post_norm_delta.astype(out.dtype)
                logits = self._project_logits(out)
        else:
            for ei, layer in enumerate(self.exit_layers):
                x, v0, new_kv = layer(x, self._cos, self._sin, offset, v0, None if cache is None else cache.exit_layers[ei])
                if cache is not None: cache.exit_layers[ei] = new_kv
            if cache is not None: cache.offset = offset + int(ids.shape[1])
            out = self.final_norm(x)
            if post_norm_delta is not None: out = out + post_norm_delta.astype(out.dtype)
            logits = self._project_logits(out)
        return logits, {"embed": x0, "post_prelude": x_pre, "post_core": x_core, "post_norm": out}

    def __call__(
        self, ids: mx.array, k_loops: int | None = None,
        cache: VResLoopKVCacheMLX | None = None, adaptive_halt: AdaptiveHaltConfig | None = None,
    ) -> mx.array:
        return self.forward_with_taps(ids, k_loops=k_loops, cache=cache, adaptive_halt=adaptive_halt)[0]


def _cfg_from_dict(d: dict[str, Any]) -> VResLoopMLXConfig:
    return VResLoopMLXConfig(**{k: d[k] for k in VResLoopMLXConfig.__dataclass_fields__ if k in d})


def _infer_cfg_from_raw(raw: dict[str, mx.array]) -> VResLoopMLXConfig:
    vocab_size, d_model = int(raw["embed.weight"].shape[0]), int(raw["embed.weight"].shape[1])
    head_dim = int(raw["prelude.0.attn.q_norm.weight"].shape[0])
    n_heads, n_kv_heads = d_model // head_dim, int(raw["prelude.0.attn.k_proj.weight"].shape[0]) // head_dim
    core_layers = sum(1 for k in raw if k.startswith("core.") and k.endswith(".attn.q_proj.weight"))
    d_ff, d_ff_core = int(raw["prelude.0.mlp.gate_proj.weight"].shape[0]), int(raw["core.0.mlp.gate_proj.weight"].shape[0])
    nope_w = int(raw["prelude.1.attn.nope_tap.nope_tap_k"].shape[1]) + 1 if "prelude.1.attn.nope_tap.nope_tap_k" in raw else 1
    use_v14 = "gate.w_chan" in raw
    v13_b0 = use_v14 or (nope_w >= 2 and "gate.du_proj.weight" in raw)
    use_hh = ("gate.du_proj.weight" in raw) and (not v13_b0)
    n_pairs = int(raw["gate.du_proj.weight"].shape[0]) // d_model if use_hh else 1
    return VResLoopMLXConfig(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads,
        core_layers=core_layers, d_ff=d_ff, d_ff_core=d_ff_core,
        use_householder=use_hh, n_householder_pairs=n_pairs,
        v13_block_v0=v13_b0, nope_gram_w=nope_w, use_v14_so2=use_v14,
    )


def _cfg_from_json(path: Path | None, raw: dict[str, mx.array] | None = None) -> VResLoopMLXConfig:
    if path is None or not path.is_file():
        return _infer_cfg_from_raw(raw) if raw is not None else VResLoopMLXConfig()
    data = json.loads(path.read_text(encoding="utf-8"))
    return _cfg_from_dict(data.get("cfg", data.get("config", data)))


def _geoq4_predicate(path: str, module: nn.Module, *, protect_exit: bool = False) -> bool:
    if not isinstance(module, (nn.Linear, nn.Embedding)): return False
    if "gate." in path or path.endswith("g_proj") or path.endswith("router") or (protect_exit and path.startswith("exit_layers.")):
        return False
    return int(module.weight.shape[-1]) % 64 == 0


def export_geoq4(
    model: LoomVResLoopMLX, out_dir: Path | str, group_size: int = 64, bits: int = 4, protect_exit: bool | None = None,
) -> dict[str, Any]:
    """Quantize LoomVResLoopMLX via GeoQ4 (default protect_exit=True on v1.3/v1.4)."""
    out_p = Path(out_dir); out_p.mkdir(parents=True, exist_ok=True)
    p_exit = bool(model.cfg.v13_block_v0 or model.cfg.use_v14_so2) if protect_exit is None else bool(protect_exit)
    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=lambda p, m: _geoq4_predicate(p, m, protect_exit=p_exit))
    mx.eval(model.parameters())
    w_path = out_p / "weights_geoq4.safetensors"
    mx.save_safetensors(str(w_path), dict(nn.utils.tree_flatten(model.parameters())))
    meta = {"cfg": asdict(model.cfg), "geoq4": {"bits": bits, "group_size": group_size, "protect_exit": p_exit}, "size_mb": round(w_path.stat().st_size / 1e6, 2)}
    (out_p / "config_geoq4.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_geoq4(geoq4_dir: Path | str) -> LoomVResLoopMLX:
    d = Path(geoq4_dir)
    meta = json.loads((d / "config_geoq4.json").read_text(encoding="utf-8"))
    model, q = LoomVResLoopMLX(_cfg_from_dict(meta["cfg"])), meta["geoq4"]
    p_exit = bool(q.get("protect_exit", False))
    nn.quantize(model, group_size=int(q["group_size"]), bits=int(q["bits"]), class_predicate=lambda p, m: _geoq4_predicate(p, m, protect_exit=p_exit))
    model.load_weights(list(mx.load(str(d / "weights_geoq4.safetensors")).items()), strict=True)
    mx.eval(model.parameters())
    return model


def load_native_model(
    model_path: Path | str, *, precision: str = "fp32", use_geoq4: bool = False, cfg: VResLoopMLXConfig | None = None,
) -> LoomVResLoopMLX:
    """Load a LoomVResLoop v1.1–v1.4 bundle dir, GeoQ4 dir, or raw FP32/BF16 `.safetensors`."""
    info = resolve_native_bundle(Path(model_path), use_geoq4=use_geoq4)
    w_path: Path = info["weights_path"]
    if info["is_geoq4"]: return load_geoq4(w_path)
    raw = mx.load(str(w_path))
    model = LoomVResLoopMLX(cfg if cfg is not None else _cfg_from_json(info["config_path"], raw=raw))
    cast_dt = {"fp32": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16}[precision]
    fp32_tags = ("norm", "v_lambda", "sink_logit", "prelude_mix", "gate.", "nope_tap")
    weights = [(k, v.astype(mx.float32 if any(t in k for t in fp32_tags) else cast_dt)) for k, v in raw.items() if k != "lm_head.weight"]
    model.load_weights(weights, strict=True)
    mx.eval(model.parameters())
    return model
