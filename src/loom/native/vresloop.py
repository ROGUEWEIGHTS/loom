# Depends on: __future__, dataclasses, math, pathlib, typing, mlx.core, mlx.nn, loom.native.{adaptive_halt,blocks,kv_cache,loader,memory_b,mlx_hooks,router,tucker_cartridge,v15_blocks}.
# Provides: Pure-MLX `LoomVResLoopMLX` (v1.1–v1.5 AsymRad + Memory B + KeyShift) runtime with live `k`-knob, zero-FLOP dense/Tucker/Atlas cartridge hot-swap, diversity alpha dial, pass-selective masks, 1-row `<eos>` dial, Vision Sensory prefix injection, inline routing, and cached adaptive halting.
"""Pure-MLX LoomVResLoop v1.1–v1.5 runtime with cartridge hot-swap, Memory B, vision prefix, and `<eos>` dial."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from loom.native.adaptive_halt import AdaptiveHaltConfig, AdaptiveHaltTrace
from loom.native.blocks import (
    BlockV0CartanGateMLX, CartanHouseholderGateMLX, CausalSphericalNoPETapMLX, ContractiveGateMLX,
    KnowledgeCartridgeMLX, PythagoreanBlockV0GateMLX, RMSNormMLX, SwiGLUMLX, apply_hybrid_rope_mlx, rope_tables_mlx,
)
from loom.native.kv_cache import StepKVCacheMLX, VResLoopKVCacheMLX, sdpa_exact_mlx
from loom.native.loader import _cfg_from_dict, _cfg_from_json, _geoq4_predicate, _infer_cfg_from_raw, export_geoq4, load_geoq4, load_native_model
from loom.native.memory_b import FactBankMLX, MemoryBConfig, build_memory_b_reader_mlx, causal_window_mean_mlx, load_fact_bank
from loom.native.mlx_hooks import (
    apply_cartridge_pass_mlx, calibrate_router_mlx, parse_cartridge_pass_mask, run_adaptive_core_loop_mlx,
)
from loom.native.router import NativeCartridgeRouter, NativeRouteDecision
from loom.native.tucker_cartridge import load_packed_cartridge
from loom.native.v15_blocks import AsymmetricAnchoredRadialGateMLX, CausalKeyShiftMLX


@dataclass(frozen=True)
class VResLoopMLXConfig:
    vocab_size: int = 32768; d_model: int = 1024; n_heads: int = 16; n_kv_heads: int = 4
    core_layers: int = 3; d_ff: int = 4096; d_ff_core: int = 4096; max_len: int = 4096
    rope_base: float = 100_000.0; logit_softcap: float = 30.0; k_eval_loops: int = 4
    v11_plus: bool = True; frozen_kv: bool = False; sandwich_norm: bool = True; gated_attn: bool = True
    use_softmax1: bool = True; use_reset_s1: bool = True; use_householder: bool = False; n_householder_pairs: int = 1
    v13_block_v0: bool = False; n_v13_blocks: int = 2; contrastive_delta: bool = True
    shared_v_kv: bool = False; nope_gram_w: int = 1; use_v14_so2: bool = False
    use_v15_asym_rad: bool = False; use_memory_b: bool = False; mem_b_d_key: int = 128
    mem_b_d_val: int = 256; mem_b_top_k: int = 8; mem_b_pool_window: int = 16; use_k_shift: bool = False


class VResAttentionMLX(nn.Module):
    """HybridRoPE, QK-Norm, GQA/crossed L0, head-wise g_proj, V0 Split-RAM v_lambda, Softmax1, and NoPE Gram."""

    def __init__(
        self, d_model: int, n_heads: int, n_kv_heads: int, use_gate: bool = True,
        use_v_res: bool = False, crossed_gqa: bool = False, use_softmax1: bool = False,
        nope_gram_w: int = 1, use_k_shift: bool = False,
    ):
        super().__init__()
        self.d_model, self.n_heads, self.n_kv_heads = d_model, n_heads, n_kv_heads
        self.n_rep, self.head_dim = n_heads // n_kv_heads, d_model // n_heads
        self.use_gate, self.use_v_res, self.crossed_gqa, self.use_softmax1 = use_gate, use_v_res, crossed_gqa, use_softmax1
        self.nope_gram_w, self.use_k_shift = max(1, int(nope_gram_w)), bool(use_k_shift)
        kv_dim = n_kv_heads * self.head_dim
        self.q_proj, self.o_proj = nn.Linear(d_model, d_model, bias=False), nn.Linear(d_model, d_model, bias=False)
        self.k_proj, self.v_proj = nn.Linear(d_model, kv_dim, bias=False), nn.Linear(d_model, kv_dim, bias=False)
        self.q_norm, self.k_norm = RMSNormMLX(self.head_dim), RMSNormMLX(self.head_dim)
        self.nope_tap = (
            CausalSphericalNoPETapMLX(n_heads, n_kv_heads, self.head_dim, window=self.nope_gram_w)
            if self.nope_gram_w >= 2 else None
        )
        self.k_shift = CausalKeyShiftMLX(n_kv_heads) if self.use_k_shift else None
        if use_gate: self.g_proj = nn.Linear(d_model, n_heads, bias=False)
        if use_v_res: self.v_lambda = mx.array(-2.0, dtype=mx.float32)
        if use_softmax1: self.sink_logit = mx.zeros((1, n_heads, 1, 1), dtype=mx.float32)
        self._crossed_v_idx = mx.array([h % n_kv_heads for h in range(n_heads)], dtype=mx.int32) if (crossed_gqa and self.n_rep > 1) else None

    def _split(self, x: mx.array, heads: int) -> mx.array:
        b, t, _ = x.shape
        return x.reshape(b, t, heads, self.head_dim).transpose(0, 2, 1, 3)

    def __call__(
        self, x: mx.array, cos: mx.array, sin: mx.array, offset: int,
        v0: mx.array | None = None, kv_state: Any | None = None,
        *, cache_step: int | None = None, use_legacy_concat: bool = False, shared_kv_fn: Any | None = None,
    ) -> tuple[mx.array, mx.array, Any]:
        b, t_q, _ = x.shape
        q_raw, k_raw = self._split(self.q_proj(x), self.n_heads), self._split(self.k_proj(x), self.n_kv_heads)
        if isinstance(kv_state, StepKVCacheMLX): qh_in, kh_in, ks_in = kv_state.taps()
        elif kv_state is not None and len(kv_state) >= 4:
            qh_in, kh_in = kv_state[2], kv_state[3]
            ks_in = kv_state[4] if len(kv_state) >= 5 else None
        else: qh_in, kh_in, ks_in = None, None, None
        qh_out, kh_out, ks_out = None, None, None
        k_tapped = k_raw
        if self.nope_tap is not None:
            q_raw, qh_out = self.nope_tap.apply_q(q_raw, hist=qh_in)
            k_tapped, kh_out = self.nope_tap.apply_k(k_raw, hist=kh_in)
        if self.k_shift is not None:
            ks_delta, ks_out = self.k_shift.delta(k_raw, hist=ks_in)
            k_tapped = k_tapped + ks_delta
        q = apply_hybrid_rope_mlx(self.q_norm(q_raw), cos, sin, offset=offset)
        k = apply_hybrid_rope_mlx(self.k_norm(k_tapped), cos, sin, offset=offset)
        v_raw = self._split(self.v_proj(x), self.n_kv_heads)
        v = v_raw
        if self.use_v_res and v0 is not None:
            lam = mx.sigmoid(self.v_lambda).astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        tail = () if (qh_out is None and ks_out is None) else ((qh_out, kh_out) if ks_out is None else (qh_out, kh_out, ks_out))
        if shared_kv_fn is not None:
            k_full, v_full = shared_kv_fn(k, v, qh_out, kh_out, ks_out)
            new_kv: Any = kv_state
        elif use_legacy_concat or (kv_state is not None and not isinstance(kv_state, StepKVCacheMLX)):
            k_full = mx.concatenate([kv_state[0], k], axis=2) if kv_state is not None else k
            v_full = mx.concatenate([kv_state[1], v], axis=2) if kv_state is not None else v
            new_kv = (k_full, v_full, *tail)
        elif cache_step is not None or isinstance(kv_state, StepKVCacheMLX):
            slot = kv_state if isinstance(kv_state, StepKVCacheMLX) else StepKVCacheMLX(step=cache_step or 256)
            k_full, v_full = slot.update_and_fetch(k, v, q_hist=qh_out, k_hist=kh_out, ks_hist=ks_out)
            new_kv = slot
        else:
            k_full, v_full = k, v
            new_kv = (k_full, v_full, *tail)
        y = sdpa_exact_mlx(
            q, k_full, v_full, scale=1.0 / math.sqrt(self.head_dim), offset=offset, t_q=t_q,
            crossed_gqa=self.crossed_gqa, crossed_v_idx=self._crossed_v_idx,
            sink_logit=(self.sink_logit if self.use_softmax1 else None), use_legacy_manual=use_legacy_concat,
        )
        if self.use_gate:
            y = y * mx.sigmoid(self.g_proj(x).transpose(0, 2, 1)[:, :, :, None])
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(b, t_q, self.d_model)), v_raw, new_kv


class VResBlockMLX(nn.Module):
    def __init__(
        self, cfg: VResLoopMLXConfig, layer_idx: int, d_ff: int,
        use_v_res: bool, crossed_gqa: bool = False, use_softmax1: bool = False,
        nope_gram_w: int = 1, use_k_shift: bool = False,
    ):
        super().__init__()
        self.sandwich = cfg.sandwich_norm
        self.attn_norm = RMSNormMLX(cfg.d_model)
        self.attn = VResAttentionMLX(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, use_gate=cfg.gated_attn,
            use_v_res=(use_v_res and layer_idx > 0), crossed_gqa=crossed_gqa,
            use_softmax1=use_softmax1, nope_gram_w=nope_gram_w, use_k_shift=use_k_shift,
        )
        if cfg.sandwich_norm:
            self.post_attn_norm, self.post_mlp_norm = RMSNormMLX(cfg.d_model), RMSNormMLX(cfg.d_model)
        self.mlp_norm, self.mlp = RMSNormMLX(cfg.d_model), SwiGLUMLX(cfg.d_model, d_ff)

    def __call__(
        self, x: mx.array, cos: mx.array, sin: mx.array, offset: int,
        v0: mx.array | None, kv_state: Any | None = None,
        *, cache_step: int | None = None, use_legacy_concat: bool = False, shared_kv_fn: Any | None = None,
    ):
        h_a, v_raw, new_kv = self.attn(
            self.attn_norm(x), cos, sin, offset, v0=v0, kv_state=kv_state,
            cache_step=cache_step, use_legacy_concat=use_legacy_concat, shared_kv_fn=shared_kv_fn,
        )
        x = x + (self.post_attn_norm(h_a) if self.sandwich else h_a)
        h_m = self.mlp(self.mlp_norm(x))
        x = x + (self.post_mlp_norm(h_m) if self.sandwich else h_m)
        return x, (v_raw if v0 is None else v0), new_kv


class LoomVResLoopMLX(nn.Module):
    """Pure-MLX LoomVResLoop v1.1–v1.5 runtime with cartridge hot-swap, Memory B, vision prefix, and `<eos>` dial."""

    def __init__(self, cfg: VResLoopMLXConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = [VResBlockMLX(cfg, i, cfg.d_ff, use_v_res=(i > 0), crossed_gqa=(i == 0), nope_gram_w=(cfg.nope_gram_w if i == 1 else 1)) for i in range(2)]
        self.core = [VResBlockMLX(cfg, i + 2, cfg.d_ff_core, use_v_res=True, use_softmax1=(cfg.use_softmax1 if cfg.v11_plus else False), nope_gram_w=(cfg.nope_gram_w if (i % 2 == 0) else 1), use_k_shift=cfg.use_k_shift) for i in range(cfg.core_layers)]
        self.cart_norm, self.prelude_mix = RMSNormMLX(cfg.d_model), mx.array(0.05, dtype=mx.float32)
        g_max = 0.92 if cfg.v11_plus else 0.85
        if cfg.use_v15_asym_rad: self.gate: nn.Module = AsymmetricAnchoredRadialGateMLX(cfg.d_model, g_max=g_max, n_blocks=cfg.n_v13_blocks)
        elif cfg.use_v14_so2: self.gate = PythagoreanBlockV0GateMLX(cfg.d_model, g_max=g_max, n_blocks=cfg.n_v13_blocks)
        elif cfg.v13_block_v0: self.gate = BlockV0CartanGateMLX(cfg.d_model, g_max=g_max, n_blocks=cfg.n_v13_blocks, contrastive_delta=cfg.contrastive_delta)
        elif cfg.use_householder: self.gate = CartanHouseholderGateMLX(cfg.d_model, g_max=g_max, n_pairs=cfg.n_householder_pairs)
        else: self.gate = ContractiveGateMLX(cfg.d_model, g_max=g_max, use_reset=(cfg.use_reset_s1 if cfg.v11_plus else False))
        if cfg.use_v14_so2 or cfg.use_v15_asym_rad:
            for blk in (*self.prelude, *self.core):
                if blk.attn.nope_tap is not None: blk.attn.nope_tap.max_gain = 1.0
        self.mem_b = (
            build_memory_b_reader_mlx(MemoryBConfig(d_model=cfg.d_model, d_key=cfg.mem_b_d_key, d_val=cfg.mem_b_d_val, top_k=cfg.mem_b_top_k, pool_window=cfg.mem_b_pool_window))
            if cfg.use_memory_b else None
        )
        self.exit_layers = [VResBlockMLX(cfg, i + 4, cfg.d_ff, use_v_res=True) for i in range(2)]
        self.final_norm = RMSNormMLX(cfg.d_model)
        self._cartridges: dict[str, Any] = {}
        self._cart_alphas: dict[str, float] = {}
        self._cart_router: NativeCartridgeRouter | None = None
        self._router_tok: Any = None
        self._neutral_hc0: list[mx.array] | None = None
        self._routed_names: tuple[str, ...] | None = None
        self._cart_pass_mask: tuple[float, ...] | None = None
        self._fact_bank: FactBankMLX | None = None
        self._cur_x_pre_pool: mx.array | None = None
        self._eos_dial: tuple[mx.array, int, float] | None = None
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

    def disable_cartridge_router(self) -> None: self._cart_router, self._routed_names = None, None
    @property
    def last_route_decision(self) -> NativeRouteDecision | None: return None if self._cart_router is None else self._cart_router.last_decision

    def mount_cartridge(
        self, name: str, source: Path | str | nn.Module | None = None, *, alpha: float = 1.0, safetensors_path: Path | str | None = None,
    ) -> None:
        if not math.isfinite(float(alpha)): raise ValueError(f"Cartridge alpha must be finite, got {alpha!r}")
        src = safetensors_path if source is None else source
        if src is None: raise ValueError("mount_cartridge requires `source` or `safetensors_path`")
        if isinstance(src, nn.Module):
            cart: Any = src
            mod_dm = getattr(cart, "d_model", None)
            if mod_dm is None and hasattr(cart, "gate_proj") and hasattr(cart.gate_proj, "weight") and not hasattr(cart.gate_proj, "scales"):
                mod_dm = int(cart.gate_proj.weight.shape[1])
            if mod_dm is not None and int(mod_dm) != self.cfg.d_model:
                raise ValueError(f"Cartridge module d_model={int(mod_dm)} != host d_model={self.cfg.d_model}")
        else:
            p = Path(src)
            if p.with_suffix(".json").is_file():
                cart, meta = load_packed_cartridge(p)
                if int(meta.get("d_model", self.cfg.d_model)) != self.cfg.d_model:
                    raise ValueError(f"Cartridge d_model={meta.get('d_model')} != host d_model={self.cfg.d_model}")
            else:
                raw = mx.load(str(p))
                if int(raw["gate_proj.weight"].shape[1]) != self.cfg.d_model:
                    raise ValueError(f"Cartridge d_model={int(raw['gate_proj.weight'].shape[1])} != host d_model={self.cfg.d_model}")
                cart = KnowledgeCartridgeMLX(self.cfg.d_model, int(raw["gate_proj.weight"].shape[0]))
                cart.load_weights(list(raw.items()), strict=True); mx.eval(cart.parameters())
        self._cartridges[name], self._cart_alphas[name], self._routed_names = cart, float(alpha), None
        if self._cart_router is not None:
            self._cart_router.baselines.pop(name, None)
            self._neutral_hc0 = calibrate_router_mlx(self._cart_router, self, self._router_tok, self._neutral_hc0)

    def mount_fact_bank(self, source: Path | str | FactBankMLX | None) -> int:
        if source is None:
            self._fact_bank = None
            if self.mem_b is not None: self.mem_b.clear_aux()
            return 0
        if self.mem_b is None: raise ValueError("Cannot mount Memory B fact bank on a host without Memory B")
        bank = source if isinstance(source, FactBankMLX) else load_fact_bank(source, backend="mlx")
        if bank.keys.ndim not in (2, 3) or bank.values.ndim != bank.keys.ndim or bank.keys.shape[:-1] != bank.values.shape[:-1]:
            raise ValueError(f"Incompatible fact bank shapes: keys={bank.keys.shape}, values={bank.values.shape}")
        if int(bank.keys.shape[-1]) != self.cfg.mem_b_d_key or int(bank.values.shape[-1]) != self.cfg.mem_b_d_val:
            raise ValueError(f"Fact bank dims ({int(bank.keys.shape[-1])}, {int(bank.values.shape[-1])}) != host ({self.cfg.mem_b_d_key}, {self.cfg.mem_b_d_val})")
        if bank.valid_mask is not None and tuple(bank.valid_mask.shape) != tuple(bank.keys.shape[:-1]):
            raise ValueError(f"Fact bank valid_mask shape {bank.valid_mask.shape} != {bank.keys.shape[:-1]}")
        if bank is not self._fact_bank: self.mem_b.clear_aux()
        self._fact_bank = bank; return int(bank.keys.shape[-2])

    def set_eos_dial(self, vec: Any, eos_id: int, alpha: float = 1.5) -> None:
        if not math.isfinite(float(alpha)): raise ValueError(f"EOS dial alpha must be finite, got {alpha!r}")
        eid = int(eos_id)
        if not (0 <= eid < self.cfg.vocab_size): raise ValueError(f"EOS token id {eid} out of range [0, {self.cfg.vocab_size})")
        v = (vec if isinstance(vec, mx.array) else mx.array(vec, dtype=mx.float32)).astype(mx.float32).reshape(-1)
        if int(v.shape[0]) != self.cfg.d_model: raise ValueError(f"EOS dial width {int(v.shape[0])} != host d_model={self.cfg.d_model}")
        if not bool(mx.all(mx.isfinite(v)).item()): raise ValueError("EOS dial vector contains non-finite values")
        self._eos_dial = (v, eid, float(alpha))

    def clear_eos_dial(self) -> None: self._eos_dial = None

    def set_cartridge_alpha(self, name: str | None, alpha: float) -> None:
        if not math.isfinite(float(alpha)): raise ValueError(f"Cartridge alpha must be finite, got {alpha!r}")
        for nm in (list(self._cartridges) if name is None else ([name] if name in self._cartridges else [])):
            self._cart_alphas[nm] = float(alpha)

    def unmount_cartridge(self, name: str) -> bool:
        self._routed_names = None; self._cart_alphas.pop(name, None)
        if self._cart_router is not None:
            self._cart_router.baselines.pop(name, None)
            auto_pins = getattr(self, "_auto_pinned_carts", None)
            if auto_pins is not None and name in auto_pins:
                auto_pins.discard(name)
                self._cart_router.pinned.discard(name)
        return self._cartridges.pop(name, None) is not None

    def list_cartridges(self) -> list[str]: return sorted(self._cartridges.keys())
    def set_cartridge_pass_mask(self, mask: Any | None) -> None: self._cart_pass_mask = parse_cartridge_pass_mask(mask)

    def _project_logits(self, out: mx.array) -> mx.array:
        logits = self.embed.as_linear(out) if hasattr(self.embed, "as_linear") else (out @ self.embed.weight.T)
        if self._eos_dial is not None:
            vec, eos_id, alpha = self._eos_dial
            if abs(alpha) > 0.0:
                delta = (alpha * (out.astype(mx.float32) @ vec)).astype(logits.dtype)
                logits = logits.at[..., eos_id].add(delta)
        return (self.cfg.logit_softcap * mx.tanh(logits / self.cfg.logit_softcap)) if self.cfg.logit_softcap > 0.0 else logits

    def forward_with_taps(
        self, ids: mx.array, k_loops: int | None = None,
        cache: VResLoopKVCacheMLX | None = None, post_norm_delta: mx.array | None = None,
        adaptive_halt: AdaptiveHaltConfig | None = None, cartridge_pass_mask: Any | None = None,
        prefix_embeds: mx.array | None = None,
    ) -> tuple[mx.array, dict[str, mx.array]]:
        k_steps = self.cfg.k_eval_loops if k_loops is None else int(k_loops)
        pmask = self._cart_pass_mask if cartridge_pass_mask is None else parse_cartridge_pass_mask(cartridge_pass_mask)
        offset = 0 if cache is None else cache.offset
        if adaptive_halt is not None and cache is not None and cache.has_shared_layers:
            raise ValueError("adaptive_halt is not supported with shared/hybrid KV cache modes; use kv_mode='native'")
        if prefix_embeds is not None:
            if offset != 0:
                raise ValueError(f"prefix_embeds is only supported on prefill (cache.offset == 0), got offset={offset}")
            if prefix_embeds.ndim != 3 or int(prefix_embeds.shape[0]) != int(ids.shape[0]) or int(prefix_embeds.shape[2]) != self.cfg.d_model:
                raise ValueError(f"Invalid prefix_embeds shape {tuple(prefix_embeds.shape)}; expected ({int(ids.shape[0])}, P, {self.cfg.d_model})")
        t_tok = int(ids.shape[1])
        if cache is not None and offset > 0 and t_tok > 1 and cache.has_shared_layers:
            lgs, taps_l = [], []
            for ti in range(t_tok):
                d_i = None if post_norm_delta is None else post_norm_delta[:, ti : ti + 1, :]
                lg_i, tp_i = self.forward_with_taps(ids[:, ti : ti + 1], k_loops=k_steps, cache=cache, post_norm_delta=d_i, adaptive_halt=adaptive_halt, cartridge_pass_mask=pmask)
                lgs.append(lg_i); taps_l.append(tp_i)
            return mx.concatenate(lgs, axis=1), {k: mx.concatenate([t[k] for t in taps_l], axis=1) for k in taps_l[0]}
        c_step = None if cache is None else cache.step
        leg = False if cache is None else cache.use_legacy_concat
        x0 = self.embed(ids)
        if prefix_embeds is not None: x0 = mx.concatenate([prefix_embeds.astype(x0.dtype), x0], axis=1)
        t_in = int(x0.shape[1])
        if offset + t_in > self.cfg.max_len: raise ValueError(f"Context length {offset + t_in} exceeds model max_len={self.cfg.max_len}")
        if offset == 0:
            for c_mod in self._cartridges.values():
                if hasattr(c_mod, "reset_request"): c_mod.reset_request()
        x, v0 = x0, None
        for pi, layer in enumerate(self.prelude):
            x, v0, new_kv = layer(x, self._cos, self._sin, offset, v0, None if cache is None else cache.prelude[pi], cache_step=c_step, use_legacy_concat=leg)
            if cache is not None: cache.prelude[pi] = new_kv

        x_pre, x_pre_pool = x, None
        if self.mem_b is not None and self._fact_bank is not None:
            x_pre_pool, new_hist = causal_window_mean_mlx(x_pre, window=self.cfg.mem_b_pool_window, hist=None if cache is None else cache.mem_b_pool_hist)
            if cache is not None: cache.mem_b_pool_hist = new_hist
        self._cur_x_pre_pool = x_pre_pool

        use_router = self._cart_router is not None and len(self._cartridges) > 1
        active_carts: list[tuple[str, Any]] = (
            [(n, self._cartridges[n]) for n in (self._routed_names or ()) if n in self._cartridges]
            if (use_router and offset > 0) else list(self._cartridges.items())
        )
        self._cached_adaptive_exit = None
        if adaptive_halt is not None:
            x, v0, self.last_halt_trace = run_adaptive_core_loop_mlx(self, x, x_pre, v0, offset, cache, active_carts, use_router, adaptive_halt, pass_mask=pmask)
        else:
            self.last_halt_trace = None
            use_sh_decode = (cache is not None and offset > 0 and cache.has_shared_layers)
            use_v0_gate = bool(self.cfg.v13_block_v0 or self.cfg.use_v14_so2 or self.cfg.use_v15_asym_rad)
            for li in range(k_steps):
                h, is_fin = x + self.prelude_mix.astype(x.dtype) * (x_pre - x), (li == k_steps - 1)
                for ci, layer in enumerate(self.core):
                    if use_sh_decode and cache.is_layer_shared(ci):
                        sh_fn = lambda kc, vc, qh, kh, ks, _li=li, _ci=ci, _f=is_fin: cache.fetch_shared_core_kv(_li, _ci, kc, vc, q_hist=qh, k_hist=kh, ks_hist=ks, is_final_loop=_f)
                        h, v0, _ = layer(h, self._cos, self._sin, offset, v0, cache.core[li][ci], use_legacy_concat=leg, shared_kv_fn=sh_fn)
                    else:
                        h, v0, new_kv = layer(h, self._cos, self._sin, offset, v0, None if cache is None else cache.core[li][ci], cache_step=c_step, use_legacy_concat=leg)
                        if cache is not None: cache.core[li][ci] = new_kv
                h, active_carts = apply_cartridge_pass_mlx(self, h, active_carts, use_router=use_router, offset=offset, pass_idx=li, pass_mask=pmask)
                if x_pre_pool is not None and self.mem_b is not None: h = h + self.mem_b(x_pre_pool, h, self._fact_bank)
                x = self.gate(x, h - x, v0_ref=x_pre) if use_v0_gate else self.gate(x, h - x)
            if cache is not None:
                if offset == 0: cache.convert_prefill_boundary(k_steps)
                elif use_sh_decode: cache.commit_decode_step(k_steps)
        self._cur_x_pre_pool, x_core = None, x

        cached_exit, self._cached_adaptive_exit = self._cached_adaptive_exit, None
        if cached_exit is not None:
            out, logits, exit_kvs = cached_exit
            if cache is not None: cache.exit_layers[:], cache.offset = exit_kvs, offset + t_in
            if post_norm_delta is not None: out = out + post_norm_delta.astype(out.dtype); logits = self._project_logits(out)
        else:
            for ei, layer in enumerate(self.exit_layers):
                x, v0, new_kv = layer(x, self._cos, self._sin, offset, v0, None if cache is None else cache.exit_layers[ei], cache_step=c_step, use_legacy_concat=leg)
                if cache is not None: cache.exit_layers[ei] = new_kv
            if cache is not None: cache.offset = offset + t_in
            out = self.final_norm(x)
            if post_norm_delta is not None: out = out + post_norm_delta.astype(out.dtype)
            logits = self._project_logits(out)
        return logits, {"embed": x0, "post_prelude": x_pre, "post_core": x_core, "post_norm": out}

    def __call__(
        self, ids: mx.array, k_loops: int | None = None, cache: VResLoopKVCacheMLX | None = None,
        adaptive_halt: AdaptiveHaltConfig | None = None, cartridge_pass_mask: Any | None = None, prefix_embeds: mx.array | None = None,
    ) -> mx.array:
        return self.forward_with_taps(ids, k_loops=k_loops, cache=cache, adaptive_halt=adaptive_halt, cartridge_pass_mask=cartridge_pass_mask, prefix_embeds=prefix_embeds)[0]


__all__ = [
    "LoomVResLoopMLX", "VResAttentionMLX", "VResBlockMLX", "VResLoopKVCacheMLX", "VResLoopMLXConfig",
    "_cfg_from_dict", "_cfg_from_json", "_geoq4_predicate", "_infer_cfg_from_raw", "export_geoq4", "load_geoq4", "load_native_model",
]
