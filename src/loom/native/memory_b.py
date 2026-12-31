# Depends on: __future__, dataclasses, math, pathlib, typing, numpy, safetensors.numpy (lazy mlx.core, mlx.nn, loom.native.blocks).
# Provides: Loom-Core v1.5 Memory B Sparse Top-K Associative Fact Reader (`MemoryBConfig`, `FactBankMLX`, `estimate_fact_bank_bytes`, `save_fact_bank`, `load_fact_bank`, `causal_window_mean_mlx`, `build_memory_b_reader_mlx`) with pure-CPU `.safetensors` bank I/O and lazy MLX streaming reader.
"""Loom-Core v1.5 Memory B: Sparse Top-K Associative Fact Reader (pure-CPU bank I/O + lazy MLX runtime)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MemoryBConfig:
    """Configuration for the v1.5 Memory B Sparse Top-K Associative Fact Reader (~7.68 MB FP16 for 10k facts)."""

    d_model: int = 1536
    d_key: int = 128
    d_val: int = 256
    top_k: int = 8
    pool_window: int = 16
    tau_init: float = 12.0
    tau_min: float = 1.0
    tau_max: float = 32.0
    s_null_init: float = 0.35
    margin_a_init: tuple[float, float] = (4.0, 4.0)
    margin_b_init: float = -1.5


@dataclass
class FactBankMLX:
    """Mounted associative fact bank for MLX (`keys`: [N, d_k] or [G, N, d_k], `values`: [N, d_v] or [G, N, d_v])."""

    keys: Any
    values: Any
    valid_mask: Any | None = None


def estimate_fact_bank_bytes(n_facts: int, d_key: int = 128, d_val: int = 256, bytes_per_elem: int = 2) -> int:
    """Return exact raw tensor byte footprint of a fact bank (default FP16: 10,000 facts = 7,680,000 B)."""
    return int(n_facts) * (int(d_key) + int(d_val)) * int(bytes_per_elem)


def save_fact_bank(path: Path | str, keys: Any, values: Any, *, metadata: dict[str, str] | None = None) -> dict[str, Any]:
    """Save an associative fact bank as FP16 `.safetensors` (framework-agnostic numpy or MLX inputs)."""
    from safetensors.numpy import save_file

    k_np = np.asarray(keys, dtype=np.float16)
    v_np = np.asarray(values, dtype=np.float16)
    if k_np.ndim not in (2, 3) or v_np.ndim != k_np.ndim or k_np.shape[:-1] != v_np.shape[:-1]:
        raise ValueError(f"Mismatched bank shapes keys={k_np.shape}, values={v_np.shape}")
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "n_facts": str(int(k_np.shape[-2])),
        "d_key": str(int(k_np.shape[-1])),
        "d_val": str(int(k_np.shape[-1] if v_np.ndim == 1 else v_np.shape[-1])),
        "dtype": "float16",
    }
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    save_file({"keys": np.ascontiguousarray(k_np), "values": np.ascontiguousarray(v_np)}, str(out_p), metadata=meta)
    return {"path": str(out_p), "n_facts": int(k_np.shape[-2]), "size_bytes": int(out_p.stat().st_size)}


def load_fact_bank(path: Path | str, *, backend: str = "numpy", dtype: Any = None) -> Any:
    """Load a `.safetensors` fact bank into `numpy` (`(keys, values)`) or `mlx` (`FactBankMLX`)."""
    from safetensors.numpy import load_file

    raw = load_file(str(path))
    k_np, v_np = raw["keys"], raw["values"]
    if backend == "numpy":
        return k_np, v_np
    if backend == "mlx":
        import mlx.core as mx

        km, vm = mx.array(k_np), mx.array(v_np)
        if dtype is not None:
            km, vm = km.astype(dtype), vm.astype(dtype)
        return FactBankMLX(keys=km, values=vm)
    raise ValueError(f"Unsupported backend {backend!r}; expected 'numpy' or 'mlx'")


def causal_window_mean_mlx(x: Any, window: int = 16, hist: Any | None = None, keep_extra: int = 0) -> tuple[Any, Any | None]:
    """Exact O(T) causal window mean in MLX with O(W) ring-buffer history for streaming KV-cache parity."""
    import mlx.core as mx

    b, t, d = x.shape
    w = max(1, int(window))
    if w == 1 or t == 0:
        return x, None
    h_len = 0 if hist is None else int(hist.shape[1])
    full = x if hist is None else mx.concatenate([hist, x], axis=1)
    cs = mx.concatenate([mx.zeros((b, 1, d), dtype=mx.float32), mx.cumsum(full.astype(mx.float32), axis=1)], axis=1)
    hi = mx.arange(h_len, h_len + t, dtype=mx.int32)
    lo = mx.maximum(hi - (w - 1), 0)
    cnt = (hi - lo + 1).astype(mx.float32)[None, :, None]
    out = ((mx.take(cs, hi + 1, axis=1) - mx.take(cs, lo, axis=1)) / cnt).astype(x.dtype)
    keep = min(int(full.shape[1]), w - 1 + max(0, int(keep_extra)))
    new_hist = full[:, -keep:, :] if keep > 0 else None
    return out, new_hist


def build_memory_b_reader_mlx(cfg: MemoryBConfig) -> Any:
    """Build pure-MLX `MemoryBReaderMLX` (dual-query sparse Top-K reader + learned null/margin gate + encoder)."""
    import mlx.core as mx
    import mlx.nn as nn
    from loom.native.blocks import RMSNormMLX

    class MemoryBReaderMLX(nn.Module):
        def __init__(self, c: MemoryBConfig) -> None:
            super().__init__()
            self.cfg = c
            self.d_model, self.d_key, self.d_val = int(c.d_model), int(c.d_key), int(c.d_val)
            self.top_k, self.pool_window = max(1, int(c.top_k)), max(1, int(c.pool_window))
            self.tau_min, self.tau_max = float(c.tau_min), float(c.tau_max)

            self.pool_norm = RMSNormMLX(self.d_model)
            self.h_norm = RMSNormMLX(self.d_model)
            self.v_norm = RMSNormMLX(self.d_val)
            self.w_p = nn.Linear(self.d_model, self.d_key, bias=False)
            self.w_h = nn.Linear(self.d_model, self.d_key, bias=False)
            self.w_o = nn.Linear(self.d_val, self.d_model, bias=False)
            self.log_tau = mx.array(math.log(float(c.tau_init)), dtype=mx.float32)
            self.s_null = mx.array(float(c.s_null_init), dtype=mx.float32)
            self.margin_a = mx.array([float(c.margin_a_init[0]), float(c.margin_a_init[1])], dtype=mx.float32)
            self.margin_b = mx.array(float(c.margin_b_init), dtype=mx.float32)
            self.out_scale = mx.array(1.0, dtype=mx.float32)
            self.enc_norm = RMSNormMLX(self.d_model)
            self.key_pool_w = nn.Linear(self.d_model, 1, bias=False)
            self.val_pool_w = nn.Linear(self.d_model, 1, bias=False)
            self.enc_k = nn.Linear(self.d_model, self.d_key, bias=False)
            self.enc_v = nn.Linear(self.d_model, self.d_val, bias=False)
            self._last_m_t: Any = None
            self._last_p_null: Any = None
            self.capture_aux: bool = False
            self.force_gate_one: bool = False
            self.force_include_idx: int | None = None
            self.s_null_override: float | None = None
            self._last_aux: dict[str, Any] | None = None
            self._pass_aux_history: list[dict[str, Any]] = []

        @property
        def last_m_t(self) -> Any:
            return self._last_m_t

        @property
        def last_p_null(self) -> Any:
            return self._last_p_null

        @property
        def last_aux(self) -> dict[str, Any] | None:
            return self._last_aux

        @property
        def pass_aux_history(self) -> list[dict[str, Any]]:
            return self._pass_aux_history

        def clear_aux(self) -> None:
            self._last_aux = None
            self._last_m_t = None
            self._last_p_null = None
            self._pass_aux_history = []

        def encode_kv(self, x_pre_fact: Any, fact_mask: Any | None = None) -> tuple[Any, Any]:
            xn = self.enc_norm(x_pre_fact)
            sk = self.key_pool_w(xn).squeeze(-1).astype(mx.float32)
            sv = self.val_pool_w(xn).squeeze(-1).astype(mx.float32)
            if fact_mask is not None:
                mb = fact_mask.astype(mx.bool_)
                sk = mx.where(mb, sk, -1e9)
                sv = mx.where(mb, sv, -1e9)
            pk = mx.softmax(sk, axis=-1, precise=True)
            pv = mx.softmax(sv, axis=-1, precise=True)
            hk = mx.sum(pk[:, :, None] * xn.astype(mx.float32), axis=1).astype(xn.dtype)
            hv = mx.sum(pv[:, :, None] * xn.astype(mx.float32), axis=1).astype(xn.dtype)
            kf = self.enc_k(hk).astype(mx.float32)
            kn = mx.maximum(mx.sqrt(mx.sum(kf * kf, axis=-1, keepdims=True)), 1e-6)
            return (kf / kn).astype(x_pre_fact.dtype), self.enc_v(hv)

        def __call__(self, x_pre_pool: Any, h: Any, bank: FactBankMLX | None) -> Any:
            if bank is None or int(bank.keys.shape[-2]) == 0:
                self.clear_aux()
                return mx.zeros_like(h)

            b, t, d = h.shape
            q_raw = self.w_p(self.pool_norm(x_pre_pool)).astype(mx.float32) + self.w_h(self.h_norm(h)).astype(mx.float32)
            q = q_raw / mx.maximum(mx.sqrt(mx.sum(q_raw * q_raw, axis=-1, keepdims=True)), 1e-6)

            keys_raw, vals_raw, vmask = bank.keys, bank.values, bank.valid_mask
            if keys_raw.ndim == 2:
                g = 1
                k_g, v_g = keys_raw[None, :, :], vals_raw[None, :, :]
                vm_g = None if vmask is None else vmask[None, :]
            elif keys_raw.ndim == 3:
                g = int(keys_raw.shape[0])
                if b % g != 0:
                    raise ValueError(f"Batch size B={b} must be divisible by bank groups G={g}")
                k_g, v_g, vm_g = keys_raw, vals_raw, vmask
            else:
                raise ValueError(f"Expected 2D or 3D bank.keys, got {tuple(keys_raw.shape)}")

            n_facts = int(k_g.shape[1])
            k_eff = min(self.top_k, n_facts)
            m_tok = (b // g) * t
            q_g = q.reshape(g, m_tok, self.d_key)
            kf = k_g.astype(mx.float32)
            k_hat = kf / mx.maximum(mx.sqrt(mx.sum(kf * kf, axis=-1, keepdims=True)), 1e-6)

            scores = q_g @ k_hat.swapaxes(-2, -1)
            if vm_g is not None:
                scores = mx.where(vm_g[:, None, :].astype(mx.bool_), scores, -1e4)

            if k_eff < n_facts:
                part_idx = mx.argpartition(-scores, kth=k_eff - 1, axis=-1)[..., :k_eff]
                part_s = mx.take_along_axis(scores, part_idx, axis=-1)
                ord_sub = mx.argsort(-part_s, axis=-1)
                topk_idx = mx.take_along_axis(part_idx, ord_sub, axis=-1)
                s_sel = mx.take_along_axis(part_s, ord_sub, axis=-1)
            else:
                topk_idx = mx.argsort(-scores, axis=-1)
                s_sel = mx.take_along_axis(scores, topk_idx, axis=-1)

            if self.force_include_idx is not None and 0 <= int(self.force_include_idx) < n_facts:
                fi = int(self.force_include_idx)
                fi_arr = mx.full(topk_idx[..., :1].shape, fi, dtype=topk_idx.dtype)
                has_fi = mx.any(topk_idx == fi_arr, axis=-1, keepdims=True)
                fi_score = scores[..., fi : fi + 1]
                rep_idx = mx.concatenate([topk_idx[..., :-1], fi_arr], axis=-1)
                rep_s = mx.concatenate([s_sel[..., :-1], fi_score], axis=-1)
                topk_idx = mx.where(has_fi, topk_idx, rep_idx)
                s_sel = mx.where(has_fi, s_sel, rep_s)

            v_f = v_g.astype(mx.float32)
            v_sel = mx.stack([mx.take(v_f[gi], topk_idx[gi], axis=0) for gi in range(g)], axis=0)

            tau = mx.clip(mx.exp(self.log_tau.astype(mx.float32)), self.tau_min, self.tau_max)
            s_null_eff = (
                mx.array(float(self.s_null_override), dtype=mx.float32)
                if self.s_null_override is not None
                else self.s_null.astype(mx.float32)
            )
            null_logit = mx.broadcast_to((tau * s_null_eff)[None, None, None], (g, m_tok, 1))
            probs = mx.softmax(mx.concatenate([tau * s_sel, null_logit], axis=-1), axis=-1, precise=True)
            p_facts, p_null = probs[..., :-1], probs[..., -1]
            r_t = mx.sum(p_facts[..., None] * v_sel, axis=-2)

            s_top1 = s_sel[..., 0]
            s_bg = s_sel[..., -1] if (n_facts > k_eff and k_eff >= 2) else mx.zeros_like(s_top1)
            m_logit = (
                self.margin_a[0].astype(mx.float32) * (s_top1 - s_bg)
                + self.margin_a[1].astype(mx.float32) * (s_top1 - s_null_eff)
                + self.margin_b.astype(mx.float32)
            )
            m_t = mx.ones_like(m_logit) if self.force_gate_one else mx.sigmoid(m_logit)
            self._last_m_t = m_t.reshape(b, t)
            self._last_p_null = p_null.reshape(b, t)

            v_out = self.w_o(self.v_norm(r_t.astype(h.dtype))).astype(mx.float32)
            dh = ((self.out_scale.astype(mx.float32) * m_t[..., None]) * v_out).reshape(b, t, d)
            if self.capture_aux:
                aux_rec = {
                    "q": q,
                    "scores": scores.reshape(b, t, n_facts),
                    "topk_idx": topk_idx.reshape(b, t, k_eff),
                    "s_sel": s_sel.reshape(b, t, k_eff),
                    "p_facts": p_facts.reshape(b, t, k_eff),
                    "p_null": self._last_p_null,
                    "m_t": self._last_m_t,
                    "tau": tau,
                    "s_null": s_null_eff,
                    "dh_norm": mx.sqrt(mx.sum(dh * dh, axis=-1)),
                    "h_norm": mx.sqrt(mx.sum(h.astype(mx.float32) * h.astype(mx.float32), axis=-1)),
                }
                self._last_aux = aux_rec
                self._pass_aux_history.append({
                    "m_t": self._last_m_t,
                    "p_null": self._last_p_null,
                    "p_top1": p_facts[..., 0].reshape(b, t),
                    "s_top1": s_top1.reshape(b, t),
                    "dh_norm": aux_rec["dh_norm"],
                    "h_norm": aux_rec["h_norm"],
                })
            return dh.astype(h.dtype)

    return MemoryBReaderMLX(cfg)
