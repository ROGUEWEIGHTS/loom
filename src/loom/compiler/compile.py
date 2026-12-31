# Depends on: __future__, dataclasses, json, pathlib, tempfile, time, typing, numpy (lazy mlx.core, mlx.nn, mlx.optimizers, safetensors.numpy, loom.native.{blocks,tucker_cartridge}).
# Provides: Frozen-chassis Universal Behavioral Knowledge Compiler (`CompileConfig`, `compile_ir_to_cartridge`) compiling tokenizer-free Behavioral IR (`binding_plus_realize`) onto any frozen `LoomVResLoopMLX` (`0.0` chassis drift, `0` bytes donor RAM) with masked replay KL, transactional host-state restoration, and optional one-step Composite-Tucker shrinkwrap.
"""Compile portable Behavioral Knowledge IR onto a frozen LoomVResLoopMLX chassis (0.0 drift)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Sequence

import numpy as np

from loom.compiler.ir import verify_prefix_cut_stability


@dataclass(frozen=True)
class CompileConfig:
    """Hyperparameters for `binding_plus_realize` Behavioral IR -> native SwiGLU cartridge compilation."""

    d_ff: int = 768
    k_loops: int = 4
    steps: int = 120
    lr: float = 2.0e-3
    weight_decay: float = 0.01
    realize_weight: float = 1.0
    replay_kl_weight: float = 1.0
    bd_clip: float = 6.0
    seed: int = 42
    shrinkwrap: bool = False
    tucker_r_in: int = 64
    tucker_r_out: int = 32
    tucker_neurons: int = 256
    tucker_bits: int = 4


_DEFAULT_REPLAY_TEXTS: tuple[str, ...] = (
    "The river curved past the quiet stone bridge before reaching the valley floor.",
    "During the autumn harvest, local farmers sorted grain and repaired wooden carts.",
    "A clear afternoon breeze moved through the tall pines along the mountain ridge.",
    "Historians examined letters from the nineteenth century to reconstruct trade routes.",
)


def _encode_cell(
    encode_fn: Callable[[str], Sequence[int]],
    ctx: str,
    cont: str,
    *,
    allow_unstable_cut: bool = False,
) -> tuple[list[int], int, list[int]]:
    ok, c_ids, y_ids = verify_prefix_cut_stability(encode_fn, ctx, cont)
    if ok:
        return c_ids + y_ids, len(c_ids), y_ids
    if not allow_unstable_cut:
        raise ValueError(
            f"Unstable tokenizer boundary between context {ctx!r} and continuation {cont!r}; "
            "adjust spacing/prefix or pass allow_unstable_cut=True to opt into LCP fallback"
        )
    full = list(encode_fn(ctx + cont))
    c0 = list(encode_fn(ctx))
    k = 0
    while k < min(len(c0), len(full)) and c0[k] == full[k]:
        k += 1
    k = max(1, min(k, len(full) - 1))
    y_ids = full[k:]
    if not y_ids:
        raise ValueError(f"Tokenization of {ctx + cont!r} produced empty continuation span")
    return full, k, y_ids


def _host_span_lp_mx(host: Any, full_ids: list[int], ctx_len: int, y_ids: list[int], k_loops: int) -> Any:
    import mlx.core as mx

    x = mx.array([full_ids[:-1]], dtype=mx.int32)
    lg = host(x, k_loops=k_loops).astype(mx.float32)
    n = len(y_ids)
    pred = lg[0, ctx_len - 1 : ctx_len - 1 + n, :]
    lse = mx.logsumexp(pred, axis=-1)
    tgt = mx.array(y_ids, dtype=mx.int32)
    chosen = mx.take_along_axis(pred, tgt[:, None], axis=-1).squeeze(-1)
    return mx.sum(chosen - lse)


def _huber_mx(diff: Any, delta: float = 1.0) -> Any:
    import mlx.core as mx

    ad = mx.abs(diff)
    return mx.where(ad <= delta, 0.5 * ad * ad, delta * (ad - 0.5 * delta))


def _prep_records(ir_rows: Sequence[dict[str, Any]], host: Any, encode_fn: Callable[[str], Sequence[int]], k_loops: int) -> list[dict[str, Any]]:
    import mlx.core as mx

    recs: list[dict[str, Any]] = []
    for row in ir_rows:
        y1, y2 = str(row["y1"]), str(row["y2"])
        for vname, v in sorted(row.get("views", {}).items()):
            if not vname.startswith("train"):
                continue
            cells: dict[str, Any] = {}
            for ck, ctx, cont in (("11", v["x1"], y1), ("12", v["x1"], y2), ("21", v["x2"], y1), ("22", v["x2"], y2)):
                full, clen, y_ids = _encode_cell(encode_fn, ctx, cont)
                lp_b = _host_span_lp_mx(host, full, clen, y_ids, k_loops)
                mx.eval(lp_b)
                cells[ck] = {"full": full, "clen": clen, "y_ids": y_ids, "lp_base": float(lp_b.item())}
            recs.append({"pair_id": row["pair_id"], "view": vname, "cells": cells, "b_d": float(v["b_d"]), "r_d": v["r_d"]})
    return recs


def _build_replay_batch(host: Any, encode_fn: Callable[[str], Sequence[int]], texts: Sequence[str], k_loops: int) -> tuple[Any, Any, Any]:
    import mlx.core as mx

    seqs = [list(encode_fn(t))[:64] for t in texts if t.strip()]
    if not seqs:
        raise ValueError("replay_texts must contain at least one non-empty string")
    max_t = max(len(s) for s in seqs)
    arr = np.zeros((len(seqs), max_t), dtype=np.int32)
    mask = np.zeros((len(seqs), max_t), dtype=np.float32)
    for i, s in enumerate(seqs):
        arr[i, : len(s)] = s
        mask[i, : len(s)] = 1.0
    x_rep = mx.array(arr, dtype=mx.int32)
    m_rep = mx.array(mask, dtype=mx.float32)
    lg_base = host(x_rep, k_loops=k_loops).astype(mx.float32)
    p_base = mx.softmax(lg_base, axis=-1)
    mx.eval(p_base)
    return x_rep, m_rep, p_base


def compile_ir_to_cartridge(
    host: Any,
    encode_fn: Callable[[str], Sequence[int]],
    ir_rows: Sequence[dict[str, Any]],
    out_path: Path | str,
    *,
    cfg: CompileConfig | None = None,
    replay_texts: Sequence[str] | None = None,
    domain_name: str = "compiled_skill",
) -> dict[str, Any]:
    """Compile Behavioral IR rows onto frozen `host` (`0.0` chassis drift) and optionally shrinkwrap to Tucker Q4."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from safetensors.numpy import save_file as save_st_np
    from loom.native.blocks import KnowledgeCartridgeMLX
    from loom.native.tucker_cartridge import compress_tucker_cartridge_mlx, save_packed_cartridge

    c = cfg or CompileConfig()
    if int(c.steps) < 1:
        raise ValueError(f"CompileConfig.steps must be >= 1, got {c.steps}")
    t0 = time.perf_counter()
    prev_carts = dict(host._cartridges)
    prev_alphas = dict(getattr(host, "_cart_alphas", {}))
    # Differentiation via nn.value_and_grad(cart, _loss_fn) targets ONLY `cart` parameters,
    # leaving `host` weights and nested trainability flags 100% untouched (Astra Pass-2 P1-02).
    try:
        host._cartridges = {}
        host._cart_alphas = {}

        recs = _prep_records(ir_rows, host, encode_fn, c.k_loops)
        if not recs:
            raise ValueError("No training views found in Behavioral IR rows")
        x_rep, m_rep, p_base = _build_replay_batch(host, encode_fn, replay_texts or _DEFAULT_REPLAY_TEXTS, c.k_loops)
        m_denom = mx.maximum(mx.sum(m_rep), 1.0)

        mx.random.seed(c.seed)
        cart = KnowledgeCartridgeMLX(host.cfg.d_model, c.d_ff)
        cart.down_proj.weight = mx.zeros_like(cart.down_proj.weight)
        cart.router.bias = mx.array([-2.5], dtype=mx.float32)
        mx.eval(cart.parameters())

        host._cartridges = {domain_name: cart}
        host._cart_alphas = {domain_name: 1.0}
        opt = optim.AdamW(learning_rate=c.lr, weight_decay=c.weight_decay)

        def _loss_fn(cart_mod: Any, rec: dict[str, Any]) -> tuple[Any, tuple[Any, Any, Any]]:
            host._cartridges = {domain_name: cart_mod}
            lps = {ck: _host_span_lp_mx(host, cd["full"], cd["clen"], cd["y_ids"], c.k_loops) for ck, cd in rec["cells"].items()}
            r_a = {ck: lps[ck] - float(rec["cells"][ck]["lp_base"]) for ck in ("11", "12", "21", "22")}
            b_a = (r_a["11"] - r_a["12"]) - (r_a["21"] - r_a["22"])
            b_tgt = max(-c.bd_clip, min(c.bd_clip, float(rec["b_d"])))
            loss_bind = _huber_mx(b_a - b_tgt, delta=1.0)

            r_d = rec["r_d"]
            w1 = "11" if float(r_d["11"]) >= float(r_d["12"]) else "12"
            w2 = "22" if float(r_d["22"]) >= float(r_d["21"]) else "21"
            loss_real = -0.5 * (
                lps[w1] / max(1, len(rec["cells"][w1]["y_ids"]))
                + lps[w2] / max(1, len(rec["cells"][w2]["y_ids"]))
            )

            lg_rep = host(x_rep, k_loops=c.k_loops).astype(mx.float32)
            log_q = lg_rep - mx.logsumexp(lg_rep, axis=-1, keepdims=True)
            kl_tok = mx.sum(p_base * (mx.log(mx.maximum(p_base, 1e-12)) - log_q), axis=-1)
            kl = mx.sum(kl_tok * m_rep) / m_denom
            return loss_bind + c.realize_weight * loss_real + c.replay_kl_weight * kl, (loss_bind, loss_real, kl)

        vag = nn.value_and_grad(cart, _loss_fn)
        rng = np.random.default_rng(c.seed)
        last_rec = recs[0]
        for _ in range(c.steps):
            last_rec = recs[int(rng.integers(0, len(recs)))]
            (loss, _), grads = vag(cart, last_rec)
            opt.update(cart, grads)
            mx.eval(cart.parameters(), opt.state, loss)
        _, post_aux = _loss_fn(cart, last_rec)
        mx.eval(*post_aux)
        final_metrics = tuple(round(float(v.item()), 5) for v in post_aux)
    finally:
        host._cartridges = prev_carts
        host._cart_alphas = prev_alphas

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    flat = {k: np.asarray(v.astype(mx.float32)) for k, v in nn.utils.tree_flatten(cart.parameters())}
    result: dict[str, Any] = {
        "domain": domain_name, "out_path": str(out_p), "steps": c.steps, "n_train_views": len(recs),
        "final_bind_loss": final_metrics[0], "final_realize_loss": final_metrics[1], "final_replay_kl": final_metrics[2],
        "elapsed_s": round(time.perf_counter() - t0, 2), "shrinkwrapped": bool(c.shrinkwrap),
    }
    if c.shrinkwrap:
        with tempfile.NamedTemporaryFile(dir=str(out_p.parent), prefix=".loom_dense_", suffix=".safetensors", delete=False) as tf:
            tmp_dense = Path(tf.name)
        try:
            save_st_np(flat, str(tmp_dense), metadata={"domain": domain_name, "mechanism": "behavioral_ir_binding_plus_realize"})
            result["dense_bytes"] = int(tmp_dense.stat().st_size)
            tuck, meta = compress_tucker_cartridge_mlx(
                tmp_dense, r_in=c.tucker_r_in, r_out=c.tucker_r_out, keep_neurons=c.tucker_neurons,
                bits_basis=c.tucker_bits, bits_core=c.tucker_bits,
            )
            saved = save_packed_cartridge(tuck, meta, out_p)
            result["packed_bytes"] = saved["size_bytes"]
            result["compression_ratio"] = round(result["dense_bytes"] / max(1, saved["size_bytes"]), 2)
        finally:
            tmp_dense.unlink(missing_ok=True)
    else:
        save_st_np(flat, str(out_p), metadata={"domain": domain_name, "mechanism": "behavioral_ir_binding_plus_realize"})
        result["dense_bytes"] = int(out_p.stat().st_size)
        out_p.with_suffix(".json").write_text(
            json.dumps({"kind": "dense_fp32", "domain": domain_name, "d_model": host.cfg.d_model, "d_ff": c.d_ff}, indent=2) + "\n",
            encoding="utf-8",
        )
    return result
