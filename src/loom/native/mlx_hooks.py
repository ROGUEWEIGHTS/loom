# Depends on: __future__, math, typing, numpy, mlx.core, loom.native.{adaptive_halt,router}.
# Provides: Pure-MLX runtime hooks connecting `LoomVResLoopMLX` to `NativeCartridgeRouter` (`calibrate_router_mlx`, `route_loop0_mlx`), pass-selective cartridge write scheduling (`parse_cartridge_pass_mask`, `pass_mask_weight`, `apply_cartridge_pass_mlx`), and cached exit-probe / canonical-loop-height adaptive halting (`run_adaptive_core_loop_mlx`) while keeping `router.py` and `adaptive_halt.py` strictly pure-CPU.
"""MLX runtime hooks for native cartridge routing and cached dynamic-loop adaptive halting."""

from __future__ import annotations

import math
from typing import Any, Mapping

import mlx.core as mx
import numpy as np

from loom.native.adaptive_halt import (
    AdaptiveHaltConfig,
    AdaptiveHaltTrace,
    check_confidence_halt_step,
    check_single_token_halt,
    vectorized_halt_step,
)
from loom.native.router import NativeCartridgeRouter, NativeRouteDecision


def extract_loop0_prewrite_tap(model: Any, ids: mx.array) -> tuple[mx.array, mx.array]:
    """Extract bit-exact `(x_pre_norm, hc_0)` at the loop-0 pre-cartridge insertion point (zero scry dep)."""
    x, v0 = model.embed(ids), None
    for layer in model.prelude:
        x, v0, _ = layer(x, model._cos, model._sin, 0, v0, None)
    x_pre = x
    x_pre_n = model.cart_norm(x_pre)
    h = x + model.prelude_mix * (x_pre - x)
    for layer in model.core:
        h, v0, _ = layer(h, model._cos, model._sin, 0, v0, None)
    hc0 = model.cart_norm(h)
    mx.eval(x_pre_n, hc0)
    return x_pre_n, hc0


def capture_neutral_hc0_mlx(host: Any, tok: Any, probes: tuple[str, ...]) -> list[mx.array]:
    hcs: list[mx.array] = []
    for text in probes:
        enc = tok.encode(text)
        ids = list(enc.ids) if hasattr(enc, "ids") else list(enc)
        x = host.embed(mx.array([ids], dtype=mx.int32))
        v0 = None
        for layer in host.prelude:
            x, v0, _ = layer(x, host._cos, host._sin, 0, v0, None)
        h = x
        for layer in host.core:
            h, v0, _ = layer(h, host._cos, host._sin, 0, v0, None)
        hc = host.cart_norm(h)
        mx.eval(hc)
        hcs.append(hc)
    return hcs


def calibrate_router_mlx(
    router: NativeCartridgeRouter,
    host: Any,
    tok: Any | None,
    neutral_hc0_cache: list[mx.array] | None,
) -> list[mx.array] | None:
    """Calibrate neutral-coset baselines for any mounted native cartridge not yet profiled."""
    if tok is None:
        return neutral_hc0_cache
    missing = [n for n in host._cartridges if n not in router.baselines]
    if not missing:
        return neutral_hc0_cache
    hcs = neutral_hc0_cache if neutral_hc0_cache is not None else capture_neutral_hc0_mlx(host, tok, router.probes)
    for name in missing:
        cart = host._cartridges[name]
        seqs: list[np.ndarray] = []
        for hc in hcs:
            if hasattr(cart, "reset_request"):
                cart.reset_request()
            c0, c2 = cart(hc)
            y = (0.5 * (c0 + c2)).astype(mx.float32)
            en = mx.sqrt(mx.sum(y * y, axis=-1) + 1e-12)[0]
            mx.eval(en)
            seqs.append(np.asarray(en, dtype=np.float32))
        if hasattr(cart, "reset_request"):
            cart.reset_request()
        router.set_baseline(name, seqs)
    return hcs


def route_loop0_mlx(
    router: NativeCartridgeRouter,
    hc: mx.array,
    cartridges: Mapping[str, Any],
) -> tuple[NativeRouteDecision, dict[str, mx.array]]:
    """Evaluate loop-0 cartridge writes once, route via Weber-Fechner 3D energy surge, and return `(decision, ys)`."""
    ys: dict[str, mx.array] = {}
    en_mx: dict[str, mx.array] = {}
    for cname, cart in cartridges.items():
        c0, c2 = cart(hc)
        y = 0.5 * (c0 + c2)
        ys[cname] = y
        yf = y.astype(mx.float32)
        en_mx[cname] = mx.sqrt(mx.sum(yf * yf, axis=-1) + 1e-12)[0]
    mx.eval(*en_mx.values())
    dec = router.route_from_energies({n: np.asarray(v, dtype=np.float32) for n, v in en_mx.items()})
    return dec, ys


def parse_cartridge_pass_mask(mask: Any | None) -> tuple[float, ...] | None:
    """Parse pass-selective write weights (`None`, bitstring like `'0011'`, CSV, or finite float sequence)."""
    if mask is None:
        return None
    if isinstance(mask, str):
        s = mask.strip()
        if not s:
            return None
        vals = tuple(float(int(ch)) for ch in s) if set(s) <= {"0", "1"} else tuple(float(tok) for tok in s.split(","))
    else:
        vals = tuple(float(v) for v in mask)
    if any(not math.isfinite(v) for v in vals):
        raise ValueError(f"Cartridge pass mask weights must be finite, got {vals!r}")
    return vals if vals else None


def pass_mask_weight(mask: tuple[float, ...] | None, pass_idx: int) -> float:
    """Return write weight for recurrent pass `pass_idx` (`1.0` when `mask` is unset or shorter)."""
    if mask is None:
        return 1.0
    return float(mask[pass_idx]) if pass_idx < len(mask) else 1.0


def apply_cartridge_pass_mlx(
    model: Any,
    h: mx.array,
    active_carts: list[tuple[str, Any]],
    *,
    use_router: bool,
    offset: int,
    pass_idx: int,
    pass_mask: tuple[float, ...] | None,
) -> tuple[mx.array, list[tuple[str, Any]]]:
    """Route on prefill pass 0 when enabled and apply pass+alpha-weighted cartridge writes without mutating weights."""
    w_pass = pass_mask_weight(pass_mask, pass_idx)
    alphas: Mapping[str, float] = getattr(model, "_cart_alphas", {})
    if offset == 0 and pass_idx == 0 and w_pass == 0.0 and active_carts:
        hc_l0 = model.cart_norm(h)
        for _, cart in active_carts:
            if hasattr(cart, "decide_from_tap") and hasattr(cart, "force_latch"):
                d_in = cart.decide_from_tap(hc_l0.astype(mx.float32), drop_first=True)
                cart.force_latch(() if d_in.abstained else d_in.selected_names)
    if use_router and offset == 0 and pass_idx == 0 and model._cart_router is not None:
        dec, ys = route_loop0_mlx(model._cart_router, model.cart_norm(h), model._cartridges)
        model._routed_names = dec.active_names
        active_carts = [(n, model._cartridges[n]) for n in dec.active_names if n in model._cartridges]
        if w_pass != 0.0:
            for cname in dec.active_names:
                gain = w_pass * float(alphas.get(cname, 1.0))
                if gain != 0.0:
                    h = h + (ys[cname] if gain == 1.0 else (mx.array(gain, dtype=h.dtype) * ys[cname]))
    elif active_carts and w_pass != 0.0:
        hc = model.cart_norm(h)
        for cname, cart in active_carts:
            gain = w_pass * float(alphas.get(cname, 1.0))
            if gain == 0.0:
                continue
            c0, c2 = cart(hc)
            h = h + (mx.array(0.5 * gain, dtype=h.dtype) * (c0 + c2))
    return h, active_carts


def _exit_probe_top1_pmax(
    model: Any, x: mx.array, v0: mx.array | None, offset: int, cache: Any, rot_mx: mx.array | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[mx.array, mx.array, list[Any]]]:
    """Read-only exit probe returning `(top1_ids, pmax, rot_arr, (out, logits, exit_kvs))` in one sync."""
    y, v_cur, exit_kvs = x, v0, []
    for ei, layer in enumerate(model.exit_layers):
        y, v_cur, new_kv = layer(
            y, model._cos, model._sin, offset, v_cur, None if cache is None else cache.exit_layers[ei],
        )
        exit_kvs.append(new_kv)
    out = model.final_norm(y)
    logits = model._project_logits(out)
    lg = logits.astype(mx.float32)
    top1, pmax = mx.argmax(lg, axis=-1), mx.max(mx.softmax(lg, axis=-1), axis=-1)
    rot_f = None if rot_mx is None else rot_mx.astype(mx.float32)
    mx.eval(top1, pmax, rot_f) if rot_f is not None else mx.eval(top1, pmax)
    rot_arr = None if rot_f is None else np.asarray(rot_f, dtype=np.float64).reshape(-1)
    return (
        np.asarray(top1, dtype=np.int64).reshape(-1),
        np.asarray(pmax, dtype=np.float64).reshape(-1),
        rot_arr,
        (out, logits, exit_kvs),
    )


def _carry_halted_kv(cache: Any, li_src: int, k_max: int, n_new: int) -> None:
    if cache is None:
        return
    from loom.native.kv_cache import StepKVCacheMLX

    n_core = len(cache.core[0])
    for li_dst in range(li_src + 1, min(k_max, len(cache.core))):
        for ci in range(n_core):
            src_kv = cache.core[li_src][ci]
            if src_kv is None:
                continue
            k_new = src_kv[0][:, :, -n_new:, :]
            v_new = None if src_kv[1] is None else src_kv[1][:, :, -n_new:, :]
            extra = src_kv[2:] if len(src_kv) > 2 else ()
            qh = extra[0] if len(extra) >= 2 else None
            kh = extra[1] if len(extra) >= 2 else None
            ks = extra[2] if len(extra) >= 3 else None
            dst_kv = cache.core[li_dst][ci]
            if isinstance(dst_kv, StepKVCacheMLX) or isinstance(src_kv, StepKVCacheMLX):
                slot = dst_kv if isinstance(dst_kv, StepKVCacheMLX) else StepKVCacheMLX(step=getattr(cache, "step", 256))
                slot.update_and_fetch(k_new, v_new, q_hist=qh, k_hist=kh, ks_hist=ks)
                cache.core[li_dst][ci] = slot
            elif dst_kv is None:
                cache.core[li_dst][ci] = (k_new, v_new, *extra)
            else:
                v_cat = None if (dst_kv[1] is None or v_new is None) else mx.concatenate([dst_kv[1], v_new], axis=2)
                cache.core[li_dst][ci] = (mx.concatenate([dst_kv[0], k_new], axis=2), v_cat, *extra)


def run_adaptive_core_loop_mlx(
    model: Any,
    x: mx.array,
    x_pre: mx.array,
    v0: mx.array | None,
    offset: int,
    cache: Any,
    active_carts: list[tuple[str, Any]],
    use_router: bool,
    cfg: AdaptiveHaltConfig,
    pass_mask: tuple[float, ...] | None = None,
) -> tuple[mx.array, mx.array | None, AdaptiveHaltTrace]:
    """Run LoomVResLoopMLX core with per-token adaptive early halting (canonical, self_confidence, hybrid)."""
    b, t_q, d_model = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    n_tok = b * t_q
    k_max = cfg.k_max if cache is None else min(cfg.k_max, len(cache.core))
    k_min = min(cfg.k_min, k_max)

    traj_mx: list[mx.array] = [x]
    traj_hist: list[np.ndarray] = []
    halted = np.zeros(n_tok, dtype=bool)
    halt_loops = np.full(n_tok, k_max, dtype=np.int32)
    halt_rel = np.ones(n_tok, dtype=np.float64)
    halt_gamma = np.ones(n_tok, dtype=np.float64)
    halt_rot = np.zeros(n_tok, dtype=np.float64)
    has_rot = False
    use_conf = cfg.halt_mode in ("self_confidence", "hybrid")
    use_canon = cfg.halt_mode in ("canonical", "hybrid")
    prev_top1: np.ndarray | None = None
    stable_counts = np.zeros(n_tok, dtype=np.int32)
    cached_exit: tuple[mx.array, mx.array, list[Any]] | None = None

    for li in range(k_max):
        h = x + model.prelude_mix.astype(x.dtype) * (x_pre - x)
        for ci, layer in enumerate(model.core):
            kv_st = None if cache is None else cache.core[li][ci]
            h, v0, new_kv = layer(h, model._cos, model._sin, offset, v0, kv_st)
            if cache is not None:
                cache.core[li][ci] = new_kv
        h, active_carts = apply_cartridge_pass_mlx(
            model, h, active_carts, use_router=use_router, offset=offset, pass_idx=li, pass_mask=pass_mask,
        )
        if getattr(model, "mem_b", None) is not None and getattr(model, "_fact_bank", None) is not None and getattr(model, "_cur_x_pre_pool", None) is not None:
            h = h + model.mem_b(model._cur_x_pre_pool, h, model._fact_bank)
        x_next = (
            model.gate(x, h - x, v0_ref=x_pre)
            if (getattr(model.cfg, "v13_block_v0", False) or getattr(model.cfg, "use_v14_so2", False) or getattr(model.cfg, "use_v15_asym_rad", False))
            else model.gate(x, h - x)
        )
        rot_mx = getattr(model.gate, "last_token_rot_angle", None)

        if np.any(halted):
            x = mx.where(mx.array(halted.reshape(b, t_q, 1)), x, x_next)
        else:
            x = x_next

        k_now = li + 1
        conf_sh = np.zeros(n_tok, dtype=bool)
        rot_arr: np.ndarray | None = None
        cached_exit = None
        if use_conf and (k_now >= max(1, k_min - cfg.stable_steps + 1)):
            probe_rot = rot_mx if (not use_canon and k_now >= k_min) else None
            top1_now, pmax_now, rot_arr, cached_exit = _exit_probe_top1_pmax(
                model, x, v0, offset, cache, rot_mx=probe_rot,
            )
            if rot_arr is not None:
                has_rot = True
            conf_sh, stable_counts = check_confidence_halt_step(
                top1_now, pmax_now, prev_top1, stable_counts, cfg, k_cur=k_now,
            )
            prev_top1 = top1_now

        if k_now < k_min:
            if use_canon:
                traj_mx.append(x)
            continue

        if use_canon:
            if traj_mx:
                traj_mx.append(x)
                traj_f = [st.astype(mx.float32) for st in traj_mx]
                rot_f = None if rot_mx is None else rot_mx.astype(mx.float32)
                mx.eval(*([*traj_f, rot_f] if rot_f is not None else traj_f))
                for st in traj_f:
                    traj_hist.append(np.asarray(st, dtype=np.float32).reshape(n_tok, d_model))
                traj_mx.clear()
            else:
                xf_st = x.astype(mx.float32)
                rot_f = None if rot_mx is None else rot_mx.astype(mx.float32)
                mx.eval(xf_st, rot_f) if rot_f is not None else mx.eval(xf_st)
                traj_hist.append(np.asarray(xf_st, dtype=np.float32).reshape(n_tok, d_model))
            if rot_mx is not None:
                has_rot = True
                rot_arr = np.asarray(rot_mx.astype(mx.float32), dtype=np.float64).reshape(n_tok)
            stacked = np.stack(traj_hist, axis=0)
            if n_tok == 1:
                sh, r_now, g_now = check_single_token_halt(
                    stacked[:, 0, :], cfg, rot_angle=(float(rot_arr[0]) if rot_arr is not None else None),
                )
                canon_sh = np.array([sh], dtype=bool)
                rel_arr, gam_arr = np.array([r_now], dtype=np.float64), np.array([g_now], dtype=np.float64)
            else:
                canon_sh, rel_arr, gam_arr = vectorized_halt_step(stacked, cfg, rot_angles=rot_arr)
        else:
            if rot_arr is None and rot_mx is not None:
                rot_f = rot_mx.astype(mx.float32)
                mx.eval(rot_f)
                has_rot = True
                rot_arr = np.asarray(rot_f, dtype=np.float64).reshape(n_tok)
            canon_sh = np.zeros(n_tok, dtype=bool)
            rel_arr, gam_arr = np.ones(n_tok, dtype=np.float64), np.ones(n_tok, dtype=np.float64)

        sh_arr = (canon_sh | conf_sh) if cfg.halt_mode == "hybrid" else (conf_sh if cfg.halt_mode == "self_confidence" else canon_sh)
        if cfg.max_rot_angle is not None and rot_arr is not None:
            sh_arr = sh_arr & (rot_arr <= cfg.max_rot_angle)
        newly = sh_arr & (~halted)

        if np.any(newly):
            halted[newly] = True
            halt_loops[newly] = k_now
            halt_rel[newly] = rel_arr[newly]
            halt_gamma[newly] = gam_arr[newly]
            if rot_arr is not None:
                halt_rot[newly] = rot_arr[newly]
        still = ~halted
        if np.any(still):
            halt_rel[still] = rel_arr[still]
            halt_gamma[still] = gam_arr[still]
            if rot_arr is not None:
                halt_rot[still] = rot_arr[still]

        if bool(np.all(halted)):
            _carry_halted_kv(cache, li, k_max, t_q)
            break

    trace = AdaptiveHaltTrace(
        mean_loops=round(float(np.mean(halt_loops)), 4),
        min_loops=int(np.min(halt_loops)),
        max_loops=int(np.max(halt_loops)),
        per_token_loops=tuple(int(v) for v in halt_loops),
        per_token_rel_dist=tuple(round(float(v), 5) for v in halt_rel),
        per_token_gamma=tuple(round(float(v), 5) for v in halt_gamma),
        per_token_rot_angle=(tuple(round(float(v), 5) for v in halt_rot) if has_rot else ()),
    )
    model._cached_adaptive_exit = cached_exit
    return x, v0, trace
