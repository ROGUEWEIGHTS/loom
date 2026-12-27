# Depends on: __future__, typing, numpy.
# Provides: Pure-FP64 static_scry_3d_dc vocab-seeded circuit tracing, manifold_scry_3d neutral-centered 3D U_in alignment & static graph diffusion, explicitly-labeled unstructured_router_only_baseline, budgeted expert selection, and layer-matched disjoint random controls.
"""Zero-prompt static_scry_3d_dc and unstructured-text manifold_scry_3d discovery math (pure CPU)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def _z(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64).reshape(-1)
    sd = float(np.std(v))
    return (v - float(np.mean(v))) / sd if sd > 1e-12 else np.zeros_like(v)


def _unit_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)


def _row_stochastic_topk(mat: np.ndarray, top_k: int) -> np.ndarray:
    """Keep top-k entries per row and row-normalize (pure numpy)."""
    n = mat.shape[0]
    k = min(int(top_k), n)
    out = np.zeros_like(mat, dtype=np.float32)
    idx = np.argpartition(mat, -k, axis=1)[:, -k:]
    rows = np.arange(n)[:, None]
    vals = np.maximum(mat[rows, idx], 0.0)
    sums = np.sum(vals, axis=1, keepdims=True)
    out[rows, idx] = np.where(sums > 1e-12, vals / np.maximum(sums, 1e-12), 0.0)
    return out


def score_domain_vocab_anchors(
    *,
    u_out: np.ndarray,
    s_out: np.ndarray,
    mu_out: np.ndarray,
    u_in: np.ndarray,
    s_in: np.ndarray,
    r_unit: np.ndarray,
    wu_dom: np.ndarray,
    we_dom: np.ndarray,
    wu_global_row_sq_mean: np.ndarray,
    we_global_row_sq_mean: np.ndarray,
    we_l00_dom: np.ndarray | None = None,
    we_l00_global_row_sq_mean: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Score all (L*E) experts against a domain token subset V_dom purely from static weights."""
    n_l, n_e, d_model, rank = u_out.shape
    n_tot = n_l * n_e
    wu_d_unit = _unit_rows(wu_dom)
    we_d_unit = _unit_rows(we_dom)

    s_f = np.asarray(s_out, dtype=np.float32).reshape(n_tot, rank)
    s_norm = s_f / np.maximum(np.linalg.norm(s_f, axis=-1, keepdims=True), 1e-12)
    u_f = np.asarray(u_out, dtype=np.float32).reshape(n_tot, d_model, rank)

    wu_spec_dom = np.zeros(n_tot, dtype=np.float64)
    for k in range(rank):
        proj = (u_f[:, :, k] * s_norm[:, k : k + 1]) @ wu_d_unit.T
        wu_spec_dom += np.mean(proj * proj, axis=1, dtype=np.float64)
    wu_bg = np.maximum(np.asarray(wu_global_row_sq_mean, dtype=np.float64).reshape(n_tot), 1e-12)
    wu_spec_enrich = np.log(np.maximum(wu_spec_dom, 1e-12) / wu_bg)

    mu_u = _unit_rows(np.asarray(mu_out, dtype=np.float32).reshape(n_tot, d_model))
    signed_pos = np.maximum(mu_u @ wu_d_unit.T, 0.0)
    k_top = max(1, wu_d_unit.shape[0] // 4)
    wu_signed = np.mean(np.partition(signed_pos, -k_top, axis=1)[:, -k_top:], axis=1, dtype=np.float64)

    r_f = np.asarray(r_unit, dtype=np.float32).reshape(n_tot, d_model)
    r_we = r_f @ we_d_unit.T
    r_we_pos = np.mean(np.partition(np.maximum(r_we, 0.0), -k_top, axis=1)[:, -k_top:], axis=1, dtype=np.float64)
    we_bg = np.maximum(np.asarray(we_global_row_sq_mean, dtype=np.float64).reshape(n_tot), 1e-12)
    router_we_enrich = np.log(np.maximum(np.mean(r_we * r_we, axis=1, dtype=np.float64), 1e-12) / we_bg)

    in_u = _unit_rows(we_l00_dom if we_l00_dom is not None else we_dom)
    si_f = np.asarray(s_in, dtype=np.float32).reshape(n_tot, rank)
    si_norm = si_f / np.maximum(np.linalg.norm(si_f, axis=-1, keepdims=True), 1e-12)
    ui_f = np.asarray(u_in, dtype=np.float32).reshape(n_tot, d_model, rank)
    read_spec_dom = np.zeros(n_tot, dtype=np.float64)
    for k in range(rank):
        proj = (ui_f[:, :, k] * si_norm[:, k : k + 1]) @ in_u.T
        read_spec_dom += np.mean(proj * proj, axis=1, dtype=np.float64)

    out: dict[str, np.ndarray] = {
        "wu_spec_enrich": wu_spec_enrich,
        "wu_signed": wu_signed,
        "wu_combined": _z(wu_spec_enrich) + 0.75 * _z(wu_signed),
        "router_we_score": _z(router_we_enrich) + 0.75 * _z(r_we_pos),
        "read_spec_score": _z(np.log(np.maximum(read_spec_dom, 1e-12))),
    }
    if we_l00_dom is not None and we_l00_global_row_sq_mean is not None:
        r_l00 = r_f @ _unit_rows(we_l00_dom).T
        r_l00_pos = np.mean(np.partition(np.maximum(r_l00, 0.0), -k_top, axis=1)[:, -k_top:], axis=1, dtype=np.float64)
        bg_l00 = np.maximum(np.asarray(we_l00_global_row_sq_mean, dtype=np.float64).reshape(n_tot), 1e-12)
        out["router_l00_score"] = _z(np.log(np.maximum(np.mean(r_l00 * r_l00, axis=1, dtype=np.float64), 1e-12) / bg_l00)) + 0.75 * _z(r_l00_pos)
    return out


def propagate_scry_circuit_scores(
    a_rw: np.ndarray,
    a_cf: np.ndarray,
    wu_seed: np.ndarray,
    router_seed: np.ndarray,
    read_seed: np.ndarray,
    *,
    alpha_rw: float = 0.6,
    top_edges: int = 48,
    damp: float = 0.75,
    n_hops: int = 4,
    w_backward: float = 1.0,
    w_forward: float = 0.35,
    laplace_depth_kernel: bool = False,
    n_layers: int | None = None,
    n_experts: int | None = None,
) -> np.ndarray:
    """Bidirectional multi-hop propagation on the DC-cleaned static scry MoE circuit graph."""
    rw_s = np.asarray(a_rw, dtype=np.float32)
    cf_s = np.asarray(a_cf, dtype=np.float32)
    rw_scale = float(np.mean(rw_s[rw_s > 0])) if np.any(rw_s > 0) else 1.0
    cf_scale = float(np.mean(cf_s[cf_s > 0])) if np.any(cf_s > 0) else 1.0
    comb = np.float32(alpha_rw) * (rw_s / np.float32(max(rw_scale, 1e-8))) + np.float32(1.0 - alpha_rw) * (
        cf_s / np.float32(max(cf_scale, 1e-8))
    )
    if laplace_depth_kernel and n_layers is not None and n_experts is not None:
        from loom.scry_moe.selmer_dark_layers import apply_laplace_depth_kernel
        comb = apply_laplace_depth_kernel(comb, n_layers=n_layers, n_experts=n_experts)

    out = np.zeros(rw_s.shape[0], dtype=np.float64)
    if abs(float(w_backward)) > 0.0:
        p_fwd = _row_stochastic_topk(comb, top_edges)
        cur = np.maximum(_z(wu_seed), 0.0).astype(np.float32)
        bwd = cur.copy()
        for _ in range(n_hops):
            cur = np.float32(damp) * (p_fwd @ cur)
            bwd += cur
        out += float(w_backward) * _z(bwd)

    if abs(float(w_forward)) > 0.0:
        p_bwd = _row_stochastic_topk(comb.T, top_edges)
        cur = np.maximum(0.65 * _z(router_seed) + 0.35 * _z(read_seed), 0.0).astype(np.float32)
        fwd = cur.copy()
        for _ in range(n_hops):
            cur = np.float32(damp) * (p_bwd @ cur)
            fwd += cur
        out += float(w_forward) * _z(fwd)

    return out


def compute_manifold_expert_alignment(
    x_dom_by_layer: Sequence[np.ndarray],
    x_neu_by_layer: Sequence[np.ndarray],
    *,
    u_in: np.ndarray,
    s_in: np.ndarray,
    r_unit: np.ndarray,
    p_dom_tok_by_layer: Sequence[np.ndarray] | None = None,
    p_neu_tok_by_layer: Sequence[np.ndarray] | None = None,
    rank_use: int | None = None,
    simplex_weight_power: float = 0.0,
    eps: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Zero-35B-donor manifold_scry_3d alignment on Standalone LoomCore OS residual states."""
    n_l, n_e, _, full_r = u_in.shape
    r = full_r if rank_use is None else min(int(rank_use), full_r)
    if len(x_dom_by_layer) != n_l or len(x_neu_by_layer) != n_l:
        raise ValueError(f"Layer count mismatch: dom={len(x_dom_by_layer)}, neu={len(x_neu_by_layer)}, atlas={n_l}")

    uin_log_ratio = np.zeros((n_l, n_e), dtype=np.float64)
    r3d_dom = np.zeros((n_l, n_e), dtype=np.float64)
    r3d_neu = np.zeros((n_l, n_e), dtype=np.float64)
    rtr_cone_ratio = np.zeros((n_l, n_e), dtype=np.float64)
    has_p = (p_dom_tok_by_layer is not None) and (p_neu_tok_by_layer is not None)

    for l in range(n_l):
        xd = np.asarray(x_dom_by_layer[l], dtype=np.float32)
        xn = np.asarray(x_neu_by_layer[l], dtype=np.float32)
        if has_p and float(simplex_weight_power) > 0.0:
            pd_w = np.asarray(p_dom_tok_by_layer[l], dtype=np.float64)  # type: ignore[index]
            pn_m = np.mean(np.asarray(p_neu_tok_by_layer[l], dtype=np.float64), axis=0)  # type: ignore[index]
            tv = 0.5 * np.sum(np.abs(pd_w - pn_m[None, :]), axis=1)
            wt = np.maximum(tv - float(np.median(tv)), 0.0) ** float(simplex_weight_power)
            wt = wt / float(np.sum(wt)) if float(np.sum(wt)) > 1e-12 else np.full(xd.shape[0], 1.0 / max(xd.shape[0], 1))
        else:
            wt = np.full(xd.shape[0], 1.0 / max(xd.shape[0], 1), dtype=np.float64)
        xd_u, xn_u = _unit_rows(xd), _unit_rows(xn)
        mu_n = np.mean(xn_u, axis=0, keepdims=True)
        xd_c, xn_c = xd_u - mu_n, xn_u - mu_n

        ul = np.asarray(u_in[l, :, :, :r], dtype=np.float32)
        sl = np.asarray(s_in[l, :, :r], dtype=np.float32)
        sn = sl / np.maximum(np.linalg.norm(sl, axis=-1, keepdims=True), 1e-12)

        ed = np.zeros(n_e, dtype=np.float64)
        en = np.zeros(n_e, dtype=np.float64)
        resp_d2 = np.zeros((xd.shape[0], n_e), dtype=np.float32) if has_p else None
        resp_n2 = np.zeros((xn.shape[0], n_e), dtype=np.float32) if has_p else None

        for k in range(r):
            uk = ul[:, :, k]
            wk2 = (sn[:, k].astype(np.float64)) ** 2
            pd_c, pn_c = xd_c @ uk.T, xn_c @ uk.T
            ed += wk2 * (wt @ (pd_c * pd_c).astype(np.float64))
            en += wk2 * np.mean(pn_c * pn_c, axis=0, dtype=np.float64)
            if has_p:
                sk = sl[:, k][None, :]
                pd_r, pn_r = (xd @ uk.T) * sk, (xn @ uk.T) * sk
                resp_d2 += pd_r * pd_r
                resp_n2 += pn_r * pn_r

        uin_log_ratio[l] = np.log((ed + eps) / (en + eps))
        if has_p:
            pd_tok = np.asarray(p_dom_tok_by_layer[l], dtype=np.float32)  # type: ignore[index]
            pn_tok = np.asarray(p_neu_tok_by_layer[l], dtype=np.float32)  # type: ignore[index]
            r3d_dom[l] = wt @ (pd_tok * np.sqrt(np.maximum(resp_d2, 0.0))).astype(np.float64)
            r3d_neu[l] = np.mean(pn_tok * np.sqrt(np.maximum(resp_n2, 0.0)), axis=0, dtype=np.float64)

        rl = np.asarray(r_unit[l], dtype=np.float32)
        rd, rn = np.maximum(xd_c @ rl.T, 0.0), np.maximum(xn_c @ rl.T, 0.0)
        rtr_cone_ratio[l] = np.log(
            (np.mean(rd * rd, axis=0, dtype=np.float64) + eps) / (np.mean(rn * rn, axis=0, dtype=np.float64) + eps)
        )

    uin_flat = uin_log_ratio.reshape(-1)
    r3d_raw = r3d_dom.reshape(-1)
    r3d_exc = (r3d_dom - r3d_neu).reshape(-1)

    if has_p:
        r3d_scale = float(np.std(r3d_raw)) or 1.0
        exc_scale = float(np.std(np.maximum(r3d_exc, 0.0))) or 1.0
        uin_pos = np.maximum(uin_flat, 0.0)
        uin_scale = float(np.std(uin_pos)) or 1.0
        local_potential = (
            0.55 * (r3d_raw / r3d_scale)
            + 0.35 * (np.maximum(r3d_exc, 0.0) / exc_scale)
            + 0.10 * (uin_pos / uin_scale)
        )
    else:
        u_sd = float(np.std(uin_flat)) or 1.0
        r_sd = float(np.std(rtr_cone_ratio.reshape(-1))) or 1.0
        local_potential = 0.65 * (uin_flat / u_sd) + 0.35 * (rtr_cone_ratio.reshape(-1) / r_sd)

    return {
        "uin_log_ratio": uin_flat,
        "r3d_raw": r3d_raw,
        "r3d_exc": r3d_exc,
        "rtr_cone_ratio": rtr_cone_ratio.reshape(-1),
        "local_potential": local_potential,
    }


def diffuse_manifold_on_scry_graph(
    local_potential: np.ndarray,
    a_rw: np.ndarray,
    a_cf: np.ndarray,
    *,
    alpha_rw: float = 0.6,
    top_edges: int = 48,
    damp: float = 0.5,
    n_hops: int = 2,
    w_fwd: float = 0.25,
    w_bwd: float = 0.25,
    laplace_depth_kernel: bool = False,
    n_layers: int | None = None,
    n_experts: int | None = None,
) -> np.ndarray:
    """Propagate nonnegative manifold_scry_3d potential over static scry circuit graph A_rw + A_cf."""
    rw_s = np.asarray(a_rw, dtype=np.float32)
    cf_s = np.asarray(a_cf, dtype=np.float32)
    rw_scale = float(np.mean(rw_s[rw_s > 0])) if np.any(rw_s > 0) else 1.0
    cf_scale = float(np.mean(cf_s[cf_s > 0])) if np.any(cf_s > 0) else 1.0
    comb = np.float32(alpha_rw) * (rw_s / np.float32(max(rw_scale, 1e-8))) + np.float32(1.0 - alpha_rw) * (
        cf_s / np.float32(max(cf_scale, 1e-8))
    )
    if laplace_depth_kernel and n_layers is not None and n_experts is not None:
        from loom.scry_moe.selmer_dark_layers import apply_laplace_depth_kernel
        comb = apply_laplace_depth_kernel(comb, n_layers=n_layers, n_experts=n_experts)

    loc = np.asarray(local_potential, dtype=np.float64).reshape(-1)
    seed_pos = np.maximum(loc, 0.0).astype(np.float32)
    p_fwd = _row_stochastic_topk(comb, top_edges)
    p_bwd = _row_stochastic_topk(comb.T, top_edges)

    fwd_acc, cur = np.zeros_like(seed_pos), seed_pos.copy()
    for _ in range(n_hops):
        cur = np.float32(damp) * (p_bwd @ cur)
        fwd_acc += cur

    bwd_acc, cur = np.zeros_like(seed_pos), seed_pos.copy()
    for _ in range(n_hops):
        cur = np.float32(damp) * (p_fwd @ cur)
        bwd_acc += cur

    return loc + float(w_fwd) * fwd_acc.astype(np.float64) + float(w_bwd) * bwd_acc.astype(np.float64)


def score_unstructured_router_only_baseline(p_dom_mean: np.ndarray, p_neu_mean: np.ndarray) -> np.ndarray:
    """Explicitly-labeled comparator: raw router top-k probability only (no 3D U_in, no circuit graph)."""
    pd = np.asarray(p_dom_mean, dtype=np.float64).reshape(-1)
    pn = np.asarray(p_neu_mean, dtype=np.float64).reshape(-1)
    exc = np.maximum(pd - pn, 0.0)
    return 0.60 * (pd / (float(np.std(pd)) or 1.0)) + 0.40 * (exc / (float(np.std(exc)) or 1.0))


def select_budgeted_experts(
    scores: np.ndarray,
    *,
    layer_offset: int = 4,
    n_layers: int = 36,
    n_experts: int = 256,
    k_total: int = 512,
    min_per_layer: int = 4,
    static_glue_scores: np.ndarray | None = None,
    glue_quota: int = 0,
) -> dict[int, list[int]]:
    """Select exactly k_total experts with min_per_layer floor and optional static Base-Glue quota."""
    sc = np.asarray(scores, dtype=np.float64).reshape(n_layers, n_experts)
    picked: set[tuple[int, int]] = set()

    if static_glue_scores is not None and glue_quota > 0:
        gs = np.asarray(static_glue_scores, dtype=np.float64).reshape(n_layers, n_experts)
        g_min = min(2, glue_quota // n_layers)
        for l in range(n_layers):
            for e in np.argsort(-gs[l], kind="stable")[:g_min]:
                picked.add((l, int(e)))
        rem_g = glue_quota - len(picked)
        if rem_g > 0:
            flat_g = sorted(
                ((float(gs[l, e]), l, e) for l in range(n_layers) for e in range(n_experts) if (l, e) not in picked),
                key=lambda x: (-x[0], x[1], x[2]),
            )
            for _, l, e in flat_g[:rem_g]:
                picked.add((l, e))

    for l in range(n_layers):
        need = max(0, int(min_per_layer) - sum(1 for ll, _ in picked if ll == l))
        if need > 0:
            for e in np.argsort(-sc[l], kind="stable"):
                if (l, int(e)) not in picked:
                    picked.add((l, int(e)))
                    need -= 1
                    if need == 0:
                        break

    rem = int(k_total) - len(picked)
    if rem > 0:
        flat = sorted(
            ((float(sc[l, e]), l, e) for l in range(n_layers) for e in range(n_experts) if (l, e) not in picked),
            key=lambda x: (-x[0], x[1], x[2]),
        )
        for _, l, e in flat[:rem]:
            picked.add((l, e))

    by_l: dict[int, list[int]] = {}
    for l, e in sorted(picked):
        by_l.setdefault(layer_offset + l, []).append(e)
    return by_l


def make_layer_matched_random_control(
    expert_map: Mapping[int, Sequence[int]],
    *,
    forbidden_maps: Sequence[Mapping[int, Sequence[int]]] = (),
    n_experts: int = 256,
    seed: int = 20261226,
) -> dict[int, list[int]]:
    """Build strictly disjoint layer-matched random control matching exact per-layer counts."""
    rng = np.random.default_rng(seed)
    forb: dict[int, set[int]] = {}
    for fm in (expert_map, *forbidden_maps):
        for li, eids in fm.items():
            forb.setdefault(int(li), set()).update(int(e) for e in eids)
    out: dict[int, list[int]] = {}
    for li, eids in sorted((int(k), v) for k, v in expert_map.items()):
        ban = forb.get(li, set())
        pool = [e for e in range(n_experts) if e not in ban]
        if len(pool) < len(eids):
            pool = [e for e in range(n_experts) if e not in {int(x) for x in eids}]
        out[li] = sorted(int(x) for x in rng.choice(pool, size=len(eids), replace=False))
    return out


def expert_map_overlap(a: Mapping[int, Sequence[int]], b: Mapping[int, Sequence[int]]) -> dict[str, Any]:
    """Compute exact intersection, Jaccard, and overlap % between two expert maps."""
    sa = {(int(l), int(e)) for l, es in a.items() for e in es}
    sb = {(int(l), int(e)) for l, es in b.items() for e in es}
    inter = len(sa & sb)
    return {
        "n_a": len(sa),
        "n_b": len(sb),
        "intersection": inter,
        "overlap_pct_of_a": round(100.0 * inter / max(len(sa), 1), 2),
        "jaccard": round(inter / max(len(sa | sb), 1), 4),
    }
