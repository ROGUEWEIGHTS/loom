# Depends on: __future__, gc, json, pathlib, typing, numpy, loom.pack.schema, loom.scry_moe.{discovery,sparse_graph,wavefront_math} (lazy mlx.core & loom.runtime.qwen35_engine on GPU path).
# Provides: Pure-CPU sparse 56L+ frontier MoE Wavefront v2 scoring (`score_sparse_wavefront_v2`) and live 0-full-donor-load manifest discovery (`discover_sparse_wavefront_manifest`) for Qwen3.5-397B and similar 28,672E+ MoEs.
"""Sparse-graph Wavefront v2 (`wavefront_scry_3d`) discovery for 28,672E+ frontier MoEs."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from loom.pack.schema import SCHEMA_VERSION, validate_discovery_mechanism
from loom.scry_moe.discovery import make_layer_matched_random_control, select_budgeted_experts
from loom.scry_moe.sparse_graph import diffuse_manifold_sparse
from loom.scry_moe.wavefront_math import recommend_extraction_tier


def score_sparse_wavefront_v2(
    x_dom_by_layer: Sequence[np.ndarray],
    p_dom_by_layer: Sequence[np.ndarray],
    x_neu_by_layer: Sequence[np.ndarray],
    p_neu_by_layer: Sequence[np.ndarray],
    layer_u_in_s_in: Iterable[tuple[np.ndarray, np.ndarray]],
    fwd_idx: np.ndarray,
    fwd_val: np.ndarray,
    bwd_idx: np.ndarray,
    bwd_val: np.ndarray,
    *,
    layer_offset: int = 4,
    n_layers: int = 56,
    n_experts: int = 512,
    k_total: int = 512,
    min_per_layer: int = 4,
    simplex_weight_power: float = 2.0,
    w_raw: float = 0.65,
    w_exc: float = 0.35,
    exclude_map: Mapping[int, Sequence[int]] | None = None,
    auto_k: bool = False,
    max_auto_k: int = 1024,
    seed: int = 20261227,
) -> dict[str, Any]:
    """Pure-CPU Simplex^2 + global r3d + sparse DC diffusion + glue-excluded Wavefront v2 scoring.

    Global (non-per-layer-flattened) r3d scaling naturally obeys the 397B Hourglass Width Law,
    keeping diffuse early layers at `min_per_layer` while concentrating specialist budget into
    sharp late factual lookup layers without manual layer cuts.
    """
    n_l, n_e = int(n_layers), int(n_experts)
    r3d_dom = np.zeros((n_l, n_e), dtype=np.float64)
    r3d_neu = np.zeros((n_l, n_e), dtype=np.float64)
    p_dom_mean = np.zeros((n_l, n_e), dtype=np.float64)

    for l, (u_in_raw, s_in_raw) in enumerate(layer_u_in_s_in):
        if l >= n_l:
            break
        u_in = np.asarray(u_in_raw, dtype=np.float32)
        s_in = np.asarray(s_in_raw, dtype=np.float32)
        rank = int(u_in.shape[-1])
        xd = np.asarray(x_dom_by_layer[l], dtype=np.float32)
        pd = np.asarray(p_dom_by_layer[l], dtype=np.float32)
        xn = np.asarray(x_neu_by_layer[l], dtype=np.float32)
        pn = np.asarray(p_neu_by_layer[l], dtype=np.float32)
        pn_mean = np.mean(pn, axis=0, dtype=np.float64)
        p_dom_mean[l] = np.mean(pd, axis=0, dtype=np.float64)

        if float(simplex_weight_power) > 0.0:
            tv = 0.5 * np.sum(np.abs(pd.astype(np.float64) - pn_mean[None, :]), axis=1)
            wt = np.maximum(tv - float(np.median(tv)), 0.0) ** float(simplex_weight_power)
            wt = wt / float(np.sum(wt)) if float(np.sum(wt)) > 1e-12 else np.full(xd.shape[0], 1.0 / max(xd.shape[0], 1))
        else:
            wt = np.full(xd.shape[0], 1.0 / max(xd.shape[0], 1), dtype=np.float64)

        rd2 = np.zeros((xd.shape[0], n_e), dtype=np.float32)
        rn2 = np.zeros((xn.shape[0], n_e), dtype=np.float32)
        for rk in range(rank):
            uk = u_in[:, :, rk]
            sk = s_in[:, rk][None, :]
            pr_d, pr_n = (xd @ uk.T) * sk, (xn @ uk.T) * sk
            rd2 += pr_d * pr_d
            rn2 += pr_n * pr_n
        r3d_dom[l] = wt @ (pd * np.sqrt(np.maximum(rd2, 0.0))).astype(np.float64)
        r3d_neu[l] = np.mean(pn * np.sqrt(np.maximum(rn2, 0.0)), axis=0, dtype=np.float64)

    r_raw = r3d_dom.reshape(-1)
    r_exc = np.maximum((r3d_dom - r3d_neu).reshape(-1), 0.0)
    loc = float(w_raw) * (r_raw / (float(np.std(r_raw)) or 1.0)) + float(w_exc) * (r_exc / (float(np.std(r_exc)) or 1.0))
    diffused = diffuse_manifold_sparse(loc, fwd_idx, fwd_val, bwd_idx, bwd_val).reshape(n_l, n_e)

    excluded_k = 0
    forb: dict[int, list[int]] = {}
    if exclude_map:
        for li_raw, eids in exclude_map.items():
            li = int(li_raw)
            li_rel = li - int(layer_offset)
            forb[li] = [int(e) for e in eids]
            if 0 <= li_rel < n_l:
                for e in eids:
                    diffused[li_rel, int(e)] = -1e9
                    excluded_k += 1

    tier_info = recommend_extraction_tier(
        p_dom_mean, layer_offset=layer_offset, target_mass=0.80, static_k_budget=k_total, max_auto_k=max_auto_k,
    )
    eff_k = int(tier_info["recommended_k_total"]) if auto_k else int(k_total)
    if auto_k and eff_k != int(k_total):
        tier_info = recommend_extraction_tier(
            p_dom_mean, layer_offset=layer_offset, target_mass=0.80, static_k_budget=eff_k, max_auto_k=max_auto_k,
        )

    emap = select_budgeted_experts(
        diffused.reshape(-1), layer_offset=layer_offset, n_layers=n_l, n_experts=n_e,
        k_total=eff_k, min_per_layer=min_per_layer,
    )
    cmap = make_layer_matched_random_control(
        emap, forbidden_maps=([forb] if forb else ()), n_experts=n_e, seed=seed,
    )
    early_end = layer_offset + max(1, n_l // 4)
    late_start = layer_offset + (3 * n_l) // 4
    early_k = sum(len(v) for k, v in emap.items() if k < early_end)
    late_k = sum(len(v) for k, v in emap.items() if k >= late_start)
    return {
        "expert_map": emap,
        "control_map": cmap,
        "tier_analysis": tier_info,
        "excluded_base_glue_k": excluded_k,
        "early_quarter_k": early_k,
        "late_quarter_k": late_k,
    }


def _capture_qwen35_pre_mlp(
    rt: Any, passages: Sequence[str], *, layer_start: int = 4, layer_end: int = 60
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    import mlx.core as mx
    try:
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    except ImportError:
        from mlx_lm.layers.attention import create_attention_mask
        from mlx_lm.layers.recurrent import create_ssm_mask

    layers = rt.model.model.layers
    n_l = int(layer_end - layer_start)
    n_e = int(rt.targs.num_experts)
    top_k = int(rt.targs.num_experts_per_tok)
    norm_topk = bool(rt.targs.norm_topk_prob)
    xs: list[list[np.ndarray]] = [[] for _ in range(n_l)]
    ps: list[list[np.ndarray]] = [[] for _ in range(n_l)]
    n_tok = 0

    for txt in passages:
        ids = list(rt.tokenizer.encode(txt, add_special_tokens=False))
        if len(ids) < 2:
            continue
        n_tok += len(ids)
        x = rt.embed_tokens(ids)
        fa_mask = create_attention_mask(x, None)
        ssm_mask = create_ssm_mask(x, None)
        for li in range(layer_end):
            lyr = layers[li]
            mask = ssm_mask if lyr.is_linear else fa_mask
            r = lyr.self_attn(lyr.input_layernorm(x), mask, None) if not lyr.is_linear else lyr.linear_attn(lyr.input_layernorm(x), mask, None)
            h = x + r
            xm = lyr.post_attention_layernorm(h)
            if li >= layer_start:
                probs = mx.softmax(lyr.mlp.gate(xm).astype(mx.float32), axis=-1)
                inds = mx.argpartition(probs, kth=-top_k, axis=-1)[..., -top_k:]
                scores = mx.take_along_axis(probs, inds, axis=-1).astype(mx.float32)
                if norm_topk:
                    scores = scores / mx.maximum(mx.sum(scores, axis=-1, keepdims=True), 1e-9)
                mx.eval(xm, inds, scores)
                rel = li - layer_start
                xs[rel].append(np.asarray(xm[0].astype(mx.float16)))
                p_mat = np.zeros((len(ids), n_e), dtype=np.float32)
                p_mat[np.arange(len(ids))[:, None], np.asarray(inds[0], dtype=np.int32)] = np.asarray(scores[0], dtype=np.float32)
                ps[rel].append(p_mat)
            x = h + lyr.mlp(xm)
        mx.eval(x)
    return [np.concatenate(a, axis=0) for a in xs], [np.concatenate(a, axis=0) for a in ps], n_tok


def discover_sparse_wavefront_manifest(
    *,
    atlas_dir: Path,
    sparse_graph_path: Path,
    core_dir: Path,
    text_dir: Path,
    out_manifest: Path,
    domain_id: str,
    base_glue_cart: Path | None = None,
    exclude_base_glue: Path | None = None,
    donor_id: str = "mlx-community/Qwen3.5-397B-A17B-4bit",
    layer_start: int = 4,
    n_layers: int = 56,
    n_experts: int = 512,
    k_total: int = 512,
    min_per_layer: int = 4,
    simplex_weight_power: float = 2.0,
    auto_k: bool = False,
    max_auto_k: int = 1024,
    seed: int = 20261227,
) -> dict[str, Any]:
    """Run 0-full-donor-load Wavefront v2 discovery on a 28,672E+ sparse-graph MoE (e.g. Qwen3.5-397B)."""
    import mlx.core as mx
    from loom.runtime.qwen35_engine import Qwen35LoomRuntime
    from loom.scry_moe.manifold import DEFAULT_NEUTRAL_ENGLISH_CORPUS, load_raw_texts_from_dir

    domain_texts = load_raw_texts_from_dir(text_dir)
    rt = Qwen35LoomRuntime(Path(core_dir).expanduser())
    try:
        if base_glue_cart is not None:
            rt.mount(Path(base_glue_cart).expanduser(), auto_routing_policy=False)
        x_neu, p_neu, n_tok_neu = _capture_qwen35_pre_mlp(rt, DEFAULT_NEUTRAL_ENGLISH_CORPUS, layer_start=layer_start, layer_end=layer_start + n_layers)
        x_dom, p_dom, n_tok_dom = _capture_qwen35_pre_mlp(rt, domain_texts, layer_start=layer_start, layer_end=layer_start + n_layers)
    finally:
        del rt
        gc.collect()
        mx.clear_cache()

    ex_path = exclude_base_glue if exclude_base_glue is not None else base_glue_cart
    exclude_map: dict[int, list[int]] | None = None
    if ex_path is not None:
        ep = Path(ex_path).expanduser()
        if ep.is_dir():
            ep = ep / "manifest.json"
        raw_em = json.loads(ep.read_text(encoding="utf-8"))["expert_map"]
        exclude_map = {int(k): [int(e) for e in v] for k, v in raw_em.items()}

    sg = np.load(Path(sparse_graph_path).expanduser())
    layers_dir = Path(atlas_dir).expanduser() / "layers"

    def _iter_layers() -> Iterable[tuple[np.ndarray, np.ndarray]]:
        for l in range(int(n_layers)):
            lp = layers_dir / f"L{int(layer_start) + l:02d}.npz"
            if not lp.is_file():
                lp = layers_dir / f"layer_{int(layer_start) + l:02d}.npz"
            with np.load(lp) as z:
                yield z["u_in"], z["s_in"]

    res = score_sparse_wavefront_v2(
        x_dom, p_dom, x_neu, p_neu, _iter_layers(),
        sg["fwd_idx"], sg["fwd_val"], sg["bwd_idx"], sg["bwd_val"],
        layer_offset=layer_start, n_layers=n_layers, n_experts=n_experts,
        k_total=k_total, min_per_layer=min_per_layer,
        simplex_weight_power=simplex_weight_power, exclude_map=exclude_map,
        auto_k=auto_k, max_auto_k=max_auto_k, seed=seed,
    )
    emap, cmap, tier_info = res["expert_map"], res["control_map"], res["tier_analysis"]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "loomcart",
        "domain_id": str(domain_id),
        "discovery_mechanism": "wavefront_scry_3d",
        "description": f"Sparse Wavefront v2 scry discovery ({len(domain_texts)} paras, {n_tok_dom} tok, 0 full-donor load)",
        "routing_policy": tier_info["recommended_routing_policy"],
        "donor": {"id": str(donor_id), "cut_layer": int(layer_start), "n_layers": int(layer_start + n_layers), "num_experts_per_layer": int(n_experts), "top_k": 10},
        "weights_included": False,
        "pruning": {"discovery_mechanism": "wavefront_scry_3d", "k_kept": sum(len(v) for v in emap.values()), "min_per_layer": int(min_per_layer)},
        "discovery_meta": {
            "n_domain_paragraphs": len(domain_texts), "n_domain_tokens": int(n_tok_dom), "n_neutral_tokens": int(n_tok_neu),
            "simplex_weight_power": float(simplex_weight_power), "excluded_base_glue_k": int(res["excluded_base_glue_k"]),
            "early_quarter_k": int(res["early_quarter_k"]), "late_quarter_k": int(res["late_quarter_k"]),
            "tier_analysis": tier_info,
        },
        "expert_map": {str(k): v for k, v in emap.items()},
        "control_map": {str(k): v for k, v in cmap.items()},
        "leakage_audit": {"status": "unmeasured", "zero_leakage_checked": False},
        "files": {},
    }
    validate_discovery_mechanism(manifest)
    out_p = Path(out_manifest).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
