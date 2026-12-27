# Depends on: __future__, gc, json, pathlib, typing, numpy, loom.pack.schema, loom.scry_moe.{discovery,graph,wavefront_math} (lazy mlx.core & loom.runtime on GPU paths).
# Provides: Layer-by-layer causal wavefront_scry_3d manifold capture & manifest builder (`capture_wavefront_on_manifold`, `discover_wavefront_manifest`) and remote HTTPS layer expert fetcher (`fetch_layer_experts_remote`).
"""Wavefront Cascade scry, Quiver Conduits, and Remote Dynamic Layer Streaming."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from loom.pack.schema import SCHEMA_VERSION, validate_discovery_mechanism
from loom.scry_moe.discovery import (
    compute_manifold_expert_alignment,
    diffuse_manifold_on_scry_graph,
    make_layer_matched_random_control,
    select_budgeted_experts,
)
from loom.scry_moe.graph import build_dc_cleaned_circuit_graph, predict_static_base_glue
from loom.scry_moe.wavefront_math import (
    quiver_conduit_bonus,
    recommend_extraction_tier,
    select_adaptive_mass_experts,
    select_layer_kept_mass_floor,
)

_DTYPE_NP: dict[str, np.dtype] = {
    "U8": np.dtype("<u1"), "I8": np.dtype("<i1"),
    "U16": np.dtype("<u2"), "I16": np.dtype("<i2"),
    "F16": np.dtype("<f2"), "BF16": np.dtype("<u2"),
    "U32": np.dtype("<u4"), "I32": np.dtype("<i4"), "F32": np.dtype("<f4"),
}


def _detect_donor_expert_quant(donor_dir: Path) -> tuple[int, int]:
    """Read default MoE switch_mlp (bits, group_size) from donor config.json (16, 0 for full BF16)."""
    cfg_p = Path(donor_dir) / "config.json"
    if not cfg_p.is_file():
        return 4, 64
    q_cfg = json.loads(cfg_p.read_text(encoding="utf-8")).get("quantization")
    if isinstance(q_cfg, dict) and q_cfg:
        return int(q_cfg.get("bits", 4)), int(q_cfg.get("group_size", 64))
    return 16, 0


def _np_to_mx(arr: np.ndarray, dtype_str: str) -> Any:
    import mlx.core as mx

    if dtype_str == "BF16":
        return mx.array(arr, dtype=mx.uint16).view(mx.bfloat16)
    return mx.array(arr)


def fetch_layer_experts_remote(
    reader: Any,
    layer_idx: int,
    expert_ids: Sequence[int],
) -> tuple[dict[str, tuple[Any, Any, Any | None]], float]:
    """Stream exact active experts for one layer over HTTPS into MLX projection tuples."""
    plan = reader._plan_expert_slices(
        {int(layer_idx): [int(e) for e in expert_ids]},
        projs=("gate_proj", "up_proj", "down_proj"),
        attrs=("weight", "scales", "biases"),
    )
    reqs: list[tuple[int, str, int, int]] = []
    item_tags: list[tuple[str, str, tuple[int, ...], list[int]]] = []
    req_i = 0
    for out_key, dt, out_shape, ranges in plan:
        tags: list[int] = []
        for sn, s, e in ranges:
            reqs.append((req_i, sn, s, e))
            tags.append(req_i)
            req_i += 1
        item_tags.append((out_key, dt, out_shape, tags))

    got = reader.client.fetch_many_ranges(reqs, max_workers=reader.max_workers)
    total_bytes = 0
    tensors: dict[str, Any] = {}
    for out_key, dt, out_shape, tags in item_tags:
        buf = b"".join(got[t] for t in tags)
        total_bytes += len(buf)
        arr = np.frombuffer(buf, dtype=_DTYPE_NP[dt]).reshape(out_shape)
        tensors[out_key] = _np_to_mx(arr, dt)

    projs: dict[str, tuple[Any, Any, Any | None]] = {}
    for p in ("gate_proj", "up_proj", "down_proj"):
        projs[p] = (
            tensors[f"L{layer_idx}_{p}_weight"],
            tensors[f"L{layer_idx}_{p}_scales"],
            tensors.get(f"L{layer_idx}_{p}_biases"),
        )
    return projs, total_bytes / 1e6


def capture_wavefront_on_manifold(
    rt: Any,
    store: Any,
    texts: Sequence[str],
    *,
    layer_start: int = 4,
    layer_end: int = 40,
    target_mass: float = 0.85,
    max_k_track: int = 48,
    bits: int = 6,
    group_size: int = 64,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, list[float], int]:
    """Layer-by-layer causal wavefront capture via os.pread (keeps hidden states on-manifold in ~4 GB RAM)."""
    import mlx.core as mx

    n_l = int(layer_end - layer_start)
    n_e = int(rt.model.args.num_experts)
    top_k = int(rt.model.args.num_experts_per_tok)
    norm_topk = bool(rt.model.args.norm_topk_prob)

    rt.unmount(keep_l00_forge=True)
    seq_states: list[mx.array] = []
    seq_lens: list[int] = []
    for txt in texts:
        ids = rt.tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < 2:
            continue
        inp = mx.array([ids], dtype=mx.int32)
        h = mx.tile(rt.model.embed_tokens(inp), (1, 1, rt.model.args.hc_count))
        fa_mask = "causal" if len(ids) > 1 else None
        for idx in range(layer_start):
            lyr = rt.layers[idx]
            h = lyr(h, mask=(None if lyr.is_linear else fa_mask), cache=None)
        mx.eval(h)
        seq_states.append(h)
        seq_lens.append(len(ids))

    x_by_layer: list[np.ndarray] = []
    p_tok_by_layer: list[np.ndarray] = []
    p_mean = np.zeros((n_l, n_e), dtype=np.float64)
    track_km: list[float] = []

    for li_rel in range(n_l):
        li = layer_start + li_rel
        lyr = rt.layers[li]
        mixed_l, hin_l, inj_l, xs_l, ps_l = [], [], [], [], []
        for h, slen in zip(seq_states, seq_lens):
            fa_mask = "causal" if slen > 1 else None
            mixed_a, h_in_a, inj_a = lyr.attn_hyper_connection(h)
            br_a = lyr.linear_attn(mixed_a, mask=None, cache=None) if lyr.is_linear else lyr.self_attn(mixed_a, mask=fa_mask, cache=None, offset=0)
            h_mid = h_in_a + (br_a[..., None, :] * inj_a[..., None]).reshape(*h_in_a.shape)

            mixed_m, h_in_m, inj_m = lyr.mlp_hyper_connection(h_mid)
            probs = mx.softmax(lyr.mlp.gate(mixed_m).astype(mx.float32), axis=-1)
            inds = mx.argpartition(probs, kth=-top_k, axis=-1)[..., -top_k:]
            scores = mx.take_along_axis(probs, inds, axis=-1).astype(mx.float32)
            if norm_topk:
                scores = scores / mx.maximum(mx.sum(scores, axis=-1, keepdims=True), 1e-9)
            mx.eval(mixed_m, h_in_m, inj_m, inds, scores)

            mixed_l.append(mixed_m)
            hin_l.append(h_in_m)
            inj_l.append(inj_m)
            xs_l.append(np.asarray(mixed_m[0].astype(mx.float16)))
            p_mat = np.zeros((slen, n_e), dtype=np.float32)
            p_mat[np.arange(slen)[:, None], np.asarray(inds[0], dtype=np.int32)] = np.asarray(scores[0], dtype=np.float32)
            ps_l.append(p_mat)

        x_cat, p_cat = np.concatenate(xs_l, axis=0), np.concatenate(ps_l, axis=0)
        pm_l = np.mean(p_cat, axis=0, dtype=np.float64)
        x_by_layer.append(x_cat)
        p_tok_by_layer.append(p_cat)
        p_mean[li_rel] = pm_l

        track_ids = select_layer_kept_mass_floor(pm_l, pm_l, target_mass=target_mass, min_k=8, max_k=max_k_track)
        track_km.append(float(np.sum(pm_l[track_ids]) / max(float(np.sum(pm_l)), 1e-12)))
        data_l, _ = store.read_expert_map({li: track_ids})
        pdict = data_l[li]
        projs = {}
        for p in ("gate_proj", "up_proj", "down_proj"):
            w, wdt = pdict[p]["weight"]
            sc_pair = pdict[p].get("scales")
            bi_pair = pdict[p].get("biases")
            sc = _np_to_mx(sc_pair[0], sc_pair[1]) if sc_pair is not None else None
            bi = _np_to_mx(bi_pair[0], bi_pair[1]) if bi_pair is not None else None
            projs[p] = (_np_to_mx(w, wdt), sc, bi)
        lyr.mlp.mount_experts(track_ids, projs, bits=int(bits), group_size=int(group_size))

        next_states = []
        for mixed_m, h_in_m, inj_m in zip(mixed_l, hin_l, inj_l):
            br_m = lyr.mlp(mixed_m)
            hn = h_in_m + (br_m[..., None, :] * inj_m[..., None]).reshape(*h_in_m.shape)
            mx.eval(hn)
            next_states.append(hn)
        seq_states = next_states
        lyr.mlp.unmount_experts()

    mx.clear_cache()
    return x_by_layer, p_tok_by_layer, p_mean, track_km, int(sum(seq_lens))


def discover_wavefront_manifest(
    *,
    atlas_path: Path,
    core_dir: Path,
    donor_dir: Path,
    text_dir: Path,
    out_manifest: Path,
    domain_id: str,
    dc_graph_path: Path | None = None,
    k_total: int = 512,
    min_per_layer: int = 6,
    glue_quota: int = 0,
    target_mass: float = 0.85,
    max_k_track: int = 48,
    use_quiver: bool = True,
    quiver_weight: float = 0.35,
    adaptive_mass: bool = False,
    layer_start_cut: int | None = None,
    auto_k: bool = False,
    max_auto_k: int = 1024,
    simplex_weight_power: float = 2.0,
    exclude_base_glue: Path | None = None,
    laplace_depth_kernel: bool = False,
    selmer_filter: bool = False,
    ramified_layers: Sequence[int] | None = None,
    seed: int = 20261226,
) -> dict[str, Any]:
    """End-to-end wavefront_scry_3d discovery on Standalone LoomCore OS + os.pread donor tracking."""
    import mlx.core as mx
    from loom.runtime.engine import LoomCoreRuntime
    from loom.runtime.nvme_store import RawSafetensorsExpertStore
    from loom.scry_moe.manifold import DEFAULT_NEUTRAL_ENGLISH_CORPUS, load_raw_texts_from_dir

    domain_texts = load_raw_texts_from_dir(text_dir)
    atlas = np.load(Path(atlas_path).expanduser())
    u_out, s_out = atlas["u_out"], atlas["s_out"]
    u_in, s_in, r_unit = atlas["u_in"], atlas["s_in"], atlas["r_unit"]
    l0 = int(atlas["layer_indices"][0])
    n_l, n_e = int(u_in.shape[0]), int(u_in.shape[1])

    if dc_graph_path is not None and Path(dc_graph_path).is_file():
        g = np.load(Path(dc_graph_path))
        a_rw_dc, a_cf_dc = g["a_rw_dc"].astype(np.float32), g["a_cf_dc"].astype(np.float32)
    else:
        g = build_dc_cleaned_circuit_graph(u_out, s_out, u_in, s_in, r_unit)
        a_rw_dc, a_cf_dc = g["a_rw_dc"], g["a_cf_dc"]

    donor_bits, donor_gs = _detect_donor_expert_quant(Path(donor_dir).expanduser())
    rt = LoomCoreRuntime(Path(core_dir).expanduser(), load_l00_forge=True, verify_sha=False)
    store = RawSafetensorsExpertStore(Path(donor_dir).expanduser())
    try:
        x_neu, p_neu_tok, _, km_neu, n_tok_neu = capture_wavefront_on_manifold(
            rt, store, DEFAULT_NEUTRAL_ENGLISH_CORPUS,
            layer_start=l0, layer_end=l0 + n_l, target_mass=target_mass, max_k_track=max_k_track,
            bits=donor_bits, group_size=donor_gs,
        )
        x_dom, p_dom_tok, p_dom_mean, km_dom, n_tok_dom = capture_wavefront_on_manifold(
            rt, store, domain_texts,
            layer_start=l0, layer_end=l0 + n_l, target_mass=target_mass, max_k_track=max_k_track,
            bits=donor_bits, group_size=donor_gs,
        )
    finally:
        store.close()
        del rt
        gc.collect()
        mx.clear_cache()

    aligned = compute_manifold_expert_alignment(
        x_dom, x_neu, u_in=u_in, s_in=s_in, r_unit=r_unit,
        p_dom_tok_by_layer=p_dom_tok, p_neu_tok_by_layer=p_neu_tok,
        simplex_weight_power=float(simplex_weight_power),
    )
    scores = diffuse_manifold_on_scry_graph(
        aligned["local_potential"], a_rw_dc, a_cf_dc,
        laplace_depth_kernel=bool(laplace_depth_kernel), n_layers=n_l, n_experts=n_e,
    )
    sc_2d = scores.reshape(n_l, n_e)
    if use_quiver:
        sc_2d = sc_2d + float(quiver_weight) * quiver_conduit_bonus(u_out, s_out, u_in, s_in, sc_2d)
    selmer_meta: dict[str, Any] | None = None
    if selmer_filter:
        from loom.scry_moe.selmer_dark_layers import selmer_admissibility_filter
        neu_r3d = (aligned["r3d_raw"] - aligned["r3d_exc"]).reshape(n_l, n_e)
        sc_2d, selmer_meta = selmer_admissibility_filter(
            sc_2d, neutral_scores_2d=neu_r3d, domain_cone_2d=aligned["r3d_exc"].reshape(n_l, n_e),
            layer_offset=l0, ramified_layers=ramified_layers,
        )

    excluded_glue_k = 0
    bg_emap_int: dict[int, list[int]] = {}
    if exclude_base_glue is not None:
        bp = Path(exclude_base_glue).expanduser()
        if bp.is_dir():
            bp = bp / "manifest.json"
        bg_emap = json.loads(bp.read_text(encoding="utf-8"))["expert_map"]
        sc_2d = sc_2d.copy()
        for l_str, eids in bg_emap.items():
            li_int = int(l_str)
            bg_emap_int[li_int] = [int(e) for e in eids]
            li_rel = li_int - l0
            if 0 <= li_rel < n_l:
                for e in eids:
                    sc_2d[li_rel, int(e)] = -1e9
                    excluded_glue_k += 1

    tier_info = recommend_extraction_tier(
        p_dom_mean, layer_offset=l0, target_mass=0.80, static_k_budget=k_total, max_auto_k=max_auto_k,
    )
    eff_k = int(tier_info["recommended_k_total"]) if auto_k else int(k_total)
    if auto_k and eff_k != int(k_total):
        tier_info = recommend_extraction_tier(
            p_dom_mean, layer_offset=l0, target_mass=0.80, static_k_budget=eff_k, max_auto_k=max_auto_k,
        )
    if adaptive_mass or layer_start_cut is not None:
        emap = select_adaptive_mass_experts(
            sc_2d, p_dom_mean, layer_offset=l0, k_total=eff_k,
            min_per_layer=min(min_per_layer, 2) if adaptive_mass else min_per_layer,
            mass_boost=0.5 if adaptive_mass else 0.0,
            layer_start_cut=layer_start_cut,
        )
    else:
        glue_sc = predict_static_base_glue(a_rw_dc, a_cf_dc, n_l, n_e) if glue_quota > 0 else None
        emap = select_budgeted_experts(
            sc_2d.reshape(-1), layer_offset=l0, n_layers=n_l, n_experts=n_e,
            k_total=eff_k, min_per_layer=min_per_layer,
            static_glue_scores=glue_sc, glue_quota=glue_quota,
        )
    cmap = make_layer_matched_random_control(emap, n_experts=n_e, seed=seed, forbidden_maps=[bg_emap_int] if bg_emap_int else None)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "loomcart",
        "domain_id": str(domain_id),
        "discovery_mechanism": "wavefront_scry_3d",
        "description": f"Wavefront Cascade scry discovery ({len(domain_texts)} paras, {n_tok_dom} tok, quiver={use_quiver}, 0 full-donor load)",
        "routing_policy": tier_info["recommended_routing_policy"],
        "weights_included": False,
        "pruning": {
            "discovery_mechanism": "wavefront_scry_3d",
            "k_kept": sum(len(v) for v in emap.values()),
            "min_per_layer": int(min_per_layer),
            "glue_quota": int(glue_quota),
            "layer_start_cut": layer_start_cut,
        },
        "discovery_meta": {
            "n_domain_paragraphs": len(domain_texts),
            "n_domain_tokens": int(n_tok_dom),
            "n_neutral_tokens": int(n_tok_neu),
            "wavefront_track_kept_mass": round(float(np.mean(km_dom)), 4),
            "neutral_track_kept_mass": round(float(np.mean(km_neu)), 4),
            "quiver_conduit_enabled": bool(use_quiver),
            "adaptive_mass_enabled": bool(adaptive_mass),
            "simplex_weight_power": float(simplex_weight_power),
            "excluded_base_glue_k": int(excluded_glue_k),
            "laplace_depth_kernel": bool(laplace_depth_kernel),
            "selmer_filter": selmer_meta,
            "tier_analysis": tier_info,
        },
        "expert_map": {str(k): v for k, v in emap.items()},
        "control_map": {str(k): v for k, v in cmap.items()},
        "leakage_audit": {"status": "unmeasured", "zero_leakage_checked": False},
        "files": {},
    }
    validate_discovery_mechanism(manifest)
    out_manifest = Path(out_manifest).expanduser()
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
