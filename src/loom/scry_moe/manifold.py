# Depends on: __future__, gc, json, pathlib, typing, mlx.core, numpy, loom.scry_moe.{discovery,graph}.
# Provides: MLX lightweight unstructured-text manifold capture strictly on Standalone 2.8 GB LoomCore OS (zero 35B donor forward passes!) for manifold_scry_3d cartridge discovery.
"""Unstructured-text manifold capture on Standalone LoomCore OS (zero 35B donor forward passes)."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from loom.scry_moe.discovery import (
    compute_manifold_expert_alignment,
    diffuse_manifold_on_scry_graph,
    make_layer_matched_random_control,
    select_budgeted_experts,
)
from loom.scry_moe.graph import build_dc_cleaned_circuit_graph, predict_static_base_glue

DEFAULT_NEUTRAL_ENGLISH_CORPUS: tuple[str, ...] = (
    "Modular software systems separate stable core interfaces from domain-specific extensions so that adding a capability does not silently degrade unrelated components.",
    "Ocean currents transport thermal energy from equatorial regions toward the poles, shaping coastal climates and regulating seasonal weather patterns across continents.",
    "During the nineteenth century, mechanical looms introduced interchangeable punched cards that allowed a single weaving frame to produce intricate patterns on demand.",
    "A careful experiment pairs every positive observation with a matched control condition so incidental artifacts cannot be mistaken for causal structure.",
    "Municipal libraries maintain archival catalogs, quiet study rooms, and shared collections that serve students, researchers, and local residents throughout the year.",
    "Suspension bridges distribute roadway loads through vertical cables into massive concrete anchorages engineered to tolerate thermal expansion and lateral wind shear.",
)


def load_raw_texts_from_dir(text_dir: Path) -> list[str]:
    """Read unstructured natural-language paragraphs from all .txt files in `text_dir`."""
    text_dir = Path(text_dir).expanduser()
    if text_dir.is_file():
        files = [text_dir]
    elif text_dir.is_dir():
        files = sorted(text_dir.glob("*.txt"))
    else:
        raise FileNotFoundError(f"Text source not found: {text_dir}")
    if not files:
        raise FileNotFoundError(f"No .txt files found in {text_dir}")

    paragraphs: list[str] = []
    for fp in files:
        for block in fp.read_text(encoding="utf-8").split("\n\n"):
            cleaned = block.strip()
            if len(cleaned) >= 16:
                paragraphs.append(cleaned)
    if not paragraphs:
        raise ValueError(f"No non-empty paragraphs (>=16 chars) found in {text_dir}")
    return paragraphs


def capture_loomcore_pre_mlp_and_router(
    rt: Any,
    texts: Sequence[str],
    *,
    layer_start: int = 4,
    layer_end: int = 40,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, int]:
    """Run unstructured raw texts through Standalone LoomCore OS ONLY (ZERO 35B donor weights!)."""
    n_l = int(layer_end - layer_start)
    n_e = int(rt.model.args.num_experts)
    top_k = int(rt.model.args.num_experts_per_tok)
    norm_topk = bool(rt.model.args.norm_topk_prob)

    xs_acc: list[list[np.ndarray]] = [[] for _ in range(n_l)]
    ps_acc: list[list[np.ndarray]] = [[] for _ in range(n_l)]
    tok_tot = 0

    for txt in texts:
        ids = rt.tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < 2:
            continue
        tok_tot += len(ids)
        inp = mx.array([ids], dtype=mx.int32)
        h = mx.tile(rt.model.embed_tokens(inp), (1, 1, rt.model.args.hc_count))
        fa_mask = "causal" if len(ids) > 1 else None

        for idx, layer in enumerate(rt.layers):
            if idx < layer_start:
                h = layer(h, mask=(None if layer.is_linear else fa_mask), cache=None)
                continue
            if idx >= layer_end:
                break
            mixed_a, h_in_a, inj_a = layer.attn_hyper_connection(h)
            br_a = layer.linear_attn(mixed_a, mask=None, cache=None) if layer.is_linear else layer.self_attn(mixed_a, mask=fa_mask, cache=None, offset=0)
            h = h_in_a + (br_a[..., None, :] * inj_a[..., None]).reshape(*h_in_a.shape)

            mixed_m, h_in_m, inj_m = layer.mlp_hyper_connection(h)
            probs = mx.softmax(layer.mlp.gate(mixed_m).astype(mx.float32), axis=-1)
            inds = mx.argpartition(probs, kth=-top_k, axis=-1)[..., -top_k:]
            scores = mx.take_along_axis(probs, inds, axis=-1)
            if norm_topk:
                scores = scores / mx.maximum(mx.sum(scores, axis=-1, keepdims=True), 1e-9)
            mx.eval(mixed_m, inds, scores)

            li_rel = idx - layer_start
            xs_acc[li_rel].append(np.asarray(mixed_m[0].astype(mx.float16)))
            p_mat = np.zeros((len(ids), n_e), dtype=np.float32)
            p_mat[np.arange(len(ids))[:, None], np.asarray(inds[0], dtype=np.int32)] = np.asarray(scores[0], dtype=np.float32)
            ps_acc[li_rel].append(p_mat)

            br_m = layer.mlp(mixed_m)
            h = h_in_m + (br_m[..., None, :] * inj_m[..., None]).reshape(*h_in_m.shape)
        mx.eval(h)

    x_by_layer = [np.concatenate(chunks, axis=0) for chunks in xs_acc]
    p_tok_by_layer = [np.concatenate(chunks, axis=0) for chunks in ps_acc]
    p_mean = np.stack([np.mean(pm, axis=0, dtype=np.float64) for pm in p_tok_by_layer], axis=0)
    return x_by_layer, p_tok_by_layer, p_mean, tok_tot


def discover_manifold_manifest(
    *,
    atlas_path: Path,
    core_dir: Path,
    text_dir: Path,
    out_manifest: Path,
    domain_id: str,
    base_glue_cart: Path | None = None,
    dc_graph_path: Path | None = None,
    neutral_texts: Sequence[str] = DEFAULT_NEUTRAL_ENGLISH_CORPUS,
    k_total: int = 512,
    min_per_layer: int = 6,
    glue_quota: int = 0,
    seed: int = 20261226,
) -> dict[str, Any]:
    """End-to-end manifold_scry_3d discovery from raw .txt files on Standalone LoomCore OS."""
    from loom.runtime.engine import LoomCoreRuntime

    domain_texts = load_raw_texts_from_dir(text_dir)
    atlas = np.load(Path(atlas_path).expanduser())
    u_out, s_out = atlas["u_out"], atlas["s_out"]
    u_in, s_in, r_unit = atlas["u_in"], atlas["s_in"], atlas["r_unit"]
    layer_indices = atlas["layer_indices"]
    l0 = int(layer_indices[0])
    n_l, n_e = int(u_in.shape[0]), int(u_in.shape[1])

    if dc_graph_path is not None and Path(dc_graph_path).is_file():
        g = np.load(Path(dc_graph_path))
        a_rw_dc, a_cf_dc = g["a_rw_dc"].astype(np.float32), g["a_cf_dc"].astype(np.float32)
    else:
        g = build_dc_cleaned_circuit_graph(u_out, s_out, u_in, s_in, r_unit)
        a_rw_dc, a_cf_dc = g["a_rw_dc"], g["a_cf_dc"]

    rt = LoomCoreRuntime(Path(core_dir).expanduser(), load_l00_forge=True, verify_sha=False)
    if base_glue_cart is not None:
        rt.mount(Path(base_glue_cart).expanduser())
    try:
        x_neu, p_neu_tok, _, n_tok_neu = capture_loomcore_pre_mlp_and_router(rt, neutral_texts, layer_start=l0, layer_end=l0 + n_l)
        x_dom, p_dom_tok, _, n_tok_dom = capture_loomcore_pre_mlp_and_router(rt, domain_texts, layer_start=l0, layer_end=l0 + n_l)
    finally:
        del rt
        gc.collect()
        mx.clear_cache()

    aligned = compute_manifold_expert_alignment(
        x_dom, x_neu, u_in=u_in, s_in=s_in, r_unit=r_unit,
        p_dom_tok_by_layer=p_dom_tok, p_neu_tok_by_layer=p_neu_tok,
    )
    scores = diffuse_manifold_on_scry_graph(aligned["local_potential"], a_rw_dc, a_cf_dc)
    glue_scores = predict_static_base_glue(a_rw_dc, a_cf_dc, n_l, n_e) if glue_quota > 0 else None
    emap = select_budgeted_experts(
        scores, layer_offset=l0, n_layers=n_l, n_experts=n_e,
        k_total=k_total, min_per_layer=min_per_layer,
        static_glue_scores=glue_scores, glue_quota=glue_quota,
    )
    cmap = make_layer_matched_random_control(emap, n_experts=n_e, seed=seed)

    manifest = {
        "schema_version": "1.0",
        "kind": "loomcart",
        "domain_id": str(domain_id),
        "discovery_mechanism": "manifold_scry_3d",
        "description": f"Unstructured-text manifold_scry_3d discovery ({len(domain_texts)} paragraphs, {n_tok_dom} tokens, 0 donor fwd)",
        "routing_policy": "zero_masked",
        "weights_included": False,
        "pruning": {
            "discovery_mechanism": "manifold_scry_3d",
            "k_kept": sum(len(v) for v in emap.values()),
            "min_per_layer": int(min_per_layer),
            "glue_quota": int(glue_quota),
        },
        "discovery_meta": {
            "n_domain_paragraphs": len(domain_texts),
            "n_domain_tokens": int(n_tok_dom),
            "n_neutral_tokens": int(n_tok_neu),
            "donor_forward_passes": 0,
        },
        "expert_map": {str(k): v for k, v in emap.items()},
        "control_map": {str(k): v for k, v in cmap.items()},
        "leakage_audit": {"status": "unmeasured", "zero_leakage_checked": False},
        "files": {},
    }
    out_manifest = Path(out_manifest).expanduser()
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
