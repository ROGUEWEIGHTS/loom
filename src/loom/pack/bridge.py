# Depends on: __future__, json, pathlib, typing, numpy, loom.pack.schema.
# Provides: Pure-CPU FP64 tokenizer-agnostic character-end alignment, per-bus ridge Plato's Key solver with validation lambda selection, and sealed scaled-FP16 .loomkey builder.
"""Pure-CPU FP64 cross-tokenizer alignment and per-bus ridge Plato's Key builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from loom.pack.schema import SCHEMA_VERSION, load_loomkey, save_loomkey, sha256_file, validate_package


def token_char_end_map(tok: Any, text: str, token_ids: Sequence[int]) -> dict[int, int]:
    """Map exact cumulative character end-offset -> token index for every clean prefix decode match."""
    out: dict[int, int] = {}
    n_txt = len(text)
    for i in range(len(token_ids)):
        dec = tok.decode(list(token_ids[: i + 1]), skip_special_tokens=True)
        if not dec or "\ufffd" in dec:
            continue
        cand = dec
        if not text.startswith(cand) and cand.startswith(" ") and text.startswith(cand[1:]):
            cand = cand[1:]
        c_end = len(cand)
        if 0 < c_end <= n_txt and text[:c_end] == cand:
            out[c_end] = i
    if len(token_ids) > 0:
        out[n_txt] = len(token_ids) - 1
    return out


def align_prompt_tokens_by_char(
    host_cmap: Mapping[str, int] | Mapping[int, int] | None,
    T_h: int,
    donor_cmap: Mapping[str, int] | Mapping[int, int] | None,
    T_d: int,
) -> np.ndarray:
    """Map each donor token j in [0..T_d-1] to the exact or nearest character-end host token index."""
    if T_h <= 0 or T_d <= 0:
        return np.zeros(max(T_d, 0), dtype=np.int64)
    if not host_cmap or not donor_cmap:
        return np.clip(np.round(np.linspace(0, T_h - 1, T_d)).astype(np.int64), 0, T_h - 1)
    hc = {int(k): int(v) for k, v in host_cmap.items()}
    dc = {int(k): int(v) for k, v in donor_cmap.items()}
    hc_chars = sorted(hc.keys())
    if not hc_chars or not dc:
        return np.clip(np.round(np.linspace(0, T_h - 1, T_d)).astype(np.int64), 0, T_h - 1)

    d_tok_to_c: dict[int, int] = {}
    for c_end, t_idx in dc.items():
        if 0 <= t_idx < T_d:
            d_tok_to_c[t_idx] = max(c_end, d_tok_to_c.get(t_idx, -1))
    known_t = sorted(d_tok_to_c.keys())
    if not known_t:
        return np.clip(np.round(np.linspace(0, T_h - 1, T_d)).astype(np.int64), 0, T_h - 1)
    d_chars = np.interp(
        np.arange(T_d, dtype=np.float64),
        np.asarray(known_t, dtype=np.float64),
        np.asarray([d_tok_to_c[t] for t in known_t], dtype=np.float64),
    )

    hc_arr = np.asarray(hc_chars, dtype=np.float64)
    out = np.empty(T_d, dtype=np.int64)
    for j in range(T_d):
        cj = float(d_chars[j])
        ci = int(round(cj))
        out[j] = hc[ci] if ci in hc else hc[hc_chars[int(np.argmin(np.abs(hc_arr - cj)))]]
    out[-1] = T_h - 1
    return np.clip(out, 0, T_h - 1)


def align_cross_tokenizer_passages(
    texts: Sequence[str],
    host_char_maps: Sequence[dict[int, int]],
    host_lens: Sequence[int],
    donor_char_maps: Sequence[dict[int, int]],
    donor_lens: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return flat index arrays (h_idx, d_idx) aligning exact shared character-end boundaries."""
    h_idx: list[int] = []
    d_idx: list[int] = []
    h_off, d_off, matched = 0, 0, 0
    for h_map, h_len, d_map, d_len in zip(host_char_maps, host_lens, donor_char_maps, donor_lens):
        shared = sorted(set(h_map.keys()) & set(d_map.keys()))
        if shared:
            matched += 1
            for c in shared:
                th, td = int(h_map[c]), int(d_map[c])
                if 0 <= th < int(h_len) and 0 <= td < int(d_len):
                    h_idx.append(h_off + th)
                    d_idx.append(d_off + td)
        h_off += int(h_len)
        d_off += int(d_len)
    return (
        np.asarray(h_idx, dtype=np.int64),
        np.asarray(d_idx, dtype=np.int64),
        {
            "n_passages": len(texts),
            "matched_passages": matched,
            "host_total_tokens": h_off,
            "donor_total_tokens": d_off,
            "n_aligned_pairs": len(h_idx),
            "align_frac_host": round(len(h_idx) / max(h_off, 1), 4),
        },
    )


def _eval_linear_fit(X: np.ndarray, Y: np.ndarray, W: np.ndarray) -> dict[str, float]:
    pred = X @ W
    res_sq = float(np.sum((Y - pred) ** 2))
    tot_sq = float(np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - res_sq / max(tot_sq, 1e-30)
    num = np.sum(pred * Y, axis=-1)
    den = np.linalg.norm(pred, axis=-1) * np.linalg.norm(Y, axis=-1) + 1e-30
    return {"r2": round(r2, 5), "mean_cos": round(float(np.mean(num / den)), 5)}


def fit_ridge_bridge(
    X_src: np.ndarray,
    Y_dst: np.ndarray,
    *,
    lam: float = 1e-2,
    scale_lam_by_trace: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit W (d_src, d_dst) minimizing ||X_src @ W - Y_dst||_F^2 + reg ||W||_F^2 in pure FP64."""
    xs = np.asarray(X_src, dtype=np.float64)
    yd = np.asarray(Y_dst, dtype=np.float64)
    if xs.ndim != 2 or yd.ndim != 2 or xs.shape[0] != yd.shape[0]:
        raise ValueError(f"Shape mismatch: X_src={xs.shape}, Y_dst={yd.shape}")
    d_s = xs.shape[1]
    gram = xs.T @ xs
    reg = float(lam) * (float(np.trace(gram)) / max(d_s, 1)) if scale_lam_by_trace else float(lam)
    W = np.linalg.solve(gram + max(reg, 1e-12) * np.eye(d_s, dtype=np.float64), xs.T @ yd)
    metrics = _eval_linear_fit(xs, yd, W)
    metrics["n"] = float(xs.shape[0])
    metrics["reg"] = float(reg)
    return W, metrics


def fit_per_bus_platos_key(
    X_host: np.ndarray,
    Y_buses: Mapping[str, np.ndarray],
    *,
    bus_order: Sequence[str] | None = None,
    lam_grid: Sequence[float] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
    val_frac: float = 0.15,
) -> tuple[np.ndarray, list[str], dict[str, float], dict[str, Any]]:
    """Fit per-bus ridge Plato's Key W_key (d_in, sum(d_bus)) with automatic validation lambda tuning."""
    xs = np.asarray(X_host, dtype=np.float64)
    n = xs.shape[0]
    n_val = max(1, int(round(n * float(val_frac))))
    n_tr = n - n_val
    if n_tr < 2:
        raise ValueError(f"Need at least 3 aligned samples to fit Plato's Key, got {n}")
    x_tr, x_va = xs[:n_tr], xs[n_tr:]

    buses = list(bus_order) if bus_order is not None else list(Y_buses.keys())
    w_blocks: list[np.ndarray] = []
    best_lams: dict[str, float] = {}
    bus_metrics: dict[str, dict[str, float]] = {}

    for b in buses:
        yb = np.asarray(Y_buses[b], dtype=np.float64)
        y_tr, y_va = yb[:n_tr], yb[n_tr:]
        best_r2, best_lam = -1e9, float(lam_grid[0])
        for lam in lam_grid:
            w_cand, _ = fit_ridge_bridge(x_tr, y_tr, lam=float(lam))
            va_m = _eval_linear_fit(x_va, y_va, w_cand)
            if va_m["r2"] > best_r2:
                best_r2, best_lam = va_m["r2"], float(lam)
        w_val, _ = fit_ridge_bridge(x_tr, y_tr, lam=best_lam)
        va_best = _eval_linear_fit(x_va, y_va, w_val)
        w_full, _ = fit_ridge_bridge(xs, yb, lam=best_lam)
        w_blocks.append(w_full.astype(np.float32))
        best_lams[b] = best_lam
        bus_metrics[b] = {"val_r2": va_best["r2"], "val_cos": va_best["mean_cos"], "lam": best_lam}

    W_key = np.concatenate(w_blocks, axis=1)
    fit_metrics = {
        "mean_val_r2": round(float(np.mean([m["val_r2"] for m in bus_metrics.values()])), 5),
        "mean_val_cos": round(float(np.mean([m["val_cos"] for m in bus_metrics.values()])), 5),
        "buses": bus_metrics,
    }
    return W_key, buses, best_lams, fit_metrics


def build_and_save_loomkey(
    *,
    host_states_npz: Path,
    donor_states_npz: Path,
    out_dir: Path,
    mode: str = "split_bus",
    host_meta: Mapping[str, Any] | None = None,
    donor_meta: Mapping[str, Any] | None = None,
    dtype: str = "float16",
) -> dict[str, Any]:
    """Load pre-captured aligned host/donor state NPZs, fit per-bus Plato's Key, and seal .loomkey/."""
    with np.load(Path(host_states_npz), allow_pickle=False) as zh:
        X = zh["X_host"]
    with np.load(Path(donor_states_npz), allow_pickle=False) as zd:
        bus_names = [k for k in ("s0", "s1", "s2", "s3") if k in zd.files]
        if not bus_names:
            bus_names = [k for k in zd.files if zd[k].ndim == 2]
        if mode == "split_bus" and "s3" in bus_names:
            bus_names = [b for b in bus_names if b != "s3"]
        y_buses = {b: zd[b] for b in bus_names}

    W_key, buses, lams, fit_metrics = fit_per_bus_platos_key(X, y_buses, bus_order=bus_names)
    d_bus = int(y_buses[buses[0]].shape[1])
    return save_loomkey(
        Path(out_dir),
        mode=mode,
        host=dict(host_meta or {"d_in": int(X.shape[1])}),
        donor=dict(donor_meta or {"d_model": d_bus, "cut_layer": 4}),
        calibration={"n_aligned_pairs": int(X.shape[0]), "zero_leakage_checked": False},
        fit_metrics=fit_metrics,
        W_key=W_key,
        bus_names=buses,
        per_bus_lam=lams,
        dtype=dtype,
    )


def compress_key_svd(W: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Factor Plato's Key W (d_in, d_out) into low-rank (U_r, Vt_r) with exact energy accounting."""
    w64 = np.asarray(W, dtype=np.float64)
    d_in, d_out = w64.shape
    r = max(1, min(int(rank), min(d_in, d_out)))
    u, s, vt = np.linalg.svd(w64, full_matrices=False)
    tot_e = float(np.sum(s ** 2)) + 1e-18
    kept_e = float(np.sum(s[:r] ** 2))
    u_r = (u[:, :r] * s[:r][None, :]).astype(np.float32)
    vt_r = vt[:r, :].astype(np.float32)
    raw_params = d_in * d_out
    factored_params = r * (d_in + d_out)
    meta = {
        "rank": r,
        "shape": [int(d_in), int(d_out)],
        "energy_retained": round(kept_e / tot_e, 6),
        "compression_ratio": round(raw_params / max(1, factored_params), 3),
        "fp16_mb": round(factored_params * 2 / 1e6, 2),
        "raw_fp16_mb": round(raw_params * 2 / 1e6, 2),
    }
    return u_r, vt_r, meta


def project_plato_key_np(x: np.ndarray, W: np.ndarray | tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Pure-NumPy linear or SVD-factored Plato's Key projection."""
    if isinstance(W, tuple):
        u_r, vt_r = W
        return (x @ u_r) @ vt_r
    return x @ W


def compress_loomkey_svd(
    in_key_dir: Path,
    out_key_dir: Path,
    *,
    rank: int = 600,
    dtype: str = "float16",
) -> dict[str, Any]:
    """Compress a `.loomkey/` into a sealed low-rank SVD `.loomkey/` (`U_r`, `Vt_r`) with SHA-256."""
    if dtype not in ("float16", "float32"):
        raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float16' or 'float32'")
    in_key_dir, out_key_dir = Path(in_key_dir).expanduser(), Path(out_key_dir).expanduser()
    m, arrs = load_loomkey(in_key_dir, preserve_compact=False, verify_sha=True)
    w_mat = arrs["W_key"] if "W_key" in arrs else arrs["W_delta"]
    u_r, vt_r, svd_meta = compress_key_svd(w_mat, rank=rank)

    out_key_dir.mkdir(parents=True, exist_ok=True)
    bridge_path = out_key_dir / "bridge.npz"
    extra = {k: v for k, v in arrs.items() if k not in ("W_key", "W_scale", "U_r", "Vt_r", "U_scale", "Vt_scale", "W_readout")}
    if dtype == "float16":
        u_sc = np.float32(max(float(np.max(np.abs(u_r))), 1e-8) / 16384.0)
        v_sc = np.float32(max(float(np.max(np.abs(vt_r))), 1e-8) / 16384.0)
        np.savez(
            bridge_path,
            U_r=(u_r / float(u_sc)).astype(np.float16),
            Vt_r=(vt_r / float(v_sc)).astype(np.float16),
            U_scale=np.asarray([u_sc], dtype=np.float32),
            Vt_scale=np.asarray([v_sc], dtype=np.float32),
            **extra,
        )
    else:
        np.savez(bridge_path, U_r=u_r.astype(np.float32), Vt_r=vt_r.astype(np.float32), **extra)

    files = {"bridge.npz": {"sha256": sha256_file(bridge_path), "bytes": int(bridge_path.stat().st_size)}}
    out_m = dict(m)
    out_m["schema_version"] = SCHEMA_VERSION
    out_m["svd_compression"] = svd_meta
    out_m["tensor_shapes"] = {
        **dict(m.get("tensor_shapes", {})),
        "U_r": list(u_r.shape),
        "Vt_r": list(vt_r.shape),
        "dtype": dtype,
        "format": "svd_low_rank",
    }
    out_m["files"] = files
    (out_key_dir / "manifest.json").write_text(json.dumps(out_m, indent=2) + "\n", encoding="utf-8")
    validate_package(out_key_dir)
    return out_m
