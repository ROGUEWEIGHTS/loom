# Depends on: __future__, dataclasses, json, math, pathlib, typing, numpy, safetensors.numpy.
# Provides: Pure-CPU FP64 gradient-free Vision Sensory Cartridge (`VisionSensoryCartridge`, `extract_quadrant_visual_descriptor`, `fit_vision_sensory_cartridge`, `project_visual_prefix`, `save_vision_cartridge`, `load_vision_cartridge`) and 1-row directional `<eos>` verbosity dial (`solve_chat_eos_dial`, `save_eos_dial`, `load_eos_dial`) for zero-weight-edit frozen Loom-Core deployments.
"""Gradient-free Plato's Key Vision Sensory Cartridge and 1-row directional `<eos>` dial (pure CPU)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from safetensors.numpy import load_file as load_st_np, save_file as save_st_np


@dataclass(frozen=True)
class VisionSensoryCartridge:
    """Compact low-rank Plato's Key Optic Nerve mapping frozen visual features onto Loom-Core's `W_E` sphere."""

    u_vis: np.ndarray        # (d_vis, rank) FP32/FP16 left factor
    v_slot: np.ndarray       # (rank, n_slots * d_model) FP32/FP16 right factor
    n_slots: int
    d_model: int
    sphere_radius: float
    donor_encoder: str = "generic_vit"

    @property
    def d_vis(self) -> int:
        return int(self.u_vis.shape[0])

    @property
    def rank(self) -> int:
        return int(self.u_vis.shape[1])

    def footprint_bytes(self, *, fp16: bool = True) -> int:
        bpe = 2 if fp16 else 4
        return int(self.u_vis.size + self.v_slot.size) * bpe


def extract_quadrant_visual_descriptor(v_tokens: np.ndarray) -> np.ndarray:
    """Build `[1, global_mean, TL, TR, BL, BR]` spatial descriptor `(N, 1 + 5*D)` from `(N, H*W, D)` vision tokens."""
    arr = np.asarray(v_tokens, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D visual tokens (N, S, D), got shape {arr.shape}")
    n, s, d = arr.shape
    side = int(round(math.sqrt(s)))
    if side * side != s or side < 2:
        raise ValueError(f"Expected square token grid with side >= 2 (e.g. 16 = 4x4), got S={s}")
    grid = arr.reshape(n, side, side, d)
    mid = side // 2
    mean_all = np.mean(arr, axis=1)
    tl = np.mean(grid[:, :mid, :mid, :], axis=(1, 2))
    tr = np.mean(grid[:, :mid, mid:, :], axis=(1, 2))
    bl = np.mean(grid[:, mid:, :mid, :], axis=(1, 2))
    br = np.mean(grid[:, mid:, mid:, :], axis=(1, 2))
    ones = np.ones((n, 1), dtype=np.float32)
    return np.concatenate([ones, mean_all, tl, tr, bl, br], axis=1)


def fit_vision_sensory_cartridge(
    phi_train: np.ndarray,
    captions: Sequence[str],
    encode_fn: Callable[[str], Sequence[int]],
    embed_table: np.ndarray,
    *,
    n_slots: int = 12,
    lam: float = 50.0,
    rank: int = 128,
    pad_token_id: int | None = None,
    donor_encoder: str = "generic_vit",
) -> VisionSensoryCartridge:
    """Closed-form dual FP64 ridge + compact rank-r SVD Plato's Key Optic Nerve (0 gradient steps)."""
    x = np.asarray(phi_train, dtype=np.float64)
    emb = np.asarray(embed_table, dtype=np.float64)
    if x.ndim != 2 or emb.ndim != 2:
        raise ValueError(f"Expected 2D phi_train {x.shape} and 2D embed_table {emb.shape}")
    n, d_vis = x.shape
    if len(captions) != n:
        raise ValueError(f"captions length {len(captions)} != phi_train rows {n}")
    d_model = int(emb.shape[1])
    if pad_token_id is None:
        sp = list(encode_fn(" "))
        pad_id = int(sp[0]) if sp else 0
    else:
        pad_id = int(pad_token_id)

    target_r = float(np.mean(np.linalg.norm(emb, axis=1)))
    y_slots = np.zeros((n, int(n_slots) * d_model), dtype=np.float64)
    for i, cap in enumerate(captions):
        ids = list(encode_fn(cap))[: int(n_slots)]
        if len(ids) < int(n_slots):
            ids = ids + [pad_id] * (int(n_slots) - len(ids))
        y_slots[i] = emb[ids].reshape(-1)

    if n <= d_vis:
        gram = x @ x.T + float(lam) * np.eye(n, dtype=np.float64)
        w_full = x.T @ np.linalg.solve(gram, y_slots)
    else:
        gram = x.T @ x + float(lam) * np.eye(d_vis, dtype=np.float64)
        w_full = np.linalg.solve(gram, x.T @ y_slots)

    r_eff = max(1, min(int(rank), int(w_full.shape[0]), int(w_full.shape[1])))
    u, s, vt = np.linalg.svd(w_full, full_matrices=False)
    sr = np.sqrt(np.maximum(s[:r_eff], 0.0))
    u_vis = (u[:, :r_eff] * sr[None, :]).astype(np.float32)
    v_slot = (sr[:, None] * vt[:r_eff, :]).astype(np.float32)
    return VisionSensoryCartridge(
        u_vis=u_vis,
        v_slot=v_slot,
        n_slots=int(n_slots),
        d_model=d_model,
        sphere_radius=target_r,
        donor_encoder=str(donor_encoder),
    )


def project_visual_prefix(cart: VisionSensoryCartridge, phi: np.ndarray) -> np.ndarray:
    """Project visual descriptors `(B, d_vis)` or `(d_vis,)` onto Loom-Core's `W_E` sphere `(B, n_slots, d_model)`."""
    x = np.asarray(phi, dtype=np.float32)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[None, :]
    if x.shape[1] != cart.d_vis:
        raise ValueError(f"Expected descriptor width {cart.d_vis}, got {x.shape[1]}")
    raw = ((x @ cart.u_vis.astype(np.float32)) @ cart.v_slot.astype(np.float32)).reshape(
        x.shape[0], cart.n_slots, cart.d_model,
    )
    norms = np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-6)
    out = (raw * (float(cart.sphere_radius) / norms)).astype(np.float32)
    return out[0] if squeeze else out


def save_vision_cartridge(path: Path | str, cart: VisionSensoryCartridge, *, fp16: bool = True) -> dict[str, Any]:
    """Serialize a `VisionSensoryCartridge` to `.safetensors` (default FP16, ~8.0 MB for r=128)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    dt = np.float16 if fp16 else np.float32
    meta = {
        "kind": "loom_vision_sensory_cartridge",
        "n_slots": str(cart.n_slots),
        "d_model": str(cart.d_model),
        "d_vis": str(cart.d_vis),
        "rank": str(cart.rank),
        "sphere_radius": f"{cart.sphere_radius:.8f}",
        "donor_encoder": cart.donor_encoder,
    }
    save_st_np(
        {"u_vis": np.ascontiguousarray(cart.u_vis.astype(dt)), "v_slot": np.ascontiguousarray(cart.v_slot.astype(dt))},
        str(out_p),
        metadata=meta,
    )
    out_p.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"path": str(out_p), "size_bytes": int(out_p.stat().st_size), "rank": cart.rank, "n_slots": cart.n_slots}


def load_vision_cartridge(path: Path | str) -> VisionSensoryCartridge:
    """Load a `VisionSensoryCartridge` from `.safetensors` + `.json` sidecar."""
    p = Path(path)
    raw = load_st_np(str(p))
    meta_p = p.with_suffix(".json")
    if not meta_p.is_file():
        raise FileNotFoundError(f"Missing sidecar metadata {meta_p}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    return VisionSensoryCartridge(
        u_vis=raw["u_vis"].astype(np.float32),
        v_slot=raw["v_slot"].astype(np.float32),
        n_slots=int(meta["n_slots"]),
        d_model=int(meta["d_model"]),
        sphere_radius=float(meta["sphere_radius"]),
        donor_encoder=str(meta.get("donor_encoder", "generic_vit")),
    )


def solve_chat_eos_dial(
    h_stop: np.ndarray,
    h_mid: np.ndarray,
    h_nonchat: np.ndarray,
    *,
    target_boost: float = 4.0,
    w_mid: float = 3.0,
    w_nonchat: float = 4.0,
    lam: float = 20.0,
) -> np.ndarray:
    """Closed-form FP64 1-row `<eos>` dial raising `<eos>` at clean chat ends while anchoring mid-sentence & prose to 0."""
    hs = np.asarray(h_stop, dtype=np.float64)
    hm = np.asarray(h_mid, dtype=np.float64)
    hn = np.asarray(h_nonchat, dtype=np.float64)
    d = int(hs.shape[1])
    a = (
        (hs.T @ hs)
        + float(w_mid) * (hm.T @ hm)
        + float(w_nonchat) * (hn.T @ hn)
        + float(lam) * np.eye(d, dtype=np.float64)
    )
    b = hs.T @ np.full((hs.shape[0],), float(target_boost), dtype=np.float64)
    return np.linalg.solve(a, b).astype(np.float32)


def save_eos_dial(path: Path | str, vec: np.ndarray, *, eos_id: int, default_alpha: float = 1.5) -> dict[str, Any]:
    """Save a 1-row directional `<eos>` dial vector (~6 KiB FP32 `.safetensors`)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    v = np.ascontiguousarray(np.asarray(vec, dtype=np.float32).reshape(-1))
    meta = {"kind": "loom_eos_dial", "eos_id": str(int(eos_id)), "d_model": str(int(v.size)), "default_alpha": str(float(default_alpha))}
    save_st_np({"eos_dial": v}, str(out_p), metadata=meta)
    out_p.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"path": str(out_p), "size_bytes": int(out_p.stat().st_size), "eos_id": int(eos_id)}


def load_eos_dial(path: Path | str) -> tuple[np.ndarray, int, float]:
    """Load `(vec_f32, eos_id, default_alpha)` from a saved 1-row `<eos>` dial."""
    p = Path(path)
    raw = load_st_np(str(p))
    meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    return raw["eos_dial"].astype(np.float32), int(meta["eos_id"]), float(meta.get("default_alpha", 1.5))
