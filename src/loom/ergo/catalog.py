# Depends on: __future__, json, os, pathlib, typing, loom.runtime.catalog.
# Provides: Pure-CPU asset path resolution (`default_ergo_dir`, `resolve_ergo_cartridge_path`) and cartridge directory discovery (`discover_ergo_cartridges`) for LoomCore-Ergo-1.1T (zero hardcoded machine paths, zero mlx imports).
"""Pure-CPU asset & cartridge discovery helpers for LoomCore-Ergo-1.1T."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from loom.runtime.catalog import default_loom_dir

DEFAULT_ERGO_HF_REPO = os.environ.get("LOOM_ERGO_REPO", "RogueWeights/LoomCore-Ergo-1.1T")


def default_ergo_dir() -> Path:
    """Return default local root for LoomCore-Ergo-1.1T (`$LOOM_ERGO_DIR` or `$LOOM_HOME/LoomCore-Ergo-1.1T`)."""
    env = os.environ.get("LOOM_ERGO_DIR")
    if env:
        return Path(env).expanduser()
    return default_loom_dir() / "LoomCore-Ergo-1.1T"


def discover_ergo_cartridges(cart_root: Path) -> list[dict[str, Any]]:
    """Scan `cart_root` for valid Ergo cartridges (directory containing manifest.json + cartridge.safetensors)."""
    root = Path(cart_root)
    if not root.exists():
        return []
    found: list[dict[str, Any]] = []
    for d in sorted(root.iterdir()):
        mp, wp = d / "manifest.json", d / "cartridge.safetensors"
        if not (d.is_dir() and mp.exists() and wp.exists()):
            continue
        m = json.loads(mp.read_text(encoding="utf-8"))
        qmode = str(m.get("quant_mode", "mxfp4"))
        bu, bd = int(m.get("bits_up", 4)), int(m.get("bits_dn", 4))
        fmt = qmode if qmode == "mxfp4" else f"affine Q{bu}/{bd}"
        found.append({
            "id": d.name,
            "path": str(d),
            "name": str(m.get("name", d.name)),
            "n_experts": int(m.get("n_experts", 0)),
            "n_layers": int(m.get("n_layers_active", len(m.get("layer_to_eids", {})))),
            "format": fmt,
            "file_gb": round(wp.stat().st_size / 1e9, 3),
        })
    return found


def resolve_ergo_cartridge_path(spec: str, cart_root: Path) -> Path:
    """Resolve a cartridge name (inside `cart_root`) or explicit filesystem path."""
    p = Path(spec).expanduser()
    if p.is_dir() and (p / "manifest.json").exists():
        return p
    cand = Path(cart_root) / spec
    if cand.is_dir() and (cand / "manifest.json").exists():
        return cand
    raise FileNotFoundError(f"Cartridge {spec!r} not found as path or under {cart_root}")
