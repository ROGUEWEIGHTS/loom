# Depends on: __future__, pathlib, typing, numpy (lazy loom.native.{open_set_router,tucker_cartridge}).
# Provides: Centralized bundle cartridge mounting & strictly validated cached `OpenSetAtlasRouterMLX` wrapping (`wrap_atlas_with_cached_router`, `mount_bundle_cartridge`) shared identically by CLI startup, interactive `/mount`, and `loom native serve` with zero silent fallbacks.
"""Validated cached OpenSetAtlasRouterMLX wrapping and unified bundle cartridge mounting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

V15_RELEASE_ATLAS16_SKILLS: tuple[str, ...] = (
    "e_aws", "e_genomics", "e_rust", "n_cybersec", "n_frontend_web", "n_shaders",
    "n_swe_tooling", "q_compilers_abi", "q_cpu_microarch", "q_ebpf", "q_gpu_kernels",
    "q_mech_interp", "q_ml_math", "q_pharma", "q_stats", "q_topology_pde",
)


def wrap_atlas_with_cached_router(atlas_mod: Any, router_cache_path: Path | None) -> Any:
    """Wrap `SharedReadAtlasMLX` with a strictly validated `OpenSetAtlasRouterMLX` (zero silent fallback)."""
    from loom.native.tucker_cartridge import SharedReadAtlasMLX

    if not isinstance(atlas_mod, SharedReadAtlasMLX) or router_cache_path is None:
        return atlas_mod
    rc_p = Path(router_cache_path).expanduser()
    if not rc_p.is_file():
        raise FileNotFoundError(f"Router cache not found: {rc_p}")

    with np.load(rc_p, allow_pickle=False) as z:
        req = ("bases40", "q_peel16", "inv_chols40", "proj_means40", "p_mus40", "p_sds40", "t_prom16")
        missing = [k for k in req if k not in z.files]
        if missing:
            raise ValueError(f"Router cache {rc_p.name} missing required keys: {missing}")
        bases, q_peel = np.asarray(z["bases40"]), np.asarray(z["q_peel16"])
        inv_c, p_m = np.asarray(z["inv_chols40"]), np.asarray(z["proj_means40"])
        p_mu, p_sd = np.asarray(z["p_mus40"]), np.asarray(z["p_sds40"])
        t_prom_arr = np.asarray(z["t_prom16"], dtype=np.float64).reshape(-1)
        cache_skills = tuple(str(s) for s in z["skill_names"].tolist()) if "skill_names" in z.files else None

    skills = tuple(atlas_mod.skill_names)
    n_sk, d_m = len(skills), int(atlas_mod.d_model)
    if cache_skills is not None:
        if len(cache_skills) != n_sk or set(cache_skills) != set(skills):
            raise ValueError(f"Router cache {rc_p.name} skill_names do not match atlas skills")
        row_idx = [cache_skills.index(nm) for nm in skills]
    else:
        if skills != V15_RELEASE_ATLAS16_SKILLS:
            raise ValueError(f"Router cache {rc_p.name} lacks 'skill_names' and atlas skills do not match canonical v1.5 atlas16")
        row_idx = list(range(n_sk))

    if t_prom_arr.size != 1 or not np.isfinite(t_prom_arr[0]):
        raise ValueError(f"Router cache {rc_p.name} has invalid t_prom16")
    if bases.ndim != 3 or bases.shape[0] < n_sk or bases.shape[1] != d_m or int(bases.shape[2]) < 1:
        raise ValueError(f"Router cache {rc_p.name} bases40 shape {bases.shape} incompatible with (n>={n_sk}, d={d_m}, r>=1)")
    r_dim = int(bases.shape[2])
    for arr, shp, nm_k in (
        (q_peel, (n_sk, d_m, r_dim), "q_peel16"),
        (inv_c[:n_sk], (n_sk, r_dim, r_dim), "inv_chols40"),
        (p_m[:n_sk], (n_sk, r_dim), "proj_means40"),
        (p_mu[:n_sk], (n_sk,), "p_mus40"),
        (p_sd[:n_sk], (n_sk,), "p_sds40"),
    ):
        if arr.shape != shp or not np.all(np.isfinite(arr)):
            raise ValueError(f"Router cache {rc_p.name} key {nm_k!r} failed shape/finiteness check (got {arr.shape}, expected {shp})")
    if not np.all(np.isfinite(bases[:n_sk])) or np.any(p_sd[:n_sk] <= 0.0):
        raise ValueError(f"Router cache {rc_p.name} contains non-finite bases or non-positive p_sds40")

    try:
        from loom.native.open_set_router import ExpertRouteRecord, OpenSetAtlasRouterMLX
    except ImportError as exc:
        raise ImportError(
            f"Cached OpenSetAtlasRouterMLX ({rc_p.name}) requires `rogueweights-scry` (`pip install 'rogueweights-loom[compress]'`)."
        ) from exc

    rt = OpenSetAtlasRouterMLX(
        d_m, scoring_mode="covector_whitened_wh", threshold_mode="bonferroni", alpha=0.05,
        use_dual_prominence_gate=True, prominence_threshold=float(t_prom_arr[0]), q_shared_in=atlas_mod.q_shared_in,
    )
    for i, nm in enumerate(skills):
        ri = row_idx[i]
        ex = atlas_mod.experts[i]
        rec = ExpertRouteRecord(
            nm, "specialist", bases[ri], inv_c[ri], p_m[ri], q_peel[ri],
            prompt_null_mean=float(p_mu[ri]), prompt_null_std=float(p_sd[ri]),
        )
        rt.mount_expert(rec, lambda hx, q_sh, _ex=ex: _ex.forward_with_shared(hx, q_sh)[0])
    return rt


def mount_bundle_cartridge(
    model: Any,
    name: str,
    path: Path,
    *,
    alpha: float = 1.0,
    router_cache: Path | None = None,
    explicit_router_cache: bool = False,
) -> bool:
    """Centralized cartridge mount shared by CLI startup, `/mount`, and `loom native serve`."""
    from loom.native.tucker_cartridge import SharedReadAtlasMLX, load_packed_cartridge

    src: Any = path
    wrapped_open_set = False
    if path.with_suffix(".json").is_file():
        mod_p, _ = load_packed_cartridge(path)
        use_rc = router_cache if (
            router_cache is not None
            and (explicit_router_cache or router_cache.parent.resolve() == path.parent.resolve())
        ) else None
        if isinstance(mod_p, SharedReadAtlasMLX) and use_rc is not None:
            src = wrap_atlas_with_cached_router(mod_p, use_rc)
            wrapped_open_set = True
        else:
            src = mod_p
    model.mount_cartridge(name, src, alpha=float(alpha))
    router = getattr(model, "_cart_router", None)
    auto_pins: set[str] = getattr(model, "_auto_pinned_carts", None)
    if auto_pins is None:
        auto_pins = set()
        model._auto_pinned_carts = auto_pins
    if wrapped_open_set and router is not None:
        if name not in router.pinned:
            auto_pins.add(name)
        router.pinned.add(name)
    elif not wrapped_open_set and name in auto_pins:
        auto_pins.discard(name)
        if router is not None:
            router.pinned.discard(name)
    return wrapped_open_set
