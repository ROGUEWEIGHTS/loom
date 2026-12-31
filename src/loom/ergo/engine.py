# Depends on: __future__, gc, pathlib, time, typing, numpy, loom.ergo.catalog, loom.ergo.silicon_alu (lazy mlx.core, tokenizers, huggingface_hub, loom.ergo.{backbone,graft,cartridge}).
# Provides: High-level `ErgoEngine` with token streaming, live `/mount` + `/unmount` heterogeneous cartridge hot-swapping, Digit-Locked Router-Triggered Silicon ALU, and `pull_ergo_release` HF Hub downloader.
"""High-level standalone Ergo-1.1T engine with live cartridge hot-swap & streaming."""

from __future__ import annotations

import gc
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np

from loom.ergo.catalog import (
    DEFAULT_ERGO_HF_REPO,
    default_ergo_dir,
    discover_ergo_cartridges,
    resolve_ergo_cartridge_path,
)
from loom.ergo.silicon_alu import get_digit_continuation_ids, score_alu_router_cone, try_eval_math_trigger


def pull_ergo_release(
    *,
    repo_id: str = DEFAULT_ERGO_HF_REPO,
    out_dir: Path | None = None,
    include_carts: Sequence[str] = (),
    all_carts: bool = False,
) -> Path:
    """Download LoomCore-Ergo-1.1T (+ Hermit Crab v4 and optional cartridges) from Hugging Face Hub."""
    from huggingface_hub import snapshot_download

    target = Path(out_dir).expanduser() if out_dir is not None else default_ergo_dir()
    target.mkdir(parents=True, exist_ok=True)
    ignore = None if all_carts else ["cartridges/*"]
    snapshot_download(repo_id=repo_id, local_dir=str(target), ignore_patterns=ignore)
    for cname in include_carts:
        snapshot_download(repo_id=repo_id, local_dir=str(target), allow_patterns=[f"cartridges/{cname}/*"])
    return target


class ErgoEngine:
    """Standalone LoomCore-Ergo-1.1T + Hermit Crab v4 engine with live hot-swap cartridges & Silicon ALU."""

    def __init__(
        self,
        *,
        core_dir: Path | None = None,
        graft_dir: Path | None = None,
        cart_specs: Sequence[str] = (),
        tau_alu: float = 0.4539,
        cart_gamma: float = 2.5,
        graft_scale: float = 0.75,
        enable_alu: bool = True,
    ) -> None:
        import mlx.core as mx
        from tokenizers import Tokenizer

        from loom.ergo.backbone import StandaloneErgoCore
        from loom.ergo.graft import load_ergo_graft, quantize_ergo_graft

        self.core_dir = Path(core_dir).expanduser() if core_dir is not None else default_ergo_dir()
        if not (self.core_dir / "loomcore_manifest.json").exists():
            raise FileNotFoundError(f"LoomCore-Ergo-1.1T not found at {self.core_dir}. Run `loom ergo pull` first.")
        self.cart_root = self.core_dir / "cartridges"
        self.graft_dir = Path(graft_dir).expanduser() if graft_dir is not None else (self.core_dir / "hermit_crab_v4_e98")
        self.tau_alu = float(tau_alu)
        self.cart_gamma = float(cart_gamma)
        self.graft_scale = float(graft_scale)
        self.enable_alu = bool(enable_alu)

        self.tok = Tokenizer.from_file(str(self.core_dir / "tokenizer.json"))
        self.digit_ids = get_digit_continuation_ids(self.tok)

        cfg_g, g_raw = load_ergo_graft(self.graft_dir)
        self.top_k_graft = int(cfg_g.get("top_k_graft", 2))
        self.graft_q = quantize_ergo_graft(g_raw, bits=4, group_size=64)
        del g_raw
        gc.collect()
        mx.clear_cache()

        self.core = StandaloneErgoCore(self.core_dir, rope_traditional=True)
        self.mounted_specs: list[str] = []
        self.cart: Any = None
        if cart_specs:
            self.mount(cart_specs, replace=True)

    def available_cartridges(self) -> list[dict[str, Any]]:
        return discover_ergo_cartridges(self.cart_root)

    def active_ram_gb(self) -> float:
        import mlx.core as mx
        return round(mx.get_active_memory() / 1e9, 2)

    def mount(self, specs: Sequence[str], *, replace: bool = False, allow_local_paths: bool = True) -> dict[str, Any]:
        """Hot-mount one or more cartridges atomically (preserves previous stack on load failure)."""
        import mlx.core as mx
        from loom.ergo.cartridge import ErgoCartridgeStack, ErgoMXFP4Cartridge

        new_specs = list(specs) if replace else (list(self.mounted_specs) + list(specs))
        paths = [resolve_ergo_cartridge_path(s, self.cart_root, allow_local_paths=allow_local_paths) for s in new_specs]
        if not paths:
            self.cart = None
            self.mounted_specs = []
            gc.collect()
            mx.clear_cache()
            return {"mounted": [], "unique_experts": 0, "deduped": 0, "active_gb": self.active_ram_gb()}
        loaded = [ErgoMXFP4Cartridge(p) for p in paths]
        new_cart: Any = loaded[0] if len(loaded) == 1 else ErgoCartridgeStack(loaded)
        self.cart = new_cart
        self.mounted_specs = new_specs
        gc.collect()
        mx.clear_cache()
        if len(loaded) == 1:
            return {"mounted": new_specs, "unique_experts": int(loaded[0].manifest["n_experts"]), "deduped": 0, "active_gb": self.active_ram_gb()}
        return {"mounted": new_specs, "unique_experts": new_cart.n_unique_experts, "deduped": new_cart.n_deduped, "active_gb": self.active_ram_gb()}

    def unmount(self) -> dict[str, Any]:
        return self.mount([], replace=True)

    def generate(
        self,
        prompt: str,
        *,
        max_new: int = 128,
        enable_alu: bool | None = None,
        stop_nl: bool = False,
        temperature: float = 0.0,
        on_token: Callable[[str], None] | None = None,
        stop_seqs: tuple[str, ...] = ("### user", "\n### ", "<|endoftext|>"),
    ) -> dict[str, Any]:
        """KV-cached streaming generation with Digit-Locked Router-Triggered Silicon ALU."""
        import mlx.core as mx
        from loom.ergo.cartridge import forward_ergo_with_cartridge

        use_alu = self.enable_alu if enable_alu is None else bool(enable_alu)
        gs = self.graft_scale if self.cart is not None else 1.0
        ids = [2] + self.tok.encode(prompt).ids
        mass = np.zeros((63, 256), dtype=np.float64)
        lg, cache, _ = forward_ergo_with_cartridge(
            self.core, mx.array([ids], dtype=mx.int32), self.graft_q,
            mode="router_moe", top_k_graft=self.top_k_graft, gamma=self.cart_gamma, graft_scale=gs,
            cartridge=self.cart, record_router_mass=mass,
        )
        mx.eval(lg)
        prompt_sc = score_alu_router_cone(mass / max(len(ids), 1))
        recent = [prompt_sc]
        triggers: list[dict[str, Any]] = []
        gen_ids: list[int] = []
        lock_digits, just_inj = False, False
        t0 = time.perf_counter()

        def _pick(row: mx.array, mask_d: bool) -> int:
            arr = np.asarray(row.astype(mx.float32))
            if mask_d:
                arr = arr.copy()
                arr[self.digit_ids] = -1e9
            if temperature <= 1e-6:
                return int(np.argmax(arr))
            scaled = (arr - float(np.max(arr))) / float(temperature)
            probs = np.exp(scaled)
            probs /= float(np.sum(probs)) + 1e-12
            top_i = np.argpartition(-probs, 40)[:40]
            p = probs[top_i]; p /= float(np.sum(p))
            return int(np.random.choice(top_i, p=p))

        def _inject(kind: str, ans_s: str, sc: float) -> mx.array:
            nonlocal cache, lock_digits, just_inj
            ans_ids = self.tok.encode(ans_s).ids
            gen_ids.extend(ans_ids)
            if on_token is not None:
                on_token(ans_s)
            triggers.append({"pos": len(gen_ids), "kind": kind, "injected": ans_s, "router_score": round(sc, 4)})
            inj_m = np.zeros((63, 256), dtype=np.float64)
            lg_i, cache, _ = forward_ergo_with_cartridge(
                self.core, mx.array([ans_ids], dtype=mx.int32), self.graft_q,
                mode="router_moe", top_k_graft=self.top_k_graft, gamma=self.cart_gamma, graft_scale=gs,
                cartridge=self.cart, cache=cache, record_router_mass=inj_m,
            )
            mx.eval(lg_i)
            recent.append(score_alu_router_cone(inj_m / max(len(ans_ids), 1)))
            lock_digits, just_inj = ans_s.strip()[-1].isdigit(), True
            return lg_i

        if use_alu and prompt_sc >= self.tau_alu:
            res0 = try_eval_math_trigger(prompt)
            if res0 is not None:
                lg = _inject(res0[0], res0[1], prompt_sc)

        nxt = _pick(lg[0, -1], lock_digits); lock_digits = False
        while len(gen_ids) < max_new:
            if nxt == 1:
                break
            gen_ids.append(nxt)
            piece = self.tok.decode([nxt])
            cur = self.tok.decode(gen_ids)
            if any(s in cur for s in stop_seqs):
                break
            if on_token is not None:
                on_token(piece)
            if stop_nl and "\n" in piece and len(gen_ids) >= 2:
                break
            step_m = np.zeros((63, 256), dtype=np.float64)
            lg, cache, _ = forward_ergo_with_cartridge(
                self.core, mx.array([[nxt]], dtype=mx.int32), self.graft_q,
                mode="router_moe", top_k_graft=self.top_k_graft, gamma=self.cart_gamma, graft_scale=gs,
                cartridge=self.cart, cache=cache, record_router_mass=step_m,
            )
            mx.eval(lg)
            recent.append(score_alu_router_cone(step_m))
            gate_sc = max(prompt_sc, max(recent[-4:]))
            if use_alu and (not just_inj) and gate_sc >= self.tau_alu and (("=" in piece) or piece.strip().lower() == "is"):
                res = try_eval_math_trigger(prompt + cur)
                if res is not None:
                    lg = _inject(res[0], res[1], gate_sc)
                    nxt = _pick(lg[0, -1], lock_digits); lock_digits = False
                    continue
            just_inj = False
            nxt = _pick(lg[0, -1], False)

        dt = time.perf_counter() - t0
        text = self.tok.decode(gen_ids)
        for s in stop_seqs:
            if s in text:
                text = text.split(s, 1)[0]
        return {
            "text": text, "tokens": len(gen_ids), "tok_s": round(len(gen_ids) / max(dt, 1e-6), 2),
            "prompt_alu_score": round(prompt_sc, 4), "n_triggers": len(triggers), "triggers": triggers,
            "mounted_carts": list(self.mounted_specs), "active_gb": self.active_ram_gb(),
        }
