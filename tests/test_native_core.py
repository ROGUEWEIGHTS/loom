# Depends on: __future__, json, tempfile, unittest, pathlib, numpy, loom.cli, loom.native.
# Provides: Fast pure-CPU unit tests for `loom.native.{bundle,router,adaptive_halt}` and `loom native` CLI subcommand wiring (zero MLX/GPU required).
"""Pure-CPU unit tests for Loom native custom looped Core OS modules."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from unittest.mock import patch

from loom.cli import build_parser
from loom.native import (
    AdaptiveHaltConfig,
    CartridgeEnergyBaseline,
    NativeCartridgeRouter,
    check_confidence_halt_step,
    check_single_token_halt,
    default_native_model_dir,
    discover_native_cartridges,
    fit_energy_baseline,
    pull_native_model,
    resolve_native_bundle,
    resolve_native_model_spec,
    score_energy_surge,
    select_active_cartridges,
    validate_native_bundle,
    vectorized_halt_step,
    write_native_bundle_manifest,
)


class TestNativeCorePureCPU(unittest.TestCase):
    def test_weber_fechner_router_and_outlier_resistance(self) -> None:
        base = fit_energy_baseline([np.array([500.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float32)])
        self.assertAlmostEqual(base.mean, 2.0, places=4)
        self.assertAlmostEqual(score_energy_surge(np.array([999.0, 2.0, 2.0], dtype=np.float32), base), 0.0, places=5)
        self.assertAlmostEqual(
            score_energy_surge(np.array([999.0, 12.0, 12.0], dtype=np.float32), base),
            float(np.log1p(5.0)),
            places=4,
        )

        # Single-token suffix outlier must lose to multi-token genuine domain firing
        spurious = np.array([50.0, 2.0, 2.0, 2.0, 2.0, 180.0], dtype=np.float32)
        genuine = np.array([50.0, 2.0, 60.0, 45.0, 35.0, 40.0], dtype=np.float32)
        s_sp = score_energy_surge(spurious, CartridgeEnergyBaseline(mean=2.0, p95=6.0))
        s_ge = score_energy_surge(genuine, CartridgeEnergyBaseline(mean=2.4, p95=9.8))
        self.assertGreater(s_ge, s_sp)

        r = NativeCartridgeRouter(max_active=1, surge_threshold=0.25)
        r.baselines["welsh"] = CartridgeEnergyBaseline(mean=2.4, p95=9.8)
        r.baselines["tarot"] = CartridgeEnergyBaseline(mean=2.0, p95=6.0)
        dec = r.route_from_energies({"welsh": genuine, "tarot": spurious})
        self.assertEqual(dec.active_names, ("welsh",))
        self.assertEqual(select_active_cartridges({"a": 0.05, "b": 0.10}, surge_threshold=0.25).active_names, ())

        # Pinned driver (e.g. chat_instruct) stays always-active alongside routed domain cart
        rp = NativeCartridgeRouter(max_active=1, surge_threshold=0.25, pinned=("chat_instruct",))
        rp.baselines["chat_instruct"] = CartridgeEnergyBaseline(mean=2.0, p95=6.0)
        rp.baselines["welsh"] = CartridgeEnergyBaseline(mean=2.4, p95=9.8)
        rp.baselines["tarot"] = CartridgeEnergyBaseline(mean=2.0, p95=6.0)
        dec_pin = rp.route_from_energies({"chat_instruct": spurious, "welsh": genuine, "tarot": spurious})
        self.assertEqual(dec_pin.active_names, ("chat_instruct", "welsh"))

        # Short-prompt statistical guard: 1-token BOS spike returns 0.0 and <min_non_bos_tokens abstains (keeping pinned chat)
        self.assertEqual(score_energy_surge(np.array([999.0], dtype=np.float32), base), 0.0)
        short_1tok = np.array([999.0], dtype=np.float32)
        short_4tok = np.array([50.0, 60.0, 55.0, 50.0], dtype=np.float32)
        self.assertEqual(rp.route_from_energies({"chat_instruct": short_1tok, "welsh": short_1tok}).active_names, ("chat_instruct",))
        self.assertEqual(rp.route_from_energies({"chat_instruct": short_4tok, "welsh": short_4tok}).active_names, ("chat_instruct",))
        self.assertEqual(r.route_from_energies({"welsh": short_1tok, "tarot": short_4tok}).active_names, ())

    def test_self_confidence_halt_step(self) -> None:
        cfg = AdaptiveHaltConfig(k_min=2, k_max=6, halt_mode="self_confidence", pmax_thr=0.5, stable_steps=2)
        counts = np.zeros(2, dtype=np.int32)
        sh1, counts = check_confidence_halt_step(np.array([10, 20]), np.array([0.8, 0.9]), None, counts, cfg, k_cur=1)
        self.assertEqual(list(sh1), [False, False])
        sh2, counts = check_confidence_halt_step(np.array([10, 21]), np.array([0.8, 0.9]), np.array([10, 20]), counts, cfg, k_cur=2)
        self.assertEqual(list(sh2), [True, False])
        self.assertEqual(list(counts), [2, 1])

    def test_canonical_loop_height_adaptive_halt(self) -> None:
        cfg = AdaptiveHaltConfig(k_min=2, k_max=8, halt_rel_tol=0.06)
        # Geometrically contracting trajectory gamma=0.25 halts cleanly by k=2..3
        h_star = np.array([1.0, -2.0, 3.0, 0.5], dtype=np.float64)
        d0 = np.array([4.0, 0.0, 0.0, 0.0], dtype=np.float64)
        traj = np.stack([h_star + (0.25 ** k) * d0 for k in range(5)], axis=0)
        sh, rel, gam = check_single_token_halt(traj, cfg)
        self.assertTrue(sh)
        self.assertLessEqual(rel, cfg.halt_rel_tol)
        self.assertAlmostEqual(gam, 0.25, places=3)

        # Diverging trajectory never halts
        div = np.stack([h_star + (1.4 ** k) * d0 for k in range(5)], axis=0)
        sh_arr, _, _ = vectorized_halt_step(np.stack([traj, div], axis=1), cfg)
        self.assertEqual(list(sh_arr), [True, False])

        # Slow near-unit contraction (g_est >= 0.98) suppresses extrapolation and must NOT false-halt
        cfg_slow = AdaptiveHaltConfig(k_min=2, k_max=8, halt_rel_tol=0.06, max_gamma=0.995)
        slow = np.array([[0.0], [1.0], [1.99]], dtype=np.float64)
        sh_slow, _, _ = check_single_token_halt(slow, cfg_slow)
        self.assertFalse(sh_slow)

    def test_native_bundle_manifest_roundtrip_and_cli_wiring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "Loom-Core-150M-v1"
            (root / "cartridges").mkdir(parents=True)
            (root / "weights_fp32.safetensors").write_bytes(b"stub-fp32-weights")
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            (root / "config.json").write_text(json.dumps({"d_model": 1024, "core_layers": 3}), encoding="utf-8")
            (root / "cartridges" / "cart_welsh_wf2_folded.safetensors").write_bytes(b"stub-cart")

            man = write_native_bundle_manifest(
                root, model_id="RogueWeights/Loom-Core-150M-v1", arch_config={"d_model": 1024, "core_layers": 3},
            )
            self.assertEqual(man["cartridges"], ["welsh_wf2"])
            val = validate_native_bundle(root, verify_sha=True)
            self.assertEqual(val["model_id"], "RogueWeights/Loom-Core-150M-v1")

            info = resolve_native_bundle(root)
            self.assertEqual(info["weights_path"], root / "weights_fp32.safetensors")
            self.assertEqual(info["tokenizer_path"], root / "tokenizer.json")
            self.assertEqual(sorted(discover_native_cartridges(info["cart_dir"]).keys()), ["welsh_wf2"])

            # Corrupting a file must fail SHA-256 verification
            (root / "tokenizer.json").write_text('{"tampered": true}', encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_native_bundle(root, verify_sha=True)

            # `loom native inspect --verify` must fail closed if manifest.json is missing
            (root / "manifest.json").unlink()
            from loom.native.cli import _cmd_native_inspect
            ns_insp = build_parser().parse_args(["native", "inspect", str(root), "--verify"])
            with self.assertRaises(FileNotFoundError):
                _cmd_native_inspect(ns_insp)

        ap = build_parser()
        ns = ap.parse_args(["native", "generate", "--pull", "--json", "--prompt", "Hello", "--adaptive-halt", "--mount-all", "--chat", "--cart-alpha", "0.5"])
        self.assertEqual(ns.native_cmd, "generate")
        self.assertEqual(ns.model, "Loom-Core-350M-v1.5")
        self.assertEqual(ns.halt_mode, "self_confidence")
        self.assertAlmostEqual(ns.cart_alpha, 0.5)
        self.assertTrue(ns.pull)
        self.assertTrue(ns.json)
        self.assertTrue(ns.adaptive_halt)
        self.assertTrue(ns.mount_all)
        self.assertTrue(ns.chat)
        self.assertAlmostEqual(ns.surge_threshold, 0.25)

        ns_m = ap.parse_args(["native", "generate", "--prompt", "Hi", "--mount", "q_stats_bal", "--mount", "e_rust_bal"])
        self.assertEqual(ns_m.mount, ["q_stats_bal", "e_rust_bal"])
        ns_m2 = ap.parse_args(["native", "generate", "--prompt", "Hi", "--mount", "q_stats_bal", "e_rust_bal"])
        self.assertEqual(ns_m2.mount, ["q_stats_bal", "e_rust_bal"])

        ns_pull = ap.parse_args(["pull", "--model", "Loom-Core-350M-v1.4", "--geoq4", "--json"])
        self.assertEqual(ns_pull.model, "Loom-Core-350M-v1.4")
        self.assertTrue(ns_pull.geoq4)
        self.assertTrue(ns_pull.json)

    def test_pull_native_model_aliases_and_geoq4_sha_verification(self) -> None:
        self.assertEqual(resolve_native_model_spec("Loom-Core-350M-v1.6"), ("Loom-Core-350M-v1.6", "RogueWeights/Loom-Core-350M-v1.6"))
        self.assertEqual(resolve_native_model_spec("v1.6"), ("Loom-Core-350M-v1.6", "RogueWeights/Loom-Core-350M-v1.6"))
        self.assertEqual(resolve_native_model_spec("Loom-Core-350M-v1.5"), ("Loom-Core-350M-v1.5", "RogueWeights/Loom-Core-350M-v1.5"))
        self.assertEqual(resolve_native_model_spec("v1.5"), ("Loom-Core-350M-v1.5", "RogueWeights/Loom-Core-350M-v1.5"))
        self.assertEqual(resolve_native_model_spec("350m"), ("Loom-Core-350M-v1.5", "RogueWeights/Loom-Core-350M-v1.5"))
        self.assertEqual(resolve_native_model_spec("Loom-Core-350M-v1.4"), ("Loom-Core-350M-v1.4", "RogueWeights/Loom-Core-350M-v1.4"))
        self.assertEqual(resolve_native_model_spec("v1.4"), ("Loom-Core-350M-v1.4", "RogueWeights/Loom-Core-350M-v1.4"))
        self.assertEqual(resolve_native_model_spec("Loom-Core-350M-v1.3"), ("Loom-Core-350M-v1.3", "RogueWeights/Loom-Core-350M-v1.3"))
        self.assertEqual(resolve_native_model_spec("v1.3"), ("Loom-Core-350M-v1.3", "RogueWeights/Loom-Core-350M-v1.3"))
        self.assertEqual(resolve_native_model_spec("Loom-Core-350M-v1.2"), ("Loom-Core-350M-v1.2", "RogueWeights/Loom-Core-350M-v1.2"))
        self.assertEqual(resolve_native_model_spec("v1.2"), ("Loom-Core-350M-v1.2", "RogueWeights/Loom-Core-350M-v1.2"))
        self.assertEqual(resolve_native_model_spec("Loom-Core-150M-v1"), ("Loom-Core-150M-v1", "RogueWeights/Loom-Core-150M-v1"))
        self.assertEqual(resolve_native_model_spec("150m"), ("Loom-Core-150M-v1", "RogueWeights/Loom-Core-150M-v1"))
        self.assertEqual(resolve_native_model_spec("CustomOrg/My-Loop-150M"), ("My-Loop-150M", "CustomOrg/My-Loop-150M"))

        with tempfile.TemporaryDirectory() as td:
            loom_home = Path(td)
            cdir = loom_home / "carts"
            cdir.mkdir()
            (cdir / "cart_alpha_folded.safetensors").write_bytes(b"a")
            (cdir / "chat_instruct.safetensors").write_bytes(b"b")
            (cdir / "chat_instruct.json").write_text('{"kind": "dense_balsort"}\n', encoding="utf-8")
            (cdir / "atlas16.safetensors").write_bytes(b"c")
            (cdir / "atlas16.json").write_text('{"kind": "shared_read_atlas"}\n', encoding="utf-8")
            (cdir / "weights_fp32.safetensors").write_bytes(b"d")
            (cdir / "ignored.safetensors").write_bytes(b"e")
            (cdir / "ignored.json").write_text('{"kind": "unknown"}\n', encoding="utf-8")
            from loom.native.bundle import discover_native_cartridges
            found = discover_native_cartridges(cdir)
            self.assertEqual(sorted(found.keys()), ["alpha", "atlas16", "chat_instruct"])
            seen_calls: list[dict] = []

            def _fake_snapshot(repo_id: str, local_dir: str, ignore_patterns=None):
                seen_calls.append({"repo_id": repo_id, "ignore": ignore_patterns})
                dst = Path(local_dir)
                (dst / "geoq4").mkdir(parents=True, exist_ok=True)
                (dst / "cartridges").mkdir(parents=True, exist_ok=True)
                (dst / "geoq4" / "weights_geoq4.safetensors").write_bytes(b"q4-bytes")
                (dst / "geoq4" / "config_geoq4.json").write_text("{}", encoding="utf-8")
                (dst / "tokenizer.json").write_text("{}", encoding="utf-8")
                (dst / "cartridges" / "cart_tarot_wf2_folded.safetensors").write_bytes(b"cart-bytes")
                if not ignore_patterns or "weights_fp32.safetensors" not in ignore_patterns:
                    (dst / "weights_fp32.safetensors").write_bytes(b"fp32-bytes")
                # Build manifest as if full bundle existed remotely, then drop fp32 if ignored
                if ignore_patterns and "weights_fp32.safetensors" in ignore_patterns:
                    (dst / "weights_fp32.safetensors").write_bytes(b"fp32-bytes")
                    write_native_bundle_manifest(dst, model_id=repo_id, arch_config={"d_model": 1024})
                    (dst / "weights_fp32.safetensors").unlink()
                else:
                    write_native_bundle_manifest(dst, model_id=repo_id, arch_config={"d_model": 1024})

            with patch("huggingface_hub.snapshot_download", side_effect=_fake_snapshot):
                dst_q4 = pull_native_model("150m", loom_dir=loom_home, geoq4_only=True, verify_sha=True)
                self.assertEqual(dst_q4, default_native_model_dir("Loom-Core-150M-v1", loom_dir=loom_home))
                self.assertEqual(seen_calls[-1]["repo_id"], "RogueWeights/Loom-Core-150M-v1")
                self.assertEqual(seen_calls[-1]["ignore"], ["weights_fp32.safetensors"])
                self.assertFalse((dst_q4 / "weights_fp32.safetensors").exists())
                self.assertTrue((dst_q4 / "geoq4" / "weights_geoq4.safetensors").is_file())


class TestNativeV14TinyMLX(unittest.TestCase):
    def test_v14_so2_kv_cache_adaptive_halt_and_geoq4_roundtrip(self) -> None:
        try:
            import mlx.core as mx
            from loom.native.blocks import VResLoopKVCacheMLX
            from loom.native.vresloop import LoomVResLoopMLX, VResLoopMLXConfig, export_geoq4, load_geoq4
        except Exception:
            self.skipTest("MLX not available")
        cfg = VResLoopMLXConfig(
            vocab_size=128, d_model=128, n_heads=4, n_kv_heads=2, core_layers=2,
            d_ff=256, d_ff_core=256, max_len=64, v13_block_v0=True, n_v13_blocks=2,
            nope_gram_w=3, use_v14_so2=True,
        )
        m = LoomVResLoopMLX(cfg)
        self.assertAlmostEqual(m.prelude[1].attn.nope_tap.max_gain, 1.0, places=6)
        m.prelude[1].attn.nope_tap.nope_tap_q = mx.full(m.prelude[1].attn.nope_tap.nope_tap_q.shape, 0.4, dtype=mx.float32)
        m.prelude[1].attn.nope_tap.nope_tap_k = mx.full(m.prelude[1].attn.nope_tap.nope_tap_k.shape, 0.3, dtype=mx.float32)
        ids = mx.array([[1, 5, 9, 13, 17, 21]], dtype=mx.int32)
        with mx.stream(mx.cpu):
            full = m(ids, k_loops=4)
            cache = VResLoopKVCacheMLX(n_core=2, k_loops=4)
            p0 = m(ids[:, :4], k_loops=4, cache=cache)
            p1 = m(ids[:, 4:5], k_loops=4, cache=cache)
            p2 = m(ids[:, 5:6], k_loops=4, cache=cache)
            inc = mx.concatenate([p0, p1, p2], axis=1)
            mx.eval(full, inc)
            self.assertLess(float(mx.max(mx.abs(full - inc)).item()), 1e-5)

            ah = AdaptiveHaltConfig(k_min=2, k_max=4, halt_mode="self_confidence", pmax_thr=0.01, stable_steps=1)
            cache_ah = VResLoopKVCacheMLX(n_core=2, k_loops=4)
            lg_ah0 = m(ids[:, :4], k_loops=4, cache=cache_ah, adaptive_halt=ah)
            lg_ah1 = m(ids[:, 4:5], k_loops=4, cache=cache_ah, adaptive_halt=ah)
            mx.eval(lg_ah0, lg_ah1)
            self.assertEqual(tuple(lg_ah1.shape), (1, 1, 128))

            with tempfile.TemporaryDirectory() as td:
                meta = export_geoq4(m, Path(td) / "geoq4")
                self.assertTrue(meta["geoq4"]["protect_exit"])
                m2 = load_geoq4(Path(td) / "geoq4")
                lg_q = m2(ids, k_loops=4)
                mx.eval(lg_q)
                self.assertEqual(tuple(lg_q.shape), (1, 6, 128))


if __name__ == "__main__":
    unittest.main()
