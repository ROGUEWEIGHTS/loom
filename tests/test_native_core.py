# Depends on: __future__, json, tempfile, unittest, pathlib, numpy, loom.cli, loom.native.
# Provides: Fast pure-CPU unit tests for `loom.native.{bundle,router,adaptive_halt}` and `loom native` CLI subcommand wiring (zero MLX/GPU required).
"""Pure-CPU unit tests for Loom native custom looped Core OS modules."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from loom.cli import build_parser
from loom.native import (
    AdaptiveHaltConfig,
    CartridgeEnergyBaseline,
    NativeCartridgeRouter,
    check_single_token_halt,
    discover_native_cartridges,
    fit_energy_baseline,
    resolve_native_bundle,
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

        ap = build_parser()
        ns = ap.parse_args(["native", "generate", "--model", "bundle_dir", "--prompt", "Hello", "--adaptive-halt", "--mount-all"])
        self.assertEqual(ns.native_cmd, "generate")
        self.assertTrue(ns.adaptive_halt)
        self.assertTrue(ns.mount_all)
        self.assertAlmostEqual(ns.surge_threshold, 0.25)


if __name__ == "__main__":
    unittest.main()
