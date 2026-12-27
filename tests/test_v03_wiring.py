# Depends on: __future__, json, pathlib, struct, tempfile, unittest, numpy, loom.cli, loom.pack.{bridge,fast_pack,schema}, loom.runtime.arch.
# Provides: Pure-CPU tests for v0.3 wiring: multi-donor `detect_core_arch` (Qwen4 vs Qwen3.5-397B), pure-CPU `pack_cartridge_pread` strict validation, `compress_loomkey_svd` FP16/FP32 round-trip + `load_loomkey` parity, and new CLI subcommands (`compress-key`, `pack-cart --fast-pread`, `serve --donor-dir`).
"""Pure-CPU tests for Loom v0.3 architecture detection, fast pread packing, SVD keys, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from loom.cli import build_parser
from loom.pack.bridge import compress_loomkey_svd
from loom.pack.fast_pack import pack_cartridge_pread
from loom.pack.schema import load_loomkey, save_loomkey, validate_package
from loom.runtime.arch import detect_core_arch
from loom.runtime.catalog import HOST_SPECS
from loom.runtime.coprocessor import _eos_id_set, _host_layers


def _write_sf(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    hdr: dict[str, dict[str, object]] = {}
    blobs: list[bytes] = []
    cur = 0
    for k, (arr, dt) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        hdr[k] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [cur, cur + len(raw)]}
        blobs.append(raw)
        cur += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


class TestV03Wiring(unittest.TestCase):
    def test_detect_core_arch_qwen4_and_qwen35(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q4 = root / "LoomCore-qwen4"
            q4.mkdir()
            (q4 / "config.json").write_text(json.dumps({
                "text_config": {"model_type": "qwen4_exp", "num_hidden_layers": 40, "num_experts": 256, "hc_count": 4, "hidden_size": 2048}
            }))
            s4 = detect_core_arch(q4)
            self.assertEqual(s4.arch, "qwen4")
            self.assertEqual((s4.layer_start, s4.num_moe_layers, s4.num_experts), (4, 36, 256))

            q35 = root / "LoomCore-Qwen3.5-397B"
            q35.mkdir()
            (q35 / "config.json").write_text(json.dumps({
                "text_config": {"model_type": "qwen3_5_moe", "num_hidden_layers": 60, "num_experts": 512, "num_experts_per_tok": 10, "hidden_size": 4096}
            }))
            s35 = detect_core_arch(q35)
            self.assertEqual(s35.arch, "qwen35")
            self.assertEqual((s35.layer_start, s35.num_moe_layers, s35.num_experts, s35.top_k), (4, 56, 512, 10))

    def test_pack_cartridge_pread_pure_cpu_and_strict_schema(self) -> None:
        rng = np.random.default_rng(13)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            donor = root / "donor"
            donor.mkdir()
            (donor / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}))
            st: dict[str, tuple[np.ndarray, str]] = {}
            wmap: dict[str, str] = {}
            for proj in ("gate_proj", "up_proj", "down_proj"):
                for attr, arr, dt in (
                    ("weight", rng.integers(0, 2**32 - 1, size=(8, 4, 2), dtype=np.uint32), "U32"),
                    ("scales", rng.integers(0, 65535, size=(8, 4, 1), dtype=np.uint16), "BF16"),
                    ("biases", rng.integers(0, 65535, size=(8, 4, 1), dtype=np.uint16), "BF16"),
                ):
                    k = f"language_model.model.layers.4.mlp.switch_mlp.{proj}.{attr}"
                    st[k] = (arr, dt)
                    wmap[k] = "model-00001.safetensors"
            _write_sf(donor / "model-00001.safetensors", st)
            (donor / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))

            man_in = {
                "domain_id": "test_domain",
                "discovery_mechanism": "static_scry_3d_dc",
                "expert_map": {"4": [1, 3, 5]},
                "control_map": {"4": [0, 2, 4]},
            }
            out_cart = root / "test_domain.loomcart"
            sealed = pack_cartridge_pread(donor, man_in, out_cart)
            self.assertTrue(sealed["weights_included"])
            self.assertEqual(sealed["pruning"]["k_kept"], 3)
            self.assertEqual(sealed["discovery_mechanism"], "static_scry_3d_dc")
            v = validate_package(out_cart, strict_mechanism=True)
            self.assertEqual(v["domain_id"], "test_domain")

            # Legacy misleading mechanism must be hard-rejected
            bad_man = {**man_in, "discovery_mechanism": "dual_phase_scry"}
            with self.assertRaises(ValueError):
                pack_cartridge_pread(donor, bad_man, root / "bad.loomcart")

    def test_compress_loomkey_svd_roundtrip_and_parity(self) -> None:
        rng = np.random.default_rng(23)
        u_true = rng.standard_normal((24, 5))
        v_true = rng.standard_normal((5, 16))
        w_true = (u_true @ v_true).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_k = root / "raw.loomkey"
            svd_k = root / "svd.loomkey"
            save_loomkey(
                raw_k,
                mode="split_bus",
                host={"d_in": 24, "tap_layers": [0, 4]},
                donor={"d_model": 16, "cut_layer": 4},
                calibration={"n_aligned_pairs": 100},
                fit_metrics={"mean_val_r2": 0.9},
                W_key=w_true,
                bus_names=["s0"],
                per_bus_lam={"s0": 1.0},
                dtype="float32",
            )
            m_svd = compress_loomkey_svd(raw_k, svd_k, rank=5, dtype="float16")
            self.assertGreater(m_svd["svd_compression"]["energy_retained"], 0.99999)
            _, arrs = load_loomkey(svd_k, preserve_compact=False, verify_sha=True)
            self.assertIn("U_r", arrs)
            self.assertIn("Vt_r", arrs)
            self.assertIn("W_key", arrs)
            np.testing.assert_allclose(arrs["W_key"], w_true, rtol=3e-3, atol=5e-3)

    def test_v03_cli_flags_parse(self) -> None:
        ap = build_parser()
        a1 = ap.parse_args(["compress-key", "--in-key", "a.loomkey", "--out-key", "b.loomkey", "--rank", "600"])
        self.assertEqual(a1.rank, 600)
        a2 = ap.parse_args(["pack-cart", "--donor-dir", "d", "--manifest", "m.json", "--out-dir", "o", "--fast-pread"])
        self.assertTrue(a2.fast_pread)
        a3 = ap.parse_args(["serve", "--donor-dir", "d", "--budget-k", "1024", "--svd-rank", "600", "--native"])
        self.assertEqual((a3.budget_k, a3.svd_rank, a3.native), (1024, 600, True))
        a4 = ap.parse_args(["serve", "--host-model", "qwen35_4b", "--coprocessor"])
        self.assertEqual((a4.host_model, a4.coprocessor), ("qwen35_4b", True))
        a5 = ap.parse_args(["serve", "--coprocessor"])
        self.assertIsNone(a5.host_model)
        self.assertIsNone(a5.max_active)
        self.assertIn("qwen35_4b", HOST_SPECS)

        class _FakeTok:
            eos_token_id = [248046, 248044]

            def convert_tokens_to_ids(self, s: str) -> int:
                return 248046 if s == "<|im_end|>" else -1

        self.assertEqual(_eos_id_set(_FakeTok()), {248044, 248046})

        class _LM:
            layers = ["l0", "l1"]

        class _Wrap:
            language_model = _LM()

        class _Model:
            model = _Wrap()

        self.assertEqual(_host_layers(_Model()), ["l0", "l1"])


if __name__ == "__main__":
    unittest.main()
