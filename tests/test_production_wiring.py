# Depends on: contextlib, io, json, pathlib, struct, tempfile, unittest, numpy, safetensors.numpy, loom.{cli,pack,runtime}.
# Provides: Production wiring unit tests for CartridgePager isotypical_beta routing, lossless Isogeny Bridge delta packing & dependency round-trip, and `loom discover base-glue --hodge-hole-fill` CLI integration.
"""Integration tests for production wiring of isotypical routing, Hodge hole-fill, and isogeny deltas."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load_file, save_file

from loom.cli import build_parser
from loom.pack.fast_pack import pack_cartridge_pread
from loom.pack.isogeny_delta import pack_isogeny_bridge_deltas, stackability_report_for_domains
from loom.pack.schema import SCHEMA_VERSION, sha256_file, validate_package
from loom.runtime.nvme_store import RawSafetensorsExpertStore
from loom.runtime.pager import CartridgeEntry, CartridgeLibraryIndex, CartridgePager


def _make_mock_cart(root: Path, dom: str, expert_map: dict[int, list[int]]) -> Path:
    cdir = root / f"{dom}.loomcart"
    cdir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for li, eids in expert_map.items():
        n = len(eids)
        # Distinct deterministic payloads per (layer, expert_id)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            vals = np.stack([np.full((16, 16), float(li * 100 + e), dtype=np.float32) for e in eids], axis=0)
            tensors[f"L{li}_{proj}_weight"] = vals
            tensors[f"L{li}_{proj}_scales"] = np.ones((n, 16, 1), dtype=np.float32)
            tensors[f"L{li}_{proj}_biases"] = np.zeros((n, 16, 1), dtype=np.float32)
    sf = cdir / "experts.safetensors"
    save_file(tensors, str(sf))
    man = {
        "schema_version": SCHEMA_VERSION,
        "kind": "loomcart",
        "domain_id": dom,
        "discovery_mechanism": "static_scry_3d_dc",
        "donor": {"model_id": "mock"},
        "routing_policy": "zero_masked",
        "expert_quantization": {"bits": 4, "group_size": 64},
        "weights_included": True,
        "pruning": {"discovery_mechanism": "static_scry_3d_dc", "k_kept": sum(len(v) for v in expert_map.values())},
        "expert_map": {str(k): v for k, v in expert_map.items()},
        "control_map": {},
        "leakage_audit": {"probe_eval_overlap": 0},
        "files": {"experts.safetensors": {"sha256": sha256_file(sf), "bytes": int(sf.stat().st_size)}},
    }
    (cdir / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return cdir


class TestProductionWiring(unittest.TestCase):
    def test_pager_isotypical_beta_separates_siblings(self) -> None:
        # Arabic has 4 shared slots (0..3) + 4 extra slots (4..7); Swahili has the 4 shared slots (0..3) + 2 unique (12,13).
        # Query hits shared slots + Arabic's 4..7 weakly while spiking Swahili's unique 12..13:
        # baseline IDF (isotypical_beta=0) picks Arabic; isotypical_beta=1.0 suppresses shared sibling overlap and picks Swahili.
        entries = [
            CartridgeEntry("arabic_vocab", None, {0: (0, 1, 2, 3, 4, 5, 6, 7)}),
            CartridgeEntry("swahili_vocab", None, {0: (0, 1, 2, 3, 12, 13)}),
            CartridgeEntry("finnish_vocab", None, {0: (0, 1, 2, 3, 14, 15)}),
            CartridgeEntry("elder_runes", None, {0: (18, 19)}),
        ]
        idx = CartridgeLibraryIndex(entries, layer_start=0, num_layers=1, num_experts=20)
        m = np.zeros(20, dtype=np.float32)
        m[0:4] = 0.08
        m[4:8] = 0.09
        m[12:14] = 0.14
        m[18:20] = 0.01  # nonzero decoy noise
        p_base = CartridgePager(idx, max_active=1, mount_threshold=0.01, isotypical_beta=0.0)
        p_iso = CartridgePager(idx, max_active=1, mount_threshold=0.01, isotypical_beta=1.0)
        self.assertEqual(p_base.observe(m, is_prefill=True).active_domains, ("arabic_vocab",))
        self.assertEqual(p_iso.observe(m, is_prefill=True).active_domains, ("swahili_vocab",))

    def test_pack_isogeny_bridge_deltas_roundtrip_and_savings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c1 = _make_mock_cart(root / "src", "swahili", {4: [0, 1, 2, 3, 10]})
            c2 = _make_mock_cart(root / "src", "finnish", {4: [0, 1, 2, 3, 11]})
            c3 = _make_mock_cart(root / "src", "arabic", {4: [0, 1, 2, 3, 12]})
            out = root / "out"
            rep = pack_isogeny_bridge_deltas([c1, c2, c3], out, bridge_name="langs_bridge.loomcart")
            self.assertEqual(rep["base_k"], 4)
            self.assertGreater(rep["byte_savings_pct"], 30.0)
            self.assertEqual(rep["resolved_load_entries"], 4)  # 1 bridge + 3 deltas

            # Verify bit-exact tensor roundtrip by reconstructing swahili from bridge + delta
            b_man = json.loads((out / "langs_bridge.loomcart" / "manifest.json").read_text())
            d_man = json.loads((out / "swahili.loomcart" / "manifest.json").read_text())
            b_t = load_file(str(out / "langs_bridge.loomcart" / "experts.safetensors"))
            d_t = load_file(str(out / "swahili.loomcart" / "experts.safetensors"))
            by_id = {e: b_t["L4_gate_proj_weight"][i] for i, e in enumerate(b_man["expert_map"]["4"])}
            by_id.update({e: d_t["L4_gate_proj_weight"][i] for i, e in enumerate(d_man["expert_map"]["4"])})
            self.assertEqual(sorted(by_id.keys()), [0, 1, 2, 3, 10])
            for e in (0, 1, 2, 3, 10):
                np.testing.assert_array_equal(by_id[e], np.full((16, 16), float(400 + e), dtype=np.float32))

            reg_mock = {"names": ["a", "b"], "gram_matrix": np.array([[1.0, 0.05], [0.05, 1.0]])}
            st = stackability_report_for_domains(reg_mock, ["a", "b"])
            self.assertEqual(st["stackability_tier"], "clean")

    def test_cli_discover_base_glue_hodge_hole_fill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            n_l, n_e, k = 4, 8, 4
            n_tot = n_l * n_e
            rng = np.random.default_rng(12)
            fwd_idx = rng.integers(0, n_tot, size=(n_tot, k), dtype=np.int32)
            bwd_idx = rng.integers(0, n_tot, size=(n_tot, k), dtype=np.int32)
            fwd_val = rng.uniform(0.1, 1.0, size=(n_tot, k)).astype(np.float32)
            bwd_val = rng.uniform(0.1, 1.0, size=(n_tot, k)).astype(np.float32)
            sg_p = root / "sparse.npz"
            np.savez(
                sg_p,
                out_rw=rng.uniform(0.0, 1.0, size=n_tot).astype(np.float32),
                out_cf=rng.uniform(0.0, 1.0, size=n_tot).astype(np.float32),
                fwd_idx=fwd_idx, fwd_val=fwd_val, bwd_idx=bwd_idx, bwd_val=bwd_val,
            )
            out_m = root / "glue_hodge.json"
            parser = build_parser()
            args = parser.parse_args([
                "discover", "base-glue",
                "--sparse-graph", str(sg_p),
                "--hodge-hole-fill",
                "--n-layers", str(n_l),
                "--n-experts", str(n_e),
                "--layer-start", "4",
                "--k-total", "12",
                "--out-manifest", str(out_m),
            ])
            with redirect_stdout(io.StringIO()):
                args.func(args)
            man = json.loads(out_m.read_text())
            self.assertEqual(man["discovery_mechanism"], "static_scry_3d_dc")
            self.assertTrue(man["pruning"]["hodge_hole_fill"])
            self.assertEqual(man["pruning"]["k_kept"], 12)
            self.assertEqual(sum(len(v) for v in man["expert_map"].values()), 12)
            for l_str, eids in man["expert_map"].items():
                self.assertTrue(set(eids).isdisjoint(man["control_map"][l_str]))
            self.assertTrue(np.isfinite(man["pruning"]["chi_gain"]))
            self.assertTrue(np.isfinite(man["pruning"]["riemann_roch_chi"]))
            self.assertGreaterEqual(man["pruning"]["betti0"], 1)

            # Missing both --atlas and --sparse-graph must raise ValueError cleanly
            bad_args = parser.parse_args(["discover", "base-glue", "--out-manifest", str(root / "bad.json")])
            with self.assertRaises(ValueError):
                bad_args.func(bad_args)

    def test_fused_bf16_pread_and_pack_cartridge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            donor = root / "mock_bf16_donor"
            donor.mkdir()
            (donor / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "num_experts": 4}))
            # Build minimal fused HF BF16 safetensors shard (gate_up_proj [4, 16, 8], down_proj [4, 8, 8])
            gu_key = "model.language_model.layers.4.mlp.experts.gate_up_proj"
            dn_key = "model.language_model.layers.4.mlp.experts.down_proj"
            gu_u16 = np.arange(4 * 16 * 8, dtype=np.uint16).reshape(4, 16, 8)
            dn_u16 = (np.arange(4 * 8 * 8, dtype=np.uint16) + 1000).reshape(4, 8, 8)
            gu_bytes, dn_bytes = gu_u16.tobytes(), dn_u16.tobytes()
            hdr = json.dumps({
                gu_key: {"dtype": "BF16", "shape": [4, 16, 8], "data_offsets": [0, len(gu_bytes)]},
                dn_key: {"dtype": "BF16", "shape": [4, 8, 8], "data_offsets": [len(gu_bytes), len(gu_bytes) + len(dn_bytes)]},
            }).encode("utf-8")
            shard = donor / "model-00001-of-00001.safetensors"
            shard.write_bytes(struct.pack("<Q", len(hdr)) + hdr + gu_bytes + dn_bytes)
            (donor / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {gu_key: shard.name, dn_key: shard.name}})
            )

            with RawSafetensorsExpertStore(donor) as store:
                packed, _stats = store.read_expert_map({4: [1, 3]})
            layer4 = packed[4]
            self.assertEqual(set(layer4.keys()), {"gate_proj", "up_proj", "down_proj"})
            self.assertEqual(set(layer4["gate_proj"].keys()), {"weight"})
            g_arr, g_dt = layer4["gate_proj"]["weight"]
            u_arr, u_dt = layer4["up_proj"]["weight"]
            self.assertEqual(g_dt, "BF16")
            self.assertEqual(u_dt, "BF16")
            self.assertEqual(g_arr.shape, (2, 8, 8))
            np.testing.assert_array_equal(g_arr, gu_u16[[1, 3], :8, :])
            np.testing.assert_array_equal(u_arr, gu_u16[[1, 3], 8:, :])

            out_cart = root / "bf16_test.loomcart"
            pack_cartridge_pread(
                donor,
                {
                    "domain_id": "bf16_test",
                    "discovery_mechanism": "static_scry_3d_dc",
                    "routing_policy": "shrinkage_renorm",
                    "donor": {"model_id": "mock_bf16_donor"},
                    "expert_map": {"4": [1, 3]},
                },
                out_cart,
            )
            man = json.loads((out_cart / "manifest.json").read_text())
            self.assertEqual(man["expert_quantization"], {"bits": 16, "group_size": 0, "mode": "bf16"})
            man_v = validate_package(out_cart, strict_mechanism=True)
            self.assertEqual(man_v["expert_quantization"], {"bits": 16, "group_size": 0, "mode": "bf16"})

    def test_size_normalized_auto_k_scoring(self) -> None:
        entries = [
            CartridgeEntry("compact_k2", None, {0: (0, 1)}),
            CartridgeEntry("broad_k8", None, {0: (2, 3, 4, 5, 6, 7, 8, 9)}),
        ]
        idx = CartridgeLibraryIndex(entries, layer_start=0, num_layers=1, num_experts=12)
        m = np.zeros(12, dtype=np.float32)
        m[0:2] = 0.20  # compact total = 0.40
        m[2:10] = 0.05  # broad total = 0.40 (smeared across 4x as many experts)
        cands = idx.score_router_mass(m, idf_alpha=0.70, isotypical_beta=0.0)
        self.assertEqual(cands[0].domain_id, "compact_k2")


if __name__ == "__main__":
    unittest.main()
