# Depends on: json, pathlib, tempfile, unittest, numpy, safetensors.numpy, loom.{cli,pack,runtime}.
# Provides: Production wiring unit tests for CartridgePager isotypical_beta routing, lossless Isogeny Bridge delta packing & dependency round-trip, and `loom discover base-glue --hodge-hole-fill` CLI integration.
"""Integration tests for production wiring of isotypical routing, Hodge hole-fill, and isogeny deltas."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from loom.cli import build_parser
from loom.pack.isogeny_delta import pack_isogeny_bridge_deltas, stackability_report_for_domains
from loom.pack.schema import SCHEMA_VERSION, sha256_file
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
        entries = [
            CartridgeEntry("arabic_vocab", None, {0: tuple(range(10)) + (10, 11)}),
            CartridgeEntry("swahili_vocab", None, {0: tuple(range(10)) + (12, 13)}),
            CartridgeEntry("finnish_vocab", None, {0: tuple(range(10)) + (14, 15)}),
            CartridgeEntry("elder_runes", None, {0: (18, 19)}),
        ]
        idx = CartridgeLibraryIndex(entries, layer_start=0, num_layers=1, num_experts=20)
        pager = CartridgePager(idx, max_active=1, mount_threshold=0.01, isotypical_beta=1.0)
        m = np.zeros(20, dtype=np.float32)
        m[:10] = 0.05
        m[12:14] = 0.30
        dec = pager.observe(m, is_prefill=True)
        self.assertEqual(dec.active_domains, ("swahili_vocab",))

    def test_pack_isogeny_bridge_deltas_roundtrip_and_savings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c1 = _make_mock_cart(root / "src", "swahili", {4: [0, 1, 2, 3, 10]})
            c2 = _make_mock_cart(root / "src", "finnish", {4: [0, 1, 2, 3, 11]})
            c3 = _make_mock_cart(root / "src", "arabic", {4: [0, 1, 2, 3, 12]})
            rep = pack_isogeny_bridge_deltas([c1, c2, c3], root / "out", bridge_name="langs_bridge.loomcart")
            self.assertEqual(rep["base_k"], 4)
            self.assertGreater(rep["byte_savings_pct"], 30.0)
            self.assertEqual(rep["resolved_load_entries"], 4)  # 1 bridge + 3 deltas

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
            args.func(args)
            man = json.loads(out_m.read_text())
            self.assertTrue(man["pruning"]["hodge_hole_fill"])
            self.assertEqual(man["pruning"]["k_kept"], 12)


if __name__ == "__main__":
    unittest.main()
