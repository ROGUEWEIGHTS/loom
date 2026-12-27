# Depends on: __future__, json, pathlib, tempfile, unittest, numpy, loom.pack.{schema,bridge,delta}.
# Provides: Pure-CPU unit tests for strict discovery_mechanism enum enforcement (rejecting dual_phase_scry), SHA-256 tamper detection, scaled FP16 .loomkey + cross-tokenizer alignment, and lossless Base-Glue/Delta round-trips.
"""Pure-CPU unit tests for `loom.pack` schema, bridge alignment, and lossless delta packing."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from loom.pack import (
    VALID_DISCOVERY_MECHANISMS,
    align_cross_tokenizer_passages,
    align_prompt_tokens_by_char,
    analyze_cartridge_overlap,
    convert_loomkey_fp16,
    fit_per_bus_platos_key,
    load_loomkey,
    merge_expert_maps,
    pack_base_and_delta_cartridges,
    resolve_delta_dependencies,
    save_loomkey,
    sha256_file,
    token_char_end_map,
    validate_discovery_mechanism,
    validate_package,
)
from loom.pack.delta import ATTRS, PROJS, _read_safetensors_header, _slice_safetensors_rows, _write_safetensors_raw


def _mk_synthetic_cart(
    root: Path,
    name: str,
    domain_id: str,
    emap: dict[int, list[int]],
    *,
    mechanism: str = "manifold_scry_3d",
    control_map: dict[int, list[int]] | None = None,
) -> Path:
    cdir = root / name
    cdir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    for li, eids in sorted(emap.items()):
        for p_idx, proj in enumerate(PROJS):
            w_rows = [np.full((4, 2), (li + 1) * 10000 + p_idx * 1000 + e, dtype=np.uint32) for e in eids]
            s_rows = [np.full((4, 1), (li * 100 + e) % 65535, dtype=np.uint16) for e in eids]
            b_rows = [np.full((4, 1), (li * 50 + e + 7) % 65535, dtype=np.uint16) for e in eids]
            tensors[f"L{li}_{proj}_weight"] = ("U32", [len(eids), 4, 2], np.stack(w_rows).tobytes())
            tensors[f"L{li}_{proj}_scales"] = ("BF16", [len(eids), 4, 1], np.stack(s_rows).tobytes())
            tensors[f"L{li}_{proj}_biases"] = ("BF16", [len(eids), 4, 1], np.stack(b_rows).tobytes())
    sf = cdir / "experts.safetensors"
    _write_safetensors_raw(sf, tensors)
    m = {
        "schema_version": "1.0",
        "kind": "loomcart",
        "domain_id": domain_id,
        "discovery_mechanism": mechanism,
        "donor": {"id": "qwen4_test", "cut_layer": 4},
        "routing_policy": "zero_masked",
        "expert_quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        "weights_included": True,
        "pruning": {"discovery_mechanism": mechanism, "k_kept": sum(len(v) for v in emap.values())},
        "expert_map": {str(k): v for k, v in emap.items()},
        "control_map": {str(k): v for k, v in (control_map or {}).items()},
        "leakage_audit": {"probe_eval_overlap": 0},
        "files": {"experts.safetensors": {"sha256": sha256_file(sf), "bytes": int(sf.stat().st_size)}},
    }
    (cdir / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    return cdir


def _read_rows(cdir: Path) -> dict[tuple[int, str, str, int], bytes]:
    m = json.loads((cdir / "manifest.json").read_text())
    sf = cdir / "experts.safetensors"
    hdr, dstart = _read_safetensors_header(sf)
    out: dict[tuple[int, str, str, int], bytes] = {}
    for l_str, eids in m["expert_map"].items():
        li = int(l_str)
        for proj in PROJS:
            for attr in ATTRS:
                tk = f"L{li}_{proj}_{attr}"
                if tk in hdr:
                    for pos, eid in enumerate(eids):
                        _, _, raw = _slice_safetensors_rows(sf, hdr, dstart, tk, [pos])
                        out[(li, proj, attr, int(eid))] = raw
    return out


class TestPackSchemaBridgeDelta(unittest.TestCase):
    def test_strict_discovery_mechanism_enum_and_tamper(self):
        for mech in VALID_DISCOVERY_MECHANISMS:
            self.assertEqual(validate_discovery_mechanism({"discovery_mechanism": mech}), mech)

        for bad in (
            {},
            {"discovery_mechanism": "dual_phase_scry"},
            {"discovery_mechanism": "static_scry_3d", "pruning": {"method": "dual_phase_scry"}},
            {"discovery_mechanism": "static_scry_3d", "pruning": {"discovery_mechanism": "manifold_scry_3d"}},
            {"discovery_mechanism": "made_up_heuristic"},
        ):
            with self.assertRaises(ValueError):
                validate_discovery_mechanism(bad)

        with tempfile.TemporaryDirectory() as td:
            cdir = _mk_synthetic_cart(Path(td), "ok.loomcart", "swahili", {4: [1, 2]}, mechanism="static_scry_3d_dc", control_map={4: [3, 4]})
            m = validate_package(cdir)
            self.assertEqual(m["discovery_mechanism"], "static_scry_3d_dc")

            # Multi-donor routing policies documented in SPEC.md must validate cleanly
            for pol in ("zero_masked", "renorm_if_hit", "kept_mass"):
                m_copy = json.loads((cdir / "manifest.json").read_text())
                m_copy["routing_policy"] = pol
                (cdir / "manifest.json").write_text(json.dumps(m_copy, indent=2) + "\n")
                self.assertEqual(validate_package(cdir)["routing_policy"], pol)

            # Tamper with binary payload -> SHA-256 mismatch
            sf = cdir / "experts.safetensors"
            data = bytearray(sf.read_bytes())
            data[-1] ^= 0xFF
            sf.write_bytes(bytes(data))
            with self.assertRaises(ValueError):
                validate_package(cdir)

    def test_validate_fail_closed_empty_files_and_path_traversal(self):
        from loom.pack.schema import validate_loomcore

        with tempfile.TemporaryDirectory() as td:
            cdir = _mk_synthetic_cart(Path(td), "ok.loomcart", "swahili", {4: [1]}, mechanism="static_scry_3d_dc")
            m = json.loads((cdir / "manifest.json").read_text())

            # weights_included=True with empty files dict must fail closed
            m_empty = dict(m, files={})
            (cdir / "manifest.json").write_text(json.dumps(m_empty) + "\n")
            with self.assertRaises(ValueError):
                validate_package(cdir)

            # Path traversal in files map must be rejected
            outside = Path(td) / "outside.safetensors"
            outside.write_bytes(b"outside")
            m_trav = dict(m, files={"../outside.safetensors": {"sha256": sha256_file(outside), "bytes": 7}})
            (cdir / "manifest.json").write_text(json.dumps(m_trav) + "\n")
            with self.assertRaises(ValueError):
                validate_package(cdir)

            # validate_loomcore must reject empty files dict (no weights listed)
            core_dir = Path(td) / "bad_core"
            core_dir.mkdir()
            (core_dir / "manifest.json").write_text(json.dumps({"kind": "loomcore", "schema_version": "1.0", "files": {}}))
            with self.assertRaises(ValueError):
                validate_loomcore(core_dir)

            # Honest unmeasured leakage_audit passes, contradictory or nonzero overlap fails
            (cdir / "manifest.json").write_text(json.dumps(dict(m, leakage_audit={"status": "unmeasured", "zero_leakage_checked": False})) + "\n")
            validate_package(cdir)
            (cdir / "manifest.json").write_text(json.dumps(dict(m, leakage_audit={"status": "unmeasured", "zero_leakage_checked": True})) + "\n")
            with self.assertRaises(ValueError):
                validate_package(cdir)
            (cdir / "manifest.json").write_text(json.dumps(dict(m, leakage_audit={"probe_eval_overlap": 2})) + "\n")
            with self.assertRaises(ValueError):
                validate_package(cdir)

    def test_union_merge_and_lossless_delta_roundtrip(self):
        merged = merge_expert_maps([{"4": [1, 3]}, {"4": [2, 3], "8": [5]}])
        self.assertEqual(merged, {"4": [1, 2, 3], "8": [5]})

        emaps = {
            "swahili": {4: [1, 2, 3, 10], 12: [5, 6, 20]},
            "finnish": {4: [1, 2, 3, 11], 12: [5, 6, 21]},
            "arabic": {4: [1, 2, 12], 12: [5, 22]},
        }
        audit = analyze_cartridge_overlap(emaps, thresholds=(2, 3))
        self.assertGreater(audit["duplication_pct"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            src_root, dst_root = Path(td) / "src", Path(td) / "dst"
            cdirs = [_mk_synthetic_cart(src_root, f"{d}.loomcart", d, em) for d, em in emaps.items()]
            rep = pack_base_and_delta_cartridges(cdirs, dst_root, min_freq=2, base_mechanism="static_scry_3d_dc")
            base_dir = dst_root / rep["base_name"]
            self.assertEqual(validate_package(base_dir)["discovery_mechanism"], "static_scry_3d_dc")
            base_rows = _read_rows(base_dir)

            d_ar = dst_root / "arabic.loomcart"
            validate_package(d_ar)
            plan, bases = resolve_delta_dependencies([d_ar])
            self.assertEqual(len(bases), 1)
            self.assertEqual(plan[0][1], {4: {1, 2}, 12: {5}})

            for cdir in cdirs:
                orig_rows = _read_rows(cdir)
                d_dir = dst_root / cdir.name
                validate_package(d_dir)
                d_plan, _ = resolve_delta_dependencies([d_dir])
                allowed_base = d_plan[0][1]
                assert allowed_base is not None
                merged_rows = {k: v for k, v in base_rows.items() if k[3] in allowed_base.get(k[0], set())}
                merged_rows.update(_read_rows(d_dir))
                self.assertEqual(merged_rows, orig_rows)

            # Tampering base_glue/manifest.json must fail delta_base_sha256 check in resolve_delta_dependencies
            bm_p = base_dir / "manifest.json"
            bm_orig = bm_p.read_text()
            bm_p.write_text(bm_orig + " ")
            with self.assertRaises(ValueError):
                resolve_delta_dependencies([d_ar])
            bm_p.write_text(bm_orig)

            # Unsorted expert_map order must slice physical rows accurately, and diverging shared bytes must fail
            uns_dir = _mk_synthetic_cart(src_root, "unsorted.loomcart", "welsh", {4: [99, 1, 2]})
            rep_u = pack_base_and_delta_cartridges([cdirs[0], uns_dir], Path(td) / "dst_uns", min_freq=2)
            self.assertEqual(_read_rows(Path(td) / "dst_uns" / "unsorted.loomcart"), {k: v for k, v in _read_rows(uns_dir).items() if k[3] == 99})
            self.assertEqual(rep_u["base_k"], 2)

            # Duplicate domain_id must fail
            dup_dir = _mk_synthetic_cart(src_root, "dup.loomcart", "swahili", {4: [1, 2]})
            with self.assertRaises(ValueError):
                pack_base_and_delta_cartridges([cdirs[0], dup_dir], Path(td) / "dst_dup", min_freq=2)

            # Mismatched shared row bytes across sources must fail
            bad_dir = _mk_synthetic_cart(src_root, "bad_bytes.loomcart", "greek", {4: [1, 2]})
            sf_b = bad_dir / "experts.safetensors"
            raw_b = bytearray(sf_b.read_bytes())
            raw_b[-1] ^= 0xFF
            sf_b.write_bytes(bytes(raw_b))
            with self.assertRaises(ValueError):
                pack_base_and_delta_cartridges([cdirs[0], bad_dir], Path(td) / "dst_bad", min_freq=2)

    def test_bridge_alignment_and_scaled_fp16_loomkey(self):
        class _FakeTok:
            def __init__(self, pieces):
                self._p = pieces

            def decode(self, ids, skip_special_tokens=True):
                del skip_special_tokens
                return "".join(self._p[i] for i in ids)

        text = "hello world"
        h_tok = _FakeTok(["hel", "lo", " wor", "ld"])
        d_tok = _FakeTok(["hello", " world"])
        h_cm = token_char_end_map(h_tok, text, [0, 1, 2, 3])
        d_cm = token_char_end_map(d_tok, text, [0, 1])
        idx = align_prompt_tokens_by_char(h_cm, 4, d_cm, 2)
        np.testing.assert_array_equal(idx, np.array([1, 3]))
        hi, di, stats = align_cross_tokenizer_passages([text], [h_cm], [4], [d_cm], [2])
        self.assertEqual(stats["n_aligned_pairs"], 2)
        np.testing.assert_array_equal(hi, np.array([1, 3]))
        np.testing.assert_array_equal(di, np.array([0, 1]))

        rng = np.random.default_rng(5)
        X = rng.standard_normal((80, 12))
        W_true = rng.standard_normal((12, 18)) * 1e-4
        Y_all = X @ W_true
        Y_buses = {"s0": Y_all[:, :6], "s1": Y_all[:, 6:12], "s2": Y_all[:, 12:18]}
        W_key, buses, lams, fit_m = fit_per_bus_platos_key(X, Y_buses, bus_order=("s0", "s1", "s2"))
        self.assertGreater(fit_m["mean_val_r2"], 0.99)

        with tempfile.TemporaryDirectory() as td:
            k32, k16 = Path(td) / "k32.loomkey", Path(td) / "k16.loomkey"
            save_loomkey(
                k32, mode="split_bus", host={"tap_layers": [0, 4]}, donor={"cut_layer": 4},
                calibration={"n_aligned_pairs": 80}, fit_metrics=fit_m,
                W_key=W_key, bus_names=buses, per_bus_lam=lams, dtype="float32",
            )
            convert_loomkey_fp16(k32, k16)
            _, a32 = load_loomkey(k32)
            _, a16 = load_loomkey(k16)
            np.testing.assert_allclose(a16["W_key"], a32["W_key"], rtol=2e-3, atol=1e-7)

    def test_control_mount_requires_physical_random_ctrl_cartridge(self):
        try:
            from loom.runtime.sparse_moe import load_and_merge_cartridges
        except ImportError:
            self.skipTest("MLX not installed (pure-CPU environment)")
        with tempfile.TemporaryDirectory() as td:
            spec = _mk_synthetic_cart(Path(td), "spec.loomcart", "welsh", {4: [1, 2]}, mechanism="wavefront_scry_3d", control_map={4: [9, 10]})
            ctrl = _mk_synthetic_cart(Path(td), "ctrl.loomcart", "welsh", {4: [9, 10]}, mechanism="random_ctrl")
            with self.assertRaises(ValueError):
                load_and_merge_cartridges([spec], use_control_map=True)
            merged_ids, _, meta = load_and_merge_cartridges([ctrl], use_control_map=True)
            self.assertEqual(merged_ids, {4: [9, 10]})
            self.assertEqual(meta["mechanisms"], ["random_ctrl"])


if __name__ == "__main__":
    unittest.main()
