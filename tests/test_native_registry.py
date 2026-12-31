# Depends on: __future__, json, pathlib, tempfile, unittest, numpy, safetensors.numpy, loom.native.{bundle,catalog_cli,registry_schema,registry_store,rkey}.
# Provides: Pure-CPU unit tests covering Cartridge Card v2 lineage validation, 4-Organ Pack v2 recipes, per-Core-ABI registry indexing/search, offline mirror pull + SHA-256 verification, `.rkey.npz` round-trip & MLX affine Q4/Q3 sketch extraction, pre-flight scry compatibility (R7 sibling collision, ABI mismatch, Corpus-Style Symmetry), and `loom catalog` CLI dispatch.
"""Pure-CPU unit tests for Loom per-Core-ABI registry, lineage v2, Pack v2, rkey, and compatibility checks."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file as save_st_np

from loom.cli import build_parser
from loom.native.bundle import sha256_file
from loom.native.registry_schema import (
    DEFAULT_CORE_ABI,
    attach_card_to_sidecar,
    build_cartridge_card,
    build_pack_recipe,
    build_registry_index,
    format_lineage_tree,
    pack_v2_to_legacy_entry,
    read_cartridge_card,
    resolve_core_abi,
    search_registry,
    validate_cartridge_card,
)
from loom.native.registry_store import (
    discover_installed_registry,
    merge_bundle_and_registry_assets,
    pull_registry_item,
    pull_registry_pack,
    resolve_rkeys_for_paths,
)
from loom.native.rkey import (
    RKeyRecord,
    check_native_stack_compatibility,
    extract_cartridge_sketch_np,
    format_compat_report,
    load_rkey,
    save_rkey,
)


def _make_dense_cart(path: Path, *, d_model: int = 32, d_ff: int = 16, basis_slice: tuple[int, int] = (0, 8), seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    a, b = basis_slice
    wg = np.zeros((d_ff, d_model), dtype=np.float32)
    wu = np.zeros((d_ff, d_model), dtype=np.float32)
    wd = np.zeros((d_model, d_ff), dtype=np.float32)
    wg[:, a:b] = rng.standard_normal((d_ff, b - a)).astype(np.float32)
    wu[:, a:b] = rng.standard_normal((d_ff, b - a)).astype(np.float32)
    wd[a:b, :] = rng.standard_normal((b - a, d_ff)).astype(np.float32)
    save_st_np(
        {
            "gate_proj.weight": wg,
            "up_proj.weight": wu,
            "down_proj.weight": wd,
            "router.weight": np.zeros((1, d_model), dtype=np.float32),
            "router.bias": np.zeros((1,), dtype=np.float32),
            "write_s0_s2": np.array([0.8, 0.8], dtype=np.float32),
        },
        str(path),
    )
    path.with_suffix(".json").write_text(
        json.dumps({"kind": "dense_fp32", "d_model": d_model, "d_ff": d_ff}, indent=2) + "\n",
        encoding="utf-8",
    )


class TestNativeRegistryAndRKey(unittest.TestCase):
    def test_card_v2_validation_enforces_charter_mechanisms(self) -> None:
        self.assertEqual(resolve_core_abi("v1.6"), DEFAULT_CORE_ABI)
        card = build_cartridge_card(
            cart_id="pharma_biomed_v1", organ="memory_a", species="knowledge",
            core_abi="v1.6", chassis_anchor_sha256="abc123",
            description="397B clinical pharmacology organ", tags=["biomed", "pharma"],
            routing={"corpus_style": "declarative_en_qa"},
            hop1_donor={"model_id": "Qwen/Qwen3.5-397B-A17B", "architecture": "qwen3_5_moe"},
            hop2_organ={"mechanism": "wavefront_v2_bf16+hodge_h1", "atlas_drawer_ids": ["C08", "C30"], "k_experts": 512},
            hop3_ir={"n_facts": 110, "corpus_style": "declarative_en_qa", "companion_fact_bank": "pharma_biomed_v1_facts"},
            hop4_build={"codec": "scry_tucker_composite_als_q4", "packed_sha256": "deadbeef"},
            completeness={"c3_exercised_expert_frac": 0.44, "c3_write_subspace_coverage": 0.35, "c4_transplant_fidelity": 0.857},
            verification={"chassis_drift": 0.0, "causal_wt2_delta_pct": 0.0, "headline_metric": "12/16 hybrid QA"},
        )
        tree = format_lineage_tree(card)
        self.assertIn("Qwen/Qwen3.5-397B-A17B", tree)
        self.assertIn("wavefront_v2_bf16+hodge_h1", tree)

        # Reject fake mechanism & missing donor on knowledge cart
        with self.assertRaises(ValueError):
            validate_cartridge_card({**card, "lineage": {**card["lineage"], "hop2_organ": {"mechanism": "magic_shortcut"}}})
        with self.assertRaises(ValueError):
            validate_cartridge_card({**card, "lineage": {**card["lineage"], "hop1_donor": None}})

    def test_rkey_sketch_and_preflight_compat_catches_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c1, c2, c3 = root / "sql_analyst_v2.safetensors", root / "pharma_biomed_v1.safetensors", root / "sql_analyst_v1.safetensors"
            _make_dense_cart(c1, basis_slice=(0, 8), seed=1)
            _make_dense_cart(c2, basis_slice=(8, 16), seed=2)
            _make_dense_cart(c3, basis_slice=(0, 8), seed=1)  # Deliberate sibling collision with c1!

            sk1 = extract_cartridge_sketch_np(c1, r_sketch=8)
            sk2 = extract_cartridge_sketch_np(c2, r_sketch=8)
            sk3 = extract_cartridge_sketch_np(c3, r_sketch=8)

            r1 = RKeyRecord("sql_analyst_v2", DEFAULT_CORE_ABI, "anc1", "skill", "sql_verified", sk1["u_read"], sk1["s_read"], sk1["u_write"], sk1["s_write"])
            r2 = RKeyRecord("pharma_biomed_v1", DEFAULT_CORE_ABI, "anc1", "knowledge", "declarative_en_qa", sk2["u_read"], sk2["s_read"], sk2["u_write"], sk2["s_write"])
            r3 = RKeyRecord("sql_analyst_v1", DEFAULT_CORE_ABI, "anc1", "skill", "sql_verified", sk3["u_read"], sk3["s_read"], sk3["u_write"], sk3["s_write"])

            # Round-trip .rkey.npz persistence
            rk_path = root / "sql_analyst_v2.rkey.npz"
            save_rkey(rk_path, r1)
            r1_rt = load_rkey(rk_path)
            self.assertEqual(r1_rt.name, "sql_analyst_v2")
            np.testing.assert_allclose(r1_rt.u_read, r1.u_read, atol=2e-3)

            # Orthogonal pair -> clean
            rep_ok = check_native_stack_compatibility([r1_rt, r2], expected_abi=DEFAULT_CORE_ABI)
            self.assertEqual(rep_ok["verdict"], "clean")
            self.assertGreater(rep_ok["sketch_3d_regulator"], 0.99)

            # Sibling collision -> warn with both family & R7 overlap warnings
            rep_bad = check_native_stack_compatibility([r1_rt, r3], expected_abi=DEFAULT_CORE_ABI)
            self.assertEqual(rep_bad["verdict"], "warn")
            self.assertTrue(any("Sibling version collision" in w for w in rep_bad["warnings"]))
            self.assertTrue(any("R7 subspace overlap" in w for w in rep_bad["warnings"]))
            self.assertIn("WARN", format_compat_report(rep_bad))

            # Corpus-Style Symmetry guard & ABI mismatch
            r_bi = RKeyRecord("welsh_v1", DEFAULT_CORE_ABI, "anc1", "knowledge", "bilingual_en_x", sk1["u_read"], sk1["s_read"], sk1["u_write"], sk1["s_write"])
            r_nat = RKeyRecord("finnish_v1", DEFAULT_CORE_ABI, "anc1", "knowledge", "native_script", sk2["u_read"], sk2["s_read"], sk2["u_write"], sk2["s_write"])
            rep_sym = check_native_stack_compatibility([r_bi, r_nat], expected_abi=DEFAULT_CORE_ABI)
            self.assertTrue(any("Corpus-Style Symmetry" in w for w in rep_sym["warnings"]))

            r_abi = RKeyRecord("old_cart", "loom-v1.5-asymrad-d1536", "anc0", "skill", "x", sk2["u_read"], sk2["s_read"], sk2["u_write"], sk2["s_write"])
            rep_abi = check_native_stack_compatibility([r1_rt, r_abi], expected_abi=DEFAULT_CORE_ABI)
            self.assertEqual(rep_abi["verdict"], "incompatible")

    def test_offline_registry_mirror_pull_pack_and_merge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mirror = root / "mirror_v16"
            loom_home = root / "loom_home"
            (mirror / "carts").mkdir(parents=True)
            (mirror / "facts").mkdir(parents=True)
            (mirror / "packs").mkdir(parents=True)

            # Build 2 carts + rkeys + 1 fact bank + 1 pack in local mirror
            for nm, sp, sl in (("chat_v5", "driver", (0, 8)), ("pharma_biomed_v1", "knowledge", (8, 16))):
                cp = mirror / "carts" / f"{nm}.safetensors"
                _make_dense_cart(cp, basis_slice=sl, seed=(10 if sp == "driver" else 20))
                card = build_cartridge_card(
                    cart_id=nm, organ="memory_a", species=sp, core_abi="v1.6", chassis_anchor_sha256="anc16",
                    description=f"Test {nm}", tags=[sp, nm],
                    hop1_donor=({"model_id": "Qwen/Qwen3.5-397B-A17B", "architecture": "qwen3_5_moe"} if sp == "knowledge" else None),
                    hop3_ir=({"n_facts": 2, "companion_fact_bank": "pharma_biomed_v1_facts"} if sp == "knowledge" else None),
                )
                attach_card_to_sidecar(cp.with_suffix(".json"), card)
                self.assertEqual(read_cartridge_card(cp.with_suffix(".json"))["id"], nm)
                sk = extract_cartridge_sketch_np(cp, r_sketch=8)
                save_rkey(mirror / "carts" / f"{nm}.rkey.npz", RKeyRecord(nm, DEFAULT_CORE_ABI, "anc16", sp, "declarative_en_qa", sk["u_read"], sk["s_read"], sk["u_write"], sk["s_write"]))

            fb_path = mirror / "facts" / "pharma_biomed_v1_facts.facts.jsonl"
            fb_path.write_text('{"key": "f1", "fact": "Warfarin inhibits VKORC1."}\n', encoding="utf-8")

            pack = build_pack_recipe(
                pack_id="biomed-scientist", core_abi="v1.6", description="Biomed 4-organ pack",
                driver="chat_v5", memory_a=["pharma_biomed_v1"], memory_b=["pharma_biomed_v1_facts"], silicon=["science", "alu"],
            )
            (mirror / "packs" / "biomed-scientist.pack.json").write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
            leg = pack_v2_to_legacy_entry(pack)
            self.assertEqual(leg["cartridges"], ["chat_v5", "pharma_biomed_v1"])
            self.assertEqual(leg["memory_b"], ["pharma_biomed_v1_facts"])

            files_meta = {
                fp.relative_to(mirror).as_posix(): {"bytes": int(fp.stat().st_size), "sha256": sha256_file(fp)}
                for fp in sorted(mirror.rglob("*")) if fp.is_file()
            }
            items = {
                "chat_v5": {**read_cartridge_card(mirror / "carts/chat_v5.json"), "files": ["carts/chat_v5.safetensors", "carts/chat_v5.json", "carts/chat_v5.rkey.npz"]},
                "pharma_biomed_v1": {**read_cartridge_card(mirror / "carts/pharma_biomed_v1.json"), "files": ["carts/pharma_biomed_v1.safetensors", "carts/pharma_biomed_v1.json", "carts/pharma_biomed_v1.rkey.npz"]},
                "pharma_biomed_v1_facts": {"id": "pharma_biomed_v1_facts", "organ": "memory_b", "species": "facts", "core_abi": DEFAULT_CORE_ABI, "description": "Pharma facts", "files": ["facts/pharma_biomed_v1_facts.facts.jsonl"]},
            }
            idx = build_registry_index(
                core_abi="v1.6", model_repo="RogueWeights/Loom-Core-350M-v1.6", chassis_anchor_sha256="anc16",
                items=items, packs={"biomed-scientist": pack}, files=files_meta,
            )
            (mirror / "registry.json").write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")

            # Search & pull pack + item with strict SHA-256 verification
            self.assertEqual([r["id"] for r in search_registry(idx, "pharma", species="knowledge")], ["pharma_biomed_v1"])
            p_res = pull_registry_pack("biomed-scientist", core_abi="v1.6", registry=mirror, loom_dir=loom_home)
            self.assertEqual(p_res["pack_id"], "biomed-scientist")
            self.assertTrue(p_res["sha256_verified"])

            i_res = pull_registry_item("pharma_biomed_v1", core_abi="v1.6", registry=mirror, loom_dir=loom_home)
            self.assertIn("facts/pharma_biomed_v1_facts.facts.jsonl", i_res["files"])

            inst = discover_installed_registry("v1.6", loom_dir=loom_home)
            self.assertEqual(sorted(inst["cartridges"].keys()), ["chat_v5", "pharma_biomed_v1"])
            self.assertIn("pharma_biomed_v1_facts", inst["facts"])
            merged = merge_bundle_and_registry_assets({"cartridges": {}, "cones": {}, "manifest_packs": {}}, core_abi="v1.6", loom_dir=loom_home)
            self.assertIn("biomed-scientist", merged["packs"])
            rks = resolve_rkeys_for_paths(inst["cartridges"], rkey_paths=inst["rkeys"])
            self.assertEqual(check_native_stack_compatibility(rks, expected_abi=DEFAULT_CORE_ABI)["verdict"], "clean")

            # CLI parser includes `loom catalog`
            ap = build_parser()
            ns = ap.parse_args(["catalog", "packs", "--abi", "v1.6"])
            self.assertEqual(ns.cmd, "catalog")
            self.assertEqual(ns.catalog_cmd, "packs")


if __name__ == "__main__":
    unittest.main()
