# Depends on: ast, json, pathlib, tempfile, unittest, numpy, loom.delta, loom.schema.
# Provides: Pure-CPU unit tests for lossless Base-Glue/Delta cartridges, exact base_expert_map slicing, CLI smoke checks, and public-release repo hygiene (zero hardcoded local paths, zero omlx/mlx_vlm imports in standalone runtime).
"""Pure-CPU unit tests for loom.delta and public-release repository hygiene."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from loom.cli import build_parser
import loom.delta as dl
from loom.schema import validate_package

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_LOOM = _REPO_ROOT / "src" / "loom"


def _imported_top_modules(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text())
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def _mk_synthetic_safetensors_cart(root: Path, name: str, domain_id: str, emap: dict[int, list[int]]) -> Path:
    cdir = root / name
    cdir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    for li, eids in sorted(emap.items()):
        for p_idx, proj in enumerate(dl.PROJS):
            w_rows = [np.full((4, 2), (li + 1) * 10000 + p_idx * 1000 + e, dtype=np.uint32) for e in eids]
            s_rows = [np.full((4, 1), (li * 100 + e) % 65535, dtype=np.uint16) for e in eids]
            b_rows = [np.full((4, 1), (li * 50 + e + 7) % 65535, dtype=np.uint16) for e in eids]
            tensors[f"L{li}_{proj}_weight"] = ("U32", [len(eids), 4, 2], np.stack(w_rows).tobytes())
            tensors[f"L{li}_{proj}_scales"] = ("BF16", [len(eids), 4, 1], np.stack(s_rows).tobytes())
            tensors[f"L{li}_{proj}_biases"] = ("BF16", [len(eids), 4, 1], np.stack(b_rows).tobytes())
    sf = cdir / "experts.safetensors"
    dl._write_safetensors_raw(sf, tensors)
    m = {
        "schema_version": "0.1",
        "kind": "loomcart",
        "domain_id": domain_id,
        "category": "test",
        "donor": {"id": "qwen4_test", "cut_layer": 4},
        "routing_policy": "zero_masked",
        "expert_quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        "weights_included": True,
        "pruning": {"k_kept": sum(len(v) for v in emap.values())},
        "expert_map": {str(k): v for k, v in emap.items()},
        "control_map": {},
        "leakage_audit": {"probe_eval_overlap": 0},
        "files": {"experts.safetensors": {"sha256": dl.sha256_file(sf), "bytes": int(sf.stat().st_size)}},
    }
    (cdir / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    return cdir


def _read_rows(cdir: Path) -> dict[tuple[int, str, str, int], bytes]:
    m = json.loads((cdir / "manifest.json").read_text())
    sf = cdir / "experts.safetensors"
    hdr, dstart = dl._read_safetensors_header(sf)
    out: dict[tuple[int, str, str, int], bytes] = {}
    for l_str, eids in m["expert_map"].items():
        li = int(l_str)
        for proj in dl.PROJS:
            for attr in dl.ATTRS:
                tk = f"L{li}_{proj}_{attr}"
                if tk not in hdr:
                    continue
                for pos, eid in enumerate(eids):
                    _, _, raw = dl._slice_safetensors_rows(sf, hdr, dstart, tk, [pos])
                    out[(li, proj, attr, int(eid))] = raw
    return out


class TestDeltaAndPublicHygiene(unittest.TestCase):
    def test_lossless_delta_pack_and_exact_base_slicing(self):
        emaps = {
            "swahili": {4: [1, 2, 3, 10], 12: [5, 6, 20]},
            "finnish": {4: [1, 2, 3, 11], 12: [5, 6, 21]},
            "korean": {4: [1, 2, 12], 12: [5, 22]},
        }
        with tempfile.TemporaryDirectory() as td:
            src_root, dst_root = Path(td) / "src", Path(td) / "dst"
            cdirs = [_mk_synthetic_safetensors_cart(src_root, f"{d}.loomcart", d, em) for d, em in emaps.items()]
            rep = dl.pack_base_and_delta_cartridges(cdirs, dst_root, min_freq=2)
            base_dir = dst_root / rep["base_name"]
            validate_package(base_dir)
            base_rows = _read_rows(base_dir)

            # Single delta mount selects ONLY korean's exact base subset (no extra experts!)
            d_ko = dst_root / "korean.loomcart"
            validate_package(d_ko)
            plan, bases = dl.resolve_delta_dependencies([d_ko])
            self.assertEqual(len(bases), 1)
            self.assertEqual(plan[0][1], {4: {1, 2}, 12: {5}})

            for cdir in cdirs:
                orig_rows = _read_rows(cdir)
                d_dir = dst_root / cdir.name
                validate_package(d_dir)
                d_plan, _ = dl.resolve_delta_dependencies([d_dir])
                allowed_base = d_plan[0][1]
                assert allowed_base is not None
                merged = {k: v for k, v in base_rows.items() if k[3] in allowed_base.get(k[0], set())}
                merged.update(_read_rows(d_dir))
                self.assertEqual(merged, orig_rows)

    def test_standalone_modules_have_zero_private_deps(self):
        forbidden = {"omlx", "mlx_vlm", "mlx_lm"}
        for fname in ("qwen4_backbone.py", "qwen4_gdn.py", "delta.py", "schema.py", "align.py", "catalog.py", "console_ui.py"):
            mods = _imported_top_modules(_SRC_LOOM / fname)
            self.assertEqual(mods & forbidden, set(), f"{fname} imported forbidden deps: {mods & forbidden}")

    def test_zero_hardcoded_machine_paths_in_public_repo(self):
        bad_needles = ("/Users/", "/Volumes/ExtremePro", "/Volumes/5TB")
        for sub in ("src", "docs", "hf", "README.md", "pyproject.toml", "NOTICE"):
            p = _REPO_ROOT / sub
            files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and f.suffix in (".py", ".md", ".json", ".toml")]
            for f in files:
                txt = f.read_text(errors="ignore")
                for needle in bad_needles:
                    self.assertNotIn(needle, txt, f"Found hardcoded machine path {needle!r} in {f}")

    def test_cli_parser_commands(self):
        parser = build_parser()
        for argv in (
            ["list"],
            ["pull", "--bundle", "chimera"],
            ["verify", "foo"],
            ["inspect", "foo"],
            ["console", "--demo"],
            ["run", "--prompt", "hi"],
            ["delta-pack", "--carts", "a", "--out", "b"],
        ):
            args = parser.parse_args(argv)
            self.assertTrue(callable(args.func))


if __name__ == "__main__":
    unittest.main()
