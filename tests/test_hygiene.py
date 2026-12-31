# Depends on: __future__, ast, pathlib, re, unittest.
# Provides: Static AST & regex hygiene gate enforcing 0 omlx/mlx_vlm imports, 0 hardcoded /Users/ or /Volumes/ paths across src/tests/docs, <400 lines per Python file, 2-line Depends/Provides headers, and inverted MLX-allowlist pure-CPU separation.
"""Static AST and regex hygiene gate for the clean `rogueweights/loom` public repo."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_LOOM = _REPO_ROOT / "src" / "loom"
_TESTS_DIR = _REPO_ROOT / "tests"


def _imported_modules(py_path: Path, *, top_level_only: bool = False) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    nodes = tree.body if top_level_only else ast.walk(tree)
    mods: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


class TestPublicRepoHygiene(unittest.TestCase):
    def test_zero_omlx_or_mlx_vlm_imports_anywhere_in_src(self):
        forbidden = {"omlx", "mlx_vlm"}
        for py in sorted(_SRC_LOOM.rglob("*.py")):
            mods = _imported_modules(py)
            self.assertEqual(mods & forbidden, set(), f"{py.relative_to(_REPO_ROOT)} imports forbidden {mods & forbidden}")
            txt = py.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"\b(omlx|mlx_vlm)\b", txt), f"Forbidden reference in {py.relative_to(_REPO_ROOT)}")

    def test_zero_hardcoded_machine_paths(self):
        bad_needles = ("/Users/", "/home/", "/Volumes/")
        targets = [
            *_SRC_LOOM.rglob("*.py"),
            *(p for p in _TESTS_DIR.rglob("*.py") if p.name != "test_hygiene.py"),
            *_REPO_ROOT.glob("*.md"),
            *(_REPO_ROOT / "docs").rglob("*.md"),
            *(_REPO_ROOT / ".github").rglob("*.yml"),
            _REPO_ROOT / "llms.txt",
            _REPO_ROOT / "pyproject.toml",
            _REPO_ROOT / "CITATION.cff",
            _REPO_ROOT / "NOTICE",
        ]
        for fp in targets:
            if not fp.is_file():
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for needle in bad_needles:
                self.assertNotIn(needle, txt, f"Hardcoded machine path {needle!r} found in {fp.relative_to(_REPO_ROOT)}")

    def test_all_python_files_under_400_lines_with_headers(self):
        py_files = sorted([*_SRC_LOOM.rglob("*.py"), *_TESTS_DIR.rglob("*.py")])
        self.assertGreaterEqual(len(py_files), 20)
        for py in py_files:
            lines = py.read_text(encoding="utf-8").splitlines()
            rel = py.relative_to(_REPO_ROOT)
            self.assertLess(len(lines), 400, f"{rel} has {len(lines)} lines (limit < 400)")
            self.assertGreaterEqual(len(lines), 2, f"{rel} too short for header")
            self.assertTrue(lines[0].startswith("# Depends on:"), f"{rel} missing '# Depends on:' line 1")
            self.assertTrue(lines[1].startswith("# Provides:"), f"{rel} missing '# Provides:' line 2")

    def test_pure_cpu_modules_have_no_mlx_or_torch_imports(self):
        mlx_toplevel_allowed = {
            "drivers/loopres.py", "drivers/mtp.py", "drivers/speculative.py",
            "ergo/backbone.py", "ergo/cartridge.py", "ergo/graft.py",
            "native/blocks.py", "native/kv_cache.py", "native/loader.py", "native/mlx_hooks.py",
            "native/open_set_router.py", "native/open_set_stages.py", "native/tucker_cartridge.py",
            "native/v15_blocks.py", "native/vresloop.py",
            "pack/quantize.py", "pack/shard_stream.py", "pack/streamer_io.py",
            "runtime/compiler.py", "runtime/console.py", "runtime/dory2_layers.py",
            "runtime/dory2_model.py", "runtime/engine.py", "runtime/qwen4_backbone.py",
            "runtime/qwen4_gdn.py", "runtime/sparse_moe.py", "runtime/streamer.py",
            "scry_moe/atlas.py", "scry_moe/manifold.py",
        }
        mlx_lazy_allowed = {
            "compiler/compile.py", "compiler/harvest.py",
            "drivers/runner.py",
            "ergo/engine.py",
            "native/atlas_mount.py", "native/cli.py", "native/commands.py", "native/eval_instrumentation.py", "native/memory_b.py", "native/server.py", "native/silicon_runtime.py", "native/stream.py",
            "runtime/auto_pager.py", "runtime/cli_generate.py", "runtime/coprocessor.py",
            "runtime/dark_layer_rescue.py", "runtime/deepseek_v41_engine.py",
            "runtime/demo_backend_397b.py", "runtime/demo_backends.py",
            "runtime/dory2_coprocessor.py", "runtime/equivariant_bsd_gate.py",
            "runtime/native_backend.py", "runtime/quotient_routing.py",
            "runtime/qwen35_engine.py", "runtime/qwen35_streamer.py",
            "runtime/qwen3_moe_engine.py", "runtime/serve_backends.py",
            "runtime/static_wu.py",
            "scry_moe/wavefront.py", "scry_moe/wavefront_397b.py",
        }
        gpu_mods = {"mlx", "mlx_lm", "torch"}
        for py in sorted(_SRC_LOOM.rglob("*.py")):
            rel = py.relative_to(_SRC_LOOM).as_posix()
            if rel in mlx_toplevel_allowed:
                continue
            top_mods = _imported_modules(py, top_level_only=True)
            self.assertEqual(top_mods & gpu_mods, set(), f"Non-MLX-toplevel module {rel} has top-level import {top_mods & gpu_mods}")
            if rel not in mlx_lazy_allowed:
                all_mods = _imported_modules(py, top_level_only=False)
                self.assertEqual(all_mods & gpu_mods, set(), f"Pure-CPU module {rel} imported {all_mods & gpu_mods}")

    def test_version_parity_and_unittest_collection(self):
        import loom

        ver = loom.__version__
        self.assertIn(f'version = "{ver}"', (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn(f'version: "{ver}"', (_REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
        self.assertIn(f"v{ver}", (_REPO_ROOT / "README.md").read_text(encoding="utf-8"))
        for py in sorted(_TESTS_DIR.glob("test_*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            has_case = any(
                isinstance(n, ast.ClassDef)
                and any(
                    (isinstance(b, ast.Attribute) and b.attr == "TestCase")
                    or (isinstance(b, ast.Name) and b.id == "TestCase")
                    for b in n.bases
                )
                for n in tree.body
            )
            self.assertTrue(has_case, f"{py.name} defines no unittest.TestCase")


if __name__ == "__main__":
    unittest.main()
