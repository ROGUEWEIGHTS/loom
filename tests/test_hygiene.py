# Depends on: __future__, ast, pathlib, re, unittest.
# Provides: Static AST & regex hygiene gate enforcing 0 omlx/mlx_vlm imports, 0 hardcoded /Users/ or /Volumes/ paths, <400 lines per Python file, 2-line Depends/Provides headers, pure-CPU separation, and zero legacy template silence gates.
"""Static AST and regex hygiene gate for the clean `rogueweights/loom` public repo."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_LOOM = _REPO_ROOT / "src" / "loom"
_TESTS_DIR = _REPO_ROOT / "tests"


def _imported_top_modules(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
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
            mods = _imported_top_modules(py)
            self.assertEqual(mods & forbidden, set(), f"{py.relative_to(_REPO_ROOT)} imports forbidden {mods & forbidden}")
            txt = py.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"\b(omlx|mlx_vlm)\b", txt), f"Forbidden reference in {py.relative_to(_REPO_ROOT)}")

    def test_zero_hardcoded_machine_paths(self):
        bad_needles = ("/Users/", "/home/", "/Volumes/")
        targets = [
            *_SRC_LOOM.rglob("*.py"),
            _REPO_ROOT / "README.md",
            _REPO_ROOT / "SPEC.md",
            _REPO_ROOT / "COMPATIBILITY.md",
            _REPO_ROOT / "CONTRIBUTING.md",
            _REPO_ROOT / "CHANGELOG.md",
            _REPO_ROOT / "AGENTS.md",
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
        pure_cpu_rel = (
            "scry_moe/geometry.py",
            "scry_moe/graph.py",
            "scry_moe/communities.py",
            "scry_moe/discovery.py",
            "scry_moe/sparse_graph.py",
            "scry_moe/cartridge_algebra.py",
            "scry_moe/wavefront_math.py",
            "scry_moe/subcone_cli.py",
            "pack/schema.py",
            "pack/bridge.py",
            "pack/delta.py",
            "pack/fast_pack.py",
            "pack/key_groupoid.py",
            "pack/remote_http.py",
            "pack/remote_stream.py",
            "runtime/arch.py",
            "runtime/catalog.py",
            "runtime/compat.py",
            "runtime/console_ui.py",
            "runtime/hub.py",
            "runtime/monoid_wu.py",
            "runtime/pager_index.py",
            "runtime/pager.py",
            "runtime/nvme_store.py",
            "runtime/server_protocol.py",
            "runtime/chat_client.py",
            "native/bundle.py",
            "native/router.py",
            "native/adaptive_halt.py",
        )
        gpu_mods = {"mlx", "mlx_lm", "torch"}
        for rel in pure_cpu_rel:
            mods = _imported_top_modules(_SRC_LOOM / rel)
            self.assertEqual(mods & gpu_mods, set(), f"Pure-CPU module {rel} imported {mods & gpu_mods}")

    def test_zero_legacy_template_silence_gates(self):
        banned = ("_fit_host_silence_gate", "fit_silence_router_key")
        for py in sorted(_SRC_LOOM.rglob("*.py")):
            txt = py.read_text(encoding="utf-8")
            for name in banned:
                self.assertNotIn(name, txt, f"Banned legacy silence gate {name!r} found in {py.relative_to(_REPO_ROOT)}")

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
