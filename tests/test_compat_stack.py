# Depends on: __future__, json, tempfile, unittest, pathlib, loom.runtime.compat.
# Provides: Fast pure-CPU unit tests for `stackability_report_for_domains` and `loom compat --stack` CLI parsing/execution.
"""Pure-CPU unit tests for `loom compat --stack` zero-data stackability checks."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from loom.cli import build_parser
from loom.runtime.compat import stackability_report_for_domains


def _write_cart(root: Path, name: str, emap: dict[str, list[int]]) -> Path:
    d = root / f"{name}.loomcart"
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"domain_id": name, "expert_map": emap}), encoding="utf-8")
    return d


class TestCompatStack(unittest.TestCase):
    def test_orthogonal_vs_colliding_stackability_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c_a = _write_cart(root, "alpha", {"4": [0, 1, 2], "5": [0, 1, 2]})
            c_b = _write_cart(root, "beta", {"4": [10, 11, 12], "5": [10, 11, 12]})
            c_c = _write_cart(root, "alpha_dup", {"4": [0, 1, 2], "5": [0, 1, 3]})
            bg = _write_cart(root, "base_glue", {"4": [0], "5": [0]})

            clean = stackability_report_for_domains([c_a, c_b])
            self.assertEqual(clean["verdict"], "clean_stack")
            self.assertAlmostEqual(clean["stackability_index"], 1.0, places=4)

            coll = stackability_report_for_domains([c_a, c_c])
            self.assertEqual(coll["verdict"], "collision_risk")
            self.assertLess(coll["stackability_index"], 0.65)

            # Excluding Base-Glue reduces overlap slightly
            coll_bg = stackability_report_for_domains([c_a, c_c], base_glue_path=bg)
            self.assertGreater(coll_bg["stackability_index"], coll["stackability_index"])

            args = build_parser().parse_args(["compat", "--stack", str(c_a), str(c_b), "--json"])
            self.assertEqual(len(args.stack), 2)


if __name__ == "__main__":
    unittest.main()
