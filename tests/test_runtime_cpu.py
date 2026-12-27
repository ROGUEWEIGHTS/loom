# Depends on: __future__, json, os, pathlib, tempfile, unittest, loom.cli, loom.runtime.{catalog,console_ui}.
# Provides: Pure-CPU unit tests for configurable LOOM_HOME catalog discovery (surfacing discovery_mechanism), CJK/ANSI console UI alignment across terminal widths, zero-shot scorer, 4-way dissociation summary, and full CLI parser coverage.
"""Pure-CPU unit tests for `loom.runtime` catalog, console UI, audit helpers, and CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

from loom.cli import build_parser
from loom.runtime.catalog import (
    SHOWCASE_PROMPTS,
    CartridgeSlot,
    default_loom_dir,
    discover_loom_assets,
    recommend_prompt,
    score_zeroshot_item,
    summarize_dissociation,
)
from loom.runtime.console_ui import (
    Theme,
    display_width,
    render_deck,
    render_demo_receipt,
    render_prompt_card,
    render_result_card,
)


class TestRuntimeCPU(unittest.TestCase):
    def test_loom_home_and_catalog_discovery(self):
        old_env = os.environ.get("LOOM_HOME")
        try:
            with tempfile.TemporaryDirectory() as td:
                os.environ["LOOM_HOME"] = td
                self.assertEqual(default_loom_dir(), Path(td))

                root = Path(td)
                core = root / "LoomCore-v1.1-qwen4-lite"
                core.mkdir()
                (core / "manifest.json").write_text(json.dumps({"kind": "loomcore", "files": {}}))

                key = root / "keys_fp16" / "olmo2_1b__to__qwen4__L04.loomkey"
                key.mkdir(parents=True)
                (key / "manifest.json").write_text(json.dumps({"kind": "loomkey"}))

                cart = root / "cartridges_scry_q4" / "swahili_vocab__manifold_scry_3d__L04__k512.loomcart"
                cart.mkdir(parents=True)
                (cart / "manifest.json").write_text(json.dumps({
                    "kind": "loomcart",
                    "domain_id": "swahili_vocab",
                    "discovery_mechanism": "manifold_scry_3d",
                    "pruning": {"k_kept": 512},
                    "expert_quantization": {"bits": 4},
                    "expert_map": {"4": [1, 2]},
                }))

                assets = discover_loom_assets(host_key="olmo2_1b")
                self.assertEqual(assets["core_dir"], core)
                self.assertEqual(assets["key_dir"], key)
                sw = next(s for s in assets["slots"] if s.domain_id == "swahili_vocab")
                self.assertTrue(sw.available)
                self.assertEqual(sw.discovery_mechanism, "manifold_scry_3d")
                self.assertEqual(recommend_prompt(["1", "2", "3", "4"]).id, "zs_chimera_polyglot")
        finally:
            if old_env is None:
                os.environ.pop("LOOM_HOME", None)
            else:
                os.environ["LOOM_HOME"] = old_env

    def test_console_ui_cjk_exact_width_alignment(self):
        slots = [
            CartridgeSlot(key=k, domain_id=f"d{i}", label=lbl, tag="Lang", cart_dir=Path("."), size_mb=906.0, k_kept=512, bits=4, discovery_mechanism="manifold_scry_3d")
            for i, (k, lbl) in enumerate([("1", "Swahili"), ("2", "Finnish"), ("3", "Kanji"), ("4", "Hangul"), ("5", "Rust"), ("6", "Music"), ("7", "Arabic"), ("8", "SQL"), ("9", "Python"), ("m", "Math")])
        ]
        for width in (80, 92, 108):
            for th in (Theme(False), Theme(True)):
                deck = render_deck(
                    host_label="OLMo-2-1B (Q4)", core_label="LoomCore-v1.1-qwen4-lite",
                    slots=slots, active_keys=("1", "3"), ctrl_mode=False,
                    union_k=910, mounted_mb=1610.0, mount_ms=145.0, active_gb=5.4, peak_gb=6.1,
                    last_tok_s=58.2, last_ttft_ms=98.0, suggested=SHOWCASE_PROMPTS[0], th=th, width=width,
                )
                for ln in deck.splitlines():
                    self.assertEqual(display_width(ln), width, f"Deck line mismatch at width={width}: {ln!r}")

                pcard = render_prompt_card("Kanji 図書館 & Hangul 무지개", "Japanese: 図書館\nKorean: 무지개", th, note="CJK check", width=width)
                for ln in pcard.splitlines():
                    self.assertEqual(display_width(ln), width)

                rcard = render_result_card("RESULT", "図書館 / 무지개 / sairaala", "58.2 t/s", th, width=width)
                for ln in rcard.splitlines():
                    self.assertEqual(display_width(ln), width)

                receipt = render_demo_receipt(
                    [{"act": "Act 3 · Kanji", "base": "雷馬所", "loom": "図書館", "tok_s": 55.0, "ttft_ms": 95.0, "ram_gb": 4.7}],
                    peak_gb=6.9, th=th, width=width,
                )
                for ln in receipt.splitlines():
                    self.assertEqual(display_width(ln), width)

    def test_zeroshot_scorer_and_4way_dissociation(self):
        s_ok = score_zeroshot_item("In Finnish, hospital is sairaala.", ("sairaala",))
        self.assertTrue(s_ok["all_hit"])
        s_miss = score_zeroshot_item("In Finnish, hospital is talo.", ("sairaala",))
        self.assertFalse(s_miss["all_hit"])

        summary = summarize_dissociation(
            host_alone={"swahili": 0.04, "finnish": 0.12},
            native_loomcore={"swahili": 0.00, "finnish": 0.08},
            host_plus_loomcore={"swahili": 0.46, "finnish": 0.50},
            random_ctrl={"swahili": 0.00, "finnish": 0.00},
        )
        self.assertEqual(summary["n_domains"], 2)
        self.assertEqual(summary["n_beats_both"], 2)
        self.assertAlmostEqual(summary["mean_host_plus_loomcore"], 0.48, places=4)

    def test_cli_all_subcommands_parse(self):
        parser = build_parser()
        for argv in (
            ["extract-core", "--donor-dir", "d", "--out-dir", "o"],
            ["scan-atlas", "--donor-dir", "d", "--out-dir", "o"],
            ["discover", "base-glue", "--atlas", "a.npz", "--out-manifest", "bg.json"],
            ["discover", "blind", "--atlas", "a.npz", "--out-dir", "b"],
            ["discover", "manifold", "--atlas", "a.npz", "--core", "c", "--text-dir", "t", "--domain-id", "d", "--out-manifest", "m.json"],
            ["pack-cart", "--donor-dir", "d", "--manifest", "m.json", "--out-dir", "o.loomcart"],
            ["delta-pack", "--cartridges", "a.loomcart", "--out-dir", "out"],
            ["fit-key", "--host-states", "h.npz", "--donor-states", "d.npz", "--out-dir", "k.loomkey"],
            ["verify", "x.loomcart"],
            ["inspect", "x.loomcart"],
            ["list", "--json"],
            ["pull", "--bundle", "starter"],
            ["generate", "--prompt", "hi", "--mount", "a.loomcart"],
            ["console", "--demo", "--fast", "--pull"],
        ):
            args = parser.parse_args(argv)
            self.assertTrue(callable(args.func))


if __name__ == "__main__":
    unittest.main()
