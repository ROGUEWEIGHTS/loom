# Depends on: json, tempfile, unittest, pathlib, loom.catalog, loom.console_ui, loom.hub.
# Provides: Fast pure-CPU unit tests for Loom asset discovery, bundle/cartridge resolution, prompt auto-recommendation, and exact CJK/ANSI box alignment at 80/92/108 columns.
"""Pure-CPU unit tests for loom.catalog, loom.hub, and loom.console_ui."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import loom.catalog as cat
import loom.console_ui as ui
import loom.hub as hub


class TestCatalogHubAndUI(unittest.TestCase):
    def test_resolve_cartridge_names_and_bundles(self):
        self.assertEqual(hub.resolve_cartridge_names(["1", "swahili"]), ["swahili_vocab"])
        self.assertEqual(len(hub.resolve_cartridge_names(["chimera"])), 8)
        self.assertEqual(len(hub.resolve_cartridge_names(["all"])), 10)
        with self.assertRaises(KeyError):
            hub.resolve_cartridge_names(["nonexistent_skill"])

    def test_cjk_display_width_and_deck_alignment(self):
        self.assertEqual(ui.display_width("図書館"), 6)
        self.assertEqual(ui.display_width("병원"), 4)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            slots = [cat.CartridgeSlot(key=k, domain_id=d, label=lbl, tag=t, cart_dir=p, ctrl_dir=p, size_mb=906.0) for k, d, lbl, t in cat.SLOT_SPECS]
            for width in (80, 92, 108):
                for color in (True, False):
                    th = ui.Theme(enabled=color)
                    deck = ui.render_deck(
                        host_label="AllenAI OLMo-2-1B (Q4)", core_label="LoomCore-v1.1-qwen4-lite",
                        slots=slots, active_keys=["1", "3", "5"], ctrl_mode=False,
                        union_k=1100, mounted_mb=1950.0, mount_ms=260.0,
                        active_gb=5.8, peak_gb=6.0, last_tok_s=54.2, last_ttft_ms=101.0,
                        suggested=cat.recommend_prompt(["1", "3", "5"]), th=th, width=width,
                    )
                    for ln in deck.splitlines():
                        self.assertEqual(ui.display_width(ln), width, f"Deck misaligned w={width}: {ui.strip_ansi(ln)!r}")

                    receipt = ui.render_demo_receipt(
                        [
                            {"act": "Act 1 · Snap Swahili", "base": "mbuzi", "loom": "samaki", "tok_s": 32.2, "ttft_ms": 110.0, "ram_gb": 4.5},
                            {"act": "Act 5B · 8x 4-Lang", "base": "井戸", "loom": "病院 / 병원", "tok_s": 68.1, "ttft_ms": 107.0, "ram_gb": 6.9},
                        ],
                        peak_gb=7.24, th=th, width=width,
                    )
                    for ln in receipt.splitlines():
                        self.assertEqual(ui.display_width(ln), width, f"Receipt misaligned w={width}: {ui.strip_ansi(ln)!r}")

    def test_discover_loom_assets(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "LoomCore-v1.1-qwen4-lite").mkdir()
            (root / "LoomCore-v1.1-qwen4-lite/manifest.json").write_text('{"kind":"loomcore"}')
            kdir = root / "keys_fp16/olmo2_1b__to__qwen4__L04.loomkey"
            kdir.mkdir(parents=True)
            (kdir / "manifest.json").write_text('{"kind":"loomkey"}')
            cdir = root / "cartridges_q4/swahili_vocab__qwen4_35b_biq4triq2__L04__k512.loomcart"
            cdir.mkdir(parents=True)
            (cdir / "experts.safetensors").write_bytes(b"0" * 512)
            (cdir / "manifest.json").write_text(json.dumps({"pruning": {"k_kept": 512}, "expert_quantization": {"bits": 4}}))

            assets = cat.discover_loom_assets(root, host_key="olmo2_1b")
            self.assertEqual(assets["core_dir"].name, "LoomCore-v1.1-qwen4-lite")
            self.assertEqual(assets["key_dir"], kdir)
            sw = next(s for s in assets["slots"] if s.domain_id == "swahili_vocab")
            self.assertTrue(sw.available)


if __name__ == "__main__":
    unittest.main()
