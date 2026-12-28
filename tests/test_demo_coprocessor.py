# Depends on: __future__, io, contextlib, unittest, loom.cli, loom.runtime.{demo_backends,demo_coprocessor,demo_scenarios,demo_ui}.
# Provides: Pure-CPU unit tests verifying CJK/ANSI exact box alignment across widths, X-ray token rendering, scenario selection & Finnish fallback, zero-GPU mock end-to-end reels (`tiny`/`35b` and `headline`/`397b`), and `loom demo coprocessor` CLI parsing.
"""Pure-CPU tests for `loom demo coprocessor` UI, scenarios, mock reels, and CLI wiring."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import unittest

from loom.cli import build_parser
from loom.runtime.demo_backends import MockCoprocDemoEngine
from loom.runtime.demo_coprocessor import _resolve_acts, run_coprocessor_demo
from loom.runtime.demo_scenarios import check_expected, get_demo_preset
from loom.runtime.demo_ui import (
    HudState,
    StagePanel,
    TokenTrace,
    display_width,
    make_demo_theme,
    render_frame,
    render_receipt,
)


class TestCoprocessorDemo(unittest.TestCase):
    def test_frame_and_receipt_exact_box_alignment_across_widths(self) -> None:
        th = make_demo_theme(no_color=False)
        hud = HudState(
            preset_title="LOOM CO-PROCESSOR · 4B + 397B FRONTIER OS",
            host_label="Qwen3.5-4B (Q4)",
            core_label="LoomCore-Qwen3.5-397B",
            donor_ratio_label="5.52 GB = 2.5% of 224 GB",
            mode_badge="CO-PROC LIVE",
            mode_tone="mint",
            active_gb=11.42,
            peak_gb=12.05,
            total_ram_gb=64.0,
            tok_s=31.4,
            ttft_ms=64.0,
            tok_s_history=[24.1, 28.5, 30.2, 31.4],
            active_experts=2048,
            total_experts=28672,
            mount_ms=142.0,
            glue_label="Hodge H¹ Glue",
            glue_mounted=True,
            active_cart_label="● obscure_pharma_orgchem",
            active_cart_tone="mint",
            sha_status="PASS",
        )
        panel = StagePanel(
            act_index=2,
            total_acts=4,
            act_names=("Host IQ", "397B OrgChem", "397B ML Math", "0 Regressions"),
            beat_headline="ACT 2 · 397B ORGANIC CHEMISTRY (図書館 CJK SAFE)",
            beat_subline="Host fails -> Disjoint ctrl fails -> Matched 397B cartridge fires",
            prompt_text="The palladium-catalyzed coupling of an aryl halide with an alkene is the",
            left_tokens=[TokenTrace("most common method for synthesis.")],
            left_verdict="MISS",
            left_ok=False,
            ctrl_line="(linux_kernel) -> most common method",
            ctrl_ok=False,
            right_tokens=[
                TokenTrace("Heck ", kl_surge=5.4, alpha_eff=0.72, overridden=True),
                TokenTrace("reaction.", kl_surge=2.1, alpha_eff=0.55, overridden=True),
                TokenTrace(" Catalyzed by Pd(0).", kl_surge=0.2, alpha_eff=0.04, overridden=False),
            ],
            right_verdict="VERIFIED",
            right_ok=True,
        )
        for width in (88, 106, 120):
            frame = render_frame(hud, panel, th, width=width)
            for ln in frame.splitlines():
                self.assertEqual(display_width(ln), width, f"Misaligned frame line at width={width}: {ln!r}")
            receipt = render_receipt(
                preset_title=hud.preset_title,
                host_label=hud.host_label,
                core_label=hud.core_label,
                donor_ratio_label=hud.donor_ratio_label,
                rows=[
                    {"label": "Host IQ", "host_text": "3901", "host_ok": True, "ctrl_ok": None, "loom_text": "3901", "loom_ok": True, "peak_kl": 0.0},
                    {"label": "397B OrgChem", "host_text": "most common method", "host_ok": False, "ctrl_ok": False, "loom_text": "Heck reaction", "loom_ok": True, "peak_kl": 5.4},
                ],
                peak_gb=12.05,
                total_ram_gb=64.0,
                avg_tok_s=31.4,
                simulated=False,
                th=th,
                width=width,
            )
            for ln in receipt.splitlines():
                self.assertEqual(display_width(ln), width, f"Misaligned receipt line at width={width}: {ln!r}")

    def test_finnish_fallback_when_welsh_absent(self) -> None:
        preset = get_demo_preset("tiny")
        acts_welsh = _resolve_acts(preset, {"swahili_vocab", "welsh_vocab", "tarot_arcana"})
        self.assertIn("spec_welsh", [a.id for a in acts_welsh])
        acts_fin = _resolve_acts(preset, {"swahili_vocab", "finnish_vocab", "sql_patterns"})
        self.assertIn("spec_finnish", [a.id for a in acts_fin])
        self.assertNotIn("spec_welsh", [a.id for a in acts_fin])

    def test_mock_reels_end_to_end_tiny_and_headline(self) -> None:
        for preset_name in ("tiny", "headline"):
            preset = get_demo_preset(preset_name)
            eng = MockCoprocDemoEngine(preset)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rows = run_coprocessor_demo(
                    preset_name, engine=eng, width=106, no_color=True,
                    use_alt_screen=False, step_mode=False, fast=True,
                )
            self.assertEqual(len(rows), len(preset.acts))
            self.assertTrue(rows[0]["host_ok"])
            self.assertTrue(rows[-1]["loom_ok"])
            spec_rows = [r for r in rows if r["ctrl_ok"] is not None]
            self.assertGreaterEqual(len(spec_rows), 2)
            for sr in spec_rows:
                self.assertFalse(sr["host_ok"])
                self.assertFalse(sr["ctrl_ok"])
                self.assertTrue(sr["loom_ok"])
                self.assertGreater(sr["peak_kl"], 2.0)
            self.assertIn("SIMULATED", buf.getvalue())

    def test_cli_demo_parser_and_check_expected(self) -> None:
        p = build_parser()
        ns = p.parse_args(["demo", "coprocessor", "--preset", "397b", "--mock", "--fast", "--width", "106", "--no-alt-screen"])
        self.assertEqual(ns.cmd, "demo")
        self.assertEqual(ns.demo_cmd, "coprocessor")
        self.assertEqual(ns.preset, "397b")
        self.assertTrue(ns.mock)
        self.assertTrue(check_expected("Courant-Fischer theorem.", (r"courant[- ]fischer",)))
        self.assertFalse(check_expected("standard approach", (r"courant[- ]fischer",)))


if __name__ == "__main__":
    unittest.main()
