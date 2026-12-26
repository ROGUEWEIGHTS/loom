# Depends on: __future__, json, pathlib, struct, tempfile, threading, unittest, urllib.error, urllib.request, numpy, loom.cli, loom.runtime.{auto_pager,nvme_store,pager,serve,server_protocol}.
# Provides: Pure-CPU unit & loopback HTTP/SSE integration tests for Loom's Automatic Cartridge Pager, static scry lookahead, bit-exact BF16/U32 os.pread NVMe store, and OpenAI-compatible `loom serve`.
"""Pure-CPU tests for Loom Automatic Cartridge Pager, NVMe store, and `loom serve`."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np

from loom.cli import build_parser
from loom.runtime.auto_pager import AutoPagingController, topk_to_flat_mass
from loom.runtime.nvme_store import PromptCompiledExpertPager, RawSafetensorsExpertStore
from loom.runtime.pager import (
    CartridgeEntry,
    CartridgeLibraryIndex,
    CartridgePager,
    apply_scry_lookahead,
    router_probs_to_flat_mass,
    select_prompt_compiled_experts,
)
from loom.runtime.serve import _repeating_tail_span, create_server
from loom.runtime.server_protocol import (
    MockLoomBackend,
    build_completion_response,
    format_chat_prompt,
    format_sse_chunk,
    parse_chat_request,
)


def _write_raw_sf(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    hdr: dict[str, dict[str, object]] = {}
    blobs: list[bytes] = []
    cur = 0
    for k, (arr, dt) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        hdr[k] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [cur, cur + len(raw)]}
        blobs.append(raw)
        cur += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def _synth_index() -> CartridgeLibraryIndex:
    base = CartridgeEntry("base_glue", Path("/mock/base_glue"), {4: (0, 1), 5: (0, 1), 6: (0, 1), 7: (0, 1)}, is_base_glue=True)
    entries = [
        CartridgeEntry("swahili", Path("/mock/swahili"), {4: (0, 2, 3), 5: (0, 2, 3), 6: (0, 2, 3), 7: (0, 2, 3)}),
        CartridgeEntry("python", Path("/mock/python"), {4: (0, 4, 5), 5: (0, 4, 5), 6: (0, 4, 5), 7: (0, 4, 5)}),
        CartridgeEntry("linux", Path("/mock/linux"), {4: (0, 4, 6), 5: (0, 4, 6), 6: (0, 4, 6), 7: (0, 4, 6)}),
        CartridgeEntry("tarot", Path("/mock/tarot"), {4: (0, 8, 9), 5: (0, 8, 9), 6: (0, 8, 9), 7: (0, 8, 9)}),
    ]
    return CartridgeLibraryIndex(entries, layer_start=4, num_layers=4, num_experts=16, base_glue=base)


def _mass(slots: dict[int, dict[int, float]]) -> np.ndarray:
    probs = {}
    for li in range(4, 8):
        r = np.zeros(16, dtype=np.float32)
        for e, v in slots.get(li, {}).items():
            r[e] = v
        probs[li] = r
    return router_probs_to_flat_mass(probs, layer_start=4, num_layers=4, num_experts=16)


class TestPagerAndNvme(unittest.TestCase):
    def test_submodular_chimera_silence_and_lookahead(self) -> None:
        idx = _synth_index()
        m_prose = _mass({li: {0: 0.5, 1: 0.5} for li in range(4, 8)})
        sel, b_m, t_m, _ = idx.select_greedy_stack(m_prose, max_active=2, min_marginal_mass=0.02)
        self.assertEqual(sel, [])
        self.assertAlmostEqual(b_m, 1.0, places=5)
        self.assertAlmostEqual(t_m, 1.0, places=5)

        m_mix = _mass({li: {0: 0.2, 4: 0.30, 5: 0.15, 2: 0.18, 3: 0.17} for li in range(4, 8)})
        sel2, _, t_m2, _ = idx.select_greedy_stack(m_mix, max_active=2, min_marginal_mass=0.05)
        self.assertEqual(set(sel2), {"python", "swahili"})
        self.assertAlmostEqual(t_m2, 1.0, places=5)

        m_e = _mass({4: {2: 1.0}})
        m_la = apply_scry_lookahead(m_e, np.array([2]), np.array([19]), np.array([1.0], dtype=np.float32), gamma=0.4)
        self.assertGreater(float(m_la[19]), 0.35)

    def test_hysteresis_and_topk_controller(self) -> None:
        idx = _synth_index()
        pager = CartridgePager(idx, max_active=1, ema_decay=0.5, mount_threshold=0.1, evict_threshold=0.04, swap_margin=0.05, min_hold_steps=2)
        mounts: list[tuple[str, ...]] = []
        ctrl = AutoPagingController(None, pager, mount_fn=lambda ps: mounts.append(tuple(Path(p).name for p in ps)) or {})

        m_sw = _mass({li: {0: 0.2, 2: 0.4, 3: 0.4} for li in range(4, 8)})
        m_tr = _mass({li: {0: 0.2, 8: 0.4, 9: 0.4} for li in range(4, 8)})
        e1 = ctrl.step_from_mass(m_sw, token_step=0, is_prefill=True)
        self.assertEqual(e1.decision.active_domains, ("swahili",))
        e2 = ctrl.step_from_mass(m_tr, token_step=16)  # held by min_hold_steps=2
        self.assertFalse(e2.decision.changed)
        e3 = ctrl.step_from_mass(m_tr, token_step=32)  # sustained shift swaps
        self.assertEqual(e3.decision.active_domains, ("tarot",))
        self.assertEqual(mounts[-1], ("base_glue", "tarot"))

        flat = topk_to_flat_mass({4: [(np.array([[[0, 2]]], dtype=np.int32), np.array([[[0.3, 0.7]]], dtype=np.float32))]}, layer_start=4, num_layers=1, num_experts=4)
        self.assertAlmostEqual(float(flat[2]), 0.7, places=5)

    def test_nvme_pread_bit_exact_and_prompt_compiler(self) -> None:
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gt: dict[str, tuple[np.ndarray, str]] = {}
            wmap: dict[str, str] = {}
            for li, shard in ((4, "s1.safetensors"), (5, "s2.safetensors")):
                st: dict[str, tuple[np.ndarray, str]] = {}
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    for attr, arr, dt in (
                        ("weight", rng.integers(0, 2**32 - 1, size=(16, 4, 2), dtype=np.uint32), "U32"),
                        ("scales", rng.integers(0, 65535, size=(16, 4, 1), dtype=np.uint16), "BF16"),
                        ("biases", rng.integers(0, 65535, size=(16, 4, 1), dtype=np.uint16), "BF16"),
                    ):
                        k = f"language_model.model.layers.{li}.mlp.switch_mlp.{proj}.{attr}"
                        st[k] = (arr, dt)
                        gt[k] = (arr, dt)
                        wmap[k] = shard
                _write_raw_sf(root / shard, st)
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

            with RawSafetensorsExpertStore(root) as store:
                mass = np.zeros((2, 16), dtype=np.float32)
                mass[0, [1, 2, 10]] = [0.5, 0.3, 0.2]
                mass[1, [4, 5]] = [0.6, 0.4]
                p = PromptCompiledExpertPager(store, layer_start=4, num_layers=2, num_experts=16, lookahead_gamma=0.0)
                comp = p.compile_for_mass(mass.reshape(-1), budget_k=5, per_layer_min=1, fetch_weights=True)
                self.assertAlmostEqual(comp["compiled_kept_mass"], 1.0, places=4)
                np.testing.assert_array_equal(
                    comp["tensors"][4]["gate_proj"]["scales"][0],
                    gt["language_model.model.layers.4.mlp.switch_mlp.gate_proj.scales"][0][[1, 2, 10]],
                )
                out_sf = root / "dyn.safetensors"
                store.write_dynamic_safetensors(comp["expert_map"], out_sf)
                self.assertTrue(out_sf.is_file())

        emap, base_m, comp_m = select_prompt_compiled_experts(
            np.eye(4, 8, dtype=np.float32).reshape(-1),
            layer_start=4, num_layers=4, num_experts=8, budget_k=4,
        )
        self.assertEqual(base_m, 0.0)
        self.assertAlmostEqual(comp_m, 1.0, places=5)
        self.assertEqual(sum(len(v) for v in emap.values()), 4)


class TestServeAndCli(unittest.TestCase):
    def test_cli_registers_serve_and_chat(self) -> None:
        ap = build_parser()
        a_sv = ap.parse_args(["serve", "--mock", "--port", "8791"])
        self.assertEqual(a_sv.cmd, "serve")
        self.assertTrue(a_sv.mock)
        self.assertEqual(a_sv.port, 8791)
        a_ch = ap.parse_args(["chat", "--url", "http://127.0.0.1:8791"])
        self.assertEqual(a_ch.cmd, "chat")

    def test_protocol_and_live_http_sse(self) -> None:
        req = parse_chat_request(json.dumps({"messages": [{"role": "user", "content": "Swahili water"}], "stream": True}).encode())
        self.assertTrue(req.stream)
        self.assertEqual(format_chat_prompt(req.messages), "Swahili water")
        self.assertTrue(format_sse_chunk("id", "m", "maji").startswith(b"data: "))
        self.assertEqual(build_completion_response("id", "m", "maji", prompt_tokens=2, completion_tokens=1)["choices"][0]["message"]["content"], "maji")

        be = MockLoomBackend()
        try:
            srv = create_server(be, host="127.0.0.1", port=0)
        except PermissionError:
            self.skipTest("Loopback bind restricted inside sandbox")
            return
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            try:
                health = json.loads(urllib.request.urlopen(f"{base}/health").read())
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, PermissionError):
                    self.skipTest("Loopback connect restricted inside sandbox")
                raise
            self.assertTrue(health["ok"])
            r = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({"model": "loom", "stream": True, "messages": [{"role": "user", "content": "Rust Arc Mutex"}]}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            saw_done = False
            final_loom: dict[str, object] = {}
            with urllib.request.urlopen(r) as resp:
                for line in resp:
                    s = line.decode("utf-8").strip()
                    if s == "data: [DONE]":
                        saw_done = True
                        break
                    if s.startswith("data: "):
                        ch = json.loads(s[6:])
                        if "loom" in ch:
                            final_loom = ch["loom"]
            self.assertTrue(saw_done)
            self.assertIn("rust_systems", final_loom.get("active_cartridges", []))
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)


    def test_repeating_tail_loop_breaker_and_early_close_stats(self) -> None:
        self.assertEqual(_repeating_tail_span("short text"), 0)
        phrase = "\nAnswer: turtle\nIn Finnish, what is it?"
        self.assertEqual(_repeating_tail_span(" prefix" + phrase + phrase), len(phrase))
        clause = "This is a repeated explanation sentence that loops again."
        self.assertEqual(_repeating_tail_span(clause + " Intervening Q&A bridge. " + clause), 48)

        class _LoopBackend:
            model_id = "loop-mock"

            def status(self) -> dict[str, object]:
                return {"model_id": self.model_id, "active_cartridges": ["finnish_vocab"], "library_size": 1}

            def stream_chat(self, req: object) -> tuple[object, dict[str, object]]:
                meta: dict[str, object] = {
                    "active_cartridges": [], "page_events": [], "prompt_tokens": 5,
                    "completion_tokens": 0, "decode_tok_s": 0.0, "ttft_ms": 1.0,
                }

                def _gen():
                    n = 0
                    try:
                        for tok in [" kilpikonna", "\nIn Finnish, turtle is?", "\nAnswer: kilpikonna"] * 10:
                            n += 1
                            yield tok
                    finally:
                        meta["active_cartridges"] = ["finnish_vocab"]
                        meta["completion_tokens"] = n
                        meta["decode_tok_s"] = 50.0

                return _gen(), meta

        try:
            srv = create_server(_LoopBackend(), host="127.0.0.1", port=0)
        except PermissionError:
            self.skipTest("Loopback bind restricted inside sandbox")
            return
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            try:
                r = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps({"model": "loop-mock", "stream": False, "messages": [{"role": "user", "content": "hi"}]}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                resp = json.loads(urllib.request.urlopen(r).read())
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, PermissionError):
                    self.skipTest("Loopback connect restricted inside sandbox")
                raise
            content = resp["choices"][0]["message"]["content"]
            self.assertEqual(content.count("In Finnish, turtle is?"), 1)
            self.assertEqual(resp["loom"]["active_cartridges"], ["finnish_vocab"])
            self.assertGreater(resp["loom"]["completion_tokens"], 0)
            self.assertEqual(resp["loom"]["decode_tok_s"], 50.0)
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
