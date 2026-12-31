# Depends on: __future__, http.server, json, pathlib, sqlite3, sys, tempfile, threading, unittest, urllib.request, numpy, loom.cli, loom.native.{atlas_mount,bundle,commands,server,silicon_alu,silicon_oracle_cache,silicon_runtime,silicon_sqlite,stream}.
# Provides: Pure-CPU and real-MLX regression tests for Silicon Co-Processor wiring (cone validation, budget/max_len enforcement, stop-string holdback, multi-turn isolation, zero-aggregate SQLite preservation, URI escaping, Memory B single-store persistence, Atlas16 strict cache validation, SSE/JSON server parity, and real tiny-MLX chunk-vs-token KV parity).
"""Comprehensive regression tests for Silicon Co-Processor & Atlas16 wiring in `loom native`."""

from __future__ import annotations

from http.server import HTTPServer
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

import numpy as np

from loom.cli import build_parser
from loom.native.atlas_mount import wrap_atlas_with_cached_router
from loom.native.bundle import discover_silicon_cones, resolve_native_bundle
from loom.native.commands import cmd_native_serve
from loom.native.server import NativeServerState, make_native_handler
from loom.native.silicon_oracle_cache import PersistentFactCache
from loom.native.silicon_runtime import SiliconCoprocessorDeck, handle_silicon_slash_command, load_silicon_cones
from loom.native.silicon_sqlite import run_sqlite_analyst_loop
from loom.native.stream import StreamResult, stream_generate_native

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    HAS_MLX = False


class _CharTok:
    """Deterministic single-char tokenizer for strict budget, stop-string, and KV parity tests."""

    def __init__(self) -> None:
        self._chars = ["<eos>"] + [chr(i) for i in range(32, 127)] + ["\n"]
        self._c2i = {c: i for i, c in enumerate(self._chars)}

    def token_to_id(self, s: str) -> int | None:
        return self._c2i.get(s)

    def encode(self, s: str):
        ids = [self._c2i.get(ch, 1) for ch in s]
        return types.SimpleNamespace(ids=ids)

    def decode(self, ids: list[int]) -> str:
        return "".join(self._chars[int(i)] for i in ids if 0 <= int(i) < len(self._chars))


class _SeqModel:
    def __init__(self, emit_str: str, tok: _CharTok, *, max_len: int = 256) -> None:
        self.core = [None]
        self.cfg = types.SimpleNamespace(max_len=max_len, d_model=16)
        self._cartridges: dict = {}
        self._cart_alphas: dict = {}
        self._cart_router = None
        self._routed_names = None
        self.mem_b = None
        self.last_halt_trace = None
        self.last_route_decision = None
        self._seq = list(tok.encode(emit_str).ids) + [0]
        self._pos = 0
        self.vocab_n = len(tok._chars)

    def list_cartridges(self) -> list[str]:
        return sorted(self._cartridges.keys())

    def mount_fact_bank(self, bank) -> int:
        self._fact_bank = bank
        return 0 if bank is None else 1

    def __call__(self, ids, **kwargs):
        t = int(ids.shape[1])
        if kwargs.get("cache") is not None:
            kwargs["cache"].offset += t
            if kwargs["cache"].offset > self.cfg.max_len:
                raise ValueError("Context length overflow")
        nxt = self._seq[min(self._pos, len(self._seq) - 1)]
        self._pos += 1
        arr = np.full((1, t, self.vocab_n), -5.0, dtype=np.float32)
        arr[0, -1, nxt] = 10.0
        return mx.array(arr)


class TestSiliconWiringPureCPU(unittest.TestCase):
    def test_cone_discovery_and_strict_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cones_dir = root / "cones"; cones_dir.mkdir()
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            (root / "weights_fp32.safetensors").write_bytes(b"")
            np.savez(cones_dir / "silicon_alu_cone_v15.npz", direction=np.ones(8), neutral_mean=np.zeros(8), threshold=np.array([0.3]))
            np.savez(cones_dir / "silicon_rogue_cone_v15.npz", direction=np.ones(8), neutral_mean=np.zeros(8), threshold=np.array([0.3]))
            found = discover_silicon_cones(cones_dir)
            self.assertEqual(list(found.keys()), ["alu"])
            loaded = load_silicon_cones(found, expected_d_model=8)
            self.assertAlmostEqual(loaded["alu"].threshold, 0.3, places=5)
            with self.assertRaises(ValueError):
                load_silicon_cones(found, expected_d_model=16)
            bad_p = cones_dir / "bad.npz"
            np.savez(bad_p, direction=np.array([np.nan] * 8), neutral_mean=np.zeros(8), threshold=np.array([0.3]))
            with self.assertRaises(ValueError):
                load_silicon_cones({"alu": bad_p}, expected_d_model=8)
            bad_thr = cones_dir / "bad_thr.npz"
            np.savez(bad_thr, direction=np.ones(8), neutral_mean=np.zeros(8), threshold=np.array([0.3, 0.4]))
            with self.assertRaises(ValueError):
                load_silicon_cones({"alu": bad_thr}, expected_d_model=8)
            # Extreme finite cone weights must normalize safely without overflow to zero/NaN
            huge = cones_dir / "huge.npz"
            np.savez(huge, direction=np.array([1e308] * 8, dtype=np.float64), neutral_mean=np.zeros(8), threshold=np.array([0.3]))
            g_huge = load_silicon_cones({"alu": huge}, expected_d_model=8)["alu"]
            self.assertAlmostEqual(float(np.linalg.norm(g_huge.direction)), 1.0, places=6)

    def test_sqlite_reserved_uri_chars_quoted_tables_and_zero_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_p = Path(td) / "sales?2024#v1%20.sqlite"
            c = sqlite3.connect(str(db_p))
            c.executescript('CREATE TABLE "odd""sales" (yr INTEGER, amt INTEGER); INSERT INTO "odd""sales" VALUES (2019, 100);')
            c.commit(); c.close()
            deck = SiliconCoprocessorDeck()
            self.addCleanup(deck.close)
            attached = deck.attach_db(str(db_p))
            self.assertEqual(attached, str(db_p.resolve()))
            # Previous connection preserved if replacement fails
            with self.assertRaises(FileNotFoundError):
                deck.attach_db(str(Path(td) / "missing.sqlite"))
            self.assertEqual(deck.db_path, str(db_p.resolve()))
            # Valid zero aggregate must NOT be broadened to 1
            tr = run_sqlite_analyst_loop(
                deck.db_conn,
                "Count sales between 2024 and 2025",
                lambda _p: 'SELECT COUNT(*) FROM "odd""sales" WHERE yr BETWEEN 2024 AND 2025',
            )
            self.assertTrue(tr.result.ok)
            self.assertEqual(tr.result.rows, ((0,),))
            self.assertEqual(tr.repaired_by, "none")

    def test_fact_cache_transactional_load_and_unsupported_host_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cache.jsonl"
            cache = PersistentFactCache()
            cache.upsert("k1", "Detector is 480 MHz.")
            cache.save(p)
            bad = Path(td) / "bad.jsonl"
            bad.write_text('{"key": "k2", "fact": "ok"}\nnot-json\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                cache.load(bad)
            self.assertEqual(cache.all_facts(), ["Detector is 480 MHz."])

            deck = SiliconCoprocessorDeck()
            no_mb = types.SimpleNamespace(mem_b=None, mount_fact_bank=lambda _b: 0)
            with self.assertRaises(ValueError):
                deck.update_memory_b(no_mb, _CharTok(), "Detector is 480 MHz.")
            self.assertEqual(deck.facts, [])

            # Key collision after reload + Fact Cone keyword-only assess_fact_epistemic (NEW-P0-01 & NEW-P1-02)
            p2 = Path(td) / "reload.jsonl"
            c2 = PersistentFactCache()
            c2.upsert("fact_0001", "Fact A")
            c2.save(p2)
            fake_mb = types.SimpleNamespace(last_m_t=np.array([[0.65]]), last_p_null=np.array([[0.2]]))
            m_ok = types.SimpleNamespace(mem_b=fake_mb, _fact_bank=object(), mount_fact_bank=lambda bk: 0 if bk is None else len(bk))
            with patch("loom.native.silicon_runtime.encode_memory_b_texts", side_effect=lambda _m, _t, fs: list(fs)):
                deck.load_fact_cache(m_ok, _CharTok(), p2)
                deck.update_memory_b(m_ok, _CharTok(), "Fact B")
                self.assertEqual(deck.facts, ["Fact A", "Fact B"])
            ev = deck.assess_fact_epistemic(m_ok, 0.91, "480 MHz", entropy_nats=0.2)
            self.assertIsNotNone(ev)
            assert ev is not None
            self.assertTrue(ev.startswith("FACT_HIT("))

    def test_serve_rejects_db_and_cli_rejects_ambiguous_router_caches(self) -> None:
        parser = build_parser()
        ns = parser.parse_args(["native", "serve", "--db", "demo.sqlite"])
        with self.assertRaises(ValueError):
            cmd_native_serve(ns, lambda _a: (None, None, {}))
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); carts = root / "cartridges"; carts.mkdir()
            (carts / "a.safetensors").write_bytes(b"")
            (carts / "a.json").write_text('{"kind":"dense_balsort"}', encoding="utf-8")
            (carts / "router_cache_1.npz").write_bytes(b"")
            (carts / "router_cache_2.npz").write_bytes(b"")
            info = resolve_native_bundle(root)
            self.assertTrue(info["router_cache_ambiguous"])
            self.assertIsNone(info["router_cache"])

    def test_slash_command_recovery_on_malformed_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "corrupt.jsonl"
            bad.write_text("{bad json\n", encoding="utf-8")
            deck = SiliconCoprocessorDeck()
            consumed = handle_silicon_slash_command(f"/cache {bad}", None, None, deck, [])
            self.assertTrue(consumed)
            self.assertEqual(deck.facts, [])


@unittest.skipUnless(HAS_MLX, "mlx not installed")
class TestSiliconWiringMLX(unittest.TestCase):
    def test_budget_max_len_stop_holdback_and_multiturn_isolation(self) -> None:
        tok = _CharTok()
        deck = SiliconCoprocessorDeck({"alu": types.SimpleNamespace(is_active=lambda h, drop_first=True: (True, 0.9))})
        deck.score_prompt = lambda m, t, txt: ({"alu": True}, {"alu": 0.9})  # type: ignore[method-assign]

        # 1. Exact max_tokens enforcement & length finish_reason on truncated ALU answer (NEW-P1-01)
        m1 = _SeqModel("done", tok, max_len=64)
        chunks, fin = [], None
        for d, r in stream_generate_native(m1, tok, "User: 987 * 654 =\nAssistant: ", max_tokens=3, coprocessors=deck, user_query="987 * 654 ="):
            if d: chunks.append(d)
            if r is not None: fin = r
        assert fin is not None
        self.assertLessEqual(fin.tokens, 3)
        self.assertEqual("".join(chunks), "645")
        self.assertEqual(fin.stopped_reason, "length")

        # 1b. UTF-8 truncation preserves valid prefix instead of dropping it (NEW-P1-07)
        from loom.native.stream import _emit_incremental
        em, dl, hs = _emit_incremental("", "abc\ufffd", ())
        self.assertEqual((em, dl, hs), ("abc", "abc", False))

        # 2. Stop-string holdback across injected newline + sampled "User:"
        deck_sci = SiliconCoprocessorDeck({"science": types.SimpleNamespace(is_active=lambda h, drop_first=True: (True, 0.8))})
        deck_sci.score_prompt = lambda m, t, txt: ({"science": True}, {"science": 0.8})  # type: ignore[method-assign]
        m2 = _SeqModel("XUser: next", tok, max_len=128)
        chunks2, fin2 = [], None
        for d, r in stream_generate_native(m2, tok, "Molar mass of H2O =", max_tokens=32, stop_strings=("\nUser:",), coprocessors=deck_sci):
            if d: chunks2.append(d)
            if r is not None: fin2 = r
        assert fin2 is not None
        self.assertEqual(fin2.stopped_reason, "stop")
        self.assertEqual("".join(chunks2), " 18.015 g/mol")
        self.assertFalse("".join(chunks2).endswith("\n"))

        # 3. Prior chat turn must NOT contaminate current-turn trigger scanning
        m3 = _SeqModel("Then x = ok", tok, max_len=128)
        hist_prompt = "User: 2 + 2 =\nAssistant: 4\nUser: Continue\nAssistant: "
        _, fin3 = "", None
        for _, r in stream_generate_native(m3, tok, hist_prompt, max_tokens=12, coprocessors=deck, user_query="Continue"):
            if r is not None: fin3 = r
        assert fin3 is not None
        self.assertEqual(fin3.coproc_events, ())

    def test_atlas16_no_silent_fallback_and_scry_free_cone_tap(self) -> None:
        from loom.native.tucker_cartridge import SharedReadAtlasMLX
        from loom.native.vresloop import LoomVResLoopMLX, VResLoopMLXConfig

        atlas = SharedReadAtlasMLX(16, 4, {f"s{i}": (4, 4, 8) for i in range(16)}, top_k=None)
        # Missing/None cache preserves serialized top_k=None
        self.assertIs(wrap_atlas_with_cached_router(atlas, None), atlas)
        self.assertIsNone(atlas.top_k)
        # Corrupt or zero-rank cache raises ValueError even without scry (NEW-P2-01 & NEW-P2-06)
        with tempfile.TemporaryDirectory() as td:
            bad_rc = Path(td) / "router_cache.npz"
            np.savez(bad_rc, bases40=np.zeros((16, 16, 4)))
            with self.assertRaises(ValueError):
                wrap_atlas_with_cached_router(atlas, bad_rc)
            self.assertIsNone(atlas.top_k)
            zero_rc = Path(td) / "zero_rank.npz"
            np.savez(
                zero_rc,
                skill_names=np.array(atlas.skill_names),
                bases40=np.zeros((16, 16, 0), dtype=np.float32),
                q_peel16=np.zeros((16, 16, 0), dtype=np.float32),
                inv_chols40=np.zeros((16, 0, 0), dtype=np.float32),
                proj_means40=np.zeros((16, 0), dtype=np.float32),
                p_mus40=np.zeros((16,), dtype=np.float64),
                p_sds40=np.ones((16,), dtype=np.float64),
                t_prom16=np.array([1.5], dtype=np.float64),
            )
            with self.assertRaises(ValueError):
                wrap_atlas_with_cached_router(atlas, zero_rc)

            # Valid cache with explicit permuted `skill_names` succeeds & binds by name
            sk_perm = list(reversed(atlas.skill_names))
            ok_rc = Path(td) / "ok_router_cache.npz"
            np.savez(
                ok_rc,
                skill_names=np.array(sk_perm),
                bases40=np.ones((16, 16, 4), dtype=np.float32) * 0.1,
                q_peel16=np.ones((16, 16, 4), dtype=np.float32) * 0.1,
                inv_chols40=np.broadcast_to(np.eye(4, dtype=np.float32), (16, 4, 4)).copy(),
                proj_means40=np.zeros((16, 4), dtype=np.float32),
                p_mus40=np.zeros((16,), dtype=np.float64),
                p_sds40=np.ones((16,), dtype=np.float64),
                t_prom16=np.array([1.5], dtype=np.float64),
            )
            try:
                import scry as _sc  # noqa: F401
                wrapped = wrap_atlas_with_cached_router(atlas, ok_rc)
                self.assertEqual(tuple(wrapped.expert_names), tuple(atlas.skill_names))
            except ImportError:
                with self.assertRaises(ImportError):
                    wrap_atlas_with_cached_router(atlas, ok_rc)

        # Cone scoring must succeed without `scry` installed
        cfg = VResLoopMLXConfig(vocab_size=128, d_model=16, n_heads=2, n_kv_heads=1, core_layers=1, d_ff=32, d_ff_core=32, max_len=64)
        model = LoomVResLoopMLX(cfg)
        deck = SiliconCoprocessorDeck({"alu": types.SimpleNamespace(is_active=lambda h, drop_first=True: (True, 0.77))})
        with patch.dict(sys.modules, {"scry": None, "scry.open_set_router_math": None}):
            act, sc = deck.score_prompt(model, _CharTok(), "2 + 2 =")
        self.assertEqual(act, {"alu": True})
        self.assertEqual(sc, {"alu": 0.77})

    def test_real_tiny_mlx_injected_chunk_vs_token_kv_parity(self) -> None:
        from loom.native.kv_cache import VResLoopKVCacheMLX
        from loom.native.vresloop import LoomVResLoopMLX, VResLoopMLXConfig

        cfg = VResLoopMLXConfig(vocab_size=128, d_model=16, n_heads=2, n_kv_heads=1, core_layers=1, d_ff=32, d_ff_core=32, max_len=64)
        model = LoomVResLoopMLX(cfg)
        tok = _CharTok()
        prompt_ids = tok.encode("2+2=").ids
        inj_ids = tok.encode(" 4").ids
        # Exact FP32 parity on mx.cpu (no Metal GEMM/GEMV TF32 split)
        with mx.stream(mx.cpu):
            c_chunk = VResLoopKVCacheMLX(n_core=1, k_loops=2)
            c_tok = VResLoopKVCacheMLX(n_core=1, k_loops=2)
            model(mx.array([prompt_ids], dtype=mx.int32), k_loops=2, cache=c_chunk)
            lg_chunk = model(mx.array([inj_ids], dtype=mx.int32), k_loops=2, cache=c_chunk)
            model(mx.array([prompt_ids], dtype=mx.int32), k_loops=2, cache=c_tok)
            lg_tok = None
            for tid in inj_ids:
                lg_tok = model(mx.array([[tid]], dtype=mx.int32), k_loops=2, cache=c_tok)
            assert lg_tok is not None
            mx.eval(lg_chunk, lg_tok)
            diff_cpu = float(mx.max(mx.abs(lg_chunk[:, -1, :] - lg_tok[:, -1, :])).item())
            self.assertLess(diff_cpu, 1e-4)
        # Also verify Metal full-prefill vs prefill+injected-chunk parity
        c_full = VResLoopKVCacheMLX(n_core=1, k_loops=2)
        c_gpu = VResLoopKVCacheMLX(n_core=1, k_loops=2)
        lg_full = model(mx.array([prompt_ids + inj_ids], dtype=mx.int32), k_loops=2, cache=c_full)
        model(mx.array([prompt_ids], dtype=mx.int32), k_loops=2, cache=c_gpu)
        lg_gpu = model(mx.array([inj_ids], dtype=mx.int32), k_loops=2, cache=c_gpu)
        mx.eval(lg_full, lg_gpu)
        self.assertLess(float(mx.max(mx.abs(lg_full[:, -1, :] - lg_gpu[:, -1, :])).item()), 1e-4)

    def test_server_sse_and_json_coprocessor_parity(self) -> None:
        tok = _CharTok()
        model = _SeqModel("x", tok, max_len=128)
        deck = SiliconCoprocessorDeck({"alu": types.SimpleNamespace(is_active=lambda h, drop_first=True: (True, 0.88))})
        deck.score_prompt = lambda m, t, txt: ({"alu": True}, {"alu": 0.88})  # type: ignore[method-assign]
        model._silicon_deck = deck
        state = NativeServerState(model, tok, {}, model_id="v15-test", default_k=1)
        srv = HTTPServer(("127.0.0.1", 0), make_native_handler(state))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            body = json.dumps({"messages": [{"role": "user", "content": "987 * 654 ="}], "max_tokens": 16}).encode("utf-8")
            with urlopen(Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}, method="POST")) as r:
                comp = json.loads(r.read().decode("utf-8"))
            self.assertEqual(comp["choices"][0]["message"]["content"], "645498")
            self.assertEqual(comp["loom_meta"]["coproc_events"], ["ALU(0.88)"])

            body_s = json.dumps({"messages": [{"role": "user", "content": "987 * 654 ="}], "max_tokens": 16, "stream": True}).encode("utf-8")
            with urlopen(Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body_s, headers={"Content-Type": "application/json"}, method="POST")) as r:
                raw_sse = r.read().decode("utf-8")
            self.assertIn("645498", raw_sse)
            self.assertIn("ALU(0.88)", raw_sse)
            # Assistant-ending history must NOT retrigger earlier user math (NEW-P1-06)
            body_a = json.dumps({
                "messages": [{"role": "user", "content": "987 * 654 ="}, {"role": "assistant", "content": "645498"}],
                "max_tokens": 8,
            }).encode("utf-8")
            with urlopen(Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body_a, headers={"Content-Type": "application/json"}, method="POST")) as r:
                comp_a = json.loads(r.read().decode("utf-8"))
            self.assertEqual(comp_a["loom_meta"]["coproc_events"], [])
        finally:
            srv.shutdown(); srv.server_close()


if __name__ == "__main__":
    unittest.main()
