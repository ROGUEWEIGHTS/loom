# Depends on: __future__, http.server, json, pathlib, sqlite3, tempfile, threading, types, unittest, urllib.error, urllib.request, loom.cli, loom.native.{bundle,packs,server,silicon_runtime}.
# Provides: Pure-CPU unit & HTTP tests certifying `loom.native.packs` (version/family deduplication, short-alias resolution, manifest & synthesized packs, zero-flag full loadout, `--bare`, auto-SQL on `--db`/`/db`, REPL `/pack`/`/packs`/`/mount all`/`/unmount all`, and `/v1/packs` + transactional `"pack"` server endpoints).
"""Unit and HTTP tests for `loom.native.packs` ergonomics across CLI, REPL, and OpenAI server."""

from __future__ import annotations

from http.server import HTTPServer
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import types
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from loom.cli import build_parser
from loom.native.bundle import resolve_native_bundle, write_native_bundle_manifest
from loom.native.packs import (
    apply_cartridge_pack,
    discover_packs,
    ensure_sql_cartridge_mounted,
    handle_pack_slash_command,
    latest_by_family,
    plan_initial_loadout,
    resolve_cartridge_alias,
    select_chat_driver,
    select_sql_cartridge,
)
from loom.native.server import NativeServerState, make_native_handler
from loom.native.silicon_runtime import SiliconCoprocessorDeck, handle_silicon_slash_command

V15_FULL_CATALOG = {
    "atlas16": Path("atlas16.safetensors"),
    "chat_abstention_v3": Path("chat_abstention_v3.safetensors"),
    "chat_instruct": Path("chat_instruct.safetensors"),
    "gsm8k_math_v1": Path("gsm8k_math_v1.safetensors"),
    "linux_bash_v1": Path("linux_bash_v1.safetensors"),
    "rust_systems_v1": Path("rust_systems_v1.safetensors"),
    "science_arc_v1": Path("science_arc_v1.safetensors"),
    "sql_analyst_v1": Path("sql_analyst_v1.safetensors"),
    "sql_analyst_v2": Path("sql_analyst_v2.safetensors"),
    "tech_explain_v1": Path("tech_explain_v1.safetensors"),
}


class _FakeModel:
    def __init__(self) -> None:
        self._cartridges: dict[str, Path] = {}
        self._cart_alphas: dict[str, float] = {}
        self._cart_router = types.SimpleNamespace(baselines={}, pinned=set())
        self._routed_names = None
        self._fact_bank = None
        self._cart_pass_mask = None
        self._bundle_avail: dict[str, Path] = {}
        self._bundle_router_cache_spec = (None, False)

    def list_cartridges(self) -> list[str]:
        return sorted(self._cartridges.keys())

    def mount_cartridge(self, name: str, source: Path | str, *, alpha: float = 1.0) -> None:
        self._cartridges[name] = Path(source)
        self._cart_alphas[name] = float(alpha)

    def unmount_cartridge(self, name: str) -> bool:
        self._cart_alphas.pop(name, None)
        self._cart_router.baselines.pop(name, None)
        return self._cartridges.pop(name, None) is not None

    def set_cartridge_alpha(self, name: str | None, alpha: float) -> None:
        for k in (list(self._cartridges) if name is None else ([name] if name in self._cartridges else [])):
            self._cart_alphas[k] = float(alpha)

    def set_cartridge_pass_mask(self, mask) -> None:
        self._cart_pass_mask = mask

    def mount_fact_bank(self, _src) -> int:
        self._fact_bank = None
        return 0


class TestNativePacksPureCPU(unittest.TestCase):
    def test_version_dedup_chat_driver_and_short_aliases(self) -> None:
        keys = list(V15_FULL_CATALOG.keys())
        self.assertEqual(select_chat_driver(keys), "chat_abstention_v3")
        self.assertEqual(select_chat_driver(["chat_instruct", "sql_analyst_v1"]), "chat_instruct")
        self.assertEqual(select_sql_cartridge(keys), "sql_analyst_v2")
        dedup = latest_by_family(keys)
        self.assertIn("chat_abstention_v3", dedup)
        self.assertNotIn("chat_instruct", dedup)
        self.assertIn("sql_analyst_v2", dedup)
        self.assertNotIn("sql_analyst_v1", dedup)
        self.assertEqual(len(dedup), 8)

        # Short aliases resolve cleanly to highest version
        self.assertEqual(resolve_cartridge_alias("sql", V15_FULL_CATALOG), "sql_analyst_v2")
        self.assertEqual(resolve_cartridge_alias("sql_analyst", V15_FULL_CATALOG), "sql_analyst_v2")
        self.assertEqual(resolve_cartridge_alias("sql_analyst_v1", V15_FULL_CATALOG), "sql_analyst_v1")
        self.assertEqual(resolve_cartridge_alias("rust", V15_FULL_CATALOG), "rust_systems_v1")
        self.assertEqual(resolve_cartridge_alias("bash", V15_FULL_CATALOG), "linux_bash_v1")
        self.assertEqual(resolve_cartridge_alias("math", V15_FULL_CATALOG), "gsm8k_math_v1")
        self.assertEqual(resolve_cartridge_alias("science", V15_FULL_CATALOG), "science_arc_v1")
        self.assertEqual(resolve_cartridge_alias("tech", V15_FULL_CATALOG), "tech_explain_v1")
        self.assertEqual(resolve_cartridge_alias("atlas", V15_FULL_CATALOG), "atlas16")
        self.assertEqual(resolve_cartridge_alias("chat", V15_FULL_CATALOG), "chat_abstention_v3")
        self.assertIsNone(resolve_cartridge_alias("nonexistent", V15_FULL_CATALOG))

    def test_plan_initial_loadout_defaults_packs_bare_and_auto_sql(self) -> None:
        # Zero-flag `loom native chat` -> full conflict-free brain
        to_m, pins, pk = plan_initial_loadout(V15_FULL_CATALOG, chat_mode=True, default_full=True)
        self.assertEqual(pk, "full")
        self.assertEqual(len(to_m), 8)
        self.assertIn("chat_abstention_v3", pins)
        self.assertNotIn("sql_analyst_v1", to_m)
        self.assertNotIn("chat_instruct", to_m)

        # `--bare` gives 0 cartridges; conflicting flags fail loudly
        self.assertEqual(plan_initial_loadout(V15_FULL_CATALOG, bare=True, chat_mode=True, default_full=True), ([], [], "bare"))
        with self.assertRaises(ValueError):
            plan_initial_loadout(V15_FULL_CATALOG, bare=True, explicit_mounts=["sql"])
        with self.assertRaises(ValueError):
            plan_initial_loadout(V15_FULL_CATALOG, pack="unknown_pack")

        # Explicit `--pack sql` respects exact pack definition even in chat mode
        m_sql, p_sql, pk_sql = plan_initial_loadout(V15_FULL_CATALOG, pack="sql", chat_mode=True, default_full=True)
        self.assertEqual((m_sql, p_sql, pk_sql), (["sql_analyst_v2"], [], "sql"))

        # Explicit `--mount rust` in chat mode auto-pins chat driver + mounts rust_systems_v1
        m_r, p_r, _ = plan_initial_loadout(V15_FULL_CATALOG, explicit_mounts=["rust"], chat_mode=True, default_full=True)
        self.assertEqual(m_r, ["chat_abstention_v3", "rust_systems_v1"])
        self.assertEqual(p_r, ["chat_abstention_v3"])

        # One-shot `generate --db shop.sqlite` auto-mounts latest SQL cartridge
        m_db, p_db, _ = plan_initial_loadout(V15_FULL_CATALOG, has_db=True, chat_mode=False, default_full=False)
        self.assertEqual(m_db, ["sql_analyst_v2"])
        self.assertEqual(p_db, [])

        # Manifest custom pack overlay works + chat_v4+ supersedes legacy tech_explain_v1 in full/dev packs
        packs = discover_packs(V15_FULL_CATALOG, {"custom": {"cartridges": ["chat", "sql", "rust"], "description": "Custom"}})
        self.assertEqual(packs["custom"]["cartridges"], ["chat_abstention_v3", "sql_analyst_v2", "rust_systems_v1"])
        self.assertEqual(packs["custom"]["pinned"], ["chat_abstention_v3"])
        self.assertIn("launch6", packs)
        v4_cat = {**V15_FULL_CATALOG, "chat_v5": Path("chat_v5.safetensors")}
        v4_packs = discover_packs(v4_cat)
        self.assertEqual(select_chat_driver(list(v4_cat)), "chat_v5")
        self.assertNotIn("tech_explain_v1", v4_packs["full"]["cartridges"])
        self.assertEqual(resolve_cartridge_alias("tech", v4_cat), "tech_explain_v1")
        myth_cat = {**v4_cat, "myth_literature_v2": Path("myth_literature_v2.safetensors")}
        self.assertEqual(resolve_cartridge_alias("myth", myth_cat), "myth_literature_v2")
        self.assertEqual(resolve_cartridge_alias("literature", myth_cat), "myth_literature_v2")

    def test_cli_flags_manifest_packs_and_repl_commands(self) -> None:
        parser = build_parser()
        ns_chat = parser.parse_args(["native", "chat"])
        self.assertTrue(ns_chat._default_full)
        ns_serve = parser.parse_args(["native", "serve"])
        self.assertTrue(ns_serve._default_full)
        ns_gen = parser.parse_args(["native", "generate", "--prompt", "hi", "--pack", "dev"])
        self.assertFalse(ns_gen._default_full)
        self.assertEqual(ns_gen.pack, "dev")

        # Manifest pack discovery + REPL `/pack`, `/mount all`, `/unmount all`, and `/db` auto-SQL
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); carts = root / "cartridges"; carts.mkdir()
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            (root / "weights_fp32.safetensors").write_bytes(b"")
            for nm in ("chat_abstention_v3", "sql_analyst_v2", "rust_systems_v1"):
                (carts / f"{nm}.safetensors").write_bytes(b"x")
                (carts / f"{nm}.json").write_text('{"kind":"tucker_swiglu"}', encoding="utf-8")
            write_native_bundle_manifest(
                root, model_id="test", arch_config={},
                packs={"coding": {"cartridges": ["chat_abstention_v3", "rust_systems_v1"], "description": "Rust chat"}},
            )
            info = resolve_native_bundle(root)
            self.assertIn("coding", info["manifest_packs"])

            m = _FakeModel()
            m._bundle_avail = info["cartridges"]
            mount_fn = lambda nm, fp: m.mount_cartridge(nm, fp)
            self.assertTrue(handle_pack_slash_command("/pack coding", m, info["cartridges"], mount_fn, manifest_packs=info["manifest_packs"]))
            self.assertEqual(m.list_cartridges(), ["chat_abstention_v3", "rust_systems_v1"])
            self.assertTrue(handle_pack_slash_command("/unmount all", m, info["cartridges"], mount_fn))
            self.assertEqual(m.list_cartridges(), [])
            self.assertTrue(handle_pack_slash_command("/mount sql", m, info["cartridges"], mount_fn))
            self.assertEqual(m.list_cartridges(), ["sql_analyst_v2"])
            self.assertTrue(handle_pack_slash_command("/unmount sql", m, info["cartridges"], mount_fn))
            self.assertEqual(m.list_cartridges(), [])

            # `/db` auto-mounts latest SQL cartridge when none mounted
            db_p = root / "shop.sqlite"
            c = sqlite3.connect(str(db_p)); c.execute("CREATE TABLE t (id INT);"); c.commit(); c.close()
            deck = SiliconCoprocessorDeck()
            self.addCleanup(deck.close)
            self.assertIsNotNone(ensure_sql_cartridge_mounted(m, info["cartridges"], mount_fn))
            self.assertEqual(m.list_cartridges(), ["sql_analyst_v2"])
            m.unmount_cartridge("sql_analyst_v2")
            self.assertTrue(handle_silicon_slash_command(f"/db {db_p}", m, None, deck, []))
            self.assertEqual(deck.db_path, str(db_p.resolve()))

    def test_http_server_packs_and_short_alias_hot_swap(self) -> None:
        m = _FakeModel()
        state = NativeServerState(m, None, V15_FULL_CATALOG, model_id="v15-test", default_k=4)
        srv = HTTPServer(("127.0.0.1", 0), make_native_handler(state))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/v1/packs") as r:
                p_data = json.loads(r.read().decode("utf-8"))
            self.assertIn("full", p_data["packs"])
            self.assertIn("dev", p_data["packs"])
            self.assertEqual(len(p_data["packs"]["full"]["cartridges"]), 8)

            # Switch entire loadout to `dev` pack via POST /v1/cartridges
            req_p = Request(
                f"http://127.0.0.1:{port}/v1/cartridges",
                data=json.dumps({"pack": "dev"}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with urlopen(req_p) as r:
                st = json.loads(r.read().decode("utf-8"))
            self.assertEqual(
                st["mounted_cartridges"],
                ["chat_abstention_v3", "linux_bash_v1", "rust_systems_v1", "sql_analyst_v2", "tech_explain_v1"],
            )

            # Mount by short alias `math` and unmount all
            req_m = Request(
                f"http://127.0.0.1:{port}/v1/cartridges",
                data=json.dumps({"mount": "math"}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with urlopen(req_m) as r:
                st2 = json.loads(r.read().decode("utf-8"))
            self.assertIn("gsm8k_math_v1", st2["mounted_cartridges"])

            req_u = Request(
                f"http://127.0.0.1:{port}/v1/cartridges",
                data=json.dumps({"unmount": "all"}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with urlopen(req_u) as r:
                st3 = json.loads(r.read().decode("utf-8"))
            self.assertEqual(st3["mounted_cartridges"], [])

            # Unknown pack returns structured 404
            req_bad = Request(
                f"http://127.0.0.1:{port}/v1/cartridges",
                data=json.dumps({"pack": "does_not_exist"}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(req_bad)
            self.assertEqual(ctx.exception.code, 404)
        finally:
            srv.shutdown(); srv.server_close()


if __name__ == "__main__":
    unittest.main()
