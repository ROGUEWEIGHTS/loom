# Depends on: __future__, http.server, json, pathlib, re, struct, tempfile, threading, unittest, numpy, loom.pack.{remote_http,remote_stream,schema}.
# Provides: Pure-CPU loopback HTTP-Range tests proving RemoteShardStreamReader extracts exact bit-identical LoomCore backbones and sparse `.loomcart/` slices (both packed switch_mlp and per-expert layouts) while transferring a tiny fraction of total shard bytes.
"""Pure-CPU loopback HTTP-Range tests for RemoteRangeClient & RemoteShardStreamReader."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import struct
import tempfile
import threading
import unittest

import numpy as np

from loom.pack.remote_http import resolve_repo_base_url
from loom.pack.remote_stream import RemoteShardStreamReader, default_structural_keep_fn
from loom.pack.schema import validate_loomcore, validate_package


def _write_safetensors(path: Path, tensors: dict[str, tuple[np.ndarray, str]]) -> None:
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    cur = 0
    for k, (arr, dt) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[k] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [cur, cur + len(raw)]}
        blobs.append(raw)
        cur += len(raw)
    hdr_b = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr_b += b" " * ((8 - (len(hdr_b) % 8)) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_b)))
        f.write(hdr_b)
        for b in blobs:
            f.write(b)


def _read_safetensors(path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        for k, m in hdr.items():
            if k == "__metadata__":
                continue
            off0, off1 = m["data_offsets"]
            f.seek(base + off0)
            out[k] = (m["dtype"], tuple(m["shape"]), f.read(off1 - off0))
    return out


class _RangeFixtureServer:
    """Minimal loopback HTTP server implementing RFC 7233 single byte-range responses."""

    def __init__(self, root: Path):
        self.root = root
        self.range_hits = 0

        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_HEAD(self) -> None:  # noqa: N802
                rel = self.path.lstrip("/")
                fp = (outer.root / rel).resolve()
                if not fp.is_file() or outer.root.resolve() not in fp.parents:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(fp.stat().st_size))
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                rel = self.path.lstrip("/")
                fp = (outer.root / rel).resolve()
                if not fp.is_file() or outer.root.resolve() not in fp.parents:
                    self.send_error(404)
                    return
                data = fp.read_bytes()
                rng = self.headers.get("Range")
                if rng:
                    m = re.match(r"bytes=(\d+)-(\d*)", rng)
                    if not m:
                        self.send_error(416)
                        return
                    s = int(m.group(1))
                    e = int(m.group(2)) if m.group(2) else len(data) - 1
                    e = min(e, len(data) - 1)
                    chunk = data[s : e + 1]
                    outer.range_hits += 1
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {s}-{e}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


class TestRemoteStream(unittest.TestCase):
    def test_url_resolution_and_filter(self) -> None:
        self.assertEqual(
            resolve_repo_base_url("org/model-397b", revision="main"),
            "https://huggingface.co/org/model-397b/resolve/main",
        )
        self.assertEqual(resolve_repo_base_url("http://127.0.0.1:9000/"), "http://127.0.0.1:9000")
        self.assertTrue(default_structural_keep_fn("language_model.model.layers.4.mlp.gate.weight"))
        self.assertTrue(default_structural_keep_fn("language_model.model.layers.4.mlp.shared_expert.down_proj.weight"))
        self.assertFalse(default_structural_keep_fn("language_model.model.layers.4.mlp.switch_mlp.gate_proj.weight"))
        self.assertFalse(default_structural_keep_fn("model.layers.4.mlp.experts.12.down_proj.weight"))
        self.assertFalse(default_structural_keep_fn("vision_tower.blocks.0.weight"))

    def test_packed_switch_mlp_remote_core_and_cartridge(self) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            root.mkdir()
            (root / "config.json").write_text(
                json.dumps({"model_type": "qwen3_5_moe_text", "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}})
            )
            (root / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 32768}))

            embed = rng.integers(0, 65535, size=(16, 8), dtype=np.uint16)
            gate = rng.standard_normal((16, 8)).astype(np.float32)
            # 16 experts x (8, 4) U32 packed weights + BF16 scales/biases
            w_g = rng.integers(0, 2**31, size=(16, 8, 4), dtype=np.uint32)
            s_g = rng.integers(0, 65535, size=(16, 8, 1), dtype=np.uint16)
            b_g = rng.integers(0, 65535, size=(16, 8, 1), dtype=np.uint16)
            w_u = rng.integers(0, 2**31, size=(16, 8, 4), dtype=np.uint32)
            w_d = rng.integers(0, 2**31, size=(16, 4, 8), dtype=np.uint32)
            vis = rng.standard_normal((32, 32)).astype(np.float32)

            k_emb = "language_model.model.embed_tokens.weight"
            k_gate = "language_model.model.layers.4.mlp.gate.weight"
            k_wg = "language_model.model.layers.4.mlp.switch_mlp.gate_proj.weight"
            k_sg = "language_model.model.layers.4.mlp.switch_mlp.gate_proj.scales"
            k_bg = "language_model.model.layers.4.mlp.switch_mlp.gate_proj.biases"
            k_wu = "language_model.model.layers.4.mlp.switch_mlp.up_proj.weight"
            k_wd = "language_model.model.layers.4.mlp.switch_mlp.down_proj.weight"
            k_vis = "vision_tower.patch_embed.weight"

            _write_safetensors(root / "shard-00001.safetensors", {k_emb: (embed, "BF16"), k_gate: (gate, "F32"), k_vis: (vis, "F32")})
            _write_safetensors(
                root / "shard-00002.safetensors",
                {k_wg: (w_g, "U32"), k_sg: (s_g, "BF16"), k_bg: (b_g, "BF16"), k_wu: (w_u, "U32"), k_wd: (w_d, "U32")},
            )
            wmap = {
                k_emb: "shard-00001.safetensors", k_gate: "shard-00001.safetensors", k_vis: "shard-00001.safetensors",
                k_wg: "shard-00002.safetensors", k_sg: "shard-00002.safetensors", k_bg: "shard-00002.safetensors",
                k_wu: "shard-00002.safetensors", k_wd: "shard-00002.safetensors",
            }
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))

            srv = _RangeFixtureServer(root)
            try:
                cache = Path(td) / "hdr_cache"
                reader = RemoteShardStreamReader(srv.url, cache_dir=cache, max_workers=2)
                info = reader.inspect_remote()
                self.assertEqual(info["expert_layout"], "switch_mlp")
                self.assertEqual(info["n_core_tensors"], 2)

                core_out = Path(td) / "core"
                core_man = reader.extract_structural_os(core_out, donor_id="toy_397b")
                validate_loomcore(core_out)
                self.assertEqual(core_man["n_tensors"], 2)
                got_core = _read_safetensors(core_out / "loomcore.safetensors")
                self.assertEqual(set(got_core.keys()), {k_emb, k_gate})
                self.assertEqual(got_core[k_emb][2], embed.tobytes())
                self.assertEqual(got_core[k_gate][2], gate.tobytes())

                # Pack only 3 experts [2, 3, 11] (note contiguous run 2..3 + single 11)
                man_in = {
                    "schema_version": "1.0", "kind": "loomcart", "domain_id": "ai_research",
                    "discovery_mechanism": "manifold_scry_3d", "routing_policy": "zero_masked",
                    "expert_map": {"4": [2, 3, 11]}, "control_map": {"4": [0, 5, 14]},
                }
                cart_out = Path(td) / "ai.loomcart"
                cman = reader.pack_cartridge_remote(man_in, cart_out)
                validate_package(cart_out, strict_mechanism=True)
                self.assertEqual(cman["pruning"]["k_kept"], 3)
                got_cart = _read_safetensors(cart_out / "experts.safetensors")
                np.testing.assert_array_equal(
                    np.frombuffer(got_cart["L4_gate_proj_weight"][2], dtype=np.uint32).reshape(3, 8, 4),
                    w_g[[2, 3, 11]],
                )
                np.testing.assert_array_equal(
                    np.frombuffer(got_cart["L4_gate_proj_scales"][2], dtype=np.uint16).reshape(3, 8, 1),
                    s_g[[2, 3, 11]],
                )
                np.testing.assert_array_equal(
                    np.frombuffer(got_cart["L4_down_proj_weight"][2], dtype=np.uint32).reshape(3, 4, 8),
                    w_d[[2, 3, 11]],
                )
                # Confirm total fetched bytes is far below full shard2 + vision bytes
                total_repo_bytes = sum((root / fn).stat().st_size for fn in ("shard-00001.safetensors", "shard-00002.safetensors"))
                self.assertLess(reader.client.bytes_fetched, total_repo_bytes)
                self.assertGreater(srv.range_hits, 4)
            finally:
                reader.client.close()
                srv.close()

    def test_per_expert_layout_remote_pack(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo_per_exp"
            root.mkdir()
            (root / "config.json").write_text(json.dumps({"model_type": "deepseek_v41_text"}))
            tensors: dict[str, tuple[np.ndarray, str]] = {}
            arrays: dict[int, np.ndarray] = {}
            for e in range(6):
                arr = rng.integers(0, 65535, size=(4, 4), dtype=np.uint16)
                arrays[e] = arr
                tensors[f"model.layers.4.mlp.experts.{e}.down_proj.weight"] = (arr, "BF16")
            _write_safetensors(root / "model.safetensors", tensors)
            srv = _RangeFixtureServer(root)
            try:
                reader = RemoteShardStreamReader(srv.url, max_workers=2)
                self.assertEqual(reader.expert_layout, "per_expert")
                man_in = {
                    "schema_version": "1.0", "kind": "loomcart", "domain_id": "ds_gem",
                    "discovery_mechanism": "static_scry_3d_blind", "routing_policy": "zero_masked",
                    "expert_map": {"4": [1, 4]}, "control_map": {"4": [0, 2]},
                }
                cart_out = Path(td) / "ds.loomcart"
                cman = reader.pack_cartridge_remote(man_in, cart_out, projs=("down_proj",), attrs=("weight",))
                validate_package(cart_out, strict_mechanism=True)
                self.assertEqual(cman["expert_quantization"], {"bits": 16, "group_size": 0, "mode": "bf16"})
                got = _read_safetensors(cart_out / "experts.safetensors")
                expected = np.stack([arrays[1], arrays[4]], axis=0)
                np.testing.assert_array_equal(
                    np.frombuffer(got["L4_down_proj_weight"][2], dtype=np.uint16).reshape(2, 4, 4),
                    expected,
                )
            finally:
                reader.client.close()
                srv.close()

    def test_remote_http_auth_host_guard_and_open_range_200_slice(self) -> None:
        from unittest.mock import patch
        from loom.pack.remote_http import RemoteRangeClient

        seen_hdrs: list[dict[str, str]] = []
        class _FakeResp:
            status = 200
            def read(self): return b"0123456789"
            def getheaders(self): return [("Content-Length", "10")]
        class _FakeConn:
            def request(self, method, path, headers): seen_hdrs.append(dict(headers))
            def getresponse(self): return _FakeResp()
            def close(self): pass

        client = RemoteRangeClient("https://evil-huggingface.co/org/repo", token="secret-tok")
        with patch.object(client, "_get_conn", return_value=_FakeConn()):
            # Must NOT send HF Bearer token to lookalike domain evil-huggingface.co
            raw = client.fetch_bytes("f.bin", start=4, end_inclusive=None)
        self.assertEqual(raw, b"456789")
        self.assertTrue(all("Authorization" not in h for h in seen_hdrs))

        # Must NOT send HF Bearer token over plain http:// even on huggingface.co
        seen_hdrs.clear()
        client_http = RemoteRangeClient("http://huggingface.co/org/repo", token="secret-tok")
        with patch.object(client_http, "_get_conn", return_value=_FakeConn()):
            client_http.fetch_bytes("f.bin", start=0, end_inclusive=3)
        self.assertTrue(all("Authorization" not in h for h in seen_hdrs))

        # Must reject mismatched Content-Range start offset on 206 Partial Content
        client_fast = RemoteRangeClient("https://evil-huggingface.co/org/repo", token="secret-tok", max_retries=1)
        class _Bad206Resp:
            status = 206
            def read(self): return b"0123"
            def getheaders(self): return [("Content-Range", "bytes 0-3/10"), ("Content-Length", "4")]
        class _Bad206Conn:
            def request(self, method, path, headers): pass
            def getresponse(self): return _Bad206Resp()
            def close(self): pass
        with patch.object(client_fast, "_get_conn", return_value=_Bad206Conn()):
            with self.assertRaises(RuntimeError):
                client_fast.fetch_bytes("f.bin", start=4, end_inclusive=7)

        # Must reject oversized 200 OK Content-Length before reading GET body on range request
        get_read_called = False
        last_method = ""
        class _Huge200Resp:
            status = 200
            def read(self):
                nonlocal get_read_called
                if last_method == "GET":
                    get_read_called = True
                return b""
            def getheaders(self): return [("Content-Length", str(200 * 1024 * 1024))]
        class _Huge200Conn:
            def request(self, method, path, headers):
                nonlocal last_method
                last_method = method
            def getresponse(self): return _Huge200Resp()
            def close(self): pass
        with patch.object(client_fast, "_get_conn", return_value=_Huge200Conn()):
            with self.assertRaises(RuntimeError):
                client_fast.fetch_bytes("f.bin", start=0, end_inclusive=7)
        self.assertFalse(get_read_called)

    def test_remote_header_cache_is_repo_namespaced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r1, r2 = Path(td) / "repo1", Path(td) / "repo2"
            r1.mkdir(); r2.mkdir()
            (r1 / "config.json").write_text("{}")
            (r2 / "config.json").write_text("{}")
            _write_safetensors(r1 / "model.safetensors", {"a": (np.zeros((2, 2), dtype=np.float32), "F32")})
            _write_safetensors(r2 / "model.safetensors", {"b": (np.ones((2, 2), dtype=np.float32), "F32")})
            s1, s2 = _RangeFixtureServer(r1), _RangeFixtureServer(r2)
            try:
                cache = Path(td) / "shared_cache"
                rd1 = RemoteShardStreamReader(s1.url, cache_dir=cache)
                rd2 = RemoteShardStreamReader(s2.url, cache_dir=cache)
                try:
                    self.assertIn("a", rd1.client.fetch_safetensors_header("model.safetensors")[1])
                    self.assertIn("b", rd2.client.fetch_safetensors_header("model.safetensors")[1])
                finally:
                    rd1.client.close(); rd2.client.close()
            finally:
                s1.close(); s2.close()

    def test_remote_fetch_many_ranges_bounds_connection_pool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            (repo / "blob.bin").write_bytes(bytes(range(256)) * 4)
            srv = _RangeFixtureServer(repo)
            from loom.pack.remote_http import RemoteRangeClient
            client = RemoteRangeClient(srv.url)
            try:
                items = [(i, "blob.bin", i * 4, i * 4 + 3) for i in range(16)]
                for _ in range(5):
                    got = client.fetch_many_ranges(items, max_workers=6)
                    self.assertEqual(len(got), 16)
                # Repeated ThreadPoolExecutor batches must reuse pooled sockets instead of leaking FDs
                self.assertLessEqual(len(client._live_conns), 6)
            finally:
                client.close()
                self.assertEqual(len(client._live_conns), 0)
                srv.close()


if __name__ == "__main__":
    unittest.main()
