# Depends on: __future__, json, pathlib, tempfile, unittest, numpy, loom.pack.bridge, loom.scry_moe.{graph,sparse_graph}, loom.runtime.{qwen35_engine,qwen35_streamer}.
# Provides: Pure-CPU tests verifying sparse 397B scry 3D graph parity vs dense graphs, fast DC removal parity, SVD Plato's Key compression, delta_of chain provenance, and mocked Native/CrossFamily Qwen3.5-397B streaming with BPE rewind.
"""Pure-CPU tests for large-scale sparse scry cartography & Qwen3.5-397B runtime/streamers."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from loom.pack.bridge import compress_key_svd, project_plato_key_np
from loom.runtime.qwen35_engine import (
    Qwen35LoomRuntime,
    collect_cartridge_provenance,
    resolve_cartridge_chain,
)
from loom.runtime.qwen35_streamer import CrossFamily397BStreamer, Native397BStreamer
from loom.scry_moe.graph import (
    compute_content_feed_matrix,
    compute_router_wake_matrix,
    remove_layer_dc_directions,
)
from loom.scry_moe.sparse_graph import (
    build_sparse_scry_graph,
    diffuse_manifold_sparse,
    exact_or_subspace_topk_svd_np,
    propagate_sparse_scry,
    remove_layer_dc_fast,
    score_dc_static_glue,
)


class _ToyTok:
    eos_token_id = 0

    def __init__(self, vocab: dict[str, int]):
        self.v = vocab
        self.inv = {i: s for s, i in vocab.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [self.v.get(ch, 1) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(self.inv.get(int(i), "?") for i in ids)


class _ToyHostModel:
    def __init__(self, d: int = 4):
        self.d = d
        self.model = self
        self.layers = [lambda x, *a, **k: x for _ in range(4)]

    def make_cache(self) -> list[int]:
        return [0] * 4

    def trim_cache(self, cache: list[int], n: int) -> None:
        for i in range(len(cache)):
            cache[i] = max(0, cache[i] - n)

    def __call__(self, inp: np.ndarray, cache: list[int] | None = None) -> np.ndarray:
        t = inp.shape[1]
        x = np.ones((1, t, self.d), dtype=np.float32)
        for lyr in self.layers:
            x = lyr(x)
        return x


class _ToyCore:
    def __init__(self, seq: list[int], tok: _ToyTok):
        self.seq = list(seq)
        self.pos = 0
        self.tok = tok
        self.model = self
        self.targs = type("T", (), {"tie_word_embeddings": True})()

    def make_cache(self) -> list[int]:
        return [0]

    def unmount(self) -> None:
        return

    def next_logits(self, t_len: int) -> np.ndarray:
        out = np.full((1, t_len, 16), -10.0, dtype=np.float32)
        nxt = self.seq[self.pos] if self.pos < len(self.seq) else 0
        self.pos += 1
        out[0, -1, nxt] = 10.0
        return out


class _Toy397Runtime(Qwen35LoomRuntime):
    def __init__(self, core: _ToyCore):
        super().__init__(core=core)

    def embed_tokens(self, token_ids) -> np.ndarray:
        return np.zeros((1, len(token_ids), 4), dtype=np.float32)

    def forward_native(self, token_ids, cache=None) -> np.ndarray:
        return self.core.next_logits(len(token_ids))

    def forward_from_cut(self, cut_layer: int, h_in: np.ndarray, cache=None) -> np.ndarray:
        return self.core.next_logits(h_in.shape[1])


class TestSparseScryAndQwen35(unittest.TestCase):
    def test_subspace_svd_dc_fast_and_sparse_graph_parity(self) -> None:
        rng = np.random.default_rng(7)
        mat = rng.standard_normal((32, 24)).astype(np.float64)
        u_ex, s_ex, _ = np.linalg.svd(mat, full_matrices=False)
        u_ap, s_ap = exact_or_subspace_topk_svd_np(mat, rank=6, oversample=8, n_iter=3)
        np.testing.assert_allclose(s_ap, s_ex[:6], rtol=1e-3, atol=1e-3)
        self.assertEqual(u_ap.shape, (32, 6))
        np.testing.assert_allclose(u_ap.T @ u_ap, np.eye(6), atol=1e-5)

        n_l, n_e, d, r = 3, 6, 16, 4
        u_out = np.zeros((n_l, n_e, d, r), dtype=np.float32)
        u_in = np.zeros((n_l, n_e, d, r), dtype=np.float32)
        s_out = rng.uniform(0.5, 2.0, size=(n_l, n_e, r)).astype(np.float32)
        s_in = rng.uniform(0.5, 2.0, size=(n_l, n_e, r)).astype(np.float32)
        for li in range(n_l):
            for e in range(n_e):
                u_out[li, e] = np.linalg.qr(rng.standard_normal((d, r)))[0]
                u_in[li, e] = np.linalg.qr(rng.standard_normal((d, r)))[0]
        r_unit = rng.standard_normal((n_l, n_e, d)).astype(np.float32)
        r_unit /= np.linalg.norm(r_unit, axis=-1, keepdims=True)

        # Fast DC removal matches dense reference retention fractions & stays finite on rank-deficient DC collapse
        u_fast, s_fast, ret_fast = remove_layer_dc_fast(u_out, s_out, n_dc=2)
        _, s_ref, ret_ref = remove_layer_dc_directions(u_out, s_out, n_dc=2)
        self.assertTrue(np.all(np.isfinite(u_fast)))
        np.testing.assert_allclose(ret_fast, ret_ref, atol=1e-4)
        np.testing.assert_allclose(s_fast, s_ref, atol=1e-4)

        # Regression: rank-1 shared DC axis dropped to zero must NOT overflow float16 u_clean to inf/nan
        u_deg = np.zeros((1, 4, 8, 2), dtype=np.float32)
        u_deg[0, :, 0, 0] = 1.0  # identical rank-1 DC axis across all 4 experts
        s_deg = np.array([[[2.0, 0.0]] * 4], dtype=np.float32)
        u_deg_c, s_deg_c, _ = remove_layer_dc_fast(u_deg, s_deg, n_dc=1)
        self.assertTrue(np.all(np.isfinite(u_deg_c)))
        self.assertTrue(np.allclose(s_deg_c, 0.0, atol=1e-5))

        # Sparse graph out_rw / in_rw / out_cf match dense O(N^2) matrices
        sp = build_sparse_scry_graph(u_out, s_out, u_in, s_in, r_unit, top_k=8, rank_cf=4)
        a_rw = compute_router_wake_matrix(u_out, s_out, r_unit)
        a_cf = compute_content_feed_matrix(u_out, s_out, u_in, s_in, rank_use=4)
        np.testing.assert_allclose(sp["out_rw"], a_rw.sum(axis=1), atol=1e-3)
        np.testing.assert_allclose(sp["in_rw"], a_rw.sum(axis=0), atol=1e-3)
        np.testing.assert_allclose(sp["out_cf"], a_cf.sum(axis=1), atol=1e-3)

        # Propagation, diffusion, and DC glue scorer behave sensibly on planted hubs
        n_tot = n_l * n_e
        sc = propagate_sparse_scry(sp["fwd_idx"], sp["fwd_val"], sp["bwd_idx"], sp["bwd_val"], rng.random(n_tot), rng.random(n_tot), rng.random(n_tot))
        df = diffuse_manifold_sparse(rng.standard_normal(n_tot), sp["fwd_idx"], sp["fwd_val"], sp["bwd_idx"], sp["bwd_val"])
        out_rw_p = np.ones(n_tot, dtype=np.float32)
        out_cf_p = np.ones(n_tot, dtype=np.float32)
        out_rw_p[5] = 20.0
        out_cf_p[5] = 20.0
        gl = score_dc_static_glue(out_rw_p, out_cf_p, n_l, n_e)
        self.assertEqual(sc.shape, (n_tot,))
        self.assertEqual(df.shape, (n_tot,))
        self.assertEqual(int(np.argmax(gl)), 5)

    def test_svd_key_delta_chain_and_mocked_397b_streamers(self) -> None:
        rng = np.random.default_rng(19)
        u_true = rng.standard_normal((16, 4))
        v_true = rng.standard_normal((4, 12))
        w_lowrank = (u_true @ v_true).astype(np.float32)
        u_r, vt_r, meta = compress_key_svd(w_lowrank, rank=4)
        self.assertGreater(meta["energy_retained"], 0.99999)
        x = rng.standard_normal((5, 16)).astype(np.float32)
        np.testing.assert_allclose(project_plato_key_np(x, (u_r, vt_r)), project_plato_key_np(x, w_lowrank), atol=1e-4)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            b = root / "base.loomcart"
            d = root / "dom.loomcart"
            b.mkdir()
            d.mkdir()
            (b / "manifest.json").write_text(json.dumps({"domain_id": "base_glue", "discovery_mechanism": "static_scry_3d_dc"}))
            (d / "manifest.json").write_text(json.dumps({"domain_id": "finnish", "discovery_mechanism": "manifold_scry_3d", "delta_of": "base.loomcart"}))
            chain = resolve_cartridge_chain([d])
            self.assertEqual([p.name for p in chain], ["base.loomcart", "dom.loomcart"])
            prov = collect_cartridge_provenance(chain)
            self.assertEqual(prov[0]["mechanism"], "static_scry_3d_dc")
            self.assertEqual(prov[1]["mechanism"], "manifold_scry_3d")

        tok = _ToyTok({"h": 2, "i": 3, "o": 4, "k": 5})
        rt_nat = _Toy397Runtime(_ToyCore([4, 5, 0], tok))
        out_nat = Native397BStreamer(rt_nat).generate("hi", max_tokens=8)
        self.assertEqual(out_nat["text"], "ok")

        rt_cf = _Toy397Runtime(_ToyCore([4, 5, 0], tok))
        w_key = np.eye(8, 4, dtype=np.float32)
        st_cf = CrossFamily397BStreamer(rt_cf, _ToyHostModel(4), tok, W_key=w_key, tap_layers=(0, 2), cut_layer=4, svd_rank=4, use_mlx=False)
        out_cf = st_cf.generate("hi", max_tokens=8)
        self.assertEqual(out_cf["text"], "ok")

        # Regression: LiveNativeCoreBackend.stream_chat calls format_chat_prompt without invalid tokenizer kwarg
        import threading
        from loom.runtime.native_backend import LiveNativeCoreBackend
        from loom.runtime.server_protocol import ChatRequest
        be = LiveNativeCoreBackend.__new__(LiveNativeCoreBackend)
        be._lock = threading.Lock()
        be.active_manual = []
        class _FakeNativeRT:
            tokenizer = tok
            def stream_generate(self, prompt, *, max_tokens, stop_strings, stats_out):
                stats_out.update({"n_tokens": 2, "decode_tok_s": 50.0, "ttft_ms": 1.0})
                yield f"echo:{prompt}"
        be.rt = _FakeNativeRT()
        gen, meta = be.stream_chat(ChatRequest(model="test", messages=({"role": "user", "content": "hi"},), stream=False, max_tokens=8, stop=None, auto_page=None, mount_domains=None))
        self.assertEqual("".join(gen), "echo:hi")
        self.assertEqual(meta["completion_tokens"], 2)


if __name__ == "__main__":
    unittest.main()
