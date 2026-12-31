# Depends on: __future__, pathlib, tempfile, unittest, numpy, loom.compiler.{harvest,ir}, loom.native.{memory_b,sensory}.
# Provides: Pure-CPU and optional-MLX unit tests certifying Loom-Core v1.5 runtime (AsymRad + Memory B + KeyShift + GeoQ4), Universal Behavioral Knowledge Compiler (IR + harvest + compile + shrinkwrap), packed Tucker/Atlas serialization, Vision Sensory Cartridge prefix injection, and reversible 1-row `<eos>` dial.
"""Unit tests for v1.5 runtime, Universal Behavioral Knowledge Compiler, Vision Sensory Cartridge, and <eos> dial."""

from __future__ import annotations

from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np

from loom.compiler.harvest import harvest_behavioral_ir, score_span_logprob_np
from loom.compiler.ir import (
    BindingPair,
    compute_2x2_binding,
    compute_centered_binding_matrix,
    compute_intervention_effect,
    load_knowledge_ir,
    save_knowledge_ir,
    summarize_knowledge_ir,
)
from loom.native.memory_b import MemoryBConfig, estimate_fact_bank_bytes, load_fact_bank, save_fact_bank
from loom.native.sensory import (
    extract_quadrant_visual_descriptor,
    fit_vision_sensory_cartridge,
    load_eos_dial,
    load_vision_cartridge,
    project_visual_prefix,
    save_eos_dial,
    save_vision_cartridge,
    solve_chat_eos_dial,
)

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    HAS_MLX = False
try:
    import scry as _scry_mod  # noqa: F401
    HAS_SCRY = True
except ImportError:
    HAS_SCRY = False


class TestCompilerAndSensoryPureCPU(unittest.TestCase):
    def test_ir_invariants_bias_cancellation_and_sha_roundtrip(self) -> None:
        # B_D cancels arbitrary row bias u(x) and column bias v(y) identically
        u = np.array([1.7, -3.2])
        v = np.array([4.1, -0.9])
        signal = np.array([[2.5, -0.5], [-0.4, 1.9]])
        r = signal + u[:, None] + v[None, :]
        bd_raw = compute_2x2_binding(r[0, 0], r[0, 1], r[1, 0], r[1, 1])
        bd_sig = compute_2x2_binding(signal[0, 0], signal[0, 1], signal[1, 0], signal[1, 1])
        self.assertAlmostEqual(bd_raw, bd_sig, places=12)
        kd = compute_centered_binding_matrix(r)
        self.assertTrue(np.allclose(kd, compute_centered_binding_matrix(signal), atol=1e-12))
        self.assertAlmostEqual(compute_intervention_effect(-1.2, -3.7), 2.5, places=12)

        pair = BindingPair("p1", "demo", " alpha", " beta", ("ctx a",), ("ctx b",), "eval a", "eval b")
        enc = lambda s: [ord(ch) % 31 + 1 for ch in s]
        rng = np.random.default_rng(7)
        base_logits = rng.standard_normal((1, 64, 32))
        def _scorer(bias: float):
            def _fn(full_ids: list[int], ctx_len: int, cont_ids: list[int]) -> float:
                lg = base_logits[:, : len(full_ids), :].copy()
                lg[0, ctx_len - 1, cont_ids[0]] += bias
                return score_span_logprob_np(lg, ctx_len, cont_ids)
            return _fn
        doc = harvest_behavioral_ir({"demo": [pair]}, enc, _scorer(0.0), {"demo": _scorer(1.5)}, donor_name="toy_donor")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ir.json"
            save_knowledge_ir(p, doc)
            loaded = load_knowledge_ir(p, verify_sha=True)
            summ = summarize_knowledge_ir(loaded)
            self.assertEqual(summ["n_domains"], 1)
            self.assertEqual(summ["domains"]["demo"]["n_pairs"], 1)
            # Tampering triggers SHA failure
            p.write_text(p.read_text(encoding="utf-8").replace("toy_donor", "tampered"), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_knowledge_ir(p, verify_sha=True)
            # Missing ir_sha256 fails verification (Astra P2-11)
            unsigned = json.loads(p.read_text(encoding="utf-8"))
            unsigned.pop("ir_sha256", None)
            p_unsigned = Path(td) / "unsigned.json"
            p_unsigned.write_text(json.dumps(unsigned), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_knowledge_ir(p_unsigned, verify_sha=True)

        # Unstable cut fails closed by default and preserves stability count when opted in (Astra P1-06/P1-14)
        from loom.compiler.harvest import score_pair_view
        tok_map = {"a": [1], "b": [2], "ab": [9, 10]}
        def _bpe(s: str) -> list[int]:
            return tok_map.get(s, [ord(c) % 30 + 1 for c in s])
        with self.assertRaises(ValueError):
            score_pair_view(_bpe, lambda f, c, t: -1.0, "a", "a", "b", "b")
        cache: dict[tuple[str, str], tuple[float, bool]] = {}
        _, st1 = score_pair_view(_bpe, lambda f, c, t: -1.0, "a", "a", "b", "b", cache=cache, allow_unstable_cut=True)
        _, st2 = score_pair_view(_bpe, lambda f, c, t: -1.0, "a", "a", "b", "b", cache=cache, allow_unstable_cut=True)
        self.assertEqual(st1, 0)
        self.assertEqual(st2, 0)
        # Strict call reusing a permissive-populated cache must STILL fail closed (Astra Pass-3)
        with self.assertRaises(ValueError):
            score_pair_view(_bpe, lambda f, c, t: -1.0, "a", "a", "b", "b", cache=cache, allow_unstable_cut=False)

    def test_memory_b_bank_and_sensory_roundtrip_pure_cpu(self) -> None:
        self.assertEqual(estimate_fact_bank_bytes(10_000, 128, 256, 2), 7_680_000)
        rng = np.random.default_rng(19)
        keys = rng.standard_normal((12, 32)).astype(np.float32)
        vals = rng.standard_normal((12, 64)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "facts.safetensors"
            save_fact_bank(bp, keys, vals)
            k2, v2 = load_fact_bank(bp, backend="numpy")
            self.assertEqual(k2.shape, (12, 32))
            self.assertEqual(v2.shape, (12, 64))

            # Vision Sensory Cartridge closed-form Plato's Key on W_E hypersphere
            v_toks = rng.standard_normal((24, 16, 16)).astype(np.float32)
            phi = extract_quadrant_visual_descriptor(v_toks)
            self.assertEqual(phi.shape, (24, 81))
            emb = rng.standard_normal((64, 32)).astype(np.float32)
            emb = emb * (10.0 / np.linalg.norm(emb, axis=1, keepdims=True))
            caps = [f"red shape {i}" for i in range(24)]
            enc = lambda s: [ord(c) % 64 for c in s]
            cart = fit_vision_sensory_cartridge(phi, caps, enc, emb, n_slots=4, lam=5.0, rank=8)
            vp = Path(td) / "vision_optic.safetensors"
            save_vision_cartridge(vp, cart)
            loaded = load_vision_cartridge(vp)
            pref = project_visual_prefix(loaded, phi[:2])
            self.assertEqual(pref.shape, (2, 4, 32))
            radii = np.linalg.norm(pref, axis=-1)
            self.assertTrue(np.allclose(radii, loaded.sphere_radius, atol=1e-2))

            # 1-row directional <eos> dial
            h_stop = rng.standard_normal((16, 32)) + 2.0
            h_mid = rng.standard_normal((32, 32)) - 0.5
            h_non = rng.standard_normal((24, 32))
            vec = solve_chat_eos_dial(h_stop, h_mid, h_non)
            self.assertGreater(float(np.mean(h_stop @ vec)), float(np.mean(h_mid @ vec)))
            ep = Path(td) / "eos_dial.safetensors"
            save_eos_dial(ep, vec, eos_id=2, default_alpha=1.5)
            v_load, eos_id, alpha = load_eos_dial(ep)
            self.assertEqual(eos_id, 2)
            self.assertAlmostEqual(alpha, 1.5)
            self.assertTrue(np.allclose(v_load, vec, atol=1e-6))


@unittest.skipUnless(HAS_MLX, "mlx not installed")
class TestV15RuntimeSensoryAndCompilerMLX(unittest.TestCase):
    def _tiny_v15(self):
        from loom.native.vresloop import LoomVResLoopMLX, VResLoopMLXConfig

        mx.random.seed(11)
        cfg = VResLoopMLXConfig(
            vocab_size=64, d_model=64, n_heads=4, n_kv_heads=2, core_layers=2,
            d_ff=128, d_ff_core=128, max_len=128, v13_block_v0=True, n_v13_blocks=2,
            nope_gram_w=3, use_v15_asym_rad=True, use_memory_b=True,
            mem_b_d_key=16, mem_b_d_val=32, mem_b_top_k=4, mem_b_pool_window=4, use_k_shift=True,
        )
        m = LoomVResLoopMLX(cfg)
        mx.eval(m.parameters())
        return m

    def test_v15_kv_parity_geoq4_vision_prefix_and_eos_dial(self) -> None:
        from loom.native.kv_cache import VResLoopKVCacheMLX
        from loom.native.loader import export_geoq4, load_geoq4
        from loom.native.memory_b import FactBankMLX

        m = self._tiny_v15()
        bank = FactBankMLX(keys=mx.random.normal((6, 16)), values=mx.random.normal((6, 32)))
        m.mount_fact_bank(bank)
        ids = mx.array([[1, 5, 9, 12, 3, 8]], dtype=mx.int32)
        # Exact IEEE FP32 KV streaming parity on CPU (avoids Metal TF32 GEMM-vs-GEMV rounding)
        with mx.stream(mx.cpu):
            lg_full = m(ids, k_loops=3)
            cache = VResLoopKVCacheMLX(n_core=2, k_loops=3)
            lg_pre = m(ids[:, :4], k_loops=3, cache=cache)
            lg_s1 = m(ids[:, 4:5], k_loops=3, cache=cache)
            lg_s2 = m(ids[:, 5:6], k_loops=3, cache=cache)
            lg_stream = mx.concatenate([lg_pre, lg_s1, lg_s2], axis=1)
            mx.eval(lg_full, lg_stream)
        self.assertLess(float(mx.max(mx.abs(lg_full - lg_stream)).item()), 1e-4)

        # Legacy concat + shared KV and bounded-history rollback are rejected (Astra Pass-2 P1-03/P1-05)
        with self.assertRaises(ValueError):
            VResLoopKVCacheMLX(n_core=2, k_loops=2, kv_mode="shared_exact", use_legacy_concat=True)
        with self.assertRaises(ValueError):
            cache.rollback(4)  # v1.5 cache has bounded NoPE/k-shift/Memory-B history

        # Vision prefix injection + KV streaming parity
        v_pref = mx.random.normal((1, 4, 64))
        with mx.stream(mx.cpu):
            lg_vfull = m(ids, k_loops=2, prefix_embeds=v_pref)
            vcache = VResLoopKVCacheMLX(n_core=2, k_loops=2)
            lg_vpre = m(ids[:, :4], k_loops=2, cache=vcache, prefix_embeds=v_pref)
            lg_vs1 = m(ids[:, 4:5], k_loops=2, cache=vcache)
            lg_vs2 = m(ids[:, 5:6], k_loops=2, cache=vcache)
            lg_vstream = mx.concatenate([lg_vpre, lg_vs1, lg_vs2], axis=1)
            mx.eval(lg_vfull, lg_vstream)
        self.assertLess(float(mx.max(mx.abs(lg_vfull - lg_vstream)).item()), 1e-4)

        # 1-row <eos> dial exact equivalence to embed.weight[eos_id] += alpha * v (exact on IEEE FP32 CPU)
        vec = np.random.default_rng(5).standard_normal((64,)).astype(np.float32) * 0.2
        with mx.stream(mx.cpu):
            m.set_eos_dial(vec, eos_id=2, alpha=1.5)
            lg_dial = m(ids[:, :3], k_loops=2)
            m.clear_eos_dial()
            orig_w = mx.array(m.embed.weight)
            m.embed.weight = orig_w.at[2].add(mx.array(1.5 * vec, dtype=orig_w.dtype))
            lg_mut = m(ids[:, :3], k_loops=2)
            m.embed.weight = orig_w
            mx.eval(lg_dial, lg_mut)
        self.assertLess(float(mx.max(mx.abs(lg_dial - lg_mut)).item()), 1e-4)

        # GeoQ4 export & reload protecting mem_b, gate, exit_layers
        with tempfile.TemporaryDirectory() as td:
            qdir = Path(td) / "geoq4"
            export_geoq4(m, qdir)
            m_q4 = load_geoq4(qdir)
            m_q4.mount_fact_bank(bank)
            lg_q4 = m_q4(ids[:, :3], k_loops=2)
            mx.eval(lg_q4)
            self.assertEqual(tuple(lg_q4.shape), (1, 3, 64))

    @unittest.skipUnless(HAS_SCRY, "rogueweights-scry optional compress extra not installed")
    def test_packed_tucker_atlas_save_load_and_compiler_shrinkwrap(self) -> None:
        from loom.compiler.compile import CompileConfig, compile_ir_to_cartridge
        from loom.native.tucker_cartridge import (
            compress_shared_read_atlas_mlx,
            load_packed_cartridge,
            save_packed_cartridge,
        )

        m = self._tiny_v15()
        ir_rows = [{
            "pair_id": "p1", "domain": "demo", "y1": " ab", "y2": " cd",
            "views": {"train_0": {"x1": "ctx one", "x2": "ctx two", "b_d": 3.0, "r_d": {"11": 2.0, "12": -0.5, "21": -0.5, "22": 2.0}}},
        }]
        enc = lambda s: [ord(ch) % 60 + 1 for ch in s]
        # Test default dense_fp32 compile -> mount_cartridge round-trip (Astra P0-02)
        with tempfile.TemporaryDirectory() as td:
            dense_default = Path(td) / "dense_default.safetensors"
            compile_ir_to_cartridge(m, enc, ir_rows, dense_default, cfg=CompileConfig(d_ff=64, k_loops=2, steps=1, shrinkwrap=False), replay_texts=("hello world",), domain_name="d0")
            m.mount_cartridge("d0", dense_default)
            # Test quantized dense Bal+Sort execution with negative activations (Astra P0-03)
            from loom.native.tucker_cartridge import compress_dense_cartridge_mlx
            q_dense, q_meta = compress_dense_cartridge_mlx(dense_default, bits=4, group_size=64)
            qp = Path(td) / "q_dense.safetensors"
            save_packed_cartridge(q_dense, q_meta, qp)
            q_loaded, _ = load_packed_cartridge(qp)
            y0, y2 = q_loaded(mx.full((1, 3, 64), -0.5, dtype=mx.float32))
            mx.eval(y0, y2)
            self.assertTrue(bool(mx.all(mx.isfinite(y0)).item()))

            # Test load_packed_cartridge succeeds even if scry is blocked (Astra P0-01)
            saved_scry = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "scry" or k.startswith("scry.")}
            sys.modules["scry"] = None  # type: ignore[assignment]
            try:
                q_noscry, _ = load_packed_cartridge(qp)
                self.assertIsNotNone(q_noscry)
            finally:
                sys.modules.pop("scry", None)
                sys.modules.update(saved_scry)

            # Test adaptive_halt + pass_mask="0000" matches base logits (Astra P1-06)
            from loom.native.adaptive_halt import AdaptiveHaltConfig
            ah = AdaptiveHaltConfig(halt_mode="self_confidence", k_min=2, k_max=3, pmax_thr=0.999)
            m.unmount_cartridge("d0")
            lg_ah_base = m(mx.array([[1, 2, 3, 4]], dtype=mx.int32), k_loops=3, adaptive_halt=ah)
            m.mount_cartridge("d0", dense_default)
            lg_ah_m0 = m(mx.array([[1, 2, 3, 4]], dtype=mx.int32), k_loops=3, adaptive_halt=ah, cartridge_pass_mask="000")
            mx.eval(lg_ah_base, lg_ah_m0)
            self.assertEqual(float(mx.max(mx.abs(lg_ah_base - lg_ah_m0)).item()), 0.0)

            # Test compile_ir_to_cartridge preserves nested host trainability & state on success/failure (Astra Pass-2 P1-02)
            import mlx.nn as nn
            before_train = sorted(dict(nn.utils.tree_flatten(m.trainable_parameters())).keys())
            m.set_cartridge_alpha("d0", 0.75)
            with self.assertRaises(ValueError):
                compile_ir_to_cartridge(m, enc, [], Path(td) / "empty.safetensors", cfg=CompileConfig(d_ff=64, k_loops=2, steps=1, shrinkwrap=False), replay_texts=("hi",))
            self.assertIn("d0", m.list_cartridges())
            self.assertAlmostEqual(m._cart_alphas["d0"], 0.75)
            self.assertEqual(sorted(dict(nn.utils.tree_flatten(m.trainable_parameters())).keys()), before_train)

            # Test uniform alpha=0.0 on SharedReadAtlasMLX (Astra P1-09)
            out_tuck = Path(td) / "skill_tuck.safetensors"
            res = compile_ir_to_cartridge(
                m, enc, ir_rows, out_tuck,
                cfg=CompileConfig(d_ff=64, k_loops=2, steps=2, shrinkwrap=True, tucker_r_in=16, tucker_r_out=16, tucker_neurons=64, tucker_bits=4),
                replay_texts=("hello world test text",),
                domain_name="demo",
            )
            self.assertTrue(res["shrinkwrapped"])
            self.assertGreater(res["compression_ratio"], 1.0)
            m.unmount_cartridge("d0")
            m.mount_cartridge("demo", out_tuck)
            lg = m(mx.array([[1, 2, 3, 4]], dtype=mx.int32), k_loops=2)
            mx.eval(lg)
            self.assertEqual(tuple(lg.shape), (1, 4, 64))

            # Also verify SharedReadAtlas save/load round-trip + alpha=0.0 exact base parity
            dense1 = Path(td) / "d1.safetensors"
            dense2 = Path(td) / "d2.safetensors"
            compile_ir_to_cartridge(m, enc, ir_rows, dense1, cfg=CompileConfig(d_ff=64, k_loops=2, steps=1, shrinkwrap=False), replay_texts=("hello world",), domain_name="s1")
            compile_ir_to_cartridge(m, enc, ir_rows, dense2, cfg=CompileConfig(d_ff=64, k_loops=2, steps=1, shrinkwrap=False), replay_texts=("hello world",), domain_name="s2")
            atlas, meta = compress_shared_read_atlas_mlx({"s1": dense1, "s2": dense2}, r_shared_in=16, r_priv_in=16, r_out=16, keep_neurons=64, bits_basis=4, bits_core=4, top_k=1)
            ap = Path(td) / "atlas.safetensors"
            save_packed_cartridge(atlas, meta, ap)
            atlas_loaded, _ = load_packed_cartridge(ap)
            self.assertEqual(atlas_loaded.top_k, 1)
            h = mx.random.normal((1, 4, 64))
            y_a, _ = atlas(h)
            y_b, _ = atlas_loaded(h)
            mx.eval(y_a, y_b)
            self.assertLess(float(mx.max(mx.abs(y_a - y_b)).item()), 1e-5)
            m.unmount_cartridge("demo")
            lg_base = m(mx.array([[1, 2, 3, 4]], dtype=mx.int32), k_loops=2)
            m.mount_cartridge("at", atlas_loaded, alpha=0.0)
            lg_a0 = m(mx.array([[1, 2, 3, 4]], dtype=mx.int32), k_loops=2)
            mx.eval(lg_base, lg_a0)
            self.assertEqual(float(mx.max(mx.abs(lg_base - lg_a0)).item()), 0.0)


if __name__ == "__main__":
    unittest.main()
