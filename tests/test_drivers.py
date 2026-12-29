# Depends on: __future__, importlib.util, json, pathlib, tempfile, typing, unittest, numpy, loom.cli, loom.drivers.
# Provides: Pure-CPU FP64 unit tests for orthogonal conflict-free merging, Triple-Gauge + MTP transplant parity, MLX affine packing, driver CLI/ops helpers, plus optional tiny-tensor MLX LoopRes BlockH128 and speculative rollback parity tests.
"""Unit tests for `loom.drivers` (orthogonal merge, MTP math, ops, LoopRes, speculative rollback)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
from typing import Any
import unittest

import numpy as np

from loom.cli import build_parser
from loom.drivers import (
    block_hadamard_vec,
    build_think_handoff,
    dequantize_affine_numpy,
    format_openai_chat_response,
    inspect_driver_dir,
    merge_orthogonal_delta,
    pack_uint32_affine_numpy,
    quantize_affine_numpy,
    resolve_driver_spec,
    resolve_spec_config,
    right_mul_block_r,
    split_thinking,
    sylvester_hadamard,
    unpack_uint32_affine_numpy,
    verify_mtp_transplant_parity_f64,
    verify_triple_gauge_parity_f64,
)

_HAS_MLX = importlib.util.find_spec("mlx") is not None


class TestDriversPureCPU(unittest.TestCase):
    def test_triple_gauge_and_conflict_free_merge_f64(self) -> None:
        self.assertLess(verify_triple_gauge_parity_f64(128), 1e-11)

        rng = np.random.default_rng(7)
        wb = rng.standard_normal((32, 48)) * 0.1
        u = np.linalg.qr(rng.standard_normal((32, 4)))[0]
        vh = np.linalg.qr(rng.standard_normal((48, 4)))[0].T
        svals = np.array([4.0, 3.0, 2.0, 1.0])[:, None]
        v = svals * vh
        da = u @ v
        wa = wb + da
        # Donor agrees along u[:, 0:2] and conflicts along u[:, 2:4], plus orthogonal tail
        v_d = v.copy()
        v_d[2:] *= -1.0
        dd_orth = (np.eye(32) - u @ u.T) @ (rng.standard_normal((32, 48)) * 0.05)
        wd = wb + u @ v_d + dd_orth

        w_cf, st_cf = merge_orthogonal_delta(wb, wa, wd, mode="conflict_free", subspace_k=4, seed=3)
        w_or, st_or = merge_orthogonal_delta(wb, wa, wd, mode="orth_subspace", subspace_k=4, seed=3)
        self.assertEqual(st_cf["removed_conflict_dirs"], 2)
        self.assertEqual(st_or["removed_conflict_dirs"], 4)
        self.assertGreater(st_cf["retained_energy_frac"], st_or["retained_energy_frac"])
        # No negative inner product remains along anchor's span
        dd_eff = w_cf - wa
        dots = np.sum((u.T @ dd_eff) * (u.T @ da), axis=1)
        self.assertTrue(np.all(dots >= -1e-12), f"Residual conflict dots: {dots}")

    def test_mtp_transplant_parity_and_affine_quant(self) -> None:
        for bsz in (64, 128):
            rep = verify_mtp_transplant_parity_f64(
                d_model=256, bsz=bsz, h_ff=512, n_heads=8, n_kv=2, head_dim=32, vocab_size=64, seq_len=4, seed=29 + bsz
            )
            self.assertLess(rep["max_hidden_err"], 1e-11)
            self.assertLess(rep["max_logit_err"], 1e-11)
            self.assertLess(rep["max_chain_logit_err"], 1e-11)

        # Negative control: omitting ratio breaks parity
        rng = np.random.default_rng(101)
        d, bsz = 128, 64
        r64 = sylvester_hadamard(bsz)
        y = rng.standard_normal((3, d))
        g_m, g_f = 1.0 + 0.35 * rng.standard_normal(d), 1.0 + 0.35 * rng.standard_normal(d)
        w_lm = rng.standard_normal((32, d)) * 0.1
        w_lm_f = right_mul_block_r(w_lm * g_f[None, :], r64, bsz)
        y_n = block_hadamard_vec(y / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + 1e-6), r64, bsz)
        lg_ref = (y / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + 1e-6) * g_m) @ w_lm.T
        u_ok = block_hadamard_vec(block_hadamard_vec(y_n, r64, bsz) * (g_m / g_f), r64, bsz)
        self.assertLess(float(np.max(np.abs(lg_ref - u_ok @ w_lm_f.T))), 1e-12)
        self.assertGreater(float(np.max(np.abs(lg_ref - y_n @ w_lm_f.T))), 1e-2)

        # Bit-exact uint32 packing & round-trip bounds for bits=4, 6, 8
        q4 = np.arange(16, dtype=np.uint32).reshape(1, 16)
        p4 = pack_uint32_affine_numpy(q4, bits=4)
        self.assertEqual(int(p4[0, 0]), 0x76543210)
        np.testing.assert_array_equal(unpack_uint32_affine_numpy(p4, bits=4, last_dim=16), q4)

        w = (rng.standard_normal((32, 128)) * 0.05).astype(np.float32)
        for bits, max_rel in ((4, 0.10), (6, 0.026), (8, 0.0065)):
            wq, sc, bi = quantize_affine_numpy(w, bits=bits, group_size=64)
            w_rec = dequantize_affine_numpy(wq, sc, bi, bits=bits, group_size=64)
            self.assertLess(float(np.linalg.norm(w - w_rec) / np.linalg.norm(w)), max_rel)

    def test_ops_aliases_spec_resolution_inspect_and_cli(self) -> None:
        is_loc, repo = resolve_driver_spec("noema_riemann", hf_org="RogueWeights")
        self.assertFalse(is_loc)
        self.assertEqual(repo, "RogueWeights/Noema-Riemann-27B-GeoQ4Mix")
        _, repo_c5 = resolve_driver_spec("clean5", hf_org="RogueWeights")
        self.assertEqual(repo_c5, "RogueWeights/Clean-5-27B-GeoQ4Mix")

        th, ans = split_thinking("<think>step 1</think>\nFinal answer.")
        self.assertEqual(th, "step 1")
        self.assertEqual(ans, "Final answer.")
        ho = build_think_handoff("P<think>\n", "draft")
        self.assertIn("</think>", ho)
        resp = format_openai_chat_response(model_id="m", answer="ok", thinking="t", prompt_tokens=5, completion_tokens=2)
        self.assertEqual(resp["choices"][0]["message"]["reasoning_content"], "t")

        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "Driver-GeoQ4Mix"
            (mdir / "loopres_adapter").mkdir(parents=True)
            (mdir / "mtp_head_geoq4").mkdir(parents=True)
            (mdir / "config.json").write_text(json.dumps({
                "model_type": "qwen3_5",
                "text_config": {"num_hidden_layers": 64, "hidden_size": 5120, "vocab_size": 248320},
                "quantization": {"bits": 4, "group_size": 64, "mode": "affine", "lm_head": {"bits": 8, "group_size": 64}},
                "loom_geo_forge": {"block_hadamard_size": 128, "merge_mode": "conflict_free"},
            }), encoding="utf-8")
            (mdir / "loopres_adapter" / "adapter_config.json").write_text(json.dumps({"num_loops": 2, "loop_start": 16, "loop_end": 48}), encoding="utf-8")
            (mdir / "loopres_adapter" / "adapter.safetensors").write_bytes(b"stub")
            (mdir / "mtp_head_geoq4" / "mtp_config.json").write_text(json.dumps({"format": "noema_mtp_transplant_geoq4", "total_mb": 302.84, "architecture": {"block_hadamard_size": 128}}), encoding="utf-8")
            (mdir / "merge_audit.json").write_text(json.dumps({"total_gb": 18.36, "tensors": []}), encoding="utf-8")

            is_loc2, p2 = resolve_driver_spec(mdir)
            self.assertTrue(is_loc2)
            self.assertEqual(Path(p2), mdir.resolve())

            cfg_auto = resolve_spec_config("auto", model_dir=mdir)
            self.assertEqual(cfg_auto["mode"], "mtp")
            self.assertEqual(cfg_auto["k"], 2)
            cfg_draft = resolve_spec_config("draft")
            self.assertEqual(cfg_draft["mode"], "draft")
            self.assertEqual(cfg_draft["k"], 3)

            info = inspect_driver_dir(mdir)
            self.assertEqual(info["loopres"]["effective_layers"], 96)
            self.assertEqual(info["mtp_head"]["total_mb"], 302.84)
            self.assertEqual(info["quant_overrides_by_bits"], {"Q8": 1})

        ap = build_parser()
        a1 = ap.parse_args(["driver", "ask", "clean5", "Prove x=x", "--spec-mode", "mtp", "--no-think"])
        self.assertEqual((a1.cmd, a1.driver_cmd, a1.model, a1.spec_mode, a1.no_think), ("driver", "ask", "clean5", "mtp", True))
        a2 = ap.parse_args(["driver", "serve", "noema_riemann", "--port", "8795"])
        self.assertEqual((a2.driver_cmd, a2.port), ("serve", 8795))


class TestDriversTinyMLX(unittest.TestCase):
    @unittest.skipUnless(_HAS_MLX, "requires mlx")
    def test_loopres_blockh128_invariance_mlx(self) -> None:
        import mlx.core as mx
        from loom.drivers.loopres import LoopResRouterMLX

        rng = np.random.default_rng(42)
        D, H, S, max_loops, q_rank = 256, 4, 2, 3, 16
        cfg = {
            "loop_start": 4, "loop_end": 12, "num_loops": 2, "max_loops": max_loops,
            "loopres_granularity": "superblock", "loopres_window": 2, "loopres_include_prelude": True,
            "loopres_query_rank": q_rank, "loopres_exit_attn": True, "loopres_num_heads": H,
        }
        n_sites, n_k = S + 1, 1 + max_loops * S
        w_np = {
            "loopres.norm_key.weight": rng.standard_normal(D) * 0.1,
            "loopres.norm_query.weight": rng.standard_normal(D) * 0.1,
            "loopres.k_loop": rng.standard_normal((n_k, D)) * 0.1,
            "loopres.w_pseudo": rng.standard_normal((max_loops - 1, n_sites, D)) * 0.1,
            "loopres.rel_bias": rng.standard_normal((n_sites, H, n_k)) * 0.5,
        }
        for s in range(n_sites):
            w_np[f"loopres.A_q.{s}"] = rng.standard_normal((q_rank, D)) * 0.1
            w_np[f"loopres.B_q.{s}"] = rng.standard_normal((D, q_rank)) * 0.1

        w_mx = {k: mx.array(v.astype(np.float32)) for k, v in w_np.items()}
        r_plain = LoopResRouterMLX(cfg, w_mx, hidden_size=D, block_hadamard_size=0, exact_cpu_fp32=True)
        r_h128 = LoopResRouterMLX(cfg, w_mx, hidden_size=D, block_hadamard_size=128, exact_cpu_fp32=True)
        r128 = sylvester_hadamard(128)
        bank_np = {k: rng.standard_normal((2, 4, D)) for k in ("pre", (1, 0), (1, 1), (2, 0), (2, 1))}
        bank_p = {k: mx.array(v.astype(np.float32)) for k, v in bank_np.items()}
        norm_p = {k: r_plain.compute_key_norm(v) for k, v in bank_p.items()}
        bank_r = {k: r_h128.to_orig_basis(mx.array(block_hadamard_vec(v, r128, 128).astype(np.float32))) for k, v in bank_np.items()}
        norm_r = {k: r_h128.compute_key_norm(v) for k, v in bank_r.items()}
        for site in range(n_sites):
            out_p = np.array(r_plain.route(bank_p, norm_p, pass_idx=2, site_idx=site), dtype=np.float64)
            out_r = block_hadamard_vec(np.array(r_h128.to_model_basis(r_h128.route(bank_r, norm_r, pass_idx=2, site_idx=site)), dtype=np.float64), r128, 128)
            self.assertLess(float(np.max(np.abs(out_p - out_r))), 1e-5)

    @unittest.skipUnless(_HAS_MLX, "requires mlx")
    def test_speculative_hybrid_rollback_exact_parity_mlx(self) -> None:
        import mlx.core as mx
        from loom.drivers.speculative import speculative_generate_greedy

        class _KV:
            def __init__(self) -> None:
                self.tokens: list[int] = []
            @property
            def offset(self) -> int:
                return len(self.tokens)
            def is_trimmable(self) -> bool:
                return True
            def trim(self, n: int) -> int:
                if n > 0:
                    del self.tokens[-n:]
                return n

        class _Arr:
            def __init__(self) -> None:
                self._s: list[Any] = [None, None]
                self._spec_hist_conv: list[Any] = []
                self._spec_hist_ssm: list[Any] = []
            def is_trimmable(self) -> bool:
                return False
            def __getitem__(self, i: int) -> Any:
                return self._s[i]
            def __setitem__(self, i: int, v: Any) -> None:
                self._s[i] = v

        class _Toy:
            def __init__(self, rule: Any) -> None:
                self.rule, self.layers = rule, []
            def make_cache(self) -> list[Any]:
                return [_KV(), _Arr()]
            def __call__(self, x_ids: mx.array, cache: list[Any] | None = None) -> mx.array:
                kv, arr = cache[0], cache[1]
                hc, hs, rows = [], [], []
                ps = 0 if arr[0] is None else int(arr[0])
                pl = 0 if arr[1] is None else int(arr[1])
                for tok in [int(t) for t in x_ids[0].tolist()]:
                    kv.tokens.append(tok)
                    ps = (ps * 3 + tok + 1) % 997
                    pl += 1
                    hc.append(ps)
                    hs.append(pl)
                    nxt = int(self.rule(tuple(kv.tokens), ps, pl)) % 32
                    row = [0.0] * 32
                    row[nxt] = 10.0
                    rows.append(row)
                arr[0], arr[1] = ps, pl
                arr._spec_hist_conv, arr._spec_hist_ssm = hc, hs
                return mx.array([rows], dtype=mx.float32)

        class _Tok:
            eos_token_id = 31
            def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                return [int(x) for x in s.split()]
            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return " ".join(str(x) for x in ids)

        def target_rule(hist: tuple[int, ...], s: int, n: int) -> int:
            return 31 if n >= 22 else (s + 2 * hist[-1] + n) % 30

        # Serial reference
        ref_m = _Toy(target_rule)
        c = ref_m.make_cache()
        for t in (3, 7, 11):
            ref_m(mx.array([[t]], dtype=mx.int32), cache=c)
        cur = int(mx.argmax(ref_m(mx.array([[19]], dtype=mx.int32), cache=c)[0, -1]).item())
        ref = [cur]
        while cur != 31 and len(ref) < 30:
            cur = int(mx.argmax(ref_m(mx.array([[cur]], dtype=mx.int32), cache=c)[0, -1]).item())
            if cur == 31:
                break
            ref.append(cur)

        for d_rule in (
            lambda h, s, n: (target_rule(h, s, n) + 1) % 30,
            lambda h, s, n: target_rule(h, s, n) if (n % 3 != 0) else (target_rule(h, s, n) + 5) % 30,
            target_rule,
        ):
            for k in (1, 2, 4):
                res = speculative_generate_greedy(_Toy(target_rule), _Toy(d_rule), _Tok(), "3 7 11 19", max_tokens=30, num_draft_tokens=k, eos_ids={31})
                self.assertEqual(res["token_ids"], ref)


if __name__ == "__main__":
    unittest.main()
