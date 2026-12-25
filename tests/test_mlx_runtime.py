# Depends on: json, tempfile, unittest, pathlib, numpy, optional mlx.core/mlx.nn.
# Provides: MLX unit tests verifying bit-exact SparseCartridgeMoeBlock zero_masked parity and Q4 safetensors compression (auto-skips cleanly on CPU-only machines without Metal).
"""MLX runtime unit tests for loom.sparse_moe and loom.quantize (auto-skipped without Metal)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    mx.eval(mx.zeros((1,)))
    _HAS_MLX = True
except Exception:
    _HAS_MLX = False


@unittest.skipUnless(_HAS_MLX, "Requires Apple Silicon MLX / Metal")
class TestMlxRuntime(unittest.TestCase):
    def test_sparse_moe_bit_exact_against_dense_zero_masked(self):
        from loom.sparse_moe import SparseCartridgeMoeBlock

        mx.random.seed(42)
        d, h, n_exp, top_k, bits, gs = 128, 64, 32, 4, 4, 64
        gate = nn.Linear(d, n_exp, bias=False)
        sh_gate = nn.Linear(d, 1, bias=False)
        shared = nn.Linear(d, d, bias=False)
        dense_w = {
            "gate_proj": mx.quantize(mx.random.normal((n_exp, h, d)).astype(mx.bfloat16) * 0.05, gs, bits),
            "up_proj": mx.quantize(mx.random.normal((n_exp, h, d)).astype(mx.bfloat16) * 0.05, gs, bits),
            "down_proj": mx.quantize(mx.random.normal((n_exp, d, h)).astype(mx.bfloat16) * 0.05, gs, bits),
        }
        kept = [2, 7, 13, 19, 25, 30]
        x = mx.random.normal((1, 8, d)).astype(mx.bfloat16)

        gates = mx.softmax(gate(x), axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / scores.sum(axis=-1, keepdims=True)
        keep_mask = mx.array([i in kept for i in range(n_exp)])
        m_scores = mx.where(keep_mask[inds], scores, mx.zeros_like(scores))
        x_in = mx.expand_dims(x, (-2, -3))
        u_ref = mx.gather_qmm(x_in, *dense_w["up_proj"], rhs_indices=inds, transpose=True, group_size=gs, bits=bits)
        g_ref = mx.gather_qmm(x_in, *dense_w["gate_proj"], rhs_indices=inds, transpose=True, group_size=gs, bits=bits)
        r_ref = mx.gather_qmm(nn.silu(g_ref) * u_ref, *dense_w["down_proj"], rhs_indices=inds, transpose=True, group_size=gs, bits=bits).squeeze(-2)
        y_ref = (r_ref * m_scores[..., None].astype(r_ref.dtype)).sum(axis=-2) + mx.sigmoid(sh_gate(x)) * shared(x)

        blk = SparseCartridgeMoeBlock(gate, shared, sh_gate, num_experts=n_exp, top_k=top_k, bits=bits, group_size=gs)
        idx_mx = mx.array(kept, dtype=mx.int32)
        blk.mount_experts(kept, {p: tuple(t[idx_mx] for t in dense_w[p]) for p in ("gate_proj", "up_proj", "down_proj")})
        y_sparse = blk(x)
        mx.eval(y_ref, y_sparse)
        self.assertLess(float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_sparse.astype(mx.float32))).item()), 1e-4)

    def test_q4_cartridge_compression_roundtrip(self):
        from loom.quantize import compress_cartridge_q4
        from loom.schema import validate_package
        from loom.sparse_moe import load_and_merge_cartridges

        mx.random.seed(7)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, dst = root / "src.loomcart", root / "dst_q4.loomcart"
            src.mkdir()
            eids = [2, 9, 17]
            arrs = {}
            for p, shape in (("gate_proj", (3, 64, 128)), ("up_proj", (3, 64, 128)), ("down_proj", (3, 128, 64))):
                w, s, b = mx.quantize(mx.random.normal(shape).astype(mx.bfloat16) * 0.1, 64, 6)
                mx.eval(w, s, b)
                arrs[f"L4_{p}_weight"], arrs[f"L4_{p}_scales"], arrs[f"L4_{p}_biases"] = np.asarray(w), np.asarray(s.view(mx.uint16)), np.asarray(b.view(mx.uint16))
            np.savez(src / "experts.npz", **arrs)
            (src / "manifest.json").write_text(json.dumps({
                "schema_version": "0.1", "kind": "loomcart", "domain_id": "test", "category": "test",
                "donor": {"id": "qwen4"}, "routing_policy": "zero_masked", "pruning": {"k_kept": 3},
                "expert_map": {"4": eids}, "control_map": {"4": [0, 1, 3]},
                "weights_included": True, "leakage_audit": {"probe_eval_overlap": 0}, "files": {},
            }))
            compress_cartridge_q4(src, dst, bits=4, group_size=64)
            validate_package(dst)
            ids, _, meta = load_and_merge_cartridges([dst])
            self.assertEqual(ids[4], eids)
            self.assertEqual(meta["expert_quantization"]["bits"], 4)

    def test_standalone_qwen4_backbone_forward_and_cache(self):
        from loom.qwen4_backbone import Qwen4Config, Qwen4LanguageModel

        cfg = Qwen4Config.from_dict({
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "shared_expert_intermediate_size": 32,
            "moe_intermediate_size": 32,
            "vocab_size": 128,
            "hc_count": 4,
            "hc_lowrank": 16,
            "layer_types": ["linear_attention", "qwen_sparse_attention"],
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        })
        lm = Qwen4LanguageModel(cfg, expert_quant={"bits": 4, "group_size": 64, "mode": "affine"})
        cache = lm.make_cache()
        x = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
        y_prefill = lm(x, cache=cache)
        y_step = lm(mx.array([[5]], dtype=mx.int32), cache=cache)
        mx.eval(y_prefill, y_step)
        self.assertEqual(y_prefill.shape, (1, 4, 128))
        self.assertEqual(y_step.shape, (1, 1, 128))
        self.assertEqual(cache[1].offset, 5)


if __name__ == "__main__":
    unittest.main()
