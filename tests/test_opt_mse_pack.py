# Depends on: __future__, unittest, numpy, loom.pack.opt_mse.
# Provides: Pure-CPU unit tests for `loom.pack.opt_mse` verifying FP64 exact SwiGLU Bal+Sort identity, bit-exact MLX uint32 affine packing for 2/3/4 bits, and Lloyd-Max MSE-optimal quantization gains over naive min-max.
"""Pure-CPU tests for SwiGLU Bal+Sort gauge and Lloyd-Max MSE-optimal affine packer."""

from __future__ import annotations

import unittest
import numpy as np

from loom.pack.opt_mse import (
    balsort_relu2_expert_np,
    balsort_swiglu_expert_np,
    pack_uint32_affine_np,
    quantize_opt_mse_affine_np,
)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


class TestOptMsePack(unittest.TestCase):
    def test_balsort_exact_fp64_identity(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.standard_normal((8, 128))
        wg = rng.standard_normal((64, 128)) * 0.1
        wu = rng.standard_normal((64, 128)) * 0.1
        wd = rng.standard_normal((128, 64)) * 0.1
        wu[3] *= 0.05
        wd[:, 3] *= 20.0
        y_ref = (_silu(x @ wg.T) * (x @ wu.T)) @ wd.T
        wg_t, wu_t, wd_t = balsort_swiglu_expert_np(wg, wu, wd, work_dtype=np.float64)
        y_new = (_silu(x @ wg_t.T) * (x @ wu_t.T)) @ wd_t.T
        self.assertLess(float(np.linalg.norm(y_ref - y_new) / np.linalg.norm(y_ref)), 1e-13)

    def test_opt_mse_packs_and_beats_minmax(self) -> None:
        rng = np.random.default_rng(29)
        w = rng.standard_normal((12, 256)).astype(np.float32) * 0.05
        w[:, 0] *= 7.0
        for bits, thr in ((2, 0.65), (3, 0.80)):
            pw, sc, bi = quantize_opt_mse_affine_np(w, bits=bits, group_size=64)
            self.assertEqual(pw.shape, (12, (256 * bits) // 32))
            q_rec = np.zeros((12, 256), dtype=np.uint32)
            mask = np.uint32((1 << bits) - 1)
            for idx in range(256):
                bp = idx * bits
                word, sh = bp // 32, bp % 32
                val = (pw[:, word] >> np.uint32(sh)) & mask
                if sh + bits > 32:
                    val |= (pw[:, word + 1] << np.uint32(32 - sh)) & mask
                q_rec[:, idx] = val
            w_opt = q_rec.astype(np.float32) * np.repeat(sc, 64, axis=-1) + np.repeat(bi, 64, axis=-1)
            g = w.reshape(-1, 64)
            qmax = float((1 << bits) - 1)
            lo, hi = g.min(axis=-1, keepdims=True), g.max(axis=-1, keepdims=True)
            s_mm = np.maximum((hi - lo) / qmax, 1e-12)
            w_mm = (np.clip(np.round((g - lo) / s_mm), 0, qmax) * s_mm + lo).reshape(w.shape)
            self.assertLess(float(np.mean((w - w_opt) ** 2)), float(np.mean((w - w_mm) ** 2)) * thr)
        self.assertEqual(pack_uint32_affine_np(rng.integers(0, 16, size=(2, 64), dtype=np.uint32), 4).shape, (2, 8))

    def test_balsort_relu2_exact_fp64_identity(self) -> None:
        rng = np.random.default_rng(37)
        x = rng.standard_normal((8, 128))
        wu = rng.standard_normal((64, 128)) * 0.1
        wd = rng.standard_normal((128, 64)) * 0.1
        wu[5] *= 0.05
        wd[:, 5] *= 25.0
        y_ref = (np.maximum(0.0, x @ wu.T) ** 2) @ wd.T
        wu_t, wd_t = balsort_relu2_expert_np(wu, wd, work_dtype=np.float64)
        y_new = (np.maximum(0.0, x @ wu_t.T) ** 2) @ wd_t.T
        self.assertLess(float(np.linalg.norm(y_ref - y_new) / np.linalg.norm(y_ref)), 1e-13)


if __name__ == "__main__":
    unittest.main()
