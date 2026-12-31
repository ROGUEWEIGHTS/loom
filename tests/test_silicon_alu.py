# Depends on: unittest, numpy, loom.native.silicon_alu.
# Provides: Pure-CPU unit tests (`test_silicon_alu.py`) verifying exact arithmetic/algebra/calculus/log/sqrt/factorial triggers, strict Python/C/SQL false-trigger guards, geometric cone calibration AUROC, and digit-continuation token discovery.
"""Unit tests for `loom.native.silicon_alu` (pure CPU, zero MLX)."""

from __future__ import annotations

import unittest

import numpy as np

from loom.native.silicon_alu import (
    calibrate_geometric_cone,
    find_digit_token_ids,
    try_eval_math_trigger,
)


class TestSiliconALU(unittest.TestCase):
    def test_exact_math_triggers(self) -> None:
        cases = [
            ("987 * 654 =", ("arithmetic", " 645498")),
            ("12345 + 67890 =", ("arithmetic", " 80235")),
            ("(19 + 5) * 3 - 7 =", ("arithmetic", " 65")),
            ("100 % 7 =", ("arithmetic", " 2")),
            ("In base 2, log_2(64) =", ("log", " 6")),
            ("sqrt(144) =", ("sqrt", " 12")),
            ("6! =", ("factorial", " 720")),
            ("If 3x + 7 = 22, then x =", ("linear_eq", " 5")),
            ("The derivative of f(x) = 3x^3 - 4x^2 + 5x - 1 with respect to x is f'(x) =", ("derivative", " 9x^2 - 8x + 5")),
            ("The indefinite integral of 4x^3 dx is", ("integral", " x^4")),
        ]
        for txt, expected in cases:
            self.assertEqual(try_eval_math_trigger(txt), expected, f"Failed on: {txt!r}")

    def test_code_and_sql_safety_guards(self) -> None:
        safe_none = [
            "def f(x):\n    y = 2 + 3 =",
            "if a + b ==",
            "SELECT * FROM t WHERE x = 1 + 2 =",
            "```python\nval = 12 * 13 =\n",
            "let total = 5 + 7 =",
            "Morning fog lingered over the harbor.",
        ]
        for txt in safe_none:
            self.assertIsNone(try_eval_math_trigger(txt), f"False trigger on: {txt!r}")

    def test_geometric_cone_calibration(self) -> None:
        rng = np.random.default_rng(7)
        d = 64
        axis = np.zeros(d); axis[0] = 1.0
        pos = [axis[None, :] * 3.0 + 0.2 * rng.standard_normal((5, d)) for _ in range(10)]
        neg = [0.2 * rng.standard_normal((5, d)) for _ in range(10)]
        gate, stats = calibrate_geometric_cone(pos, neg)
        self.assertEqual(stats["auroc"], 1.0)
        self.assertTrue(gate.is_active(pos[0])[0])
        self.assertFalse(gate.is_active(neg[0])[0])

    def test_find_digit_token_ids(self) -> None:
        vocab = ["hello", "0", "42", " 5", "9x", "abc"]
        self.assertEqual(find_digit_token_ids(len(vocab), lambda i: vocab[i]), [1, 2, 4])

    def test_explicit_math_error_guards(self) -> None:
        self.assertEqual(try_eval_math_trigger("Compute 100 / 0 ="), ("arithmetic_error", " undefined (division by zero)"))
        self.assertEqual(try_eval_math_trigger("Compute 2 ^ 10000 ="), ("arithmetic_error", " overflow (exponent > 32)"))
        self.assertEqual(try_eval_math_trigger("Compute sqrt(-1) ="), ("sqrt_complex", " i"))
        self.assertEqual(try_eval_math_trigger("sqrt(-9) ="), ("sqrt_complex", " 3i"))


if __name__ == "__main__":
    unittest.main()
