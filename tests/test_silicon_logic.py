# Depends on: __future__, unittest, numpy, loom.native.silicon_logic, loom.native.silicon_logic_core.
# Provides: Unit tests for Router-Triggered Silicon Logic, CSP/SMT (Z3), Number Theory, and Symbolic Math (SymPy) co-processor + security and zero-false-trigger guards.
"""Unit tests for loom.native.silicon_logic (pure-Python + Z3 + SymPy backends)."""

from __future__ import annotations

import unittest
import numpy as np

from loom.native.silicon_logic import (
    available_logic_backends,
    calibrate_geometric_cone,
    try_eval_logic_trigger,
)
from loom.native.silicon_logic_core import (
    check_entailment,
    check_tautology,
    solve_csp,
    solve_sat,
)


class SiliconLogicTests(unittest.TestCase):
    def test_pure_python_propositional_sat_entailment_tautology(self) -> None:
        r1 = try_eval_logic_trigger("Logic: (A -> B), (B -> C), A |- C. Valid?")
        self.assertIsNotNone(r1)
        self.assertEqual(r1.value, "VALID")
        self.assertEqual(r1.backend, "pure_python")

        r2 = try_eval_logic_trigger("Logic: (A -> B), B |- A. Valid?")
        self.assertIsNotNone(r2)
        self.assertTrue(r2.value.startswith("INVALID"))
        self.assertIn("A=False", r2.value)
        self.assertIn("B=True", r2.value)

        r3 = try_eval_logic_trigger("SAT: (P or Q) and (not P or R) and not Q and not R. Satisfiable?")
        self.assertIsNotNone(r3)
        self.assertEqual(r3.value, "UNSAT")

        r4 = try_eval_logic_trigger("Tautology: (A -> B) <-> (not B -> not A). Valid?")
        self.assertIsNotNone(r4)
        self.assertEqual(r4.value, "TAUTOLOGY")

        valid, cex = check_entailment(["A or B", "not A"], "B")
        self.assertTrue(valid)
        self.assertIsNone(cex)
        is_taut, _ = check_tautology("A or not A")
        self.assertTrue(is_taut)
        sat, model = solve_sat("A xor B")
        self.assertTrue(sat and model is not None and model["A"] != model["B"])

    def test_pure_python_linear_quadratic_number_theory_and_csp(self) -> None:
        r_lin = try_eval_logic_trigger("System: 2x + 3y = 13; 4x - y = 5. Solution:")
        self.assertIsNotNone(r_lin)
        self.assertEqual(r_lin.value, "x = 2, y = 3")
        self.assertEqual(r_lin.backend, "pure_python")

        r_lin3 = try_eval_logic_trigger("System: x + y + z = 6; 2x - y + z = 3; x + 2y - z = 2. Solution:")
        self.assertIsNotNone(r_lin3)
        self.assertEqual(r_lin3.value, "x = 1, y = 2, z = 3")

        r_quad = try_eval_logic_trigger("Quadratic: x^2 - 5x + 6 = 0. Roots:")
        self.assertIsNotNone(r_quad)
        self.assertEqual(r_quad.value, "x = 2, 3")

        r_mod = try_eval_logic_trigger("Solve congruence: 17x ≡ 1 (mod 31). x =")
        self.assertIsNotNone(r_mod)
        self.assertEqual(r_mod.value, "x ≡ 11 (mod 31)")

        r_crt = try_eval_logic_trigger("CRT: x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7). x =")
        self.assertIsNotNone(r_crt)
        self.assertEqual(r_crt.value, "x ≡ 23 (mod 105)")

        r_pf = try_eval_logic_trigger("Prime factorization of 360 =")
        self.assertIsNotNone(r_pf)
        self.assertEqual(r_pf.value, "2^3 * 3^2 * 5")

        r_phi = try_eval_logic_trigger("Euler totient of 36 =")
        self.assertIsNotNone(r_phi)
        self.assertEqual(r_phi.value, "12")

        r_csp = try_eval_logic_trigger(
            "Constraints [alldiff, 1..9]: x + y + z = 12, x < y, y < z, x * y = 6. Solution:",
            backend="pure_python",
        )
        self.assertIsNotNone(r_csp)
        self.assertEqual(r_csp.value, "x = 2, y = 3, z = 7")
        self.assertEqual(r_csp.backend, "pure_python")

        sol = solve_csp({"A": [1, 2, 3], "B": [1, 2, 3], "C": [1, 2, 3]}, ["A != B", "B != C", "A != C", "A < B", "B < C"], alldiff=True)
        self.assertEqual(sol, {"A": 1, "B": 2, "C": 3})

    def test_z3_backend_smt_and_optimization(self) -> None:
        if not available_logic_backends()["z3"]:
            self.skipTest("z3-solver not installed")
        r_opt = try_eval_logic_trigger(
            "Optimize: maximize 3x + 5y subject to x + 2y <= 14, 3x - y >= 0, x - y <= 2, x >= 0, y >= 0. Solution:"
        )
        self.assertIsNotNone(r_opt)
        self.assertEqual(r_opt.backend, "z3")
        self.assertIn("max = 38", r_opt.value)  # x=6, y=4 -> 18+20=38

        r_csp = try_eval_logic_trigger(
            "Constraints [alldiff, 1..9]: x + y + z = 12, x < y, y < z, x * y = 6. Solution:",
            backend="z3",
        )
        self.assertIsNotNone(r_csp)
        self.assertEqual(r_csp.backend, "z3")
        self.assertEqual(r_csp.value, "x = 2, y = 3, z = 7")

        r_unsat = try_eval_logic_trigger("Constraints [int, 1..5]: x + y = 12. Solution:", backend="z3")
        self.assertIsNotNone(r_unsat)
        self.assertEqual(r_unsat.value, "UNSAT")

    def test_sympy_backend_symbolic_calculus_algebra_matrix(self) -> None:
        if not available_logic_backends()["sympy"]:
            self.skipTest("sympy not installed")
        r_lim = try_eval_logic_trigger("Limit: lim_{x->0} sin(x)/x =")
        self.assertIsNotNone(r_lim)
        self.assertEqual(r_lim.value, "1")
        self.assertEqual(r_lim.backend, "sympy")

        r_lim2 = try_eval_logic_trigger("Limit: limit((1 + 1/n)^n, n -> oo) =")
        self.assertIsNotNone(r_lim2)
        self.assertEqual(r_lim2.value, "E")

        r_int = try_eval_logic_trigger("Integral: integrate(x^2, x, 0, 3) =")
        self.assertIsNotNone(r_int)
        self.assertEqual(r_int.value, "9")

        r_diff = try_eval_logic_trigger("Derivative: d^2/dx^2 (x^4) =")
        self.assertIsNotNone(r_diff)
        self.assertEqual(r_diff.value, "12*x^2")

        r_diff2 = try_eval_logic_trigger("Derivative: diff(x^3 * sin(x), x) =")
        self.assertIsNotNone(r_diff2)
        self.assertIn("cos(x)", r_diff2.value)
        self.assertIn("sin(x)", r_diff2.value)

        r_diff3 = try_eval_logic_trigger("Differentiate x^3 * sin(x) with respect to x")
        self.assertIsNotNone(r_diff3)
        self.assertEqual(r_diff3.value, r_diff2.value)

        r_fac = try_eval_logic_trigger("Factor: factor(x^3 - 1) =")
        self.assertIsNotNone(r_fac)
        self.assertEqual(r_fac.value, "(x - 1)*(x^2 + x + 1)")

        r_simp = try_eval_logic_trigger("Simplify: simplify(sin(x)^2 + cos(x)^2) =")
        self.assertIsNotNone(r_simp)
        self.assertEqual(r_simp.value, "1")

        r_nonlin = try_eval_logic_trigger("System: x^2 + y^2 = 25; x + y = 7. Solution:")
        self.assertIsNotNone(r_nonlin)
        self.assertEqual(r_nonlin.backend, "sympy")
        self.assertIn("x = 3, y = 4", r_nonlin.value)
        self.assertIn("x = 4, y = 3", r_nonlin.value)

        r_det = try_eval_logic_trigger("Matrix: det([[1, 2], [3, 4]]) =")
        self.assertIsNotNone(r_det)
        self.assertEqual(r_det.value, "-2")

    def test_security_and_zero_false_trigger_guards(self) -> None:
        # Must NEVER execute code or trigger on Python, SQL, prose, or injection attempts
        bad_prompts = [
            "def solve(x):\n    return x * 2\n",
            "SELECT count(*) FROM employees WHERE salary > 50000;",
            "Limit: lim_{x->0} __import__('os').system('echo hi') =",
            "Factor: factor((lambda: 1)()) =",
            "Constraints [int, 1..5]: __import__('os').system('ls') == 0. Solution:",
            "The quick brown fox jumps over the lazy dog.",
            '{"status": "ok", "count": 42}',
        ]
        for p in bad_prompts:
            self.assertIsNone(try_eval_logic_trigger(p), msg=f"Unexpected trigger on: {p!r}")

    def test_geometric_cone_reuse(self) -> None:
        rng = np.random.default_rng(7)
        pos = [np.array([2.0, 0.0, 0.0, 0.0]) + 0.1 * rng.standard_normal((4, 4)) for _ in range(6)]
        neg = [np.array([-2.0, 0.0, 0.0, 0.0]) + 0.1 * rng.standard_normal((4, 4)) for _ in range(6)]
        gate, stats = calibrate_geometric_cone(pos, neg, name="silicon_logic")
        self.assertEqual(stats["auroc"], 1.0)
        self.assertTrue(gate.is_active(pos[0])[0])
        self.assertFalse(gate.is_active(neg[0])[0])


if __name__ == "__main__":
    unittest.main()
