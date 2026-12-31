# Depends on: __future__, unittest, loom.native.silicon_sandbox.
# Provides: Unit tests for the AST-guarded isolated Python execution sandbox and self-healing traceback reflex loop (security attacks, infinite loops, syntax/runtime tracebacks, and closed-loop repair).
"""Unit tests for loom.native.silicon_sandbox."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from loom.native.silicon_sandbox import (
    audit_python_ast,
    extract_python_code,
    probe_os_sandbox_cmd,
    run_python_sandbox,
    run_self_healing_code_loop,
)


class SiliconSandboxTests(unittest.TestCase):
    def test_security_blocks_malicious_code_and_infinite_loops(self) -> None:
        attacks = [
            "import os\nos.system('echo pwn')",
            "from subprocess import Popen\nPopen(['ls'])",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "().__class__.__bases__[0].__subclasses__()",
            "x = 2 ** 1000000",
        ]
        for code in attacks:
            ok, reason = audit_python_ast(code)
            self.assertFalse(ok, msg=f"AST should block: {code}")
            self.assertIn("SecurityError", reason)
            res = run_python_sandbox(code)
            self.assertFalse(res.passed)
            self.assertTrue(res.blocked_security)

        inf_res = run_python_sandbox("def f():\n    while True:\n        pass\nf()", timeout_s=0.4, require_os_isolation=False)
        self.assertFalse(inf_res.passed)
        self.assertEqual(inf_res.error_type, "TimeoutError")

    def test_fails_closed_when_os_containment_unavailable(self) -> None:
        with patch("loom.native.silicon_sandbox.probe_os_sandbox_cmd", return_value=None):
            res = run_python_sandbox("print(1+1)", require_os_isolation=True)
            self.assertFalse(res.passed)
            self.assertTrue(res.blocked_security)
            self.assertEqual(res.error_type, "SandboxContainmentError")
            tr = run_self_healing_code_loop("Write f.", "f", ["assert f() == 1"], lambda p, k, t: "def f(): return 1", require_os_isolation=True)
            self.assertFalse(tr.passed)
            self.assertEqual(tr.attempts, 0)
            self.assertEqual(tr.solved_at_stage, "containment_unavailable")

    def test_extract_and_execute_valid_function(self) -> None:
        raw = "Sure! Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```\nHope that helps!"
        code = extract_python_code(raw, fn_name="add")
        self.assertEqual(code, "def add(a, b):\n    return a + b")
        res = run_python_sandbox(code, ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"], require_os_isolation=(probe_os_sandbox_cmd() is not None))
        self.assertTrue(res.passed)

    def test_self_healing_traceback_repair_loop(self) -> None:
        def fake_model(prompt: str, k: int, temp: float) -> str:
            if "Python sandbox error:" in prompt:
                self.assertIn("AssertionError", prompt)
                return "def is_even(n):\n    return n % 2 == 0"
            return "def is_even(n):\n    return n % 2 == 1"

        tr = run_self_healing_code_loop(
            "Write is_even(n).",
            "is_even",
            ["assert is_even(4) is True", "assert is_even(3) is False"],
            fake_model,
            loop_depths=(4,),
            n_repair_rounds=1,
            n_temp_samples=0,
            require_os_isolation=(probe_os_sandbox_cmd() is not None),
        )
        self.assertTrue(tr.passed)
        self.assertEqual(tr.solved_at_stage, "traceback_repair_1")
        self.assertIn("n % 2 == 0", tr.best_code)

    def test_multi_loop_depth_sweep_selection(self) -> None:
        def depth_model(prompt: str, k: int, temp: float) -> str:
            if k == 8:
                return "def sq(x):\n    return x * x"
            return "def sq(x):\n    return x + x"

        tr = run_self_healing_code_loop(
            "Write sq(x).", "sq", ["assert sq(5) == 25"], depth_model,
            loop_depths=(4, 2, 6, 8), n_repair_rounds=0, n_temp_samples=0,
            require_os_isolation=(probe_os_sandbox_cmd() is not None),
        )
        self.assertTrue(tr.passed)
        self.assertEqual(tr.solved_at_stage, "loop_depth_k8")
        self.assertEqual(tr.attempts, 4)


if __name__ == "__main__":
    unittest.main()
