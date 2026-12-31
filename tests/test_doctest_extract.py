# Depends on: __future__, pytest, loom.native.doctest_extract.
# Provides: Pure-logic unit tests for `doctest_extract` (visible `>>>` extraction, float tolerance, security rejection, body/repair assembly, and zero-leakage self-healing loop).
"""Unit tests for visible doctest extraction and self-healing completion loop."""

from __future__ import annotations

from loom.native.doctest_extract import (
    assemble_completion_body,
    extract_doctest_assertions,
    extract_entry_point,
    run_doctest_self_healing,
)

SAMPLE_PROMPT = '''from typing import List


def sum_even(nums: List[int]) -> int:
    """Return the sum of even integers in nums.
    >>> sum_even([1, 2, 3, 4])
    6
    >>> sum_even([])
    0
    >>> sum_even([1, 3, 5])
    0
    """
'''


def test_extract_entry_point_and_doctests() -> None:
    assert extract_entry_point(SAMPLE_PROMPT) == "sum_even"
    tests = extract_doctest_assertions(SAMPLE_PROMPT)
    assert len(tests) == 3
    assert "assert (sum_even([1, 2, 3, 4])) == (6)" in tests
    assert "assert (sum_even([])) == (0)" in tests


def test_float_and_arrow_doctests_and_security_filter() -> None:
    p = '''def half(x: float) -> float:
    """Return half of x.
    >>> half(5.0)
    2.5
    >>> half(4.0) -> 2.0
    >>> __import__('os').system('echo pwn')
    0
    """
'''
    tests = extract_doctest_assertions(p, fn_name="half")
    assert len(tests) == 2
    assert any("abs(_res - (2.5))" in t for t in tests)
    assert all("__import__" not in t for t in tests)


def test_assemble_body_and_full_repair_preserves_imports() -> None:
    body = "    return sum(x for x in nums if x % 2 == 0)\n\ndef extra():\n    pass\n"
    code = assemble_completion_body(SAMPLE_PROMPT, body, fn_name="sum_even")
    assert "from typing import List" in code
    assert "def extra" not in code
    assert "return sum(x for x in nums if x % 2 == 0)" in code

    repaired = "```python\ndef sum_even(nums: List[int]) -> int:\n    return sum(n for n in nums if n % 2 == 0)\n```"
    code2 = assemble_completion_body(SAMPLE_PROMPT, repaired, fn_name="sum_even")
    assert "from typing import List" in code2
    assert "return sum(n for n in nums if n % 2 == 0)" in code2


def test_run_doctest_self_healing_recovers_via_traceback_repair() -> None:
    calls: list[str] = []

    def fake_gen(p: str, k: int, temp: float) -> str:
        calls.append(f"k={k},rep={'Previous buggy' in p}")
        if "Previous buggy" in p:
            return "def sum_even(nums: List[int]) -> int:\n    return sum(x for x in nums if x % 2 == 0)\n```"
        return "    return sum(x for x in nums if x % 2 == 1)\n"

    tr = run_doctest_self_healing(
        SAMPLE_PROMPT, "sum_even", fake_gen,
        loop_depths=(4, 2), n_repair_rounds=1, n_temp_samples=0, require_os_isolation=False,
    )
    assert tr.passed is True
    assert tr.solved_at_stage == "traceback_repair_1"
    assert tr.attempts == 3
