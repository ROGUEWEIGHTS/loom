# Depends on: __future__, ast, math, re, typing, loom.native.silicon_sandbox.
# Provides: Visible-prompt doctest extractor (`extract_doctest_assertions`, `extract_entry_point`) and docstring-completion self-healing wrapper (`run_doctest_self_healing`) for zero-leakage Organ-4 `[C+A+S]` Python verification.
"""Extract visible `>>>` doctest assertions from a Python prompt for zero-leakage sandbox verification."""

from __future__ import annotations

import ast
import re
from typing import Callable, Sequence

from .silicon_sandbox import (
    CodeReflexTrace,
    SandboxResult,
    audit_python_ast,
    build_traceback_repair_prompt,
    extract_python_code,
    probe_os_sandbox_cmd,
    run_python_sandbox,
)

_DEF_RE = re.compile(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.MULTILINE)


def extract_entry_point(prompt: str) -> str | None:
    """Return the last top-level function name defined in `prompt`."""
    matches = _DEF_RE.findall(prompt)
    return matches[-1] if matches else None


def _is_safe_literal_expr(src: str) -> tuple[bool, bool]:
    """Check whether `src` is a clean literal/container expression; return `(ok, has_float)`."""
    try:
        node = ast.parse(src, mode="eval").body
    except SyntaxError:
        return False, False
    has_float = False

    def _walk(n: ast.AST) -> bool:
        nonlocal has_float
        if isinstance(n, ast.Constant):
            if isinstance(n.value, float):
                has_float = True
            return isinstance(n.value, (int, float, str, bool, type(None)))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            return _walk(n.operand)
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            return all(_walk(e) for e in n.elts)
        if isinstance(n, ast.Dict):
            return all(k is not None and _walk(k) and _walk(v) for k, v in zip(n.keys, n.values))
        return False

    return _walk(node), has_float


def _parse_doctest_pairs(prompt: str) -> list[tuple[str, str]]:
    """Extract raw `(call_expr, expected_expr)` pairs from `>>>` lines inside `prompt`."""
    lines = prompt.replace("\r\n", "\n").splitlines()
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s.startswith(">>>"):
            i += 1
            continue
        call_parts = [s[3:].strip()]
        i += 1
        while i < len(lines) and lines[i].strip().startswith("..."):
            call_parts.append(lines[i].strip()[3:].strip())
            i += 1
        call_src = " ".join(p for p in call_parts if p).strip()
        # Handle inline `>>> fn(x) == y` or `>>> fn(x) -> y` or `>>> fn(x) => y`
        if not call_src:
            continue
        m_arrow = re.match(r"^(.+?)\s*(?:->|=>)\s*(.+)$", call_src)
        if m_arrow:
            pairs.append((m_arrow.group(1).strip(), m_arrow.group(2).strip()))
            continue
        # Collect expected output line(s) right below `>>>`
        out_lines: list[str] = []
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt or nxt.startswith(">>>") or nxt.startswith('"""') or nxt.startswith("'''"):
                break
            if nxt.endswith('"""') or nxt.endswith("'''"):
                trimmed = nxt[:-3].strip()
                if trimmed:
                    out_lines.append(trimmed)
                i += 1
                break
            out_lines.append(nxt)
            i += 1
            # Stop after a single balanced expression
            joined = " ".join(out_lines)
            try:
                ast.parse(joined, mode="eval")
                break
            except SyntaxError:
                if len(out_lines) >= 3:
                    break
        if out_lines:
            pairs.append((call_src, " ".join(out_lines).strip()))
    return pairs


def extract_doctest_assertions(prompt: str, fn_name: str | None = None, *, max_tests: int = 8) -> list[str]:
    """Convert visible `>>>` doctests in `prompt` into safe executable assertions (zero hidden-test leakage)."""
    target = fn_name or extract_entry_point(prompt)
    assertions: list[str] = []
    seen: set[str] = set()
    for raw_call, raw_exp in _parse_doctest_pairs(prompt):
        call_clean = re.split(r"\s+#", raw_call, maxsplit=1)[0].strip()
        exp_clean = re.split(r"\s+#", raw_exp, maxsplit=1)[0].strip()
        if not call_clean or not exp_clean:
            continue
        if target and f"{target}(" not in call_clean:
            continue
        # Validate call is a single safe expression
        try:
            call_ast = ast.parse(call_clean, mode="eval")
        except SyntaxError:
            continue
        if not isinstance(call_ast.body, (ast.Call, ast.Compare)):
            continue
        if isinstance(call_ast.body, ast.Compare):
            stmt = f"assert ({call_clean})"
        else:
            ok_lit, has_float = _is_safe_literal_expr(exp_clean)
            if not ok_lit:
                continue
            if has_float:
                stmt = (
                    f"_res = ({call_clean})\n"
                    f"assert isinstance(_res, (int, float)) and abs(_res - ({exp_clean})) <= max(1e-4, 1e-4 * abs({exp_clean}))"
                )
            else:
                stmt = f"assert ({call_clean}) == ({exp_clean})"
        ok_sec, _ = audit_python_ast(stmt)
        if not ok_sec:
            continue
        try:
            ast.parse(stmt)
        except SyntaxError:
            continue
        if stmt not in seen:
            seen.add(stmt)
            assertions.append(stmt)
            if len(assertions) >= max_tests:
                break
    return assertions


def assemble_completion_body(prompt: str, completion: str, fn_name: str | None = None) -> str:
    """Assemble either an indented body completion OR a full `def fn(...)` repair output safely."""
    target = fn_name or extract_entry_point(prompt) or ""
    text = completion.replace("\r\n", "\n")
    if "```" in text:
        m = re.search(r"```(?:python|py)?\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE)
        text = m.group(1) if m else text.split("```", 1)[0]
    if target and re.search(rf"^\s*def\s+{re.escape(target)}\s*\(", text, re.MULTILINE):
        extracted = extract_python_code(text, fn_name=target)
        # Preserve any leading typing/math imports from `prompt` if omitted in repair output.
        p_imps = [ln for ln in prompt.splitlines() if re.match(r"^\s*(?:import |from )", ln)]
        missing = [imp for imp in p_imps if imp.strip() not in extracted]
        return ("\n".join(missing) + "\n\n" + extracted if missing else extracted).rstrip() + "\n"
    lines = text.split("\n")
    kept: list[str] = []
    saw_indented = False
    for ln in lines:
        st = ln.strip()
        if not st:
            kept.append(ln)
            continue
        if ln.startswith((" ", "\t")):
            saw_indented = True
            kept.append(ln)
            continue
        if saw_indented:
            break
        if st.startswith(("def ", "class ", "if __name__", "#")):
            break
        kept.append("    " + ln)
        saw_indented = True
    return prompt + "\n".join(kept).rstrip() + "\n"


def _rank_res(res: SandboxResult) -> int:
    if res.passed:
        return 100
    if res.blocked_security or res.error_type == "EmptyCodeError":
        return 0
    return {"SyntaxError": 1, "TimeoutError": 2, "AssertionError": 4}.get(res.error_type or "", 3)


def run_doctest_self_healing(
    prompt: str,
    fn_name: str,
    generate_fn: Callable[[str, int, float], str],
    *,
    loop_depths: Sequence[int] = (4, 2, 6, 8),
    n_repair_rounds: int = 2,
    n_temp_samples: int = 4,
    sample_temp: float = 0.55,
    timeout_s: float = 1.5,
    require_os_isolation: bool = True,
) -> CodeReflexTrace:
    """Zero-leakage Organ-4 self-healing loop using ONLY visible `>>>` doctests extracted from `prompt`."""
    import time

    t0 = time.perf_counter()
    if require_os_isolation and probe_os_sandbox_cmd() is None:
        err = SandboxResult(False, "", "SandboxContainmentError", "OS containment backend unavailable", blocked_security=True)
        return CodeReflexTrace(fn_name, False, "", err, "containment_unavailable", 0, round((time.perf_counter() - t0) * 1000.0, 1))

    visible_tests = extract_doctest_assertions(prompt, fn_name=fn_name)
    # If prompt has no parseable doctests, still verify compilation + callable definition in sandbox.
    checks = visible_tests if visible_tests else [f"assert callable({fn_name})"]
    attempts = 0
    stage_log: list[dict[str, str]] = []
    seen_codes: set[str] = set()
    best_res = SandboxResult(False, "", "EmptyCodeError", "no attempt")

    def _try(stage: str, p_txt: str, k: int, temp: float) -> SandboxResult:
        nonlocal attempts, best_res
        attempts += 1
        raw = generate_fn(p_txt, k, temp)
        code = assemble_completion_body(prompt, raw, fn_name=fn_name)
        if code in seen_codes and best_res.code:
            res = SandboxResult(False, code, "DuplicateCandidate", "already tested")
        else:
            seen_codes.add(code)
            res = run_python_sandbox(code, checks, timeout_s=timeout_s, require_os_isolation=require_os_isolation)
        stage_log.append({
            "stage": stage, "k": str(k), "temp": str(temp), "n_vis": str(len(visible_tests)),
            "ok": str(res.passed), "err": f"{res.error_type or 'OK'}: {(res.error_msg or '')[:80]}",
        })
        if _rank_res(res) > _rank_res(best_res) or (res.passed and not best_res.passed):
            best_res = res
        return res

    for idx, k in enumerate(loop_depths):
        st = "greedy_k4" if (idx == 0 and k == 4) else f"loop_depth_k{k}"
        r = _try(st, prompt, k, 0.0)
        if r.passed:
            return CodeReflexTrace(fn_name, True, r.code, r, st, attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))
        if r.error_type == "SandboxContainmentError":
            return CodeReflexTrace(fn_name, False, r.code, r, "containment_error", attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))

    for rep_i in range(n_repair_rounds):
        if not best_res.code or best_res.blocked_security:
            break
        m_doc = re.search(r'^(\s*"""[\s\S]*?"""\s*\n|\s*\'\'\'[\s\S]*?\'\'\'\s*\n)', best_res.code, re.MULTILINE)
        compact_buggy = (best_res.code[: m_doc.start()] + best_res.code[m_doc.end() :]).strip() if m_doc else best_res.code.strip()
        rp = build_traceback_repair_prompt(prompt, compact_buggy, best_res, fn_name)
        r = _try(f"traceback_repair_{rep_i + 1}", rp, 4, 0.0 if rep_i == 0 else 0.35)
        if r.passed:
            return CodeReflexTrace(fn_name, True, r.code, r, f"traceback_repair_{rep_i + 1}", attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))

    for s_i in range(n_temp_samples):
        r = _try(f"sandbox_sample_{s_i + 1}", prompt, 4 if (s_i % 2 == 0) else 6, sample_temp if s_i < 2 else min(0.75, sample_temp + 0.15))
        if r.passed:
            return CodeReflexTrace(fn_name, True, r.code, r, "sandbox_verified_sample", attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))

    return CodeReflexTrace(fn_name, False, best_res.code, best_res, "unsolved", attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))
