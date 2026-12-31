# Depends on: __future__, dataclasses, fractions, re, time, typing, loom.native.silicon_alu, loom.native.silicon_logic_core, loom.native.silicon_logic_backends.
# Provides: Unified Router-Triggered Silicon Formal Logic, Constraint Solving & Symbolic Math Co-Processor (`LogicResult`, `SiliconLogicTrace`, `try_eval_logic_trigger`, `available_logic_backends`) for Loom-Core v1.5 with pure-Python + optional Z3/SymPy backends and strict code/SQL/prose safety guards.
"""Router-Triggered Silicon Formal Logic, CSP/SMT & Symbolic Math Co-Processor (zero eval())."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
import time
from typing import Sequence

from loom.native.silicon_alu import GeometricConeGate, calibrate_geometric_cone
from loom.native.silicon_logic_backends import (
    has_sympy,
    has_z3,
    sympy_algebra,
    sympy_diff,
    sympy_integrate,
    sympy_limit,
    sympy_matrix_op,
    sympy_solve_equations,
    z3_solve_constraints,
)
from loom.native.silicon_logic_core import (
    check_entailment,
    check_tautology,
    euler_totient,
    format_fraction,
    prime_factors,
    solve_crt,
    solve_csp,
    solve_linear_system,
    solve_mod_congruence,
    solve_quadratic,
    solve_sat,
)

__all__ = [
    "GeometricConeGate",
    "calibrate_geometric_cone",
    "LogicResult",
    "SiliconLogicTrace",
    "available_logic_backends",
    "try_eval_logic_trigger",
]

_CODE_LINE_RE = re.compile(
    r"^\s*(?:def |class |if |elif |else:|while |for |return |import |from |let |pub |fn |const |var |"
    r"int |char |void |bool |size_t |typedef |#include)"
)
_SQL_LINE_RE = re.compile(r"^\s*(?:SELECT |INSERT |UPDATE |DELETE |CREATE |ALTER |WHERE |JOIN )", re.IGNORECASE)
_CODE_ASSIGN_RE = re.compile(r"^\s{2,}[A-Za-z_][A-Za-z0-9_]*\s*=")

_ENTAIL_RE = re.compile(
    r"(?:Logic|Entailment|Prove)\s*:\s*([^\n]+?)\s*(?:\|-|⊨)\s*([^\n.?]+?)\s*(?:\.\s*(?:Valid|Answer|Result)\s*[?:=]?|\s*(?:=>|=|:|\?))\s*$",
    re.IGNORECASE,
)
_SAT_RE = re.compile(
    r"SAT\s*:\s*([^\n.?]+?)\s*(?:\.\s*(?:Satisfiable|Answer|Result)\s*[?:=]?|\s*(?:=>|=|:|\?))\s*$",
    re.IGNORECASE,
)
_TAUT_RE = re.compile(
    r"Tautology\s*:\s*([^\n.?]+?)\s*(?:\.\s*(?:Valid|Answer|Result)\s*[?:=]?|\s*(?:=>|=|:|\?))\s*$",
    re.IGNORECASE,
)
_OPT_RE = re.compile(
    r"(?:Optimize|SMT|LP|ILP)\s*:\s*(maximize|minimize)\s+([^\n]+?)\s+subject\s+to\s+([^\n.]+?)(?:\s*\((real|int|integers?)\))?\s*(?:\.\s*(?:Solution|Answer|Result)\s*[:=]?|\s*(?:=>|=|:))\s*$",
    re.IGNORECASE,
)
_CSP_RE = re.compile(
    r"(?:Constraints|CSP|SMT)\s*(?:\[([^\]]+)\])?\s*:\s*([^\n.]+?)(?:\s*\(([^)]+)\))?\s*(?:\.\s*(?:Solution|Answer|Result)\s*[:=]?|\s*(?:=>|=|:))\s*$",
    re.IGNORECASE,
)
_CRT_RE = re.compile(
    r"CRT\s*:\s*([^\n.]+?)\s*(?:\.\s*[a-z]\s*=|\s*(?:=>|=|:))\s*$",
    re.IGNORECASE,
)
_MOD_RE = re.compile(
    r"(?:Congruence|Mod|Solve\s+congruence)\s*:\s*(-?\d*)\s*\*?\s*([a-z])\s*(?:≡|==|=)\s*(-?\d+)\s*\(\s*mod\s+(\d+)\s*\)\s*(?:\.\s*[a-z]\s*=|\s*(?:=>|=|:))?\s*$",
    re.IGNORECASE,
)
_PFACT_RE = re.compile(r"(?:Prime\s+factorization\s+of|factor_int\s*\()\s*(\d+)\s*\)?\s*(?:=|:)\s*$", re.IGNORECASE)
_TOTIENT_RE = re.compile(r"(?:Euler\s+totient\s+of|phi\s*\()\s*(\d+)\s*\)?\s*(?:=|:)\s*$", re.IGNORECASE)
_SYS_RE = re.compile(
    r"(?:System|Equations|Solve\s+system)\s*:\s*([^\n.]+?)\s*(?:\.\s*(?:Solution|Answer|Result)\s*[:=]?|\s*(?:=>|=|:))\s*$",
    re.IGNORECASE,
)
_QUAD_RE = re.compile(
    r"Quadratic\s*:\s*([^\n.=]+=\s*[^\n.]+?)\s*(?:\.\s*(?:Roots|Solution|Answer)\s*[:=]?|\s*(?:=>|:))\s*$",
    re.IGNORECASE,
)
_LIMIT_RE = re.compile(
    r"(?:Limit\s*:\s*)?(?:lim_?\{\s*([a-z])\s*->\s*([^}]+)\s*\}\s*([^\n=]+?)|limit\s*\(\s*([^,]+),\s*([a-z])\s*->\s*([^)]+)\))\s*=\s*$",
    re.IGNORECASE,
)
_INTEG_DEF_RE = re.compile(
    r"(?:Integral\s*:\s*)?integrate\s*\(\s*([^,]+),\s*([a-z])(?:\s*,\s*([^,]+),\s*([^)]+))?\s*\)\s*=\s*$",
    re.IGNORECASE,
)
_DIFF_SYM_RE = re.compile(
    r"(?:(?:Derivative\s*:\s*)?d(?:\^(\d))?\s*/\s*d([a-z])(?:\^\d)?\s*\((.+)\)\s*=|"
    r"(?:Derivative\s*:\s*)?diff\s*\(\s*([^,]+),\s*([a-z])(?:\s*,\s*(\d))?\s*\)\s*=|"
    r"Differentiate\s+([^\n]+?)\s+with\s+respect\s+to\s+([a-z])\s*[?:=]?)\s*$",
    re.IGNORECASE,
)
_ALG_RE = re.compile(
    r"(?:Algebra\s*:\s*|Factor\s*:\s*|Simplify\s*:\s*|Expand\s*:\s*)?(factor|simplify|expand)\s*\((.+)\)\s*=\s*$",
    re.IGNORECASE,
)
_MAT_RE = re.compile(
    r"(?:Matrix\s*:\s*)?(det|inv|rank|trace)\s*\(\s*(\[\[.*\]\])\s*\)\s*=\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LogicResult:
    """Result from one Router-Triggered Silicon Logic invocation."""

    value: str
    expr: str
    kind: str
    backend: str   # "pure_python" | "z3" | "sympy"
    solver_ms: float


@dataclass(frozen=True)
class SiliconLogicTrace:
    """Record of one mid-thought Silicon Logic co-processor invocation."""

    kind: str
    backend: str
    expr: str
    value: str
    cone_score: float
    step: int


def available_logic_backends() -> dict[str, bool]:
    return {"pure_python": True, "z3": has_z3(), "sympy": has_sympy()}


def _looks_like_code_or_sql(text: str) -> bool:
    for line in text.splitlines()[-6:]:
        if _CODE_LINE_RE.match(line) or _SQL_LINE_RE.match(line) or _CODE_ASSIGN_RE.match(line):
            return True
    return False


def _fmt_bool_model(model: dict[str, bool] | None) -> str:
    if not model:
        return ""
    return ", ".join(f"{k}={v}" for k, v in sorted(model.items()))


def _parse_csp_meta(meta: str) -> tuple[str, tuple[int, int] | None, bool]:
    low = meta.lower()
    var_type = "real" if "real" in low else ("bool" if "bool" in low else "int")
    alldiff = ("alldiff" in low) or ("distinct" in low)
    m_dom = re.search(r"(-?\d+)\s*\.\.\s*(-?\d+)", low)
    domain = (int(m_dom.group(1)), int(m_dom.group(2))) if m_dom else None
    return var_type, domain, alldiff


def _parse_quad_coeffs(eq_s: str) -> tuple[Fraction, Fraction, Fraction, str] | None:
    lhs_s, rhs_s = eq_s.split("=", 1)
    if rhs_s.strip() != "0":
        return None
    s = lhs_s.replace(" ", "").replace("−", "-")
    m_var = re.search(r"([a-z])\^2", s)
    if not m_var:
        return None
    v = m_var.group(1)
    a, b, c = Fraction(0), Fraction(0), Fraction(0)
    pos = 0
    while pos < len(s):
        sign = 1
        if s[pos] == "+":
            pos += 1
        elif s[pos] == "-":
            sign = -1
            pos += 1
        m = re.match(rf"(\d+(?:/\d+)?)?\*?({v}\^2|{v})?", s[pos:])
        if not m or (not m.group(1) and not m.group(2)):
            return None
        coef = sign * (Fraction(m.group(1)) if m.group(1) else Fraction(1))
        pw = m.group(2) or ""
        if pw == f"{v}^2":
            a += coef
        elif pw == v:
            b += coef
        else:
            c += coef
        pos += len(m.group(0))
    return a, b, c, v


def _split_constraints(raw: str) -> list[str]:
    return [p.strip() for p in re.split(r"[;,]", raw) if p.strip()]


def try_eval_logic_trigger(text: str, *, backend: str = "auto") -> LogicResult | None:
    """Detect and solve a formal logic, constraint/SMT, number-theory, or symbolic math trigger at text tail."""
    if _looks_like_code_or_sql(text):
        return None
    tail = text[-480:]
    use_z3 = backend in ("auto", "z3") and has_z3()
    use_sympy = backend in ("auto", "sympy") and has_sympy()
    t0 = time.perf_counter()

    def _wrap(val: str, expr: str, kind: str, be: str) -> LogicResult:
        return LogicResult(value=val, expr=expr.strip(), kind=kind, backend=be, solver_ms=round((time.perf_counter() - t0) * 1000.0, 3))

    try:
        if m := _ENTAIL_RE.search(tail):
            premises = [p.strip() for p in re.split(r"[;,]", m.group(1)) if p.strip()]
            concl = m.group(2).strip()
            valid, cex = check_entailment(premises, concl)
            if valid is None:
                return None
            val = "VALID" if valid else f"INVALID (counterexample: {_fmt_bool_model(cex)})"
            return _wrap(val, f"{', '.join(premises)} |- {concl}", "entailment", "pure_python")

        if m := _SAT_RE.search(tail):
            sat, model = solve_sat(m.group(1).strip())
            if sat is None:
                return None
            val = f"SAT ({_fmt_bool_model(model)})" if sat else "UNSAT"
            return _wrap(val, m.group(1), "sat", "pure_python")

        if m := _TAUT_RE.search(tail):
            is_taut, cex = check_tautology(m.group(1).strip())
            if is_taut is None:
                return None
            val = "TAUTOLOGY" if is_taut else f"NOT A TAUTOLOGY (counterexample: {_fmt_bool_model(cex)})"
            return _wrap(val, m.group(1), "tautology", "pure_python")

        if m := _OPT_RE.search(tail):
            if use_z3:
                sense, obj_s, cons_s, vtype_s = m.group(1).lower(), m.group(2).strip(), m.group(3), (m.group(4) or "int").lower()
                vtype = "real" if "real" in vtype_s else "int"
                ans = z3_solve_constraints(_split_constraints(cons_s), var_type=vtype, objective=(sense, obj_s))
                if ans is not None:
                    return _wrap(ans, f"{sense} {obj_s} s.t. {cons_s}", "smt_optimize", "z3")

        if m := _CSP_RE.search(tail):
            meta = f"{m.group(1) or ''} {m.group(3) or ''}"
            vtype, domain, alldiff = _parse_csp_meta(meta)
            cons = _split_constraints(m.group(2))
            if use_z3:
                ans = z3_solve_constraints(cons, var_type=vtype, domain=domain, alldiff=alldiff)
                if ans is not None:
                    return _wrap(ans, m.group(2), "smt_csp", "z3")
            if domain is not None and vtype == "int":
                vars_found = sorted({v for c in cons for v in re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", c) if v not in ("abs", "and", "or", "not")})
                if vars_found and (domain[1] - domain[0] + 1) <= 30:
                    dom_map = {v: list(range(domain[0], domain[1] + 1)) for v in vars_found}
                    try:
                        sol = solve_csp(dom_map, cons, alldiff=alldiff, raise_on_budget=True)
                    except TimeoutError:
                        return None
                    val = "UNSAT" if sol is None else ", ".join(f"{k} = {v}" for k, v in sorted(sol.items()))
                    return _wrap(val, m.group(2), "csp", "pure_python")

        if m := _CRT_RE.search(tail):
            pairs = [(int(r), int(n)) for r, n in re.findall(r"(?:≡|==|=)\s*(-?\d+)\s*\(\s*mod\s+(\d+)\s*\)", m.group(1), re.IGNORECASE)]
            if pairs:
                res = solve_crt(pairs)
                val = "no solution" if res is None else f"x ≡ {res[0]} (mod {res[1]})"
                return _wrap(val, m.group(1), "crt", "pure_python")

        if m := _MOD_RE.search(tail):
            a_s, var, b_s, mod_s = m.group(1), m.group(2), m.group(3), m.group(4)
            a = 1 if a_s in ("", "+") else (-1 if a_s == "-" else int(a_s))
            return _wrap(solve_mod_congruence(a, int(b_s), int(mod_s), var=var), m.group(0), "mod_congruence", "pure_python")

        if m := _PFACT_RE.search(tail):
            pf = prime_factors(int(m.group(1)))
            if pf is not None:
                return _wrap(pf, m.group(1), "prime_factorization", "pure_python")

        if m := _TOTIENT_RE.search(tail):
            phi = euler_totient(int(m.group(1)))
            if phi is not None:
                return _wrap(str(phi), m.group(1), "euler_totient", "pure_python")

        if m := _QUAD_RE.search(tail):
            parsed = _parse_quad_coeffs(m.group(1))
            if parsed is not None:
                return _wrap(solve_quadratic(*parsed), m.group(1), "quadratic", "pure_python")
            if use_sympy:
                ans = sympy_solve_equations([m.group(1)])
                if ans is not None:
                    return _wrap(ans, m.group(1), "quadratic", "sympy")

        if m := _SYS_RE.search(tail):
            eqs = _split_constraints(m.group(1))
            lin = solve_linear_system(eqs)
            if isinstance(lin, dict):
                return _wrap(", ".join(f"{k} = {format_fraction(v)}" for k, v in sorted(lin.items())), m.group(1), "linear_system", "pure_python")
            if isinstance(lin, str):
                return _wrap(lin, m.group(1), "linear_system", "pure_python")
            if use_sympy:
                ans = sympy_solve_equations(eqs)
                if ans is not None:
                    return _wrap(ans, m.group(1), "nonlinear_system", "sympy")

        if use_sympy:
            if m := _LIMIT_RE.search(tail):
                if m.group(1):
                    var, pt, expr = m.group(1), m.group(2).strip(), m.group(3).strip()
                else:
                    expr, var, pt = m.group(4).strip(), m.group(5), m.group(6).strip()
                direction = pt[-1] if pt.endswith(("+", "-")) and len(pt) > 1 else None
                pt_clean = pt[:-1] if direction else pt
                ans = sympy_limit(expr, var, pt_clean, direction=direction)
                if ans is not None:
                    return _wrap(ans, f"lim_{{{var}->{pt}}} {expr}", "symbolic_limit", "sympy")

            if m := _INTEG_DEF_RE.search(tail):
                ans = sympy_integrate(m.group(1), m.group(2), m.group(3), m.group(4))
                if ans is not None:
                    return _wrap(ans, m.group(0), "symbolic_integral", "sympy")

            if m := _DIFF_SYM_RE.search(tail):
                if m.group(3):
                    expr, var, order = m.group(3), m.group(2), (int(m.group(1)) if m.group(1) else 1)
                elif m.group(4):
                    expr, var, order = m.group(4), m.group(5), (int(m.group(6)) if m.group(6) else 1)
                else:
                    expr, var, order = m.group(7), m.group(8), 1
                ans = sympy_diff(expr.strip(), var, order=order)
                if ans is not None:
                    return _wrap(ans, m.group(0), "symbolic_derivative", "sympy")

            if m := _ALG_RE.search(tail):
                ans = sympy_algebra(m.group(1).lower(), m.group(2))
                if ans is not None:
                    return _wrap(ans, m.group(0), f"symbolic_{m.group(1).lower()}", "sympy")

            if m := _MAT_RE.search(tail):
                ans = sympy_matrix_op(m.group(1).lower(), m.group(2))
                if ans is not None:
                    return _wrap(ans, m.group(0), f"matrix_{m.group(1).lower()}", "sympy")
    except Exception:
        return None
    return None
