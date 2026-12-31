# Depends on: __future__, ast, fractions, math, re, typing, numpy.
# Provides: Pure-CPU Router-Triggered Silicon ALU Co-Processor for LoomCore-Ergo-1.1T (`ALU_ROUTER_CONE` frozen-router gate, 1-token digit-continuation lock, zero-`eval` AST arithmetic, exact linear equation solver, polynomial/elementary calculus & log engine, with strict code-assignment safety guards).
"""Pure-CPU Router-Triggered Silicon ALU Co-Processor for LoomCore-Ergo-1.1T."""

from __future__ import annotations

import ast
from fractions import Fraction
import math
import re
from typing import Any

import numpy as np

# 13 zero-noise ALU/Math experts in Amazon-FMR/Ergo's frozen 1.1T router (1-indexed layer, expert_id)
ALU_ROUTER_CONE: tuple[tuple[int, int], ...] = (
    (12, 44), (32, 89), (33, 207), (35, 219), (40, 94), (40, 150),
    (42, 28), (45, 129), (46, 78), (47, 108), (52, 177), (54, 124), (56, 170),
)

_CODE_LINE_RE = re.compile(
    r"^\s*(?:def |class |if |elif |else:|while |for |return |import |from |let |pub |fn |const |var |int |char |void |bool |size_t |typedef |#include)"
)
_ARITH_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?(?:\s*(?:\^|\*\*|[+\-*/×÷])\s*(?:\([^()=]+\)|-?\d+(?:\.\d+)?))+)\s*=\s*$")
_ARITH_PARENS_RE = re.compile(r"(?<![A-Za-z0-9_])(\(?-?\d+(?:\.\d+)?(?:\s*[+\-*/×÷^]\s*\(?-?\d+(?:\.\d+)?\)?)+)\s*=\s*$")
_LOG_RE = re.compile(r"log_(\d+)\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*$", re.IGNORECASE)
_LIN_TRIGGER_RE = re.compile(r"(?:then\s+|,\s*|\n\s*)([a-z])\s*=\s*$", re.IGNORECASE)
_DERIV_TRIG_RE = re.compile(
    r"(?:derivative\s+of\s+(?:f\s*\(\s*x\s*\)\s*=\s*)?([^\n]+?)\s+with\s+respect\s+to\s+x\s+is(?:\s+f'\(x\)\s*=)?|"
    r"d\s*\(\s*([^)]+)\s*\)\s*/\s*d\s*x\s*=)\s*$",
    re.IGNORECASE,
)
_INTEG_TRIG_RE = re.compile(
    r"(?:antiderivative|indefinite\s+integral)(?:\s*\([^)]*\))?\s+of\s+([^\n]+?)\s+dx\s+is\s*$",
    re.IGNORECASE,
)


def get_digit_continuation_ids(tok: Any) -> np.ndarray:
    """Return vocab token IDs that begin with an ASCII digit (used for 1-token post-ALU digit lock)."""
    vocab = tok.get_vocab()
    ids = [int(tid) for piece, tid in vocab.items() if piece and piece[0].isdigit()]
    return np.array(sorted(ids), dtype=np.int32)


def score_alu_router_cone(router_mass: np.ndarray) -> float:
    """Sum frozen-router top-8 probability mass on the 13 Ergo-1.1T ALU experts."""
    return float(sum(float(router_mass[li - 1, ei]) for li, ei in ALU_ROUTER_CONE))


def _fmt_frac(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    dec = float(val)
    if abs(dec - round(dec, 6)) < 1e-9:
        return f"{dec:g}"
    return f"{val.numerator}/{val.denominator}"


def _safe_eval_arith_ast(expr: str) -> Fraction | None:
    """Strictly numeric AST evaluator (zero eval(), exact Fraction arithmetic, exponent capped)."""
    cleaned = expr.replace("×", "*").replace("÷", "/").replace("^", "**").strip()
    if not cleaned or len(cleaned) > 120 or not re.fullmatch(r"[0-9.\s+\-*/()]+", cleaned):
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _walk(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp):
            l, r = _walk(node.left), _walk(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                if r == 0:
                    raise ZeroDivisionError
                return l / r
            if isinstance(node.op, ast.Pow):
                if r.denominator != 1 or abs(r.numerator) > 32:
                    raise ValueError("exponent out of bounds")
                return l ** r.numerator
        raise ValueError("unsupported AST node")

    try:
        return _walk(tree)
    except Exception:
        return None


def _parse_linear_side(side: str, var: str) -> tuple[Fraction, Fraction] | None:
    s = side.replace(" ", "").replace("−", "-")
    if not s or not re.fullmatch(rf"[0-9{var}+\-*/().]+", s, flags=re.IGNORECASE):
        return None
    s = re.sub(rf"(\d)({var}|\()", r"\1*\2", s, flags=re.IGNORECASE)
    s = re.sub(rf"(\))(\d|{var}|\()", r"\1*\2", s, flags=re.IGNORECASE)
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _lin(node: ast.AST) -> tuple[Fraction, Fraction]:
        if isinstance(node, ast.Expression):
            return _lin(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(0), Fraction(str(node.value))
        if isinstance(node, ast.Name) and node.id.lower() == var.lower():
            return Fraction(1), Fraction(0)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            a, b = _lin(node.operand)
            return (a, b) if isinstance(node.op, ast.UAdd) else (-a, -b)
        if isinstance(node, ast.BinOp):
            a1, b1 = _lin(node.left)
            a2, b2 = _lin(node.right)
            if isinstance(node.op, ast.Add):
                return a1 + a2, b1 + b2
            if isinstance(node.op, ast.Sub):
                return a1 - a2, b1 - b2
            if isinstance(node.op, ast.Mult):
                if a1 != 0 and a2 != 0:
                    raise ValueError("nonlinear")
                return a1 * b2 + a2 * b1, b1 * b2
            if isinstance(node.op, ast.Div):
                if a2 != 0 or b2 == 0:
                    raise ValueError("nonlinear div")
                return a1 / b2, b1 / b2
        raise ValueError("unsupported")

    try:
        return _lin(tree)
    except Exception:
        return None


def _solve_linear_from_context(text: str, var: str) -> str | None:
    window = text[-220:]
    head = re.sub(rf"{re.escape(var)}\s*=\s*$", "", window, flags=re.IGNORECASE)
    eq_re = re.compile(
        rf"(?<![A-Za-z])([0-9{re.escape(var)} \t+\-*/().]+)\s*=\s*([0-9{re.escape(var)} \t+\-*/().]+)",
        re.IGNORECASE,
    )
    for m in reversed(list(eq_re.finditer(head))):
        lhs_s, rhs_s = m.group(1).strip(" ."), m.group(2).strip(" .")
        if var.lower() not in (lhs_s + rhs_s).lower():
            continue
        lhs = _parse_linear_side(lhs_s, var)
        rhs = _parse_linear_side(rhs_s, var)
        if lhs is None or rhs is None:
            continue
        a, b = lhs[0] - rhs[0], rhs[1] - lhs[1]
        if a != 0:
            return _fmt_frac(b / a)
    return None


def _parse_poly_terms(expr: str) -> dict[int, Fraction] | None:
    s = expr.strip().rstrip(".,;").replace(" ", "").replace("−", "-")
    if not s or not re.fullmatch(r"[0-9xX+\-^*().]+", s):
        return None
    s = s.replace("**", "^").replace("*", "")
    terms = re.findall(r"[+-]?[^+-]+", s)
    if not terms or "".join(terms) != s:
        return None
    poly: dict[int, Fraction] = {}
    for t in terms:
        m = re.fullmatch(r"([+-]?\d*(?:\.\d+)?)([xX](?:\^(\d+))?)?", t)
        if not m or not m.group(0):
            return None
        c_str, x_part, p_str = m.group(1), m.group(2), m.group(3)
        if x_part:
            coeff = Fraction(1) if c_str in ("", "+") else (Fraction(-1) if c_str == "-" else Fraction(c_str))
            power = int(p_str) if p_str else 1
        else:
            coeff, power = Fraction(c_str), 0
        poly[power] = poly.get(power, Fraction(0)) + coeff
    return poly


def _fmt_poly(poly: dict[int, Fraction]) -> str:
    parts: list[str] = []
    for p in sorted(poly.keys(), reverse=True):
        c = poly[p]
        if c == 0:
            continue
        sign, ac = ("-" if c < 0 else "+"), abs(c)
        c_txt = "" if (ac == 1 and p > 0) else _fmt_frac(ac)
        var_txt = "" if p == 0 else ("x" if p == 1 else f"x^{p}")
        term = f"{c_txt}{var_txt}"
        parts.append((f"-{term}" if sign == "-" else term) if not parts else f" {sign} {term}")
    return "".join(parts) if parts else "0"


def _eval_derivative(expr: str) -> str | None:
    s = re.sub(r"forx>0.*", "", expr.strip().rstrip(".,;").replace(" ", ""), flags=re.IGNORECASE)
    if s.lower() == "sin(x)":
        return "cos(x)"
    if s.lower() == "cos(x)":
        return "-sin(x)"
    if s.lower() == "ln(x)":
        return "1/x"
    m_exp = re.fullmatch(r"e\^\(?([+-]?\d*)x\)?", s, flags=re.IGNORECASE)
    if m_exp:
        k = m_exp.group(1)
        return "e^x" if k in ("", "+") else f"{k}e^({k}x)"
    poly = _parse_poly_terms(s)
    return _fmt_poly({p - 1: c * p for p, c in poly.items() if p >= 1}) if poly is not None else None


def _eval_integral(expr: str) -> str | None:
    poly = _parse_poly_terms(expr)
    return _fmt_poly({p + 1: c / (p + 1) for p, c in poly.items() if p >= 0}) if poly is not None else None


def try_eval_math_trigger(text: str) -> tuple[str, str] | None:
    """Safely evaluate an exact math expression at the end of `text`; returns (kind, ' ' + answer) or None."""
    if not text:
        return None
    last_line = text.splitlines()[-1] if text.splitlines() else text
    if _CODE_LINE_RE.match(last_line) or re.search(r"(?:==|!=|<=|>=|:=|\+=|-=|\*=|/=)\s*$", last_line):
        return None
    if "```" in text and text.count("```") % 2 == 1:
        return None

    m_log = _LOG_RE.search(last_line)
    if m_log:
        base, val = float(m_log.group(1)), float(m_log.group(2))
        if base > 1 and val > 0:
            res = math.log(val, base)
            return ("log", f" {int(round(res))}" if abs(res - round(res)) < 1e-9 else f" {res:.6g}")

    m_der = _DERIV_TRIG_RE.search(text[-200:])
    if m_der:
        ans = _eval_derivative(m_der.group(1) or m_der.group(2))
        if ans is not None:
            return ("derivative", f" {ans}")

    m_int = _INTEG_TRIG_RE.search(text[-200:])
    if m_int:
        ans = _eval_integral(m_int.group(1))
        if ans is not None:
            return ("integral", f" {ans}")

    m_ar = _ARITH_RE.search(last_line) or _ARITH_PARENS_RE.search(last_line)
    if m_ar:
        prefix_same_eq = last_line[: m_ar.start(1)].rsplit("=", 1)[-1].rsplit(":", 1)[-1]
        if re.search(r"[A-Za-z]\s*[+\-*/^]\s*$", prefix_same_eq):
            m_ar = None
    if m_ar:
        expr = m_ar.group(1)
        if re.search(r"[+\-*/×÷^]", expr.lstrip("-")):
            val = _safe_eval_arith_ast(expr)
            if val is not None:
                return ("arithmetic", f" {_fmt_frac(val)}")

    m_lin = _LIN_TRIGGER_RE.search(text[-60:])
    if m_lin:
        ans = _solve_linear_from_context(text, m_lin.group(1))
        if ans is not None:
            return ("linear_eq", f" {ans}")
    return None
