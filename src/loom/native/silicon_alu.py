# Depends on: __future__, ast, dataclasses, fractions, math, re, typing, numpy.
# Provides: Pure-CPU Router-Triggered Silicon ALU Co-Processor (`GeometricConeGate`, `calibrate_geometric_cone`, `try_eval_math_trigger`, `find_digit_token_ids`, `SiliconALUTrace`) for Loom-Core v1.1-v1.5: zero-eval AST/Fraction arithmetic, linear equation solver, polynomial/elementary calculus, log/sqrt/factorial, SQL/code safety guards, and post-injection digit-gluing prevention.
"""Pure-CPU Router-Triggered Silicon ALU Co-Processor for Loom-Core (zero eval(), zero MLX)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import math
import re
from typing import Any, Callable, Sequence

import numpy as np

_CODE_LINE_RE = re.compile(
    r"^\s*(?:def |class |if |elif |else:|while |for |return |import |from |let |pub |fn |const |var |"
    r"int |char |void |bool |size_t |typedef |#include)"
)
_SQL_LINE_RE = re.compile(r"^\s*(?:SELECT |INSERT |UPDATE |DELETE |CREATE |ALTER |WHERE |JOIN )", re.IGNORECASE)
_CODE_ASSIGN_RE = re.compile(r"^\s{2,}[A-Za-z_][A-Za-z0-9_]*\s*=")
_ARITH_PARENS_RE = re.compile(r"(?<![A-Za-z0-9_])(\(?-?\d+(?:\.\d+)?(?:\s*(?:\^|\*\*|[+\-*/%×÷])\s*\(?-?\d+(?:\.\d+)?\)?)+)\s*=\s*$")
_ARITH_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?(?:\s*(?:\^|\*\*|[+\-*/%×÷])\s*(?:\([^()=]+\)|-?\d+(?:\.\d+)?))+)\s*=\s*$")
_LOG_RE = re.compile(r"log_(\d+)\s*\(\s*(\d+(?:\.\d+)?)\s*\)\s*=\s*$", re.IGNORECASE)
_SQRT_RE = re.compile(r"(?:sqrt|√)\s*\(?\s*(-?\d+(?:\.\d+)?)\s*\)?\s*=\s*$", re.IGNORECASE)
_FACT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,2})\s*!\s*=\s*$")
_LIN_TRIGGER_RE = re.compile(r"(?:then\s+|,\s*|\n\s*|:\s*)([a-z])\s*=\s*$", re.IGNORECASE)
_DERIV_TRIG_RE = re.compile(
    r"(?:derivative\s+of\s+(?:[a-z]\s*\(\s*x\s*\)\s*=\s*)?([^\n]+?)\s+with\s+respect\s+to\s+x\s+is(?:\s+[a-z]'\(x\)\s*=)?|"
    r"d\s*\(\s*([^)]+)\s*\)\s*/\s*d\s*x\s*=)\s*$",
    re.IGNORECASE,
)
_INTEG_TRIG_RE = re.compile(
    r"(?:antiderivative|indefinite\s+integral)(?:\s*\([^)]*\))?\s+of\s+([^\n]+?)\s+dx\s+is\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GeometricConeGate:
    """Zero-weight whitened geometric direction separating target syscall states from neutral prose/code."""

    direction: np.ndarray        # (D,) unit vector in neutral-centered space
    neutral_mean: np.ndarray     # (D,) neutral mean hidden state
    threshold: float             # decision threshold on projection score
    name: str = "silicon_alu"

    def score_states(self, h: np.ndarray, *, drop_first: bool = True) -> float:
        """Score a `(T, D)` or `(D,)` loop-0 hidden state against the geometric cone."""
        arr = np.asarray(h, dtype=np.float64)
        if arr.ndim == 1:
            vec = arr
        else:
            sl = arr[1:] if (drop_first and arr.shape[0] > 1) else arr
            vec = np.mean(sl, axis=0)
        centered = vec - self.neutral_mean
        nrm = float(np.linalg.norm(centered))
        if nrm < 1e-8:
            return 0.0
        return float(np.dot(centered / nrm, self.direction))

    def is_active(self, h: np.ndarray, *, drop_first: bool = True) -> tuple[bool, float]:
        sc = self.score_states(h, drop_first=drop_first)
        return (sc >= self.threshold), sc


def calibrate_geometric_cone(
    pos_states: Sequence[np.ndarray],
    neg_states: Sequence[np.ndarray],
    *,
    name: str = "silicon_alu",
    margin_frac: float = 0.45,
) -> tuple[GeometricConeGate, dict[str, float]]:
    """Closed-form Fisher/centroid unit cone on frozen loop-0 states (zero SGD, pure CPU)."""
    def _pool(lst: Sequence[np.ndarray]) -> np.ndarray:
        vecs = []
        for a in lst:
            arr = np.asarray(a, dtype=np.float64)
            if arr.ndim == 2:
                arr = np.mean(arr[1:] if arr.shape[0] > 1 else arr, axis=0)
            vecs.append(arr)
        return np.stack(vecs, axis=0)

    p_mat, n_mat = _pool(pos_states), _pool(neg_states)
    mu_n = np.mean(n_mat, axis=0)
    mu_p = np.mean(p_mat, axis=0)
    diff = mu_p - mu_n
    nrm = float(np.linalg.norm(diff))
    if nrm < 1e-12:
        raise ValueError("Positive and negative calibration centroids are identical")
    direction = diff / nrm

    def _cos(mat: np.ndarray) -> np.ndarray:
        c = mat - mu_n[None, :]
        norms = np.maximum(np.linalg.norm(c, axis=1), 1e-8)
        return (c @ direction) / norms

    sp, sn = _cos(p_mat), _cos(n_mat)
    # Exact rank-based AUROC
    auroc = float(np.mean((sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])))
    lo = float(np.max(sn))
    hi = float(np.min(sp))
    thr = (lo + float(margin_frac) * (hi - lo)) if hi > lo else float(0.5 * (np.mean(sp) + np.mean(sn)))
    gate = GeometricConeGate(direction=direction, neutral_mean=mu_n, threshold=thr, name=name)
    stats = {
        "auroc": round(auroc, 4),
        "pos_mean": round(float(np.mean(sp)), 4),
        "pos_min": round(hi, 4),
        "neg_mean": round(float(np.mean(sn)), 4),
        "neg_max": round(lo, 4),
        "threshold": round(thr, 4),
    }
    return gate, stats


@dataclass(frozen=True)
class SiliconALUTrace:
    """Record of one mid-thought Silicon ALU invocation."""

    kind: str
    injected_text: str
    router_score: float
    step_index: int


def find_digit_token_ids(vocab_size: int, decode_id_fn: Callable[[int], str]) -> list[int]:
    """Return token IDs beginning with an ASCII digit or math continuation op (`^`, `/`, `.`) to stop 1-step gluing."""
    out: list[int] = []
    for tid in range(int(vocab_size)):
        s = decode_id_fn(tid)
        if s and (s[0].isdigit() or s[0] in "^/." ):
            out.append(tid)
    return out


def _fmt_frac(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    dec = float(val)
    if abs(dec - round(dec, 6)) < 1e-9:
        return f"{dec:g}"
    return f"{val.numerator}/{val.denominator}"


def _safe_eval_arith_ast(expr: str) -> Fraction | str | None:
    cleaned = expr.replace("×", "*").replace("÷", "/").replace("^", "**").strip()
    if not cleaned or len(cleaned) > 120 or not re.fullmatch(r"[0-9.\s+\-*/%()]+", cleaned):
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
            if isinstance(node.op, ast.Add): return l + r
            if isinstance(node.op, ast.Sub): return l - r
            if isinstance(node.op, ast.Mult): return l * r
            if isinstance(node.op, ast.Div):
                if r == 0: raise ZeroDivisionError
                return l / r
            if isinstance(node.op, ast.Mod):
                if r == 0: raise ZeroDivisionError
                return l % r
            if isinstance(node.op, ast.Pow):
                if r.denominator != 1 or abs(r.numerator) > 32: raise OverflowError("exponent > 32")
                return l ** r.numerator
        raise ValueError("unsupported AST")

    try:
        return _walk(tree)
    except ZeroDivisionError:
        return "undefined (division by zero)"
    except OverflowError as exc:
        return f"overflow ({exc})"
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
        if isinstance(node, ast.Expression): return _lin(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return Fraction(0), Fraction(str(node.value))
        if isinstance(node, ast.Name) and node.id.lower() == var.lower(): return Fraction(1), Fraction(0)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            a, b = _lin(node.operand)
            return (a, b) if isinstance(node.op, ast.UAdd) else (-a, -b)
        if isinstance(node, ast.BinOp):
            a1, b1 = _lin(node.left)
            a2, b2 = _lin(node.right)
            if isinstance(node.op, ast.Add): return a1 + a2, b1 + b2
            if isinstance(node.op, ast.Sub): return a1 - a2, b1 - b2
            if isinstance(node.op, ast.Mult):
                if a1 != 0 and a2 != 0: raise ValueError("nonlinear")
                return a1 * b2 + a2 * b1, b1 * b2
            if isinstance(node.op, ast.Div):
                if a2 != 0 or b2 == 0: raise ValueError("nonlinear div")
                return a1 / b2, b1 / b2
        raise ValueError("unsupported")

    try:
        return _lin(tree)
    except Exception:
        return None


def _solve_linear_from_context(text: str, var: str) -> str | None:
    window = text[-220:]
    head = re.sub(rf"{re.escape(var)}\s*=\s*$", "", window, flags=re.IGNORECASE)
    eq_re = re.compile(rf"(?<![A-Za-z])([0-9{re.escape(var)} \t+\-*/().]+)\s*=\s*([0-9{re.escape(var)} \t+\-*/().]+)", re.IGNORECASE)
    for m in reversed(list(eq_re.finditer(head))):
        lhs_s, rhs_s = m.group(1).strip(" ."), m.group(2).strip(" .")
        if var.lower() not in (lhs_s + rhs_s).lower():
            continue
        lhs, rhs = _parse_linear_side(lhs_s, var), _parse_linear_side(rhs_s, var)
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
        if c == 0: continue
        sign, ac = ("-" if c < 0 else "+"), abs(c)
        c_txt = "" if (ac == 1 and p > 0) else _fmt_frac(ac)
        var_txt = "" if p == 0 else ("x" if p == 1 else f"x^{p}")
        term = f"{c_txt}{var_txt}"
        parts.append((f"-{term}" if sign == "-" else term) if not parts else f" {sign} {term}")
    return "".join(parts) if parts else "0"


def _eval_derivative(expr: str) -> str | None:
    s = re.sub(r"forx>0.*", "", expr.strip().rstrip(".,;").replace(" ", ""), flags=re.IGNORECASE)
    if s.lower() == "sin(x)": return "cos(x)"
    if s.lower() == "cos(x)": return "-sin(x)"
    if s.lower() == "ln(x)": return "1/x"
    m_exp = re.fullmatch(r"e\^\(?([+-]?\d*)x\)?", s, flags=re.IGNORECASE)
    if m_exp:
        k = m_exp.group(1)
        return "e^x" if k in ("", "+") else f"{k}e^({k}x)"
    poly = _parse_poly_terms(s)
    return None if poly is None else _fmt_poly({p - 1: c * p for p, c in poly.items() if p >= 1})


def _eval_integral(expr: str) -> str | None:
    poly = _parse_poly_terms(expr)
    return None if poly is None else _fmt_poly({p + 1: c / (p + 1) for p, c in poly.items() if p >= 0})


def try_eval_math_trigger(text: str) -> tuple[str, str] | None:
    """Safely evaluate an exact math trigger at the end of `text`; returns (kind, ' ' + answer) or None."""
    if not text:
        return None
    last_line = text.splitlines()[-1] if text.splitlines() else text
    if _CODE_LINE_RE.match(last_line) or _SQL_LINE_RE.match(last_line) or _CODE_ASSIGN_RE.match(last_line):
        return None
    if re.search(r"(?:==|!=|<=|>=|:=|\+=|-=|\*=|/=)\s*$", last_line):
        return None
    if "```" in text and text.count("```") % 2 == 1:
        return None

    m_log = _LOG_RE.search(last_line)
    if m_log:
        base, val = float(m_log.group(1)), float(m_log.group(2))
        if base > 1 and val > 0:
            res = math.log(val, base)
            return ("log", f" {int(round(res))}" if abs(res - round(res)) < 1e-9 else f" {res:.6g}")

    m_sq = _SQRT_RE.search(last_line)
    if m_sq:
        val = float(m_sq.group(1))
        if val >= 0:
            res = math.sqrt(val)
            return ("sqrt", f" {int(round(res))}" if abs(res - round(res)) < 1e-9 else f" {res:.6g}")
        mag = math.sqrt(-val)
        m_s = "" if abs(mag - 1.0) < 1e-9 else (str(int(round(mag))) if abs(mag - round(mag)) < 1e-9 else f"{mag:.6g}")
        return ("sqrt_complex", f" {m_s}i")

    m_ft = _FACT_RE.search(last_line)
    if m_ft:
        n = int(m_ft.group(1))
        if 0 <= n <= 20:
            return ("factorial", f" {math.factorial(n)}")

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

    m_ar = _ARITH_PARENS_RE.search(last_line) or _ARITH_RE.search(last_line)
    if m_ar:
        prefix_same_eq = last_line[: m_ar.start(1)].rsplit("=", 1)[-1].rsplit(":", 1)[-1]
        if re.search(r"[A-Za-z]\s*[+\-*/^]\s*$", prefix_same_eq):
            m_ar = None
    if m_ar:
        expr = m_ar.group(1)
        if re.search(r"[+\-*/%×÷^]", expr.lstrip("-")):
            val = _safe_eval_arith_ast(expr)
            if isinstance(val, str):
                return ("arithmetic_error", f" {val}")
            if val is not None:
                return ("arithmetic", f" {_fmt_frac(val)}")

    m_lin = _LIN_TRIGGER_RE.search(text[-60:])
    if m_lin:
        ans = _solve_linear_from_context(text, m_lin.group(1))
        if ans is not None:
            return ("linear_eq", f" {ans}")
    return None
