# Depends on: __future__, ast, contextlib, re, signal, threading, typing, optional z3, optional sympy.
# Provides: Safe zero-eval Z3 SMT/Optimize and SymPy symbolic math backends (`has_z3`, `has_sympy`, `z3_solve_constraints`, `sympy_limit`, `sympy_integrate`, `sympy_diff`, `sympy_algebra`, `sympy_solve_equations`, `sympy_matrix_op`) for `loom.native.silicon_logic`.
"""Optional safe Z3 SMT/Optimize and SymPy symbolic backends (zero eval(), pure AST compilers + deadlines)."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import re
import signal
import threading
from typing import Any, Iterator, Sequence

try:
    import z3  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    z3 = None

try:
    import sympy as sp  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    sp = None


def has_z3() -> bool:
    return z3 is not None


def has_sympy() -> bool:
    return sp is not None


_SYMPY_ALLOWED_FUNCS = frozenset({
    "sin", "cos", "tan", "sec", "csc", "cot", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "exp", "log", "ln", "sqrt", "Abs", "abs",
    "Rational", "factorial",
})
_SYMPY_CONSTS = frozenset({"pi", "E", "e", "oo", "inf", "I"})


def _normalize_math_expr(expr: str) -> str:
    s = expr.strip().replace("^", "**").replace("−", "-").replace("×", "*").replace("÷", "/")
    s = re.sub(r"(\d)([A-Za-z(])", r"\1*\2", s)
    s = re.sub(r"\)([A-Za-z0-9(])", r")*\1", s)
    return s


def _validate_safe_ast(expr: str, *, allowed_calls: frozenset[str]) -> ast.AST:
    if "__" in expr or ";" in expr or "\n" in expr or len(expr) > 400:
        raise ValueError("Rejected unsafe or overly long expression")
    tree = ast.parse(expr, mode="eval").body
    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Subscript, ast.Lambda, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
            raise ValueError(f"Disallowed AST node: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in allowed_calls:
                raise ValueError(f"Disallowed call in expression")
    return tree


# ---------------------------------------------------------------------------
# 1. Z3 SMT & Optimization Backend (Safe AST -> Z3 Compiler)
# ---------------------------------------------------------------------------

_Z3_ALLOWED_CALLS = frozenset({"abs", "Abs", "Distinct", "Implies", "Xor", "If", "And", "Or", "Not"})


def _ast_to_z3(node: ast.AST, env: dict[str, Any], var_ctor: Any) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return z3.BoolVal(node.value)
        if isinstance(node.value, int):
            return z3.IntVal(node.value) if var_ctor is z3.Int else z3.RealVal(node.value)
        if isinstance(node.value, float):
            return z3.RealVal(str(node.value))
        raise ValueError("Unsupported Z3 constant")
    if isinstance(node, ast.Name):
        if node.id in ("True", "False"):
            return z3.BoolVal(node.id == "True")
        if node.id not in env:
            env[node.id] = var_ctor(node.id)
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        v = _ast_to_z3(node.operand, env, var_ctor)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.Not):
            return z3.Not(v)
        raise ValueError("Unsupported Z3 unary op")
    if isinstance(node, ast.BinOp):
        l, r = _ast_to_z3(node.left, env, var_ctor), _ast_to_z3(node.right, env, var_ctor)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, (ast.Div, ast.FloorDiv)):
            return l / r
        if isinstance(node.op, ast.Mod):
            return l % r
        if isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and 0 <= node.right.value <= 8:
                res = z3.IntVal(1) if var_ctor is z3.Int else z3.RealVal(1)
                for _ in range(node.right.value):
                    res = res * l
                return res
            raise ValueError("Exponent must be small non-negative integer")
        raise ValueError("Unsupported Z3 binary op")
    if isinstance(node, ast.BoolOp):
        vals = [_ast_to_z3(v, env, var_ctor) for v in node.values]
        return z3.And(*vals) if isinstance(node.op, ast.And) else z3.Or(*vals)
    if isinstance(node, ast.Compare):
        left = _ast_to_z3(node.left, env, var_ctor)
        parts = []
        for op, comp in zip(node.ops, node.comparators):
            right = _ast_to_z3(comp, env, var_ctor)
            if isinstance(op, ast.Eq):
                parts.append(left == right)
            elif isinstance(op, ast.NotEq):
                parts.append(left != right)
            elif isinstance(op, ast.Lt):
                parts.append(left < right)
            elif isinstance(op, ast.LtE):
                parts.append(left <= right)
            elif isinstance(op, ast.Gt):
                parts.append(left > right)
            elif isinstance(op, ast.GtE):
                parts.append(left >= right)
            else:
                raise ValueError("Unsupported Z3 comparison")
            left = right
        return parts[0] if len(parts) == 1 else z3.And(*parts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        args = [_ast_to_z3(a, env, var_ctor) for a in node.args]
        if fn in ("abs", "Abs") and len(args) == 1:
            return z3.If(args[0] >= 0, args[0], -args[0])
        if fn == "Distinct":
            return z3.Distinct(*args)
        if fn == "Implies" and len(args) == 2:
            return z3.Implies(args[0], args[1])
        if fn == "Xor" and len(args) == 2:
            return z3.Xor(args[0], args[1])
        if fn == "If" and len(args) == 3:
            return z3.If(args[0], args[1], args[2])
        if fn == "And":
            return z3.And(*args)
        if fn == "Or":
            return z3.Or(*args)
        if fn == "Not" and len(args) == 1:
            return z3.Not(args[0])
    raise ValueError(f"Unsupported Z3 AST node: {type(node).__name__}")


def _fmt_z3_val(val: Any) -> str:
    if z3.is_rational_value(val):
        n, d = val.numerator_as_long(), val.denominator_as_long()
        return str(n) if d == 1 else f"{n}/{d}"
    return str(val)


def z3_solve_constraints(
    constraints: Sequence[str],
    *,
    var_type: str = "int",
    domain: tuple[int, int] | None = None,
    alldiff: bool = False,
    objective: tuple[str, str] | None = None,
    timeout_ms: int = 500,
) -> str | None:
    """Solve SMT constraints or linear/integer optimization with Z3 (bounded timeout)."""
    if not has_z3():
        return None
    var_ctor = z3.Real if var_type == "real" else (z3.Bool if var_type == "bool" else z3.Int)
    env: dict[str, Any] = {}
    solver: Any = z3.Optimize() if objective is not None else z3.Solver()
    solver.set("timeout", int(timeout_ms))

    for c in constraints:
        norm = re.sub(r"(?<![=!<>])=(?!=)", "==", _normalize_math_expr(c))
        tree = _validate_safe_ast(norm, allowed_calls=_Z3_ALLOWED_CALLS)
        solver.add(_ast_to_z3(tree, env, var_ctor))

    if domain is not None and var_type != "bool":
        lo, hi = domain
        for v in env.values():
            solver.add(v >= lo, v <= hi)
    if alldiff and len(env) >= 2:
        solver.add(z3.Distinct(*env.values()))

    obj_expr = None
    if objective is not None:
        sense, expr_s = objective
        obj_tree = _validate_safe_ast(_normalize_math_expr(expr_s), allowed_calls=_Z3_ALLOWED_CALLS)
        obj_expr = _ast_to_z3(obj_tree, env, var_ctor)
        if sense == "maximize":
            solver.maximize(obj_expr)
        else:
            solver.minimize(obj_expr)

    status = solver.check()
    if status == z3.unsat:
        return "UNSAT"
    if status != z3.sat:
        return None
    model = solver.model()
    parts = [f"{name} = {_fmt_z3_val(model.evaluate(v, model_completion=True))}" for name, v in sorted(env.items())]
    if obj_expr is not None:
        opt_val = _fmt_z3_val(model.evaluate(obj_expr, model_completion=True))
        tag = "max" if objective[0] == "maximize" else "min"
        return f"{', '.join(parts)} ({tag} = {opt_val})"
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# 2. SymPy Symbolic Math Backend (Pure AST Compiler + Bounded Deadlines, Zero Eval)
# ---------------------------------------------------------------------------

@contextmanager
def _sympy_deadline(timeout_s: float = 0.5) -> Iterator[None]:
    if not (hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer") and (threading.current_thread() is threading.main_thread())):
        raise TimeoutError("sympy deadline requires POSIX main thread")
    def _on_alarm(_sig: int, _frm: Any) -> None:
        raise TimeoutError("sympy deadline exceeded")
    prev = signal.signal(signal.SIGALRM, _on_alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev)


def _ast_to_sympy(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError("Unsupported boolean in SymPy expr")
        if isinstance(node.value, int):
            if abs(node.value) > 10**18:
                raise ValueError("Integer literal too large")
            return sp.Integer(node.value)
        if isinstance(node.value, float):
            return sp.nsimplify(sp.Rational(str(node.value)))
        raise ValueError("Unsupported constant in SymPy expr")
    if isinstance(node, ast.Name):
        consts = {"pi": sp.pi, "E": sp.E, "e": sp.E, "oo": sp.oo, "inf": sp.oo, "I": sp.I}
        return consts[node.id] if node.id in consts else sp.Symbol(node.id)
    if isinstance(node, ast.UnaryOp):
        v = _ast_to_sympy(node.operand)
        if isinstance(node.op, ast.USub): return -v
        if isinstance(node.op, ast.UAdd): return +v
        raise ValueError("Unsupported SymPy unary op")
    if isinstance(node, ast.BinOp):
        l, r = _ast_to_sympy(node.left), _ast_to_sympy(node.right)
        if isinstance(node.op, ast.Add): return l + r
        if isinstance(node.op, ast.Sub): return l - r
        if isinstance(node.op, ast.Mult): return l * r
        if isinstance(node.op, ast.Div): return l / r
        if isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, ast.Pow):
                raise ValueError("Nested exponentiation disallowed")
            if not r.free_symbols:
                rv = abs(complex(r.evalf()))
                if rv > 12.0 or ((not l.free_symbols) and abs(complex(l.evalf())) > 1000.0 and rv > 4.0):
                    raise ValueError("SymPy exponent exceeds limit")
            return l ** r
        raise ValueError("Unsupported SymPy binary op")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        fmap = {
            "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sec": sp.sec, "csc": sp.csc, "cot": sp.cot,
            "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
            "exp": sp.exp, "log": sp.log, "ln": sp.log, "sqrt": sp.sqrt, "Abs": sp.Abs, "abs": sp.Abs,
            "Rational": sp.Rational, "factorial": sp.factorial,
        }
        if fn not in fmap or node.keywords:
            raise ValueError(f"Disallowed SymPy call: {fn}")
        args = [_ast_to_sympy(a) for a in node.args]
        if fn == "factorial":
            if len(args) != 1 or not args[0].is_Integer or int(args[0]) < 0 or int(args[0]) > 20:
                raise ValueError("factorial arg out of bounds")
        return fmap[fn](*args)
    raise ValueError(f"Unsupported SymPy AST node: {type(node).__name__}")


def _safe_sympy_parse(expr_s: str) -> Any:
    norm = _normalize_math_expr(expr_s)
    tree = _validate_safe_ast(norm, allowed_calls=_SYMPY_ALLOWED_FUNCS)
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("SymPy expression too complex")
    return _ast_to_sympy(tree)


def _fmt_sympy(expr: Any) -> str:
    return str(expr).replace("**", "^")


def sympy_limit(expr_s: str, var_s: str, point_s: str, direction: str | None = None) -> str | None:
    if not has_sympy():
        return None
    try:
        with _sympy_deadline(0.5):
            expr, var, pt = _safe_sympy_parse(expr_s), sp.Symbol(var_s.strip()), _safe_sympy_parse(point_s)
            res = sp.limit(expr, var, pt, dir=direction) if direction in ("+", "-") else sp.limit(expr, var, pt)
            return _fmt_sympy(sp.simplify(res))
    except TimeoutError:
        return None


def sympy_integrate(expr_s: str, var_s: str, lower_s: str | None = None, upper_s: str | None = None) -> str | None:
    if not has_sympy():
        return None
    try:
        with _sympy_deadline(0.5):
            expr, var = _safe_sympy_parse(expr_s), sp.Symbol(var_s.strip())
            res = sp.integrate(expr, (var, _safe_sympy_parse(lower_s), _safe_sympy_parse(upper_s))) if (lower_s is not None and upper_s is not None) else sp.integrate(expr, var)
            return None if isinstance(res, sp.Integral) else _fmt_sympy(sp.simplify(res))
    except TimeoutError:
        return None


def sympy_diff(expr_s: str, var_s: str, order: int = 1) -> str | None:
    if not has_sympy() or order < 1 or order > 6:
        return None
    try:
        with _sympy_deadline(0.5):
            return _fmt_sympy(sp.simplify(sp.diff(_safe_sympy_parse(expr_s), sp.Symbol(var_s.strip()), order)))
    except TimeoutError:
        return None


def sympy_algebra(op: str, expr_s: str) -> str | None:
    if not has_sympy():
        return None
    try:
        with _sympy_deadline(0.5):
            expr = _safe_sympy_parse(expr_s)
            if op == "factor": return _fmt_sympy(sp.factor(expr))
            if op == "expand": return _fmt_sympy(sp.expand(expr))
            if op == "simplify": return _fmt_sympy(sp.simplify(expr))
    except TimeoutError:
        return None
    return None


def sympy_solve_equations(eqs: Sequence[str]) -> str | None:
    if not has_sympy() or not eqs or len(eqs) > 6:
        return None
    try:
        with _sympy_deadline(0.5):
            sp_eqs, syms = [], set()
            for eq in eqs:
                expr = (_safe_sympy_parse(eq.split("=", 1)[0]) - _safe_sympy_parse(eq.split("=", 1)[1])) if "=" in eq else _safe_sympy_parse(eq)
                sp_eqs.append(expr); syms |= expr.free_symbols
            if not syms or len(syms) > 6:
                return None
            ordered = sorted(syms, key=lambda s: s.name)
            sols = sp.solve(sp_eqs, ordered, dict=True)
            if not sols:
                return "no solution"
            rendered = [", ".join(f"{k.name} = {_fmt_sympy(sol[k])}" for k in ordered if k in sol) for sol in sols[:6]]
            rendered = [r for r in rendered if r]
            return "; ".join(rendered) if rendered else "no solution"
    except TimeoutError:
        return None


def sympy_matrix_op(op: str, mat_s: str) -> str | None:
    if not has_sympy():
        return None
    tree = _validate_safe_ast(mat_s.strip(), allowed_calls=frozenset())
    if not isinstance(tree, ast.List) or not tree.elts or len(tree.elts) > 6:
        return None
    try:
        with _sympy_deadline(0.5):
            rows = []
            for row_node in tree.elts:
                if not isinstance(row_node, ast.List) or not row_node.elts or len(row_node.elts) > 6:
                    return None
                rows.append([_ast_to_sympy(el) for el in row_node.elts])
            mat = sp.Matrix(rows)
            if op == "det": return _fmt_sympy(mat.det())
            if op == "inv":
                if mat.det() == 0: return "singular (not invertible)"
                inv = mat.inv()
                return "[" + ", ".join("[" + ", ".join(_fmt_sympy(inv[r, c]) for c in range(inv.cols)) + "]" for r in range(inv.rows)) + "]"
            if op == "rank": return str(int(mat.rank()))
            if op == "trace": return _fmt_sympy(mat.trace())
    except TimeoutError:
        return None
    return None
