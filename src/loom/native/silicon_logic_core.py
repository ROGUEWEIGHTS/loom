# Depends on: __future__, ast, fractions, math, re, typing, loom.native.silicon_logic_sat.
# Provides: Zero-dependency pure-Python exact Fraction linear systems, quadratic/modular/CRT/factorization number theory, finite-domain CSP solver, and re-exported DPLL SAT helpers for `loom.native.silicon_logic`.
"""Zero-dependency pure-Python linear algebra, number theory, and finite-domain CSP solvers."""

from __future__ import annotations

import ast
from fractions import Fraction
import math
import re
from typing import Any, Sequence

from loom.native.silicon_logic_sat import check_entailment, check_tautology, solve_sat

__all__ = [
    "check_entailment",
    "check_tautology",
    "euler_totient",
    "format_fraction",
    "prime_factors",
    "solve_crt",
    "solve_csp",
    "solve_linear_system",
    "solve_mod_congruence",
    "solve_quadratic",
    "solve_sat",
]


def format_fraction(val: Fraction) -> str:
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


# ---------------------------------------------------------------------------
# 1. Exact Linear System Solver (`Fraction` RREF) & Quadratic / Number Theory
# ---------------------------------------------------------------------------

def _parse_linear_side(side: str) -> dict[str, Fraction] | None:
    s = side.replace(" ", "").replace("−", "-")
    if not s:
        return None
    terms: dict[str, Fraction] = {"": Fraction(0)}
    pos = 0
    while pos < len(s):
        sign = 1
        if s[pos] == "+":
            pos += 1
        elif s[pos] == "-":
            sign = -1
            pos += 1
        m = re.match(r"(\d+(?:/\d+|\.\d+)?)?\*?([A-Za-z][A-Za-z0-9_]*)?", s[pos:])
        if not m or (not m.group(1) and not m.group(2)):
            return None
        num_s, var = m.group(1), m.group(2) or ""
        coeff = Fraction(num_s) if num_s else Fraction(1)
        terms[var] = terms.get(var, Fraction(0)) + sign * coeff
        pos += len(m.group(0))
    return terms


def solve_linear_system(equations: Sequence[str]) -> dict[str, Fraction] | str | None:
    """Solve an exact `n x m` linear system over Q via Fraction RREF."""
    parsed: list[tuple[dict[str, Fraction], Fraction]] = []
    var_set: set[str] = set()
    for eq in equations:
        if "=" not in eq or eq.count("=") != 1:
            return None
        lhs_s, rhs_s = eq.split("=")
        lhs, rhs = _parse_linear_side(lhs_s), _parse_linear_side(rhs_s)
        if lhs is None or rhs is None:
            return None
        row: dict[str, Fraction] = {}
        for k in set(lhs) | set(rhs):
            if k == "":
                continue
            c = lhs.get(k, Fraction(0)) - rhs.get(k, Fraction(0))
            if c != 0:
                row[k] = c
                var_set.add(k)
        const = rhs.get("", Fraction(0)) - lhs.get("", Fraction(0))
        parsed.append((row, const))
    vars_sorted = sorted(var_set)
    if not vars_sorted:
        return None
    n_vars = len(vars_sorted)
    mat = [[r.get(v, Fraction(0)) for v in vars_sorted] + [c] for r, c in parsed]
    pivot_row = 0
    pivot_cols: list[int] = []
    for col in range(n_vars):
        piv = next((r for r in range(pivot_row, len(mat)) if mat[r][col] != 0), None)
        if piv is None:
            continue
        mat[pivot_row], mat[piv] = mat[piv], mat[pivot_row]
        div = mat[pivot_row][col]
        mat[pivot_row] = [x / div for x in mat[pivot_row]]
        for r in range(len(mat)):
            if r != pivot_row and mat[r][col] != 0:
                fac = mat[r][col]
                mat[r] = [mat[r][j] - fac * mat[pivot_row][j] for j in range(n_vars + 1)]
        pivot_cols.append(col)
        pivot_row += 1
    for r in range(pivot_row, len(mat)):
        if mat[r][n_vars] != 0:
            return "no solution"
    if len(pivot_cols) < n_vars:
        return "infinitely many solutions"
    return {vars_sorted[col]: mat[idx][n_vars] for idx, col in enumerate(pivot_cols)}


def solve_quadratic(a: Fraction, b: Fraction, c: Fraction, var: str = "x") -> str:
    """Exact quadratic roots for `a*x^2 + b*x + c = 0`."""
    if a == 0:
        if b == 0:
            return "all reals" if c == 0 else "no solution"
        return f"{var} = {format_fraction(-c / b)}"
    disc = b * b - 4 * a * c
    if disc == 0:
        return f"{var} = {format_fraction(-b / (2 * a))}"
    if disc > 0:
        rn, rd = math.isqrt(disc.numerator), math.isqrt(disc.denominator)
        if rn * rn == disc.numerator and rd * rd == disc.denominator:
            sq = Fraction(rn, rd)
            r1, r2 = sorted([(-b - sq) / (2 * a), (-b + sq) / (2 * a)])
            return f"{var} = {format_fraction(r1)}, {format_fraction(r2)}"
        return f"{var} = ({format_fraction(-b)} ± sqrt({format_fraction(disc)})) / {format_fraction(2 * a)}"
    return f"{var} = ({format_fraction(-b)} ± i*sqrt({format_fraction(-disc)})) / {format_fraction(2 * a)}"


def _egcd(a: int, b: int) -> tuple[int, int, int]:
    if b == 0:
        return abs(a), (1 if a >= 0 else -1), 0
    g, x1, y1 = _egcd(b, a % b)
    return g, y1, x1 - (a // b) * y1


def solve_mod_congruence(a: int, b: int, m: int, var: str = "x") -> str:
    """Solve `a * x ≡ b (mod m)` exactly."""
    if m <= 0:
        return "invalid modulus"
    g, x0, _ = _egcd(a % m, m)
    if b % g != 0:
        return "no solution"
    m_red = m // g
    sol = ((x0 * (b // g)) % m_red + m_red) % m_red
    return f"{var} ≡ {sol} (mod {m_red})"


def solve_crt(pairs: Sequence[tuple[int, int]]) -> tuple[int, int] | None:
    """Generalized Chinese Remainder Theorem for `(remainder, modulus)` pairs."""
    if not pairs:
        return None
    x, m = pairs[0][0] % pairs[0][1], pairs[0][1]
    for r, n in pairs[1:]:
        if n <= 0:
            return None
        g, s, _ = _egcd(m, n)
        if (r - x) % g != 0:
            return None
        lcm = (m // g) * n
        step = ((r - x) // g * s) % (n // g)
        x = (x + m * step) % lcm
        m = lcm
    return x, m


def prime_factors(n: int) -> str | None:
    """Exact prime factorization for `2 <= n <= 10^14`."""
    if n < 2 or n > 10**14:
        return None
    factors: list[tuple[int, int]] = []
    rem = n
    d = 2
    while d * d <= rem:
        if rem % d == 0:
            exp = 0
            while rem % d == 0:
                rem //= d
                exp += 1
            factors.append((d, exp))
        d = 3 if d == 2 else d + 2
    if rem > 1:
        factors.append((rem, 1))
    return " * ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in factors)


def euler_totient(n: int) -> int | None:
    if n < 1 or n > 10**14:
        return None
    res, rem, d = n, n, 2
    while d * d <= rem:
        if rem % d == 0:
            while rem % d == 0:
                rem //= d
            res -= res // d
        d = 3 if d == 2 else d + 2
    if rem > 1:
        res -= res // rem
    return res


# ---------------------------------------------------------------------------
# 2. Finite-Domain Backtracking CSP Solver (Safe AST, Zero eval())
# ---------------------------------------------------------------------------

def _eval_csp_node(node: ast.AST, env: dict[str, int]) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, bool)):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        v = _eval_csp_node(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.Not):
            return not v
        raise ValueError("Unsupported unary op")
    if isinstance(node, ast.BinOp):
        l, r = _eval_csp_node(node.left, env), _eval_csp_node(node.right, env)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.FloorDiv):
            return None if r == 0 else l // r
        if isinstance(node.op, ast.Mod):
            return None if r == 0 else l % r
        if isinstance(node.op, ast.Pow) and 0 <= r <= 12:
            return l ** r
        raise ValueError("Unsupported binary op")
    if isinstance(node, ast.BoolOp):
        vals = [_eval_csp_node(v, env) for v in node.values]
        return all(vals) if isinstance(node.op, ast.And) else any(vals)
    if isinstance(node, ast.Compare):
        left = _eval_csp_node(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_csp_node(comp, env)
            if left is None or right is None:
                return False
            ok = (
                (left == right) if isinstance(op, ast.Eq) else
                (left != right) if isinstance(op, ast.NotEq) else
                (left < right) if isinstance(op, ast.Lt) else
                (left <= right) if isinstance(op, ast.LtE) else
                (left > right) if isinstance(op, ast.Gt) else
                (left >= right) if isinstance(op, ast.GtE) else False
            )
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "abs" and len(node.args) == 1:
        return abs(_eval_csp_node(node.args[0], env))
    raise ValueError(f"Unsupported CSP AST node: {type(node).__name__}")


def solve_csp(
    domains: dict[str, Sequence[int]],
    constraints: Sequence[str],
    *,
    alldiff: bool = False,
    max_nodes: int = 100000,
    raise_on_budget: bool = False,
) -> dict[str, int] | None:
    """Solve a finite-domain integer CSP with safe AST constraints and backtracking."""
    parsed: list[tuple[ast.AST, set[str]]] = []
    for c in constraints:
        norm = re.sub(r"(?<![=!<>])=(?!=)", "==", c.strip()).replace("^", "**")
        norm = re.sub(r"(\d)([A-Za-z])", r"\1*\2", norm)
        tree = ast.parse(norm, mode="eval").body
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id != "abs"}
        if not used.issubset(domains.keys()):
            return None
        if not used:
            if not _eval_csp_node(tree, {}):
                return None
            continue
        parsed.append((tree, used))

    order = sorted(domains.keys(), key=lambda v: len(domains[v]))
    env: dict[str, int] = {}
    used_vals: set[int] = set()
    nodes = 0
    exhausted = False

    def backtrack(idx: int) -> bool:
        nonlocal nodes, exhausted
        if idx == len(order):
            return True
        var = order[idx]
        for val in domains[var]:
            nodes += 1
            if nodes > max_nodes:
                exhausted = True
                return False
            if alldiff and val in used_vals:
                continue
            env[var] = val
            if alldiff:
                used_vals.add(val)
            ok = True
            for tree, req in parsed:
                if var in req and req.issubset(env.keys()):
                    if not _eval_csp_node(tree, env):
                        ok = False
                        break
            if ok and backtrack(idx + 1):
                return True
            del env[var]
            if alldiff:
                used_vals.discard(val)
            if exhausted:
                return False
        return False

    if backtrack(0):
        return dict(env)
    if exhausted and raise_on_budget:
        raise TimeoutError(f"CSP node budget ({max_nodes}) exceeded")
    return None
