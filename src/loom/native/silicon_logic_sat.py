# Depends on: __future__, re, time, typing.
# Provides: Zero-dependency pure-Python propositional logic parser, Tseitin CNF encoder, and bounded DPLL SAT/tautology/entailment solver (`solve_sat`, `check_tautology`, `check_entailment`) for `loom.native.silicon_logic`.
"""Zero-dependency pure-Python propositional logic parser, Tseitin CNF, and bounded DPLL SAT solver."""

from __future__ import annotations

import re
import time
from typing import Any, Sequence

_PROP_TOK_RE = re.compile(
    r"\s*(<->|<=>|->|=>|&&|\|\||[()~!&|^¬∧∨⊕]|"
    r"\b(?:iff|implies|and|or|not|xor|true|false)\b|[A-Za-z][A-Za-z0-9_]*)",
    re.IGNORECASE,
)


class _PropParser:
    def __init__(self, text: str) -> None:
        self.toks: list[str] = []
        pos = 0
        while pos < len(text):
            if text[pos].isspace():
                pos += 1
                continue
            m = _PROP_TOK_RE.match(text, pos)
            if not m:
                raise ValueError(f"Unexpected token at {text[pos:pos+12]!r}")
            self.toks.append(m.group(1))
            pos = m.end()
        self.i = 0

    def peek(self) -> str | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self) -> str:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def parse(self) -> tuple[Any, ...]:
        node = self._iff()
        if self.peek() is not None:
            raise ValueError(f"Trailing token: {self.peek()!r}")
        return node

    def _iff(self) -> tuple[Any, ...]:
        left = self._implies()
        while (p := self.peek()) and p.lower() in ("<->", "<=>", "iff"):
            self.take()
            left = ("iff", left, self._implies())
        return left

    def _implies(self) -> tuple[Any, ...]:
        left = self._xor()
        if (p := self.peek()) and p.lower() in ("->", "=>", "implies"):
            self.take()
            return ("imp", left, self._implies())
        return left

    def _xor(self) -> tuple[Any, ...]:
        left = self._or()
        while (p := self.peek()) and p.lower() in ("xor", "^", "⊕"):
            self.take()
            left = ("xor", left, self._or())
        return left

    def _or(self) -> tuple[Any, ...]:
        left = self._and()
        while (p := self.peek()) and p.lower() in ("or", "|", "||", "∨"):
            self.take()
            left = ("or", left, self._and())
        return left

    def _and(self) -> tuple[Any, ...]:
        left = self._not()
        while (p := self.peek()) and p.lower() in ("and", "&", "&&", "∧"):
            self.take()
            left = ("and", left, self._not())
        return left

    def _not(self) -> tuple[Any, ...]:
        if (p := self.peek()) and p.lower() in ("not", "~", "!", "¬"):
            self.take()
            return ("not", self._not())
        return self._atom()

    def _atom(self) -> tuple[Any, ...]:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of formula")
        if tok == "(":
            self.take()
            inner = self._iff()
            if self.peek() != ")":
                raise ValueError("Missing closing ')'")
            self.take()
            return inner
        self.take()
        low = tok.lower()
        if low == "true":
            return ("const", True)
        if low == "false":
            return ("const", False)
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", tok):
            return ("var", tok)
        raise ValueError(f"Invalid atom: {tok!r}")


def _to_tseitin_cnf(ast_node: tuple[Any, ...]) -> tuple[list[list[int]], dict[str, int]]:
    var_ids: dict[str, int] = {}
    clauses: list[list[int]] = []
    next_id = 1

    def fresh() -> int:
        nonlocal next_id
        vid = next_id
        next_id += 1
        return vid

    def encode(node: tuple[Any, ...]) -> int:
        op = node[0]
        if op == "var":
            name = node[1]
            if name not in var_ids:
                var_ids[name] = fresh()
            return var_ids[name]
        if op == "const":
            v = fresh()
            clauses.append([v if node[1] else -v])
            return v
        if op == "not":
            return -encode(node[1])
        a, b = encode(node[1]), encode(node[2])
        v = fresh()
        if op == "and":
            clauses.extend([[-v, a], [-v, b], [v, -a, -b]])
        elif op == "or":
            clauses.extend([[v, -a], [v, -b], [-v, a, b]])
        elif op == "imp":
            clauses.extend([[v, a], [v, -b], [-v, -a, b]])
        elif op == "iff":
            clauses.extend([[-v, -a, b], [-v, a, -b], [v, a, b], [v, -a, -b]])
        elif op == "xor":
            clauses.extend([[-v, a, b], [-v, -a, -b], [v, -a, b], [v, a, -b]])
        return v

    root = encode(ast_node)
    clauses.append([root])
    return clauses, var_ids


class _SatBudgetExceeded(Exception):
    """Raised when bounded DPLL exhausts its node or wall-time budget."""


def _dpll(
    clauses: list[list[int]],
    assign: dict[int, bool],
    budget: list[int],
    deadline: float,
) -> dict[int, bool] | None:
    budget[0] -= 1
    if budget[0] < 0 or time.perf_counter() > deadline:
        raise _SatBudgetExceeded()
    while True:
        simplified: list[list[int]] = []
        unit: int | None = None
        for cl in clauses:
            sat = False
            rem: list[int] = []
            for lit in cl:
                val = assign.get(abs(lit))
                if val is None:
                    rem.append(lit)
                elif (val and lit > 0) or (not val and lit < 0):
                    sat = True
                    break
            if sat:
                continue
            if not rem:
                return None
            if len(rem) == 1 and unit is None:
                unit = rem[0]
            simplified.append(rem)
        clauses = simplified
        if not clauses:
            return assign
        if unit is not None:
            assign = dict(assign)
            assign[abs(unit)] = unit > 0
            continue
        break
    pick = abs(clauses[0][0])
    for guess in (True, False):
        nxt = dict(assign)
        nxt[pick] = guess
        res = _dpll(clauses, nxt, budget, deadline)
        if res is not None:
            return res
    return None


def solve_sat(
    formula: str,
    *,
    max_nodes: int = 20_000,
    timeout_s: float = 0.5,
) -> tuple[bool | None, dict[str, bool] | None]:
    """Return `(is_sat, model)` for a propositional formula (`is_sat=None` if search budget exceeded)."""
    tree = _PropParser(formula).parse()
    clauses, var_ids = _to_tseitin_cnf(tree)
    try:
        sol = _dpll(clauses, {}, [max(1, int(max_nodes))], time.perf_counter() + float(timeout_s))
    except _SatBudgetExceeded:
        return None, None
    if sol is None:
        return False, None
    return True, {name: bool(sol.get(vid, False)) for name, vid in sorted(var_ids.items())}


def check_tautology(
    formula: str,
    *,
    max_nodes: int = 20_000,
    timeout_s: float = 0.5,
) -> tuple[bool | None, dict[str, bool] | None]:
    """Return `(is_tautology, counterexample)` (`None` if search budget exceeded)."""
    sat, model = solve_sat(f"not ({formula})", max_nodes=max_nodes, timeout_s=timeout_s)
    if sat is None:
        return None, None
    return (False, model) if sat else (True, None)


def check_entailment(
    premises: Sequence[str],
    conclusion: str,
    *,
    max_nodes: int = 20_000,
    timeout_s: float = 0.5,
) -> tuple[bool | None, dict[str, bool] | None]:
    """Return `(is_valid, counterexample)` for `premises |- conclusion` (`None` if budget exceeded)."""
    lhs = " and ".join(f"({p})" for p in premises if p.strip())
    query = f"({lhs}) and not ({conclusion})" if lhs else f"not ({conclusion})"
    sat, model = solve_sat(query, max_nodes=max_nodes, timeout_s=timeout_s)
    if sat is None:
        return None, None
    return (False, model) if sat else (True, None)
