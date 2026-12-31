# Depends on: __future__, fractions, math, re, typing.
# Provides: Pure-CPU IUPAC 118-element Chemistry Engine (`ATOMIC_MASS`, `parse_chemical_formula`, `molar_mass`, `mass_percent`, `balance_chemical_equation`) for `loom.native.silicon_science` using exact Fraction nullspace stoichiometry balancing.
"""Pure-CPU 118-element IUPAC molar mass, composition, and exact Fraction stoichiometry balancer."""

from __future__ import annotations

from fractions import Fraction
import math
import re

# Standard IUPAC atomic weights (g/mol) for all 118 elements
ATOMIC_MASS: dict[str, float] = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "Ne": 20.180, "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06,
    "Cl": 35.45, "Ar": 39.948, "K": 39.098, "Ca": 40.078, "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996,
    "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38, "Ga": 69.723, "Ge": 72.630,
    "As": 74.922, "Se": 78.971, "Br": 79.904, "Kr": 83.798, "Rb": 85.468, "Sr": 87.62, "Y": 88.906, "Zr": 91.224,
    "Nb": 92.906, "Mo": 95.95, "Tc": 98.0, "Ru": 101.07, "Rh": 102.91, "Pd": 106.42, "Ag": 107.87, "Cd": 112.41,
    "In": 114.82, "Sn": 118.71, "Sb": 121.76, "Te": 127.60, "I": 126.90, "Xe": 131.29, "Cs": 132.91, "Ba": 137.33,
    "La": 138.91, "Ce": 140.12, "Pr": 140.91, "Nd": 144.24, "Pm": 145.0, "Sm": 150.36, "Eu": 151.96, "Gd": 157.25,
    "Tb": 158.93, "Dy": 162.50, "Ho": 164.93, "Er": 167.26, "Tm": 168.93, "Yb": 173.05, "Lu": 174.97, "Hf": 178.49,
    "Ta": 180.95, "W": 183.84, "Re": 186.21, "Os": 190.23, "Ir": 192.22, "Pt": 195.08, "Au": 196.97, "Hg": 200.59,
    "Tl": 204.38, "Pb": 207.2, "Bi": 208.98, "Po": 209.0, "At": 210.0, "Rn": 222.0, "Fr": 223.0, "Ra": 226.0,
    "Ac": 227.0, "Th": 232.04, "Pa": 231.04, "U": 238.03, "Np": 237.0, "Pu": 244.0, "Am": 243.0, "Cm": 247.0,
    "Bk": 247.0, "Cf": 251.0, "Es": 252.0, "Fm": 257.0, "Md": 258.0, "No": 259.0, "Lr": 266.0, "Rf": 267.0,
    "Db": 268.0, "Sg": 269.0, "Bh": 270.0, "Hs": 277.0, "Mt": 278.0, "Ds": 281.0, "Rg": 282.0, "Cn": 285.0,
    "Nh": 286.0, "Fl": 289.0, "Mc": 290.0, "Lv": 293.0, "Ts": 294.0, "Og": 294.0,
}

_FORMULA_TOK_RE = re.compile(r"([A-Z][a-z]?|\d+|[\(\)\[\]])")


def _parse_single_unit(part: str) -> dict[str, int]:
    """Parse one chemical formula unit without hydrate dots, supporting nested `()` and `[]`."""
    s = part.strip()
    m_lead = re.match(r"^(\d+)(.+)$", s)
    lead_mult = int(m_lead.group(1)) if m_lead else 1
    body = m_lead.group(2) if m_lead else s

    tokens = _FORMULA_TOK_RE.findall(body)
    if "".join(tokens) != body or not tokens:
        raise ValueError(f"Invalid chemical formula: {part!r}")

    stack: list[dict[str, int]] = [{}]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("(", "["):
            stack.append({})
            i += 1
        elif tok in (")", "]"):
            if len(stack) < 2:
                raise ValueError("Unmatched closing bracket")
            group = stack.pop()
            mult = 1
            if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                mult = int(tokens[i + 1])
                i += 2
            else:
                i += 1
            for el, cnt in group.items():
                stack[-1][el] = stack[-1].get(el, 0) + cnt * mult
        elif re.fullmatch(r"[A-Z][a-z]?", tok):
            if tok not in ATOMIC_MASS:
                raise ValueError(f"Unknown element: {tok!r}")
            mult = 1
            if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                mult = int(tokens[i + 1])
                i += 2
            else:
                i += 1
            stack[-1][tok] = stack[-1].get(tok, 0) + mult
        else:
            raise ValueError(f"Unexpected token {tok!r} in formula")
    if len(stack) != 1 or not stack[0]:
        raise ValueError("Unclosed bracket or empty formula")
    return {el: cnt * lead_mult for el, cnt in stack[0].items()}


def parse_chemical_formula(formula: str) -> dict[str, int]:
    """Parse chemical formulas including nested groups `Ca3(PO4)2` and hydrates `CuSO4·5H2O`."""
    clean = formula.strip().replace("·", ".").replace("•", ".").replace("*", ".")
    parts = [p.strip() for p in clean.split(".") if p.strip()]
    if not parts:
        raise ValueError("Empty chemical formula")
    totals: dict[str, int] = {}
    for p in parts:
        sub = _parse_single_unit(p)
        for el, cnt in sub.items():
            totals[el] = totals.get(el, 0) + cnt
    return totals


def molar_mass(formula: str) -> float:
    """Compute exact IUPAC molar mass in g/mol."""
    counts = parse_chemical_formula(formula)
    return sum(ATOMIC_MASS[el] * cnt for el, cnt in counts.items())


def mass_percent(formula: str, element: str) -> float:
    """Compute mass percentage of `element` in `formula`."""
    counts = parse_chemical_formula(formula)
    if element not in ATOMIC_MASS:
        raise ValueError(f"Unknown element: {element!r}")
    total = sum(ATOMIC_MASS[el] * cnt for el, cnt in counts.items())
    if total <= 0:
        raise ValueError("Zero molar mass")
    return 100.0 * (ATOMIC_MASS[element] * counts.get(element, 0)) / total


def _rref_nullspace_1d(matrix: list[list[Fraction]]) -> list[Fraction] | None:
    """Compute a 1D right nullspace vector over Q via exact Fraction RREF."""
    if not matrix or not matrix[0]:
        return None
    n_rows, n_cols = len(matrix), len(matrix[0])
    mat = [list(r) for r in matrix]
    pivot_cols: list[int] = []
    r = 0
    for c in range(n_cols):
        piv = next((i for i in range(r, n_rows) if mat[i][c] != 0), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        div = mat[r][c]
        mat[r] = [v / div for v in mat[r]]
        for i in range(n_rows):
            if i != r and mat[i][c] != 0:
                fac = mat[i][c]
                mat[i] = [mat[i][j] - fac * mat[r][j] for j in range(n_cols)]
        pivot_cols.append(c)
        r += 1
    free_cols = [c for c in range(n_cols) if c not in pivot_cols]
    if len(free_cols) != 1:
        return None
    fc = free_cols[0]
    vec = [Fraction(0)] * n_cols
    vec[fc] = Fraction(1)
    for row_idx, pc in enumerate(pivot_cols):
        vec[pc] = -mat[row_idx][fc]
    return vec


def balance_chemical_equation(eq_str: str) -> str | None:
    """Balance an unbalanced chemical equation via exact Fraction nullspace stoichiometry."""
    s = eq_str.strip().replace("→", "->").replace("=>", "->")
    if "->" not in s:
        return None
    lhs_s, rhs_s = s.split("->", 1)
    reactants = [re.sub(r"^\s*\d+\s*", "", p.strip()) for p in lhs_s.split("+") if p.strip()]
    products = [re.sub(r"^\s*\d+\s*", "", p.strip()) for p in rhs_s.split("+") if p.strip()]
    if not reactants or not products or len(reactants) + len(products) > 12:
        return None

    r_maps = [parse_chemical_formula(sp) for sp in reactants]
    p_maps = [parse_chemical_formula(sp) for sp in products]
    elements = sorted({el for m in (r_maps + p_maps) for el in m})
    if not elements:
        return None

    mat: list[list[Fraction]] = []
    for el in elements:
        row = [Fraction(m.get(el, 0)) for m in r_maps] + [Fraction(-m.get(el, 0)) for m in p_maps]
        mat.append(row)

    ns = _rref_nullspace_1d(mat)
    if ns is None:
        return None
    if all(v < 0 for v in ns):
        ns = [-v for v in ns]
    if any(v <= 0 for v in ns):
        return None

    lcm_den = 1
    for v in ns:
        lcm_den = math.lcm(lcm_den, v.denominator)
    ints = [int(v * lcm_den) for v in ns]
    g = 0
    for k in ints:
        g = math.gcd(g, k)
    ints = [k // g for k in ints]

    def _fmt_side(species: list[str], coeffs: list[int]) -> str:
        return " + ".join(f"{c} {sp}" if c > 1 else sp for c, sp in zip(coeffs, species))

    n_r = len(reactants)
    return f"{_fmt_side(reactants, ints[:n_r])} -> {_fmt_side(products, ints[n_r:])}"
