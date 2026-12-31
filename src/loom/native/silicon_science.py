# Depends on: __future__, dataclasses, math, re, time, typing, loom.native.silicon_alu, loom.native.silicon_science_chem.
# Provides: Zero-dependency pure-CPU Physics & Chemistry Dimensional-Analysis Co-Processor (`ScienceResult`, `SiliconScienceTrace`, `convert_units`, `check_dimensional_expr`, `try_eval_science_trigger`) with 7D SI dimensions, compound units, CODATA physics formulas, IUPAC molar mass, and exact Fraction stoichiometry balancing.
"""Zero-dependency pure-CPU Physics & Chemistry Dimensional-Analysis Co-Processor (zero eval())."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time

from loom.native.silicon_alu import GeometricConeGate, calibrate_geometric_cone
from loom.native.silicon_science_chem import (
    balance_chemical_equation,
    mass_percent,
    molar_mass,
)

__all__ = [
    "GeometricConeGate",
    "calibrate_geometric_cone",
    "ScienceResult",
    "SiliconScienceTrace",
    "convert_units",
    "check_dimensional_expr",
    "try_eval_science_trigger",
]

# 7D SI Dimension Tuple: (M, L, T, I, Theta, N, J)
Dim = tuple[int, int, int, int, int, int, int]
_D0: Dim = (0, 0, 0, 0, 0, 0, 0)

# Exact CODATA 2018 SI Physical Constants
C_LIGHT = 299792458.0            # m/s
H_PLANCK = 6.62607015e-34        # J*s
E_CHARGE = 1.602176634e-19       # C
R_GAS = 8.314462618              # J/(mol*K)
K_BOLTZ = 1.380649e-23           # J/K
N_AVOGADRO = 6.02214076e23       # 1/mol

# Base & derived units -> (scale_to_SI, 7D SI dimension)
_UNITS: dict[str, tuple[float, Dim]] = {
    # Mass [M]
    "kg": (1.0, (1, 0, 0, 0, 0, 0, 0)), "g": (1e-3, (1, 0, 0, 0, 0, 0, 0)),
    "mg": (1e-6, (1, 0, 0, 0, 0, 0, 0)), "ug": (1e-9, (1, 0, 0, 0, 0, 0, 0)),
    "lb": (0.45359237, (1, 0, 0, 0, 0, 0, 0)), "oz": (0.028349523125, (1, 0, 0, 0, 0, 0, 0)),
    "t": (1000.0, (1, 0, 0, 0, 0, 0, 0)),
    # Length [L]
    "m": (1.0, (0, 1, 0, 0, 0, 0, 0)), "km": (1e3, (0, 1, 0, 0, 0, 0, 0)),
    "cm": (1e-2, (0, 1, 0, 0, 0, 0, 0)), "mm": (1e-3, (0, 1, 0, 0, 0, 0, 0)),
    "um": (1e-6, (0, 1, 0, 0, 0, 0, 0)), "nm": (1e-9, (0, 1, 0, 0, 0, 0, 0)),
    "pm": (1e-12, (0, 1, 0, 0, 0, 0, 0)), "angstrom": (1e-10, (0, 1, 0, 0, 0, 0, 0)),
    "mi": (1609.344, (0, 1, 0, 0, 0, 0, 0)), "ft": (0.3048, (0, 1, 0, 0, 0, 0, 0)),
    "in": (0.0254, (0, 1, 0, 0, 0, 0, 0)), "au": (1.495978707e11, (0, 1, 0, 0, 0, 0, 0)),
    "ly": (9.4607304725808e15, (0, 1, 0, 0, 0, 0, 0)),
    # Time [T]
    "s": (1.0, (0, 0, 1, 0, 0, 0, 0)), "ms": (1e-3, (0, 0, 1, 0, 0, 0, 0)),
    "us": (1e-6, (0, 0, 1, 0, 0, 0, 0)), "ns": (1e-9, (0, 0, 1, 0, 0, 0, 0)),
    "min": (60.0, (0, 0, 1, 0, 0, 0, 0)), "h": (3600.0, (0, 0, 1, 0, 0, 0, 0)),
    "hr": (3600.0, (0, 0, 1, 0, 0, 0, 0)), "day": (86400.0, (0, 0, 1, 0, 0, 0, 0)),
    "yr": (31557600.0, (0, 0, 1, 0, 0, 0, 0)),
    # Volume [L^3]
    "L": (1e-3, (0, 3, 0, 0, 0, 0, 0)), "mL": (1e-6, (0, 3, 0, 0, 0, 0, 0)),
    # Amount [N] & Current [I] & Temp [Theta]
    "mol": (1.0, (0, 0, 0, 0, 0, 1, 0)), "mmol": (1e-3, (0, 0, 0, 0, 0, 1, 0)),
    "A": (1.0, (0, 0, 0, 1, 0, 0, 0)), "K": (1.0, (0, 0, 0, 0, 1, 0, 0)),
    # Force [M L T^-2], Energy [M L^2 T^-2], Power [M L^2 T^-3], Pressure [M L^-1 T^-2]
    "N": (1.0, (1, 1, -2, 0, 0, 0, 0)), "kN": (1e3, (1, 1, -2, 0, 0, 0, 0)),
    "J": (1.0, (1, 2, -2, 0, 0, 0, 0)), "kJ": (1e3, (1, 2, -2, 0, 0, 0, 0)),
    "MJ": (1e6, (1, 2, -2, 0, 0, 0, 0)), "cal": (4.184, (1, 2, -2, 0, 0, 0, 0)),
    "kcal": (4184.0, (1, 2, -2, 0, 0, 0, 0)), "eV": (E_CHARGE, (1, 2, -2, 0, 0, 0, 0)),
    "keV": (E_CHARGE * 1e3, (1, 2, -2, 0, 0, 0, 0)), "MeV": (E_CHARGE * 1e6, (1, 2, -2, 0, 0, 0, 0)),
    "kWh": (3.6e6, (1, 2, -2, 0, 0, 0, 0)), "erg": (1e-7, (1, 2, -2, 0, 0, 0, 0)),
    "W": (1.0, (1, 2, -3, 0, 0, 0, 0)), "kW": (1e3, (1, 2, -3, 0, 0, 0, 0)),
    "MW": (1e6, (1, 2, -3, 0, 0, 0, 0)), "hp": (745.6998715822702, (1, 2, -3, 0, 0, 0, 0)),
    "Pa": (1.0, (1, -1, -2, 0, 0, 0, 0)), "kPa": (1e3, (1, -1, -2, 0, 0, 0, 0)),
    "MPa": (1e6, (1, -1, -2, 0, 0, 0, 0)), "bar": (1e5, (1, -1, -2, 0, 0, 0, 0)),
    "atm": (101325.0, (1, -1, -2, 0, 0, 0, 0)), "torr": (101325.0 / 760.0, (1, -1, -2, 0, 0, 0, 0)),
    "psi": (6894.757293168, (1, -1, -2, 0, 0, 0, 0)),
    # Frequency [T^-1], Charge [I T], Voltage [M L^2 T^-3 I^-1], Resistance [M L^2 T^-3 I^-2]
    "Hz": (1.0, (0, 0, -1, 0, 0, 0, 0)), "kHz": (1e3, (0, 0, -1, 0, 0, 0, 0)),
    "MHz": (1e6, (0, 0, -1, 0, 0, 0, 0)), "GHz": (1e9, (0, 0, -1, 0, 0, 0, 0)),
    "C": (1.0, (0, 0, 1, 1, 0, 0, 0)), "V": (1.0, (1, 2, -3, -1, 0, 0, 0)),
    "ohm": (1.0, (1, 2, -3, -2, 0, 0, 0)),
}

_CODE_LINE_RE = re.compile(
    r"^\s*(?:def |class |if |elif |else:|while |for |return |import |from |let |pub |fn |const |var |"
    r"int |char |void |bool |size_t |typedef |#include)"
)
_SQL_LINE_RE = re.compile(r"^\s*(?:SELECT |INSERT |UPDATE |DELETE |CREATE |ALTER |WHERE |JOIN )", re.IGNORECASE)
_CODE_ASSIGN_RE = re.compile(r"^\s{2,}[A-Za-z_][A-Za-z0-9_]*\s*=")

_MOLAR_RE = re.compile(r"(?:Molar\s+mass\s+of|Chemistry\s*:\s*molar\s+mass\s+of)\s+([A-Za-z0-9\(\)\[\]·•.*]+)\s*(?:=|:|\?)\s*$", re.IGNORECASE)
_MASS_PCT_RE = re.compile(r"(?:Mass\s+percent\s+of|Percent\s+by\s+mass\s+of)\s+([A-Z][a-z]?)\s+in\s+([A-Za-z0-9\(\)\[\]·•.*]+)\s*(?:=|:|\?)\s*$", re.IGNORECASE)
_BALANCE_RE = re.compile(r"(?:Balance(?:\s+equation)?\s*:|Stoichiometry\s*:)\s*([^\n=?]+(?:->|→|=>)[^\n=?]+?)\s*(?:=|:|\?)?\s*$", re.IGNORECASE)
_G_TO_MOL_RE = re.compile(r"(?:Moles\s+in|Convert)\s+(\d+(?:\.\d+)?)\s*g\s+(?:of\s+)?([A-Za-z0-9\(\)\[\]·•.*]+)\s+(?:to\s+mol|moles?)\s*[=?:]?\s*$", re.IGNORECASE)
_UNIT_CONV_RE = re.compile(
    r"(?:Convert|Unit\s+conversion)\s*:?\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*°?([A-Za-z0-9*/^.-]+)\s+(?:to|in)\s+°?([A-Za-z0-9*/^.-]+)\s*[=?:]?\s*$",
    re.IGNORECASE,
)
_DIM_CHECK_RE = re.compile(
    r"(?:Dimensions?|DimCheck|Physics\s+check)\s*:\s*(-?\d+(?:\.\d+)?)\s*([A-Za-z0-9*/^.-]+)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*([A-Za-z0-9*/^.-]+)\s*[=?:]?\s*$",
    re.IGNORECASE,
)
_DIM_EQ_RE = re.compile(
    r"(?:Check\s+dimensions?|DimEq|Dimensional\s+check)\s*:\s*([A-Za-z0-9*/^.\s]+?)\s*=\s*([A-Za-z0-9*/^.\s]+?)\s*[?:]?\s*$",
    re.IGNORECASE,
)
_PHYS_SYMS: dict[str, Dim] = {
    "m": (1, 0, 0, 0, 0, 0, 0), "L": (0, 1, 0, 0, 0, 0, 0), "x": (0, 1, 0, 0, 0, 0, 0),
    "d": (0, 1, 0, 0, 0, 0, 0), "r": (0, 1, 0, 0, 0, 0, 0), "h": (0, 1, 0, 0, 0, 0, 0),
    "t": (0, 0, 1, 0, 0, 0, 0), "v": (0, 1, -1, 0, 0, 0, 0), "c": (0, 1, -1, 0, 0, 0, 0),
    "a": (0, 1, -2, 0, 0, 0, 0), "g": (0, 1, -2, 0, 0, 0, 0), "F": (1, 1, -2, 0, 0, 0, 0),
    "p": (1, 1, -1, 0, 0, 0, 0), "E": (1, 2, -2, 0, 0, 0, 0), "W": (1, 2, -2, 0, 0, 0, 0),
    "K": (1, 2, -2, 0, 0, 0, 0), "P": (1, 2, -3, 0, 0, 0, 0), "A": (0, 2, 0, 0, 0, 0, 0),
    "rho": (1, -3, 0, 0, 0, 0, 0), "q": (0, 0, 1, 1, 0, 0, 0), "I": (0, 0, 0, 1, 0, 0, 0),
    "V": (1, 2, -3, -1, 0, 0, 0), "R": (1, 2, -3, -2, 0, 0, 0), "f": (0, 0, -1, 0, 0, 0, 0),
}
_PHOTON_RE = re.compile(r"(?:Photon\s+energy\s+(?:at|for))\s+(\d+(?:\.\d+)?)\s*(nm|um|m)\s*[=?:]?\s*$", re.IGNORECASE)
_LORENTZ_RE = re.compile(r"(?:Lorentz\s+factor|gamma)\s+(?:at|for)\s+v\s*=\s*(0?\.\d+)\s*c\s*[=?:]?\s*$", re.IGNORECASE)
_IDEAL_GAS_RE = re.compile(
    r"Ideal\s+gas\s*:\s*n\s*=\s*(\d+(?:\.\d+)?)\s*mol\s*,\s*T\s*=\s*(\d+(?:\.\d+)?)\s*K\s*,\s*V\s*=\s*(\d+(?:\.\d+)?)\s*(m\^3|L)\s*,?\s*P\s*=\s*$",
    re.IGNORECASE,
)
_HALFLIFE_RE = re.compile(
    r"Half-?life\s*:\s*N0\s*=\s*(\d+(?:\.\d+)?)\s*,\s*t\s*=\s*(\d+(?:\.\d+)?)\s*,\s*t_half\s*=\s*(\d+(?:\.\d+)?)\s*,?\s*N\s*=\s*$",
    re.IGNORECASE,
)
_KE_RE = re.compile(
    r"Kinetic\s+energy\s*:\s*m\s*=\s*(\d+(?:\.\d+)?)\s*([A-Za-z]+)\s*,\s*v\s*=\s*(\d+(?:\.\d+)?)\s*([A-Za-z/]+)\s*[=:]?\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ScienceResult:
    value: str
    expr: str
    kind: str
    solver_ms: float


@dataclass(frozen=True)
class SiliconScienceTrace:
    kind: str
    expr: str
    value: str
    cone_score: float
    step: int


def _looks_like_code_or_sql(text: str) -> bool:
    for line in text.splitlines()[-6:]:
        if _CODE_LINE_RE.match(line) or _SQL_LINE_RE.match(line) or _CODE_ASSIGN_RE.match(line):
            return True
    return False


def _dim_add(a: Dim, b: Dim, sign: int = 1) -> Dim:
    return tuple(x + sign * y for x, y in zip(a, b))  # type: ignore[return-value]


def _dim_mul(a: Dim, k: int) -> Dim:
    return tuple(x * k for x in a)  # type: ignore[return-value]


def _fmt_dim(d: Dim) -> str:
    names = ("M", "L", "T", "I", "Theta", "N", "J")
    parts = [f"{nm}^{p}" if p != 1 else nm for nm, p in zip(names, d) if p != 0]
    return "[" + (" ".join(parts) if parts else "1") + "]"


def _fmt_num(x: float) -> str:
    if x == 0.0:
        return "0"
    ax = abs(x)
    if ax >= 1e6 or ax < 1e-3:
        return f"{x:.4e}"
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.4f}".rstrip("0").rstrip(".")


def parse_unit_expr(expr: str) -> tuple[float, Dim]:
    """Parse compound SI unit strings like `km/h`, `m/s^2`, `kcal/mol`, `kg*m/s^2`."""
    s = expr.strip()
    if "/" in s:
        num_s, den_s = s.split("/", 1)
    else:
        num_s, den_s = s, ""
    scale = 1.0
    dim = _D0

    def _apply(part: str, sign: int) -> None:
        nonlocal scale, dim
        for atom in re.split(r"[*·]", part.strip("() ")):
            atom = atom.strip()
            if not atom or atom == "1":
                continue
            m = re.fullmatch(r"([A-Za-z]+)(?:\^(-?\d+))?", atom)
            if not m or m.group(1) not in _UNITS:
                raise ValueError(f"Unknown unit: {atom!r}")
            u_scale, u_dim = _UNITS[m.group(1)]
            exp = int(m.group(2)) if m.group(2) else 1
            eff = sign * exp
            scale *= u_scale ** eff
            dim = _dim_add(dim, _dim_mul(u_dim, eff))

    _apply(num_s, +1)
    if den_s:
        _apply(den_s, -1)
    return scale, dim


def convert_units(value: float, u_from: str, u_to: str) -> str:
    """Exact SI unit converter with affine temperature support and dimensional mismatch checking."""
    uf, ut = u_from.strip().lstrip("°"), u_to.strip().lstrip("°")
    temp_units = {"C", "F", "K"}
    if uf in temp_units or ut in temp_units:
        if uf not in temp_units or ut not in temp_units:
            return f"DIMENSION MISMATCH ({uf} vs {ut})"
        kelvin = value + 273.15 if uf == "C" else ((value - 32.0) * 5.0 / 9.0 + 273.15 if uf == "F" else value)
        out = kelvin - 273.15 if ut == "C" else ((kelvin - 273.15) * 9.0 / 5.0 + 32.0 if ut == "F" else kelvin)
        return f"{_fmt_num(out)} {ut}"

    s1, d1 = parse_unit_expr(uf)
    s2, d2 = parse_unit_expr(ut)
    if d1 != d2:
        return f"DIMENSION MISMATCH ({_fmt_dim(d1)} != {_fmt_dim(d2)})"
    out = value * (s1 / s2)
    return f"{_fmt_num(out)} {ut}"


def check_dimensional_expr(v1: float, u1: str, op: str, v2: float, u2: str) -> str:
    """Evaluate dimensional arithmetic and catch Mars-Climate-Orbiter-style unit mismatches."""
    s1, d1 = parse_unit_expr(u1)
    s2, d2 = parse_unit_expr(u2)
    si1, si2 = v1 * s1, v2 * s2
    if op in ("+", "-"):
        if d1 != d2:
            return f"DIMENSION MISMATCH ({_fmt_dim(d1)} != {_fmt_dim(d2)})"
        res = si1 + si2 if op == "+" else si1 - si2
        return f"VALID: {_fmt_num(res)} SI {_fmt_dim(d1)}"
    if op == "*":
        return f"VALID: {_fmt_num(si1 * si2)} SI {_fmt_dim(_dim_add(d1, d2, +1))}"
    if op == "/" and si2 != 0:
        return f"VALID: {_fmt_num(si1 / si2)} SI {_fmt_dim(_dim_add(d1, d2, -1))}"
    raise ValueError("Invalid dimensional operation")


def _parse_phys_dim(expr: str) -> Dim:
    """Parse symbolic physics product/quotient like `m * v`, `m * a`, `m * v^2 / 2` into 7D SI dim."""
    s = expr.strip()
    num_s, den_s = s.split("/", 1) if "/" in s else (s, "")
    dim = _D0

    def _apply(part: str, sign: int) -> None:
        nonlocal dim
        for atom in re.split(r"[*·\s]+", part.strip("() ")):
            atom = atom.strip()
            if not atom or re.fullmatch(r"\d+(?:\.\d+)?", atom):
                continue
            m = re.fullmatch(r"([A-Za-z]+)(?:\^(-?\d+))?", atom)
            if not m or m.group(1) not in _PHYS_SYMS:
                raise ValueError(f"Unknown physics symbol: {atom!r}")
            exp = int(m.group(2)) if m.group(2) else 1
            dim = _dim_add(dim, _dim_mul(_PHYS_SYMS[m.group(1)], sign * exp))

    _apply(num_s, +1)
    if den_s:
        _apply(den_s, -1)
    return dim


def try_eval_science_trigger(text: str) -> ScienceResult | None:
    """Detect and solve a chemistry/physics/dimensional-analysis trigger at text tail (zero eval())."""
    if _looks_like_code_or_sql(text):
        return None
    tail = text[-480:]
    t0 = time.perf_counter()

    def _wrap(val: str, expr: str, kind: str) -> ScienceResult:
        return ScienceResult(value=val, expr=expr.strip(), kind=kind, solver_ms=round((time.perf_counter() - t0) * 1000.0, 3))

    try:
        if m := _BALANCE_RE.search(tail):
            bal = balance_chemical_equation(m.group(1))
            if bal is not None:
                return _wrap(bal, m.group(1), "stoichiometry_balance")
            return _wrap("UNSOLVABLE STOICHIOMETRY (elements do not balance)", m.group(1), "stoichiometry_error")

        if m := _MOLAR_RE.search(tail):
            try:
                mm = molar_mass(m.group(1))
            except ValueError as exc:
                return _wrap(f"UNKNOWN FORMULA ({exc})", m.group(1), "molar_mass_error")
            return _wrap(f"{mm:.3f} g/mol", m.group(1), "molar_mass")

        if m := _MASS_PCT_RE.search(tail):
            pct = mass_percent(m.group(2), m.group(1))
            return _wrap(f"{pct:.2f}%", f"{m.group(1)} in {m.group(2)}", "mass_percent")

        if m := _G_TO_MOL_RE.search(tail):
            g, formula = float(m.group(1)), m.group(2)
            mols = g / molar_mass(formula)
            return _wrap(f"{mols:.4f} mol", m.group(0), "grams_to_moles")

        if m := _DIM_CHECK_RE.search(tail):
            ans = check_dimensional_expr(float(m.group(1)), m.group(2), m.group(3), float(m.group(4)), m.group(5))
            return _wrap(ans, m.group(0), "dimensional_check")

        if m := _DIM_EQ_RE.search(tail):
            dl, dr = _parse_phys_dim(m.group(1)), _parse_phys_dim(m.group(2))
            if dl == dr:
                return _wrap(f"DIMENSIONALLY VALID ({_fmt_dim(dl)})", m.group(0), "dimensional_eq_check")
            return _wrap(f"DIMENSION MISMATCH ({_fmt_dim(dl)} != {_fmt_dim(dr)})", m.group(0), "dimensional_eq_check")

        if m := _UNIT_CONV_RE.search(tail):
            ans = convert_units(float(m.group(1)), m.group(2), m.group(3))
            return _wrap(ans, m.group(0), "unit_conversion")

        if m := _PHOTON_RE.search(tail):
            lam_val, unit = float(m.group(1)), m.group(2).lower()
            scale = 1e-9 if unit == "nm" else (1e-6 if unit == "um" else 1.0)
            lam_m = lam_val * scale
            if lam_m > 0:
                e_j = H_PLANCK * C_LIGHT / lam_m
                e_ev = e_j / E_CHARGE
                return _wrap(f"{e_ev:.4f} eV ({e_j:.4e} J)", m.group(0), "photon_energy")

        if m := _LORENTZ_RE.search(tail):
            beta = float(m.group(1))
            if 0.0 <= beta < 1.0:
                gamma = 1.0 / math.sqrt(1.0 - beta * beta)
                return _wrap(f"{gamma:.4f}", f"v={beta}c", "lorentz_gamma")

        if m := _IDEAL_GAS_RE.search(tail):
            n, T, V, v_unit = float(m.group(1)), float(m.group(2)), float(m.group(3)), m.group(4)
            v_m3 = V * 1e-3 if v_unit == "L" else V
            if v_m3 > 0:
                p_pa = n * R_GAS * T / v_m3
                return _wrap(f"{p_pa:.2f} Pa", m.group(0), "ideal_gas")

        if m := _HALFLIFE_RE.search(tail):
            n0, t_el, t_half = float(m.group(1)), float(m.group(2)), float(m.group(3))
            if t_half > 0:
                rem = n0 * (0.5 ** (t_el / t_half))
                return _wrap(_fmt_num(rem), m.group(0), "half_life")

        if m := _KE_RE.search(tail):
            m_val, m_u, v_val, v_u = float(m.group(1)), m.group(2), float(m.group(3)), m.group(4)
            sm, dm = parse_unit_expr(m_u)
            sv, dv = parse_unit_expr(v_u)
            if dm == (1, 0, 0, 0, 0, 0, 0) and dv == (0, 1, -1, 0, 0, 0, 0):
                ke_j = 0.5 * (m_val * sm) * ((v_val * sv) ** 2)
                return _wrap(f"{_fmt_num(ke_j)} J", m.group(0), "kinetic_energy")
    except Exception:
        return None
    return None
