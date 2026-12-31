# Depends on: __future__, ast, base64, dataclasses, datetime, hashlib, ipaddress, re, time, typing, zoneinfo, zlib, loom.native.silicon_alu.
# Provides: Zero-dependency pure-CPU Router-Triggered Silicon Utility Belt Co-Processor (`UtilResult`, `SiliconUtilTrace`, `try_eval_util_trigger`) covering 6 notorious 1T-LLM failure modes: bitwise/hex/binary math, IPv4/IPv6 CIDR subnetting, exact calendar/timezone math, SHA-256/CRC32/Base64, exact BPE-hostile character counting/reversal, and live Python regex evaluation.
"""Zero-dependency stdlib Silicon Utility Belt Co-Processor for Loom-Core v1.5 (zero eval())."""

from __future__ import annotations

import ast
import base64
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import hashlib
import ipaddress
import re
import time
from zoneinfo import ZoneInfo
import zlib

from loom.native.silicon_alu import GeometricConeGate, calibrate_geometric_cone

__all__ = [
    "GeometricConeGate",
    "calibrate_geometric_cone",
    "UtilResult",
    "SiliconUtilTrace",
    "try_eval_util_trigger",
]

_CODE_LINE_RE = re.compile(
    r"^\s*(?:def |class |if |elif |else:|while |for |return |import |from |let |pub |fn |const |var |"
    r"int |char |void |bool |size_t |typedef |#include)"
)
_SQL_LINE_RE = re.compile(r"^\s*(?:SELECT |INSERT |UPDATE |DELETE |CREATE |ALTER |WHERE |JOIN )", re.IGNORECASE)
_CODE_ASSIGN_RE = re.compile(r"^\s{2,}[A-Za-z_][A-Za-z0-9_]*\s*=")

# 1. Bitwise, Hex, Binary, Octal & Popcount
_BIT_EXPR_RE = re.compile(
    r"(?:Bitwise\s*:\s*)?((?:~?\s*\(?-?(?:0x[0-9a-fA-F]+|0b[01]+|0o[0-7]+|\d+)\)?)"
    r"(?:\s*(?:\^|&|\||<<|>>|[+\-])\s*~?\s*\(?-?(?:0x[0-9a-fA-F]+|0b[01]+|0o[0-7]+|\d+)\)?)+)\s*=\s*$"
)
_BASE_CONV_RE = re.compile(r"(?:Base\s*:\s*)?(hex|bin|oct|popcount)\s*\(\s*(0x[0-9a-fA-F]+|0b[01]+|0o[0-7]+|\d+)\s*\)\s*=\s*$", re.IGNORECASE)
_INT_BASE_RE = re.compile(r"(?:Base\s*:\s*)?int\s*\(\s*[\"']([0-9a-fA-FxXbBoO_]+)[\"']\s*,\s*(\d+)\s*\)\s*=\s*$")

# 2. IPv4 / IPv6 & CIDR Subnetting
_CIDR_IN_RE = re.compile(
    r"(?:(?:CIDR|IP)\s*:\s*|Is\s+)([0-9a-fA-F:.]+)\s+in\s+([0-9a-fA-F:.]+/\d{1,3})\s*[?:=]?\s*$",
    re.IGNORECASE,
)
_CIDR_INFO_RE = re.compile(r"(?:Subnet|CIDR(?:\s+info)?)\s*:\s*([0-9a-fA-F:.]+/\d{1,3})\s*[=?:]?\s*$", re.IGNORECASE)
_CIDR_OVERLAP_RE = re.compile(
    r"(?:CIDR\s+overlap|Do)\s*:?\s*([0-9a-fA-F:.]+/\d{1,3})\s+and\s+([0-9a-fA-F:.]+/\d{1,3})(?:\s+overlap)?\s*[?:=]?\s*$",
    re.IGNORECASE,
)

# 3. Exact Calendar, Day-of-Week, Date Arithmetic & Timezones
_DOW_RE = re.compile(
    r"(?:What\s+day\s+of\s+the\s+week\s+(?:was|is|will\s+be)|Day\s+of\s+(?:the\s+)?week\s+(?:for|of)\s*:?)\s*(\d{4}-\d{2}-\d{2})\s*[?:=]?\s*$",
    re.IGNORECASE,
)
_DAYS_BETWEEN_RE = re.compile(
    r"(?:How\s+many\s+)?days\s+between\s+(\d{4}-\d{2}-\d{2})\s+and\s+(\d{4}-\d{2}-\d{2})\s*[?:=]?\s*$",
    re.IGNORECASE,
)
_DATE_OFFSET_RE = re.compile(
    r"(?:Date\s*:\s*)?(\d{4}-\d{2}-\d{2})\s*([+-])\s*(\d{1,6})\s+days?\s*=\s*$",
    re.IGNORECASE,
)
_TZ_CONV_RE = re.compile(
    r"(?:Timezone\s*:\s*)?(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2})\s+([A-Za-z0-9_/+.-]+)\s+(?:to|in)\s+([A-Za-z0-9_/+.-]+)\s*[=?:]?\s*$",
    re.IGNORECASE,
)

# 4. Hashing, CRC32 & Base64
_HASH_RE = re.compile(r"(?:Hash\s*:\s*)?(sha256|sha1|md5|crc32)\s*\(\s*([\"'])(.*?)\2\s*\)\s*=\s*$", re.IGNORECASE)
_B64_RE = re.compile(r"(?:Encode\s*:\s*|Decode\s*:\s*)?(base64_encode|base64_decode)\s*\(\s*([\"'])(.*?)\2\s*\)\s*=\s*$", re.IGNORECASE)

# 5. Exact BPE-Hostile Character Counting, Length & Reversal
_CHAR_COUNT_RE = re.compile(
    r"(?:How\s+many\s+(?:times\s+does\s+(?:the\s+letter\s+)?)?|Count\s+(?:the\s+letter\s+)?)[\"']([^\"']{1,8})[\"']\s+(?:appear\s+)?in\s+[\"']([^\"']{1,200})[\"']\s*[?:=]?\s*$",
    re.IGNORECASE,
)
_CHAR_COUNT_NL_RE = re.compile(
    r"(?:How\s+many\s+times\s+does\s+the\s+letter|Count\s+the\s+letter)\s+([A-Za-z])\s+(?:appear\s+)?in\s+(?:the\s+word\s+)?([A-Za-z0-9_-]{2,80})\s*[?:=]?\s*$",
    re.IGNORECASE,
)
_STR_LEN_RE = re.compile(r"(?:String\s+length\s+of|len\s*\()\s*([\"'])(.*?)\1\s*\)?\s*[?:=]?\s*$", re.IGNORECASE)
_STR_REV_RE = re.compile(r"(?:Reverse(?:\s+string)?\s*:?\s*)([\"'])(.*?)\1\s*[?:=]?\s*$", re.IGNORECASE)

# 6. Live Python Regex Engine
_REGEX_RE = re.compile(
    r"(?:Regex\s*:\s*)?(regex_findall|regex_match|regex_search)\s*\(\s*r?([\"'])(.*?)\2\s*,\s*([\"'])(.*?)\4\s*\)\s*=\s*$",
    re.IGNORECASE,
)

_TZ_ALIASES: dict[str, str] = {
    "utc": "UTC", "gmt": "UTC", "pst": "America/Los_Angeles", "pdt": "America/Los_Angeles",
    "est": "America/New_York", "edt": "America/New_York", "cst": "America/Chicago",
    "mst": "America/Denver", "jst": "Asia/Tokyo", "cet": "Europe/Berlin", "bst": "Europe/London",
}


@dataclass(frozen=True)
class UtilResult:
    """Result from one Router-Triggered Silicon Utility Belt invocation."""

    value: str
    expr: str
    kind: str
    solver_ms: float


@dataclass(frozen=True)
class SiliconUtilTrace:
    """Record of one mid-thought Silicon Utility Belt invocation."""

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


def _eval_bitwise_ast(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _eval_bitwise_ast(node.operand)
        if isinstance(node.op, ast.Invert):
            return ~v
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        raise ValueError("Unsupported unary op")
    if isinstance(node, ast.BinOp):
        l, r = _eval_bitwise_ast(node.left), _eval_bitwise_ast(node.right)
        if isinstance(node.op, ast.BitXor):
            return l ^ r
        if isinstance(node.op, ast.BitAnd):
            return l & r
        if isinstance(node.op, ast.BitOr):
            return l | r
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.LShift):
            if not (0 <= r <= 128):
                raise ValueError("Shift out of bounds")
            return l << r
        if isinstance(node.op, ast.RShift):
            if not (0 <= r <= 128):
                raise ValueError("Shift out of bounds")
            return l >> r
        raise ValueError("Unsupported binary op")
    raise ValueError("Disallowed AST node")


def _fmt_bitwise(expr: str, val: int) -> str:
    if "0x" in expr.lower():
        return f"-0x{-val:X}" if val < 0 else f"0x{val:X}"
    if "0b" in expr.lower():
        return f"-0b{-val:b}" if val < 0 else f"0b{val:b}"
    return str(val)


def _resolve_tz(name: str) -> ZoneInfo:
    key = _TZ_ALIASES.get(name.strip().lower(), name.strip())
    return ZoneInfo(key)


def try_eval_util_trigger(text: str) -> UtilResult | None:
    """Detect and solve a deterministic systems/utility trigger at text tail (zero eval(), stdlib only)."""
    if _looks_like_code_or_sql(text):
        return None
    tail = text[-480:]
    t0 = time.perf_counter()

    def _wrap(val: str, expr: str, kind: str) -> UtilResult:
        return UtilResult(value=val, expr=expr.strip(), kind=kind, solver_ms=round((time.perf_counter() - t0) * 1000.0, 3))

    try:
        # 1. Bitwise & hex/bin/oct arithmetic (bare decimal `2^10 =` or `2+3 =` stays in ALU!)
        if m := _BIT_EXPR_RE.search(tail):
            expr = m.group(1).strip()
            has_base_lit = bool(re.search(r"(?:0x|0b|0o)", expr, re.IGNORECASE))
            has_bit_op = bool(re.search(r"(?:&|\||<<|>>|~)", expr)) or (bool(re.search(r"\^", expr)) and bool(re.search(r"Bitwise\s*:", m.group(0), re.IGNORECASE)))
            if has_base_lit or has_bit_op:
                tree = ast.parse(expr, mode="eval").body
                val = _eval_bitwise_ast(tree)
                return _wrap(_fmt_bitwise(expr, val), expr, "bitwise")

        if m := _BASE_CONV_RE.search(tail):
            fn, raw = m.group(1).lower(), m.group(2)
            n = int(raw, 0)
            if fn == "hex":
                return _wrap(f"0x{n:X}", m.group(0), "base_conv")
            if fn == "bin":
                return _wrap(bin(n), m.group(0), "base_conv")
            if fn == "oct":
                return _wrap(oct(n), m.group(0), "base_conv")
            if fn == "popcount":
                return _wrap(str(n.bit_count()), m.group(0), "popcount")

        if m := _INT_BASE_RE.search(tail):
            return _wrap(str(int(m.group(1), int(m.group(2)))), m.group(0), "base_conv")

        # 2. IPv4 / IPv6 & CIDR subnetting
        if m := _CIDR_IN_RE.search(tail):
            ip = ipaddress.ip_address(m.group(1))
            net = ipaddress.ip_network(m.group(2), strict=False)
            inside = ip in net
            verdict = "YES" if inside else "NO"
            rng = f"{net.network_address} - {net.broadcast_address}"
            return _wrap(f"{verdict} ({net} covers {rng})", m.group(0), "cidr_membership")

        if m := _CIDR_INFO_RE.search(tail):
            net = ipaddress.ip_network(m.group(1), strict=False)
            hosts = max(0, net.num_addresses - 2) if (net.version == 4 and net.prefixlen < 31) else net.num_addresses
            return _wrap(f"network={net}, broadcast={net.broadcast_address}, hosts={hosts}", m.group(1), "cidr_info")

        if m := _CIDR_OVERLAP_RE.search(tail):
            n1 = ipaddress.ip_network(m.group(1), strict=False)
            n2 = ipaddress.ip_network(m.group(2), strict=False)
            return _wrap("YES" if n1.overlaps(n2) else "NO", m.group(0), "cidr_overlap")

        # 3. Exact calendar, day-of-week, date arithmetic & timezones
        if m := _DOW_RE.search(tail):
            try:
                d = date.fromisoformat(m.group(1))
            except ValueError:
                return _wrap(f"INVALID DATE ({m.group(1)})", m.group(1), "invalid_date")
            return _wrap(d.strftime("%A"), m.group(1), "day_of_week")

        if m := _DAYS_BETWEEN_RE.search(tail):
            try:
                d1, d2 = date.fromisoformat(m.group(1)), date.fromisoformat(m.group(2))
            except ValueError:
                return _wrap(f"INVALID DATE ({m.group(1)}, {m.group(2)})", m.group(0), "invalid_date")
            return _wrap(str(abs((d2 - d1).days)), f"{d1}..{d2}", "days_between")

        if m := _DATE_OFFSET_RE.search(tail):
            try:
                d = date.fromisoformat(m.group(1))
            except ValueError:
                return _wrap(f"INVALID DATE ({m.group(1)})", m.group(1), "invalid_date")
            delta = int(m.group(3)) * (1 if m.group(2) == "+" else -1)
            return _wrap((d + timedelta(days=delta)).isoformat(), m.group(0), "date_offset")

        if m := _TZ_CONV_RE.search(tail):
            dt_src = datetime.fromisoformat(f"{m.group(1)}T{m.group(2)}").replace(tzinfo=_resolve_tz(m.group(3)))
            dt_dst = dt_src.astimezone(_resolve_tz(m.group(4)))
            off = dt_dst.strftime("%z")
            off_fmt = f"UTC{off[:3]}:{off[3:]}" if len(off) == 5 else "UTC"
            return _wrap(f"{dt_dst.strftime('%Y-%m-%d %H:%M %Z')} ({off_fmt})", m.group(0), "timezone")

        # 4. Hashing, CRC32 & Base64
        if m := _HASH_RE.search(tail):
            algo, payload = m.group(1).lower(), m.group(3).encode("utf-8")
            if algo == "sha256":
                return _wrap(hashlib.sha256(payload).hexdigest(), m.group(0), "hash_sha256")
            if algo == "sha1":
                return _wrap(hashlib.sha1(payload).hexdigest(), m.group(0), "hash_sha1")
            if algo == "md5":
                return _wrap(hashlib.md5(payload).hexdigest(), m.group(0), "hash_md5")
            if algo == "crc32":
                return _wrap(f"0x{zlib.crc32(payload) & 0xFFFFFFFF:08x}", m.group(0), "hash_crc32")

        if m := _B64_RE.search(tail):
            fn, payload = m.group(1).lower(), m.group(3)
            if fn == "base64_encode":
                return _wrap(base64.b64encode(payload.encode("utf-8")).decode("ascii"), m.group(0), "base64_encode")
            raw = base64.b64decode(payload.encode("ascii"), validate=True)
            return _wrap(raw.decode("utf-8"), m.group(0), "base64_decode")

        # 5. Exact BPE-hostile string counting, length & reversal
        if m := (_CHAR_COUNT_RE.search(tail) or _CHAR_COUNT_NL_RE.search(tail)):
            needle, haystack = m.group(1), m.group(2)
            cnt = haystack.lower().count(needle.lower()) if len(needle) == 1 else haystack.count(needle)
            return _wrap(str(cnt), f"count({needle!r}, {haystack!r})", "char_count")

        if m := _STR_LEN_RE.search(tail):
            return _wrap(str(len(m.group(2))), m.group(2), "str_len")

        if m := _STR_REV_RE.search(tail):
            return _wrap(m.group(2)[::-1], m.group(2), "str_reverse")

        # 6. Live Python Regex Engine (ReDoS structural guard + hard deadline on all threads)
        if m := _REGEX_RE.search(tail):
            fn, pat, text_in = m.group(1).lower(), m.group(3), m.group(5)
            if len(pat) > 80 or len(text_in) > 200:
                return None
            # Reject nested quantifiers, quantified alternations, backreferences, or >3 quantifiers (incl. '?')
            if (
                re.search(r"\\[1-9]", pat)
                or re.search(r"\([^)]*(?:[+*?|]|\{\d+,)[^)]*\)\s*(?:[+*?]|\{)", pat)
                or len(re.findall(r"(?<!\\)(?:[+*?]|\{\d+,)", pat)) > 3
            ):
                return None
            try:
                re.compile(pat)
            except re.error as exc:
                return _wrap(f"INVALID REGEX ({exc})", m.group(0), "invalid_regex")
            ans_rx = _run_regex_bounded(pat, fn, text_in, timeout_s=0.15)
            if ans_rx is not None:
                return _wrap(ans_rx, m.group(0), fn)
    except Exception:
        return None
    return None


def _run_regex_bounded(pat: str, fn: str, text_in: str, *, timeout_s: float = 0.15) -> str | None:
    """Run regex under SIGALRM on main thread or isolated subprocess timeout on worker threads."""
    import json
    import signal
    import subprocess
    import sys
    import threading

    use_alarm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer") and (threading.current_thread() is threading.main_thread())
    if not use_alarm:
        runner = (
            "import json,re,sys; d=json.loads(sys.stdin.read()); rx=re.compile(d['p']); f,t=d['f'],d['t']; "
            "print(str(rx.findall(t)) if f=='regex_findall' else ('MATCH' if rx.match(t) else 'NO MATCH') if f=='regex_match' else (f'FOUND: {m.group(0)!r}' if (m:=rx.search(t)) else 'NO MATCH'))"
        )
        try:
            pr = subprocess.run([sys.executable, "-I", "-c", runner], input=json.dumps({"p": pat, "f": fn, "t": text_in}), capture_output=True, text=True, timeout=max(0.25, timeout_s), env={})
            return pr.stdout.strip() if pr.returncode == 0 else None
        except Exception:
            return None

    rx = re.compile(pat)
    prev_handler = None
    def _on_alarm(_signum: int, _frame: Any) -> None:
        raise TimeoutError("regex timeout")
    try:
        prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        if fn == "regex_findall":
            return str(rx.findall(text_in))
        if fn == "regex_match":
            return "MATCH" if rx.match(text_in) else "NO MATCH"
        if fn == "regex_search":
            sm = rx.search(text_in)
            return f"FOUND: {sm.group(0)!r}" if sm else "NO MATCH"
    except TimeoutError:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        if prev_handler is not None:
            signal.signal(signal.SIGALRM, prev_handler)
    return None
