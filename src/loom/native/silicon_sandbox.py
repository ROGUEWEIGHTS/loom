# Depends on: __future__, ast, dataclasses, functools, os, re, secrets, shutil, subprocess, sys, tempfile, threading, time, typing.
# Provides: Zero-dependency OS-contained & AST-guarded Python execution sandbox & Self-Healing Code Reflex Loop (`SandboxResult`, `CodeReflexTrace`, `probe_os_sandbox_cmd`, `audit_python_ast`, `extract_python_code`, `run_python_sandbox`, `build_traceback_repair_prompt`, `run_self_healing_code_loop`) with fail-closed containment.
"""OS-contained, AST-guarded Python execution sandbox and self-healing traceback reflex loop."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import functools
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable, Sequence

_MAX_PIPE_BYTES = 16384


def _darwin_sandbox_profile(workdir: str) -> str:
    """Build a macOS Seatbelt profile denying network, writes, and user-home reads except Python runtime + workdir."""
    exe_real = os.path.realpath(sys.executable)
    home = os.path.realpath(os.path.expanduser("~"))
    homes_root = os.path.dirname(home)
    allow_dirs = sorted({
        sys.prefix, os.path.realpath(sys.prefix),
        sys.base_prefix, os.path.realpath(sys.base_prefix),
        os.path.dirname(sys.executable), os.path.dirname(exe_real),
        workdir, os.path.realpath(workdir),
    })
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')
    allow_rules = " ".join(f'(subpath "{esc(d)}")' for d in allow_dirs if d)
    deny_home = f'(subpath "{esc(homes_root)}")' if (homes_root and homes_root != "/") else f'(subpath "{esc(home)}")'
    return f"(version 1)(allow default)(deny network*)(deny file-write*)(deny file-read-data {deny_home})(allow file-read-data {allow_rules})"


def _os_sandbox_prefix(workdir: str) -> tuple[str, ...] | None:
    """Build the OS containment wrapper command for `workdir` (`sandbox-exec` on macOS, `bwrap` on Linux)."""
    if sys.platform == "darwin" and os.path.isfile("/usr/bin/sandbox-exec"):
        return ("/usr/bin/sandbox-exec", "-p", _darwin_sandbox_profile(workdir))
    if sys.platform.startswith("linux"):
        bwrap = shutil.which("bwrap")
        if bwrap:
            cmd = [bwrap, "--unshare-net", "--unshare-pid", "--die-with-parent", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
            for p in sorted({"/usr", "/lib", "/lib64", "/bin", "/etc/alternatives", sys.prefix, os.path.realpath(sys.prefix), sys.base_prefix, os.path.realpath(sys.base_prefix), workdir}):
                if p and os.path.exists(p):
                    cmd.extend(["--ro-bind", p, p])
            cmd.append("--")
            return tuple(cmd)
    return None

_ALLOWED_IMPORTS = frozenset({"math", "fractions", "decimal", "collections", "itertools", "functools",
    "heapq", "bisect", "string", "re", "statistics", "operator", "typing", "copy", "random"})
_FORBIDDEN_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "memoryview", "object", "type", "super", "exit", "quit", "help",
})
_CHILD_RUNNER = """
import builtins, io, resource, sys, types
_SAFE_MODS = {
    "math": ("acos","acosh","asin","asinh","atan","atan2","atanh","cbrt","ceil","comb","copysign","cos","cosh","degrees","dist","e","erf","erfc","exp","exp2","expm1","fabs","factorial","floor","fmod","frexp","fsum","gamma","gcd","hypot","inf","isclose","isfinite","isinf","isnan","isqrt","lcm","ldexp","lgamma","log","log10","log1p","log2","modf","nan","perm","pi","pow","prod","radians","remainder","sin","sinh","sqrt","tan","tanh","tau","trunc"),
    "collections": ("Counter","OrderedDict","defaultdict","deque","namedtuple"), "itertools": ("accumulate","batched","chain","combinations","combinations_with_replacement","compress","count","cycle","dropwhile","filterfalse","groupby","islice","pairwise","permutations","product","repeat","starmap","takewhile","zip_longest"),
    "functools": ("cmp_to_key","lru_cache","partial","reduce"), "heapq": ("heapify","heappop","heappush","heappushpop","heapreplace","merge","nlargest","nsmallest"),
    "bisect": ("bisect","bisect_left","bisect_right","insort","insort_left","insort_right"), "fractions": ("Fraction",), "decimal": ("Decimal",),
    "string": ("ascii_letters","ascii_lowercase","ascii_uppercase","digits","hexdigits","octdigits","punctuation","whitespace"), "statistics": ("fmean","geometric_mean","harmonic_mean","mean","median","median_high","median_low","mode","multimode","pstdev","pvariance","quantiles","stdev","variance"),
    "operator": ("abs","add","and_","eq","floordiv","ge","gt","invert","itemgetter","le","lshift","lt","mod","mul","ne","neg","not_","or_","pos","pow","rshift","sub","truediv","xor"), "re": ("DOTALL","IGNORECASE","MULTILINE","compile","escape","findall","fullmatch","match","search","split","sub"),
    "typing": ("Any","Callable","Dict","Iterable","List","Optional","Sequence","Set","Tuple","Union"), "copy": ("copy","deepcopy"), "random": ("Random","choice","randint","random","sample","seed","shuffle","uniform"),
}
for lim_name, vals in (("RLIMIT_CPU", (2, 2)), ("RLIMIT_FSIZE", (0, 0))):
    lim = getattr(resource, lim_name, None)
    if lim is None: sys.stderr.write(f"SandboxContainmentError: missing mandatory {lim_name}\\n"); sys.exit(99)
    try: resource.setrlimit(lim, vals)
    except Exception as _exc: sys.stderr.write(f"SandboxContainmentError: failed to enforce {lim_name}: {_exc}\\n"); sys.exit(99)
try:
    _as_lim = getattr(resource, "RLIMIT_AS", None)
    if _as_lim is not None: resource.setrlimit(_as_lim, (268435456, 268435456))
except Exception: pass
sys.setrecursionlimit(500)
_real_imp = builtins.__import__
_mod_cache = {}
def _safe_imp(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name not in _SAFE_MODS:
        raise ImportError(f"forbidden import: {name}")
    if name not in _mod_cache:
        raw = _real_imp(name, None, None, (), 0)
        _mod_cache[name] = types.SimpleNamespace(**{k: getattr(raw, k) for k in _SAFE_MODS[name] if hasattr(raw, k)})
    mod = _mod_cache[name]
    if fromlist:
        for attr in fromlist:
            if attr == "*" or attr.startswith("_") or not hasattr(mod, attr):
                raise ImportError(f"forbidden symbol: {name}.{attr}")
    return mod
_SAFE_NAMES = (
    "abs","all","any","ascii","bin","bool","bytearray","bytes","callable","chr","complex",
    "dict","divmod","enumerate","filter","float","format","frozenset","hash","hex","int",
    "isinstance","issubclass","iter","len","list","map","max","min","next","oct","ord","pow",
    "print","range","repr","reversed","round","set","slice","sorted","str","sum","tuple","zip",
    "Exception","ValueError","TypeError","KeyError","IndexError","ZeroDivisionError",
    "AssertionError","RuntimeError","StopIteration","OverflowError",
)
_safe_b = {k: getattr(builtins, k) for k in _SAFE_NAMES if hasattr(builtins, k)}
_safe_b["__import__"] = _safe_imp
_sentinel = sys.argv[1]
_code = sys.stdin.read(24576)
_buf = io.StringIO()
class _CapIO:
    def write(self, s):
        if _buf.tell() < 4096: _buf.write(str(s)[: max(0, 4096 - _buf.tell())])
        return len(str(s))
    def flush(self): pass
_orig_out = sys.stdout
sys.stdout = _CapIO()
try:
    _ns = {"__builtins__": _safe_b, "__name__": "__sandbox__"}
    exec(compile(_code, "<sandbox>", "exec"), _ns, _ns)
finally:
    sys.stdout = _orig_out
_orig_out.write(_buf.getvalue()[:4096] + "\\n" + _sentinel + "\\n")
"""


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of executing candidate Python code + assertions in an isolated child process."""

    passed: bool
    code: str
    error_type: str | None = None
    error_msg: str | None = None
    stdout: str = ""
    elapsed_ms: float = 0.0
    blocked_security: bool = False


@dataclass(frozen=True)
class CodeReflexTrace:
    """Full self-healing reflex trace across loop depths, traceback repairs, and sampling."""

    fn_name: str
    passed: bool
    best_code: str
    best_result: SandboxResult
    solved_at_stage: str = "unsolved"
    attempts: int = 0
    total_ms: float = 0.0
    stage_log: tuple[dict[str, str], ...] = field(default_factory=tuple)


def audit_python_ast(code: str) -> tuple[bool, str]:
    """Static AST security gate blocking dangerous imports, builtins, and dunder escapes."""
    if len(code) > 12_000:
        return False, "SecurityError: code exceeds 12KB limit"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        # Allow SyntaxError to proceed as a normal syntax failure (not a security block)
        return True, f"syntax_only:{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    return False, f"SecurityError: forbidden import '{root}'"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in _ALLOWED_IMPORTS:
                return False, f"SecurityError: forbidden import '{root}'"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return False, f"SecurityError: forbidden private/dunder attribute '{node.attr}'"
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES:
                return False, f"SecurityError: forbidden builtin '{node.id}'"
            if node.id.startswith("__") and node.id.endswith("__") and node.id not in ("__name__",):
                return False, f"SecurityError: forbidden dunder name '{node.id}'"
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and abs(node.right.value) > 1000:
                return False, "SecurityError: excessive exponentiation"
    return True, "ok"


def extract_python_code(raw: str, fn_name: str | None = None) -> str:
    """Extract a clean Python function/snippet from fenced or raw model generation."""
    s = raw.strip()
    if "```" in s:
        m = re.search(r"```(?:python|py)?\s*\n?(.*?)```", s, re.DOTALL | re.IGNORECASE)
        if m:
            s = m.group(1).strip()
    # Cut trailing chat turns
    for marker in ("\nUser:", "\nAssistant:", "\n# Test", "\nassert ", "\nprint("):
        if marker in s:
            s = s.split(marker, 1)[0]
    lines = s.splitlines()
    if fn_name:
        def_idx = next((i for i, ln in enumerate(lines) if re.match(rf"^\s*def\s+{re.escape(fn_name)}\s*\(", ln)), None)
        if def_idx is not None:
            # Keep any leading safe imports right before `def`
            imp_lines = [ln for ln in lines[:def_idx] if re.match(r"^\s*(?:import |from )", ln)]
            body: list[str] = [lines[def_idx].lstrip()]
            for ln in lines[def_idx + 1 :]:
                if ln.strip() == "":
                    body.append("")
                elif ln.startswith((" ", "\t")):
                    body.append(ln)
                elif ln.startswith(("def ", "class ")):
                    # Allow helper defs if they are valid Python, stop on prose
                    body.append(ln)
                else:
                    break
            return "\n".join(imp_lines + body).strip()
    return s.strip()


@functools.lru_cache(maxsize=1)
def probe_os_sandbox_cmd() -> tuple[str, ...] | None:
    """Probe & verify enforceable OS containment (execution allowed AND file-write blocked)."""
    try:
        with tempfile.TemporaryDirectory(prefix="loom_sb_probe_") as td:
            prefix = _os_sandbox_prefix(td)
            if prefix is None:
                return None
            r_ok = subprocess.run([*prefix, sys.executable, "-I", "-B", "-c", "pass"], capture_output=True, timeout=2.0, env={}, cwd=td)
            if r_ok.returncode != 0:
                return None
            r_wr = subprocess.run(
                [*prefix, sys.executable, "-I", "-B", "-c", "open('probe_write.tmp','w').write('x')"],
                capture_output=True, timeout=2.0, env={}, cwd=td,
            )
            if r_wr.returncode == 0 or os.path.exists(os.path.join(td, "probe_write.tmp")):
                return None
            return (prefix[0],)
    except Exception:
        return None


def _run_bounded_proc(cmd: Sequence[str], stdin_text: str, timeout_s: float, cwd: str) -> tuple[int, str, str]:
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={}, cwd=cwd)
    out_b, err_b = bytearray(), bytearray()

    def _drain(pipe, buf: bytearray) -> None:
        try:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                if len(buf) < _MAX_PIPE_BYTES:
                    buf.extend(chunk[: _MAX_PIPE_BYTES - len(buf)])
        finally:
            pipe.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_b), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_b), daemon=True)
    t_out.start(); t_err.start()
    try:
        assert proc.stdin is not None
        try: proc.stdin.write(stdin_text.encode("utf-8"))
        except BrokenPipeError: pass
        finally: proc.stdin.close()
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.wait(); t_out.join(timeout=0.5); t_err.join(timeout=0.5); raise
    t_out.join(timeout=0.5); t_err.join(timeout=0.5)
    return rc, out_b.decode("utf-8", errors="replace"), err_b.decode("utf-8", errors="replace")


def run_python_sandbox(
    code: str,
    test_assertions: Sequence[str] = (),
    *,
    timeout_s: float = 1.5,
    require_os_isolation: bool = True,
) -> SandboxResult:
    """Run candidate Python + assertions inside an OS-contained, RLIMIT-bounded child process."""
    t0 = time.perf_counter()
    clean = code.strip()
    if not clean:
        return SandboxResult(False, clean, "EmptyCodeError", "no Python code generated", elapsed_ms=0.0)

    ok_ast, reason = audit_python_ast(clean)
    if not ok_ast:
        return SandboxResult(False, clean, "SecurityError", reason, elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2), blocked_security=True)
    try:
        ast.parse(clean)
    except SyntaxError as exc:
        return SandboxResult(False, clean, "SyntaxError", f"line {exc.lineno}: {exc.msg}", elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))
    assert_src = "\n".join(test_assertions)
    if assert_src.strip():
        ok_test, reason_t = audit_python_ast(assert_src)
        if not ok_test:
            return SandboxResult(False, clean, "SecurityError", f"assertion {reason_t}", elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2), blocked_security=True)
    sb_ok = probe_os_sandbox_cmd() is not None
    if require_os_isolation and not sb_ok:
        return SandboxResult(False, clean, "SandboxContainmentError", "OS containment backend (sandbox-exec/bwrap) unavailable; failing closed", elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2), blocked_security=True)
    full_script = clean + "\n\n" + assert_src + "\n"
    sentinel = f"__LOOM_SANDBOX_OK_{secrets.token_hex(8)}__"
    try:
        with tempfile.TemporaryDirectory(prefix="loom_sb_") as empty_dir:
            sb_prefix = _os_sandbox_prefix(empty_dir) if sb_ok else ()
            cmd = [*(sb_prefix or ()), sys.executable, "-I", "-B", "-c", _CHILD_RUNNER, sentinel]
            rc, raw_out, raw_err = _run_bounded_proc(cmd, full_script, timeout_s, empty_dir)
    except subprocess.TimeoutExpired:
        return SandboxResult(False, clean, "TimeoutError", f"execution exceeded {timeout_s:.1f}s timeout", elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2))

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if rc == 0 and sentinel in raw_out:
        user_out = raw_out.split(sentinel, 1)[0].strip()[:400]
        return SandboxResult(True, clean, stdout=user_out, elapsed_ms=dt_ms)
    if rc == 0:
        return SandboxResult(False, clean, "EarlyExitError", "sandbox exited before assertions completed", elapsed_ms=dt_ms)

    err_lines = [ln.strip() for ln in raw_err[:4096].strip().splitlines() if ln.strip()]
    last_line = err_lines[-1] if err_lines else "RuntimeError: non-zero exit"
    err_type = last_line.split(":", 1)[0].strip() if ":" in last_line else last_line
    failing_ctx = next((ln for ln in reversed(err_lines[:-1]) if "assert " in ln or "line " in ln), "")
    msg = f"{last_line} ({failing_ctx})" if failing_ctx else last_line
    is_sec = err_type in ("SecurityError", "SandboxContainmentError")
    return SandboxResult(False, clean, err_type, msg[:240], stdout=raw_out.strip()[:200], elapsed_ms=dt_ms, blocked_security=is_sec)


def build_traceback_repair_prompt(task_prompt: str, failed_code: str, result: SandboxResult, fn_name: str) -> str:
    """Build a compact, concrete traceback-repair prompt for Loom-Core v1.5."""
    err_summary = f"{result.error_type}: {result.error_msg}" if result.error_msg else (result.error_type or "Error")
    return f"{task_prompt}\nPrevious buggy attempt:\n```python\n{failed_code}\n```\nPython sandbox error: {err_summary}\nWrite the corrected Python function `{fn_name}`:\n```python\n"


def _rank_failure(res: SandboxResult) -> int:
    """Prefer runtime/assertion failures over empty/syntax failures as repair seeds."""
    if res.passed: return 100
    if res.blocked_security or res.error_type == "EmptyCodeError": return 0
    return {"SyntaxError": 1, "TimeoutError": 2, "AssertionError": 4}.get(res.error_type or "", 3)


def run_self_healing_code_loop(
    task_prompt: str,
    fn_name: str,
    visible_tests: Sequence[str],
    generate_fn: Callable[[str, int, float], str],
    *,
    loop_depths: Sequence[int] = (4, 2, 6, 8),
    n_repair_rounds: int = 2,
    n_temp_samples: int = 6,
    sample_temp: float = 0.55,
    require_os_isolation: bool = True,
) -> CodeReflexTrace:
    """Closed-loop multi-depth + traceback-repair + sandbox-verified sampling reflex."""
    t0 = time.perf_counter()
    if require_os_isolation and probe_os_sandbox_cmd() is None:
        err = SandboxResult(False, "", "SandboxContainmentError", "OS containment backend unavailable; failing closed", blocked_security=True)
        return CodeReflexTrace(fn_name, False, "", err, "containment_unavailable", 0, round((time.perf_counter() - t0) * 1000.0, 1))
    attempts = 0
    stage_log: list[dict[str, str]] = []
    seen_codes: set[str] = set()
    best_res = SandboxResult(False, "", "EmptyCodeError", "no attempt")

    def _try(stage: str, prompt: str, k: int, temp: float) -> SandboxResult:
        nonlocal attempts, best_res
        attempts += 1
        raw = generate_fn(prompt, k, temp)
        code = extract_python_code(raw, fn_name=fn_name)
        if code in seen_codes and best_res.code:
            res = SandboxResult(False, code, "DuplicateCandidate", "already tested")
        else:
            seen_codes.add(code)
            res = run_python_sandbox(code, visible_tests, require_os_isolation=require_os_isolation)
        stage_log.append({"stage": stage, "k": str(k), "temp": str(temp), "ok": str(res.passed), "err": f"{res.error_type or 'OK'}: {(res.error_msg or '')[:80]}"})
        if _rank_failure(res) > _rank_failure(best_res) or (res.passed and not best_res.passed):
            best_res = res
        return res

    # Stage 0 & 1: Deterministic multi-loop-depth sweep (k=4 first, then k=2, 6, 8)
    for idx, k in enumerate(loop_depths):
        st = "greedy_k4" if (idx == 0 and k == 4) else f"loop_depth_k{k}"
        r = _try(st, task_prompt, k, 0.0)
        if r.passed:
            return CodeReflexTrace(fn_name, True, r.code, r, st, attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))
        if r.error_type == "SandboxContainmentError":
            return CodeReflexTrace(fn_name, False, r.code, r, "containment_error", attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))

    # Stage 2: Traceback-driven self-repair loop on best failing candidate
    for rep_i in range(n_repair_rounds):
        if not best_res.code or best_res.blocked_security: break
        r = _try(f"traceback_repair_{rep_i+1}", build_traceback_repair_prompt(task_prompt, best_res.code, best_res, fn_name), 4, 0.0 if rep_i == 0 else 0.35)
        if r.passed: return CodeReflexTrace(fn_name, True, r.code, r, f"traceback_repair_{rep_i+1}", attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))
        if r.error_type == "SandboxContainmentError": return CodeReflexTrace(fn_name, False, r.code, r, "containment_error", attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))

    # Stage 3: Fast sandbox-verified temperature sampling (early-stops on first verified PASS)
    for s_i in range(n_temp_samples):
        r = _try(f"sandbox_sample_{s_i+1}", task_prompt, 4 if (s_i % 2 == 0) else 6, sample_temp if s_i < 3 else min(0.75, sample_temp + 0.15))
        if r.passed: return CodeReflexTrace(fn_name, True, r.code, r, "sandbox_verified_sample", attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))
        if r.error_type == "SandboxContainmentError": return CodeReflexTrace(fn_name, False, r.code, r, "containment_error", attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))

    return CodeReflexTrace(fn_name, False, best_res.code, best_res, "unsolved", attempts, round((time.perf_counter() - t0) * 1000.0, 1), tuple(stage_log))
