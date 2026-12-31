# Depends on: __future__, dataclasses, difflib, re, sqlite3, time, typing, loom.native.silicon_sqlite_schema.
# Provides: Zero-dependency pure-CPU Read-Only SQLite Execution & Self-Repair Co-Processor (`SQLiteExecResult`, `SQLAnalystTrace`, `is_safe_readonly_sql`, `introspect_schema_ddl`, `get_schema_catalog`, `execute_readonly_sql`, `repair_sql_deterministic`, `build_sql_repair_prompt`, `format_sqlite_result`, `run_sqlite_analyst_loop`) for Loom-Core v1.5 + 1.02 MB sql_analyst_v1.
"""Read-only sandboxed SQLite execution & self-repairing data-analyst co-processor (stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import re
import sqlite3
import time
from typing import Any, Callable

from loom.native.silicon_sqlite_schema import resolve_alias_column_error, select_relevant_schema

_FORBIDDEN_KW_RE = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|VACUUM|"
    r"REPLACE|REINDEX|TRIGGER|SAVEPOINT|RELEASE|ROLLBACK|COMMIT|BEGIN|LOAD_EXTENSION)\b",
    re.IGNORECASE,
)
_STR_LITERAL_RE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_NO_SUCH_COL_RE = re.compile(r"no such column:\s*([A-Za-z0-9_.\"`]+)", re.IGNORECASE)
_NO_SUCH_TBL_RE = re.compile(r"no such table:\s*([A-Za-z0-9_.\"`]+)", re.IGNORECASE)
_AMBIG_COL_RE = re.compile(r"ambiguous column name:\s*([A-Za-z0-9_]+)", re.IGNORECASE)


@dataclass(frozen=True)
class SQLiteExecResult:
    """Outcome of a single sandboxed read-only SQLite query execution."""

    ok: bool
    sql: str
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[Any, ...], ...] = ()
    error: str | None = None
    elapsed_ms: float = 0.0
    truncated: bool = False


@dataclass(frozen=True)
class SQLAnalystTrace:
    """Full execution & self-repair trace for one analytical question."""

    question: str
    initial_sql: str
    final_sql: str
    result: SQLiteExecResult
    repaired_by: str = "none"   # "none" | "neural_retry" | "deterministic_schema" | "nocase_retry"
    repair_steps: tuple[dict[str, str], ...] = field(default_factory=tuple)


def extract_clean_sql(raw: str) -> str:
    """Strip markdown fences, leading labels, and trailing commentary from generated SQL."""
    s = raw.strip()
    if "```" in s:
        m = re.search(r"```(?:sql)?\s*(.*?)```", s, re.DOTALL | re.IGNORECASE)
        if m:
            s = m.group(1).strip()
    s = re.sub(r"^(?:SQL\s*:|Query\s*:)\s*", "", s, flags=re.IGNORECASE).strip()
    first_line = s.splitlines()[0].strip() if s else ""
    if ";" in first_line:
        parts = [p.strip() for p in first_line.split(";") if p.strip()]
        if len(parts) == 1:
            return parts[0]
        return first_line
    return first_line


def is_safe_readonly_sql(sql: str) -> tuple[bool, str]:
    """Verify SQL is a single read-only SELECT/WITH statement with zero write/DDL/PRAGMA verbs."""
    s = _BLOCK_COMMENT_RE.sub(" ", sql)
    s = _LINE_COMMENT_RE.sub(" ", s).strip()
    if not s:
        return False, "empty SQL"
    scrubbed = _STR_LITERAL_RE.sub("''", s)
    if ";" in scrubbed.rstrip(";"):
        return False, "multiple SQL statements are forbidden"
    clean = scrubbed.rstrip(";").strip()
    if not re.match(r"^(?:SELECT|WITH)\b", clean, re.IGNORECASE):
        return False, "only read-only SELECT/WITH queries are allowed"
    if m := _FORBIDDEN_KW_RE.search(clean):
        return False, f"forbidden write/DDL keyword: {m.group(0).upper()}"
    return True, "ok"


_ALLOWED_SQL_FUNCS = frozenset({
    "abs", "avg", "char", "coalesce", "count", "date", "datetime", "dense_rank",
    "glob", "group_concat", "hex", "ifnull", "iif", "instr", "json", "json_array_length",
    "json_extract", "json_type", "julianday", "length", "like", "lower", "ltrim",
    "max", "min", "nullif", "printf", "quote", "rank", "replace", "round", "row_number",
    "rtrim", "sign", "strftime", "substr", "substring", "sum", "time", "total", "trim",
    "typeof", "unicode", "unixepoch", "upper",
})


def _readonly_authorizer(action: int, arg1: str | None, arg2: str | None, dbname: str | None, source: str | None) -> int:
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_OK if (arg2 or "").lower() in _ALLOWED_SQL_FUNCS else sqlite3.SQLITE_DENY
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ}
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        allowed.add(sqlite3.SQLITE_RECURSIVE)
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def introspect_schema_ddl(conn: sqlite3.Connection) -> str:
    """Return compact CREATE TABLE statements matching sql_analyst_v1's native schema format."""
    cur = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name"
    )
    ddls = []
    for (ddl,) in cur.fetchall():
        compact = re.sub(r"\s+", " ", ddl.strip())
        ddls.append(compact)
    return "\n".join(ddls)


def get_schema_catalog(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """Return `{table_name: [col1, col2, ...]}` for all user tables in `conn`."""
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    catalog: dict[str, list[str]] = {}
    for tbl in tables:
        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
        catalog[tbl] = cols
    return catalog


def _open_isolated_readonly_conn(conn: sqlite3.Connection) -> sqlite3.Connection:
    """Return a fresh read-only connection with zero caller-registered UDFs."""
    dbs = conn.execute("PRAGMA database_list").fetchall()
    main_file = next((str(r[2]) for r in dbs if r[1] == "main" and r[2]), "")
    if main_file:
        from urllib.parse import quote
        iso = sqlite3.connect(f"file:{quote(main_file, safe='/')}?mode=ro", uri=True)
    else:
        if conn.in_transaction:
            raise sqlite3.OperationalError("uncommitted :memory: transaction cannot be snapshotted; commit first")
        iso = sqlite3.connect(":memory:")
        conn.backup(iso)
    iso.execute("PRAGMA query_only = ON")
    return iso


def execute_readonly_sql(
    conn: sqlite3.Connection, sql: str, *, max_rows: int = 25, max_vm_ops: int = 500_000,
) -> SQLiteExecResult:
    """Execute a read-only SELECT query on an isolated zero-UDF connection with authorizer + VM/length limits."""
    t0, clean_sql = time.perf_counter(), sql.strip().rstrip(";")
    if len(clean_sql) > 4096:
        return SQLiteExecResult(False, clean_sql[:256], error="SecurityError: SQL exceeds 4KB limit", elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3))
    ok_safe, reason = is_safe_readonly_sql(clean_sql)
    if not ok_safe:
        return SQLiteExecResult(False, clean_sql, error=f"SecurityError: {reason}", elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3))
    ops, iso = 0, None
    def _progress() -> int:
        nonlocal ops
        ops += 1000
        return 1 if ops > max_vm_ops else 0
    try:
        iso = _open_isolated_readonly_conn(conn)
        if hasattr(iso, "setlimit"):
            for lim_attr, cap in (("SQLITE_LIMIT_LENGTH", 1_000_000), ("SQLITE_LIMIT_EXPR_DEPTH", 64)):
                lim_id = getattr(sqlite3, lim_attr, None)
                if lim_id is not None:
                    iso.setlimit(lim_id, cap)
        iso.set_authorizer(_readonly_authorizer)
        iso.set_progress_handler(_progress, 1000)
        cur = iso.execute(clean_sql)
        cols = tuple(d[0] for d in (cur.description or ()))
        fetched = cur.fetchmany(max_rows + 1)
        return SQLiteExecResult(
            ok=True, sql=clean_sql, columns=cols, rows=tuple(tuple(r) for r in fetched[:max_rows]),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3), truncated=len(fetched) > max_rows,
        )
    except sqlite3.Error as exc:
        return SQLiteExecResult(
            ok=False, sql=clean_sql, error=f"{type(exc).__name__}: {exc}",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    finally:
        if iso is not None:
            iso.close()


def _referenced_tables(sql: str, catalog: dict[str, list[str]]) -> list[str]:
    low_map = {t.lower(): t for t in catalog}
    found = []
    for m in re.finditer(r"\b(?:FROM|JOIN)\s+[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?", sql, re.IGNORECASE):
        t = low_map.get(m.group(1).lower())
        if t and t not in found:
            found.append(t)
    return found


def repair_sql_deterministic(sql: str, error: str, catalog: dict[str, list[str]]) -> str | None:
    """Deterministic schema-guided SQL repair for alias/column/table typos and ambiguity."""
    if alias_fix := resolve_alias_column_error(sql, error, catalog):
        return alias_fix
    # 1. Convert double-quoted string literals after `=` / `IN` / `LIKE` to single quotes if mistaken as column
    if m := _NO_SUCH_COL_RE.search(error):
        bad = m.group(1).strip("\"`")
        if f'"{bad}"' in sql:
            cand = sql.replace(f'"{bad}"', f"'{bad}'")
            if cand != sql:
                return cand
        bad_leaf = bad.split(".")[-1]
        ref_tbls = _referenced_tables(sql, catalog) or list(catalog.keys())
        pool = [c for t in ref_tbls for c in catalog.get(t, ())]
        # Exact case-insensitive match first, then fuzzy match
        low_pool = {c.lower(): c for c in pool}
        repl = low_pool.get(bad_leaf.lower())
        if repl is None:
            norm_map = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in pool}
            repl = norm_map.get(re.sub(r"[^a-z0-9]", "", bad_leaf.lower()))
        if repl is None:
            matches = difflib.get_close_matches(bad_leaf.lower(), list(low_pool.keys()), n=1, cutoff=0.6)
            if matches:
                repl = low_pool[matches[0]]
        if repl and repl != bad_leaf:
            cand = re.sub(rf"\b{re.escape(bad_leaf)}\b", repl, sql)
            if cand != sql:
                return cand

    if m := _NO_SUCH_TBL_RE.search(error):
        bad_t = m.group(1).strip("\"`")
        low_t = {t.lower(): t for t in catalog}
        repl = low_t.get(bad_t.lower())
        if repl is None:
            matches = difflib.get_close_matches(bad_t.lower(), list(low_t.keys()), n=1, cutoff=0.55)
            if matches:
                repl = low_t[matches[0]]
        if repl and repl != bad_t:
            cand = re.sub(rf"\b{re.escape(bad_t)}\b", repl, sql)
            if cand != sql:
                return cand

    if m := _AMBIG_COL_RE.search(error):
        col = m.group(1)
        ref_tbls = _referenced_tables(sql, catalog)
        owners = [t for t in ref_tbls if any(c.lower() == col.lower() for c in catalog.get(t, ()))]
        if owners:
            qual = f"{owners[0]}.{col}"
            cand = re.sub(rf"(?<![A-Za-z0-9_.])\b{re.escape(col)}\b", qual, sql)
            if cand != sql:
                return cand
    return None


def apply_nocase_equality(sql: str) -> str | None:
    """Append COLLATE NOCASE to `col = 'literal'` comparisons for case-insensitive retry."""
    if "COLLATE NOCASE" in sql.upper():
        return None
    cand = re.sub(r"(=\s*(?:'[^']*'|\"[^\"]*\"))(?!\s*COLLATE\b)", r"\1 COLLATE NOCASE", sql)
    return cand if cand != sql else None


def repair_empty_result_sql(sql: str) -> list[tuple[str, str]]:
    """Candidate live-DB repairs when valid SQL returns 0 rows or NULL."""
    cands: list[tuple[str, str]] = []
    if nc := apply_nocase_equality(sql):
        cands.append(("nocase_retry", nc))
    # Drop trailing hallucinated GROUP BY ... HAVING ... that emptied a valid aggregate query
    m_gb = re.search(r"\s+GROUP\s+BY\b.*?\bHAVING\b.*$", sql, re.IGNORECASE)
    if m_gb and re.match(r"^\s*SELECT\s+(?:COUNT|SUM|AVG|MIN|MAX)\s*\(", sql, re.IGNORECASE):
        cands.append(("empty_result_repair", sql[: m_gb.start()].strip()))
    # Drop hallucinated BETWEEN a AND b on an aggregate query returning NULL
    m_btw = re.search(r"\s+WHERE\s+[A-Za-z0-9_.]+\s+BETWEEN\s+\d+\s+AND\s+\d+\s*$", sql, re.IGNORECASE)
    if m_btw and re.match(r"^\s*SELECT\s+(?:COUNT|SUM|AVG|MIN|MAX)\s*\(", sql, re.IGNORECASE):
        cands.append(("empty_result_repair", sql[: m_btw.start()].strip()))
    return cands


def build_sql_prompt(schema_ddl: str, question: str) -> str:
    return f"Schema:\n{schema_ddl}\nQuestion: {question}\nSQL:"


def build_sql_repair_prompt(schema_ddl: str, question: str, failed_sql: str, error: str, catalog: dict[str, list[str]]) -> str:
    cols_hint = "; ".join(f"{t}({', '.join(cs)})" for t, cs in catalog.items())
    return (
        f"Schema:\n{schema_ddl}\n"
        f"Columns: {cols_hint}\n"
        f"Question: {question}\n"
        f"Previous SQL failed: {failed_sql}\n"
        f"SQLite error: {error}\n"
        f"Corrected SQL:"
    )


def format_sqlite_result(res: SQLiteExecResult, *, max_display_rows: int = 8) -> str:
    """Render SQLite rows concisely (scalar for 1x1, compact table for multi-row)."""
    if not res.ok:
        return f"SQLite Error: {res.error}"
    if not res.rows:
        return "(0 rows)"
    if len(res.rows) == 1 and len(res.rows[0]) == 1:
        val = res.rows[0][0]
        return "NULL" if val is None else (f"{val:.4g}" if isinstance(val, float) else str(val))
    lines = [" | ".join(res.columns)]
    for row in res.rows[:max_display_rows]:
        fmt = [("NULL" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))) for v in row]
        lines.append(" | ".join(fmt))
    if len(res.rows) > max_display_rows or res.truncated:
        lines.append(f"... ({len(res.rows)}{'+' if res.truncated else ''} rows)")
    return "\n".join(lines)


def run_sqlite_analyst_loop(
    conn: sqlite3.Connection,
    question: str,
    generate_fn: Callable[[str], str],
    *,
    max_neural_repairs: int = 1,
    use_schema_linker: bool = True,
    allow_deterministic_repair: bool = True,
    allow_nocase_retry: bool = True,
) -> SQLAnalystTrace:
    """End-to-end schema-linked SQL generation -> read-only SQLite execution -> self-repair loop."""
    if use_schema_linker:
        schema_ddl, _, _ = select_relevant_schema(conn, question)
    else:
        schema_ddl = introspect_schema_ddl(conn)
    catalog = get_schema_catalog(conn)
    prompt = build_sql_prompt(schema_ddl, question)
    initial_sql = extract_clean_sql(generate_fn(prompt))
    cur_sql = initial_sql
    res = execute_readonly_sql(conn, cur_sql)
    steps: list[dict[str, str]] = []
    repaired_by = "none"

    # 1. Chained deterministic schema/alias/quoting repairs (up to 3 steps, <0.2ms)
    if allow_deterministic_repair:
        for _ in range(3):
            if res.ok or not res.error or res.error.startswith("SecurityError"):
                break
            det_sql = repair_sql_deterministic(cur_sql, res.error, catalog)
            if det_sql is None or det_sql == cur_sql:
                break
            steps.append({"stage": "deterministic_schema", "prev_sql": cur_sql, "error": res.error, "next_sql": det_sql})
            cur_sql = det_sql
            res = execute_readonly_sql(conn, cur_sql)
            if res.ok:
                repaired_by = "deterministic_schema"
                break

    # 2. Neural error-feedback self-repair loop (feeds exact SQLite error back to v1.5 + sql_analyst_v1)
    for attempt in range(max_neural_repairs):
        if res.ok or (res.error and res.error.startswith("SecurityError")):
            break
        rep_prompt = build_sql_repair_prompt(schema_ddl, question, cur_sql, res.error or "unknown error", catalog)
        next_sql = extract_clean_sql(generate_fn(rep_prompt))
        steps.append({"stage": f"neural_retry_{attempt+1}", "prev_sql": cur_sql, "error": res.error or "", "next_sql": next_sql})
        if not next_sql or next_sql == cur_sql:
            break
        next_res = execute_readonly_sql(conn, next_sql)
        if not next_res.ok and allow_deterministic_repair and next_res.error:
            for _ in range(2):
                det2 = repair_sql_deterministic(next_sql, next_res.error or "", catalog)
                if det2 is None or det2 == next_sql:
                    break
                next_sql = det2
                next_res = execute_readonly_sql(conn, next_sql)
                if next_res.ok:
                    break
        cur_sql, res = next_sql, next_res
        if res.ok:
            repaired_by = "neural_retry"
            break

    # 3. Live-DB empty-result / case-insensitive retry when query succeeded with 0 rows or (NULL,)
    is_empty = res.ok and (not res.rows or (len(res.rows) == 1 and all(v is None or v == 0 for v in res.rows[0])))
    if is_empty and allow_nocase_retry:
        for tag, cand_sql in repair_empty_result_sql(cur_sql):
            c_res = execute_readonly_sql(conn, cand_sql)
            has_signal = c_res.ok and c_res.rows and not (len(c_res.rows) == 1 and all(v is None or v == 0 for v in c_res.rows[0]))
            if has_signal:
                steps.append({"stage": tag, "prev_sql": cur_sql, "error": "empty_result", "next_sql": cand_sql})
                cur_sql, res = cand_sql, c_res
                if repaired_by == "none":
                    repaired_by = tag
                break

    return SQLAnalystTrace(
        question=question,
        initial_sql=initial_sql,
        final_sql=cur_sql,
        result=res,
        repaired_by=repaired_by,
        repair_steps=tuple(steps),
    )
