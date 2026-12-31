# Depends on: __future__, re, sqlite3, typing.
# Provides: Pure-CPU Live Cell-Value Grounding & Schema Linker (`select_relevant_schema`, `resolve_alias_column_error`) for `loom.native.silicon_sqlite`: inspects live SQLite tables/values in <1ms to prune distractor tables/columns and link foreign-key bridges before neural SQL generation.
"""Pure-CPU live cell-value grounding, schema linking, and alias-column repair for SQLite."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

_STOPWORDS = frozenset({
    "what", "which", "who", "where", "when", "how", "many", "much", "show", "list",
    "find", "give", "tell", "get", "the", "a", "an", "of", "in", "on", "at", "to",
    "for", "from", "by", "with", "about", "all", "each", "every", "are", "is", "was",
    "were", "be", "been", "has", "have", "had", "do", "does", "did", "that", "this",
    "their", "than", "more", "less", "most", "least", "equal", "greater", "higher",
    "lower", "highest", "lowest", "average", "total", "number", "combined", "among",
    "into", "after", "before", "between", "and", "or", "not", "who", "work", "written",
})

_SYNONYMS: dict[str, tuple[str, ...]] = {
    "expensive": ("price", "cost"),
    "cost": ("price", "budget"),
    "cheap": ("price", "cost"),
    "earliest": ("year", "date"),
    "oldest": ("year", "age"),
    "latest": ("year", "date"),
    "newest": ("year", "date"),
    "publication": ("year",),
    "published": ("year",),
    "paid": ("salary",),
    "earn": ("salary",),
    "earning": ("salary",),
    "pay": ("salary",),
    "catalog": ("books", "book"),
    "received": ("grade",),
}


def _stem(word: str) -> str:
    w = word.lower().strip()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _question_terms(question: str) -> tuple[set[str], set[str]]:
    raw_toks = re.findall(r"[A-Za-z0-9_]+", question)
    words = {t.lower() for t in raw_toks if t.lower() not in _STOPWORDS and len(t) >= 2}
    stems = {_stem(w) for w in words}
    for w in list(words):
        for syn in _SYNONYMS.get(w, ()):
            stems.add(_stem(syn))
            words.add(syn)
    return words, stems


def _identifier_parts(ident: str) -> set[str]:
    parts = [p.lower() for p in re.split(r"[^A-Za-z0-9]+", ident) if p]
    return set(parts) | {_stem(p) for p in parts}


def _quote_ident(ident: str) -> str:
    return '"' + str(ident).replace('"', '""') + '"'


def _match_live_cell_values(
    conn: sqlite3.Connection,
    catalog: dict[str, list[tuple[str, str]]],
    question: str,
    *,
    max_vm_ops: int = 200_000,
) -> dict[str, set[str]]:
    """Scan small text/varchar columns via a bounded read-only query to ground literals in `question`."""
    q_low = question.lower()
    hits: dict[str, set[str]] = {}
    ops = [0]

    def _progress() -> int:
        ops[0] += 1000
        return 1 if ops[0] > max_vm_ops else 0

    conn.set_progress_handler(_progress, 1000)
    try:
        for tbl, col_infos in catalog.items():
            qtbl = _quote_ident(tbl)
            for col, ctype in col_infos:
                ct = (ctype or "").upper()
                if not any(k in ct for k in ("CHAR", "TEXT", "STR", "CLOB")):
                    continue
                qcol = _quote_ident(col)
                try:
                    vals = conn.execute(f"SELECT DISTINCT {qcol} FROM {qtbl} WHERE {qcol} IS NOT NULL LIMIT 60").fetchall()
                except sqlite3.Error:
                    continue
                for (v,) in vals:
                    if not isinstance(v, str):
                        continue
                    vs = v.strip()
                    if not vs or len(vs) > 40:
                        continue
                    if len(vs) == 1:
                        if re.search(rf"\b(?:{re.escape(col.lower())})\s+{re.escape(vs.lower())}\b", q_low):
                            hits.setdefault(tbl, set()).add(col)
                    elif re.search(rf"\b{re.escape(vs.lower())}\b", q_low):
                        hits.setdefault(tbl, set()).add(col)
    finally:
        conn.set_progress_handler(None, 0)
    return hits


def select_relevant_schema(
    conn: sqlite3.Connection,
    question: str,
    *,
    max_tables: int = 2,
) -> tuple[str, dict[str, list[str]], dict[str, Any]]:
    """Prune distractor tables & columns via live cell-value grounding + lexical/FK linking (<1ms)."""
    tbls = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    full_info: dict[str, list[tuple[str, str]]] = {}
    for t in tbls:
        info = conn.execute(f"PRAGMA table_info({_quote_ident(t)})").fetchall()
        full_info[t] = [(r[1], (r[2] or "").upper()) for r in info]

    words, stems = _question_terms(question)
    val_hits = _match_live_cell_values(conn, full_info, question)

    tbl_scores: dict[str, float] = {}
    col_hits: dict[str, set[str]] = {t: set(val_hits.get(t, set())) for t in tbls}

    for t in tbls:
        t_parts = _identifier_parts(t)
        score = 3.0 * len(t_parts & stems)
        if t in val_hits:
            score += 4.0 * len(val_hits[t])
        for col, _ in full_info[t]:
            c_parts = _identifier_parts(col)
            is_id_col = col.lower() == "id" or col.lower().endswith("_id")
            if col.lower() in words:
                score += 3.5
                col_hits[t].add(col)
            elif not is_id_col and (c_parts - {"id"}) & stems:
                score += 2.5
                col_hits[t].add(col)
        tbl_scores[t] = score

    # Pick tables that actually carry signal (1 table if one dominates, 2 if multi-table question)
    ranked = sorted(tbls, key=lambda t: (-tbl_scores[t], t))
    chosen: list[str] = []
    if ranked and tbl_scores[ranked[0]] > 0:
        chosen.append(ranked[0])
        for cand in ranked[1:max_tables]:
            # Add second table only if it has a matched column or live cell value not covered by chosen[0]
            has_new_signal = bool(val_hits.get(cand)) or (
                tbl_scores[cand] >= 3.0 and bool(col_hits[cand] - col_hits[chosen[0]])
            )
            if has_new_signal:
                chosen.append(cand)
    else:
        chosen = ranked[:max_tables]

    # When 2 tables are chosen, always include their shared FK join column(s)!
    if len(chosen) >= 2:
        col_sets = {t: {c for c, _ in full_info[t]} for t in chosen}
        shared = set.intersection(*(col_sets[t] for t in chosen))
        for t in chosen:
            col_hits[t] |= shared

    # Build compact CREATE TABLE statements with only relevant columns (fallback to all cols if none hit)
    ddl_lines: list[str] = []
    pruned_catalog: dict[str, list[str]] = {}
    for t in chosen:
        keep = [
            (c, ct) for c, ct in full_info[t]
            if (not col_hits[t]) or (c in col_hits[t])
        ]
        # Ensure at least one column exists
        if not keep:
            keep = full_info[t]
        pruned_catalog[t] = [c for c, _ in keep]
        fmt_id = lambda s: s if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s) else _quote_ident(s)
        cols_ddl = ", ".join(f"{fmt_id(c)} {ct}" if ct else fmt_id(c) for c, ct in keep)
        ddl_lines.append(f"CREATE TABLE {fmt_id(t)} ({cols_ddl})")

    meta = {
        "chosen_tables": chosen,
        "val_hits": {k: sorted(v) for k, v in val_hits.items()},
        "pruned_catalog": pruned_catalog,
    }
    return "\n".join(ddl_lines), pruned_catalog, meta


def resolve_alias_column_error(sql: str, error: str, catalog: dict[str, list[str]]) -> str | None:
    """Fix `no such column: T2.salary` -> `T1.salary` when `salary` belongs to another aliased table in SQL."""
    m = re.search(r"no such column:\s*([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)", error, re.IGNORECASE)
    if not m:
        return None
    bad_alias, col = m.group(1), m.group(2)
    # Extract `FROM/JOIN table [AS] alias`
    alias_map: dict[str, str] = {}
    low_cat = {t.lower(): t for t in catalog}
    for am in re.finditer(r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*))?", sql, re.IGNORECASE):
        tbl = low_cat.get(am.group(1).lower())
        if tbl:
            al = am.group(2) or tbl
            if al.upper() not in ("ON", "WHERE", "GROUP", "ORDER", "JOIN", "INNER", "LEFT", "LIMIT"):
                alias_map[al] = tbl
            else:
                alias_map[tbl] = tbl
    # Find another alias whose table actually owns `col`
    for al, tbl in alias_map.items():
        if al.lower() == bad_alias.lower():
            continue
        for real_col in catalog.get(tbl, ()):
            if real_col.lower() == col.lower():
                cand = re.sub(rf"\b{re.escape(bad_alias)}\.{re.escape(col)}\b", f"{al}.{real_col}", sql)
                if cand != sql:
                    return cand
    return None
