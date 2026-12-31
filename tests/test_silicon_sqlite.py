# Depends on: __future__, sqlite3, unittest, loom.native.silicon_sqlite.
# Provides: Unit tests for Read-Only SQLite Execution & Self-Repair Co-Processor (authorizer security, schema introspection, deterministic typo/ambiguity/quoting repair, COLLATE NOCASE retry, and neural error-feedback self-repair loop).
"""Unit tests for loom.native.silicon_sqlite."""

from __future__ import annotations

import sqlite3
import unittest

from loom.native.silicon_sqlite import (
    execute_readonly_sql,
    format_sqlite_result,
    get_schema_catalog,
    introspect_schema_ddl,
    is_safe_readonly_sql,
    repair_sql_deterministic,
    run_sqlite_analyst_loop,
)


def _make_demo_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE departments (dept_id INTEGER PRIMARY KEY, name TEXT, budget REAL);
        CREATE TABLE employees (emp_id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER, salary INTEGER);
        INSERT INTO departments VALUES (1, 'Engineering', 500.0), (2, 'Research', 350.0);
        INSERT INTO employees VALUES
            (10, 'Alice', 1, 180000),
            (11, 'Bob', 1, 150000),
            (12, 'Cara', 2, 165000);
        """
    )
    return conn


class SiliconSQLiteTests(unittest.TestCase):
    def _db(self) -> sqlite3.Connection:
        conn = _make_demo_db()
        self.addCleanup(conn.close)
        return conn

    def test_readonly_security_blocks_writes_and_injection(self) -> None:
        conn = self._db()
        bad_queries = [
            "DROP TABLE employees",
            "DELETE FROM employees WHERE emp_id = 10",
            "INSERT INTO departments VALUES (9, 'Evil', 0)",
            "UPDATE employees SET salary = 0",
            "PRAGMA table_info(employees)",
            "ATTACH DATABASE ':memory:' AS hack",
            "SELECT * FROM employees; DROP TABLE employees",
        ]
        for q in bad_queries:
            ok, _ = is_safe_readonly_sql(q)
            self.assertFalse(ok, msg=f"Should reject: {q}")
            res = execute_readonly_sql(conn, q)
            self.assertFalse(res.ok)
            self.assertIn("SecurityError", res.error or "")
        # Verify rows completely untouched
        chk = execute_readonly_sql(conn, "SELECT COUNT(*) FROM employees")
        self.assertTrue(chk.ok)
        self.assertEqual(chk.rows, ((3,),))

    def test_introspection_and_execution(self) -> None:
        conn = self._db()
        ddl = introspect_schema_ddl(conn)
        self.assertIn("CREATE TABLE departments", ddl)
        self.assertIn("CREATE TABLE employees", ddl)
        cat = get_schema_catalog(conn)
        self.assertEqual(cat["departments"], ["dept_id", "name", "budget"])
        res = execute_readonly_sql(conn, "SELECT MAX(salary) FROM employees")
        self.assertTrue(res.ok)
        self.assertEqual(format_sqlite_result(res), "180000")

    def test_deterministic_schema_and_nocase_repair(self) -> None:
        conn = self._db()
        cat = get_schema_catalog(conn)
        # Typo column name: salry -> salary
        bad_sql = "SELECT MAX(salry) FROM employees"
        r0 = execute_readonly_sql(conn, bad_sql)
        self.assertFalse(r0.ok)
        fixed = repair_sql_deterministic(bad_sql, r0.error or "", cat)
        self.assertEqual(fixed, "SELECT MAX(salary) FROM employees")

        # Ambiguous column name in JOIN
        ambig = "SELECT name FROM employees JOIN departments ON employees.dept_id = departments.dept_id"
        r_amb = execute_readonly_sql(conn, ambig)
        self.assertFalse(r_amb.ok)
        fixed_amb = repair_sql_deterministic(ambig, r_amb.error or "", cat)
        self.assertIsNotNone(fixed_amb)
        self.assertTrue(execute_readonly_sql(conn, fixed_amb or "").ok)

        # End-to-end loop with lowercase string literal -> explicit opt-in COLLATE NOCASE retry
        trace = run_sqlite_analyst_loop(
            conn,
            "What is the budget of Engineering?",
            lambda _p: 'SELECT budget FROM departments WHERE name = "engineering"',
            allow_nocase_retry=True,
        )
        self.assertTrue(trace.result.ok)
        self.assertEqual(trace.result.rows, ((500.0,),))
        self.assertIn(trace.repaired_by, ("deterministic_schema", "nocase_retry"))

    def test_neural_error_feedback_self_repair_loop(self) -> None:
        conn = self._db()
        calls = {"n": 0}

        def fake_model(prompt: str) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                return "SELECT bogus_completely_wrong_xyz FROM employees"
            self.assertIn("SQLite error:", prompt)
            return "SELECT COUNT(*) FROM employees WHERE salary > 160000"

        trace = run_sqlite_analyst_loop(conn, "Count employees with salary > 160000", fake_model)
        self.assertEqual(calls["n"], 2)
        self.assertTrue(trace.result.ok)
        self.assertEqual(trace.result.rows, ((2,),))
        self.assertEqual(trace.repaired_by, "neural_retry")

    def test_live_cell_grounding_schema_linker_and_alias_repair(self) -> None:
        from loom.native.silicon_sqlite_schema import resolve_alias_column_error, select_relevant_schema

        conn = self._db()
        ddl, pruned, meta = select_relevant_schema(conn, "What is the budget of Engineering?")
        self.assertEqual(meta["chosen_tables"], ["departments"])
        self.assertIn("budget", pruned["departments"])
        self.assertIn("name", pruned["departments"])
        self.assertNotIn("employees", ddl)

        bad_alias = "SELECT AVG(T2.salary) FROM employees AS T1 JOIN departments AS T2 ON T1.dept_id = T2.dept_id"
        fixed = resolve_alias_column_error(bad_alias, "OperationalError: no such column: T2.salary", get_schema_catalog(conn))
        self.assertEqual(fixed, "SELECT AVG(T1.salary) FROM employees AS T1 JOIN departments AS T2 ON T1.dept_id = T2.dept_id")


if __name__ == "__main__":
    unittest.main()
