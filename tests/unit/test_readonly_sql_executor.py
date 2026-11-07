"""Unit tests for the Read-Only SQL executor and PostgreSQL SQLSTATE diagnostic traces."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import psycopg

from slm_sql_guard.sql_agent import (
    CatalogValidatingInMemoryExecutor,
    PostgresReadOnlyExecutor,
)


def test_in_memory_executor_executes_valid_join_query() -> None:
    executor = CatalogValidatingInMemoryExecutor()
    sql = (
        "SELECT d.department_name, COUNT(*) AS headcount, SUM(c.annual_budget_eur) AS budget "
        "FROM employees e "
        "JOIN departments d ON e.department_id = d.id "
        "JOIN cost_centers c ON d.cost_center_id = c.id "
        "GROUP BY d.department_name LIMIT 10"
    )
    res = executor.execute_readonly(sql, statement_timeout_ms=2500, max_rows=5)
    assert res.succeeded is True
    assert res.read_only_enforced is True
    assert res.statement_timeout_ms == 2500
    assert res.row_count == 3
    assert res.columns == ["department_name", "headcount", "budget"]
    assert res.diagnostic_trace is None


def test_in_memory_executor_detects_undefined_column_42703() -> None:
    executor = CatalogValidatingInMemoryExecutor()
    # 'emp_code' does not exist on employees; the actual column is 'employee_code'
    bad_sql = "SELECT e.emp_code FROM employees e LIMIT 10"
    res = executor.execute_readonly(bad_sql)
    assert res.succeeded is False
    assert res.diagnostic_trace is not None
    assert res.diagnostic_trace.sqlstate == "42703"
    assert res.diagnostic_trace.error_category == "UNDEFINED_COLUMN"
    assert res.diagnostic_trace.offending_identifier == "e.emp_code"
    assert res.diagnostic_trace.suggested_replacement == "e.employee_code"

    # Unqualified non-existent column
    bad_unqual = "SELECT total_eur_amount FROM invoices LIMIT 10"
    res2 = executor.execute_readonly(bad_unqual)
    assert res2.succeeded is False
    assert res2.diagnostic_trace is not None
    assert res2.diagnostic_trace.sqlstate == "42703"
    assert res2.diagnostic_trace.suggested_replacement == "total_eur"


def test_in_memory_executor_detects_ambiguous_column_42702() -> None:
    executor = CatalogValidatingInMemoryExecutor()
    # 'id' exists on both employees and departments without table qualifier
    amb_sql = (
        "SELECT id, department_name FROM employees e JOIN departments d ON e.department_id = d.id"
    )
    res = executor.execute_readonly(amb_sql)
    assert res.succeeded is False
    assert res.diagnostic_trace is not None
    assert res.diagnostic_trace.sqlstate == "42702"
    assert res.diagnostic_trace.error_category == "AMBIGUOUS_COLUMN"
    assert res.diagnostic_trace.offending_identifier == "id"
    assert res.diagnostic_trace.suggested_replacement == "e.id"


def test_in_memory_executor_detects_grouping_error_42803() -> None:
    executor = CatalogValidatingInMemoryExecutor()
    # department_name is projected alongside COUNT(*) without GROUP BY
    grp_sql = "SELECT d.department_name, COUNT(*) AS cnt FROM departments d"
    res = executor.execute_readonly(grp_sql)
    assert res.succeeded is False
    assert res.diagnostic_trace is not None
    assert res.diagnostic_trace.sqlstate == "42803"
    assert res.diagnostic_trace.error_category == "GROUPING_ERROR"
    assert res.diagnostic_trace.offending_identifier == "d.department_name"


def test_postgres_readonly_executor_enforces_read_only_and_handles_psycopg_errors() -> None:
    fake_cursor = MagicMock()
    col_desc = MagicMock()
    col_desc.name = "region_name"
    fake_cursor.description = [col_desc]
    fake_cursor.fetchmany.return_value = [("Europe",)]

    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.cursor.return_value.__enter__.return_value = fake_cursor

    with patch("psycopg.connect", return_value=fake_conn):
        pg_exec = PostgresReadOnlyExecutor("postgresql://slm_readonly:x@localhost:5432/db")
        ok_res = pg_exec.execute_readonly(
            "SELECT region_name FROM regions", statement_timeout_ms=1500
        )
        assert ok_res.succeeded is True
        assert ok_res.rows == [{"region_name": "Europe"}]
        executed_calls = [c.args[0] for c in fake_cursor.execute.call_args_list]
        assert "SET LOCAL TRANSACTION READ ONLY;" in executed_calls
        assert "SET LOCAL statement_timeout = 1500;" in executed_calls
        fake_conn.rollback.assert_called_once()

    class FakePgError(psycopg.Error):
        sqlstate = "42703"

        @property
        def diag(self) -> Any:
            d = MagicMock()
            d.message_primary = 'column "bad_col" does not exist'
            d.message_hint = 'Perhaps you meant "region_name".'
            return d

    with patch("psycopg.connect", side_effect=FakePgError("column does not exist")):
        pg_exec = PostgresReadOnlyExecutor("postgresql://slm_readonly:x@localhost:5432/db")
        err_res = pg_exec.execute_readonly("SELECT bad_col FROM regions")
        assert err_res.succeeded is False
        assert err_res.diagnostic_trace is not None
        assert err_res.diagnostic_trace.sqlstate == "42703"
        assert err_res.diagnostic_trace.error_category == "UNDEFINED_COLUMN"
