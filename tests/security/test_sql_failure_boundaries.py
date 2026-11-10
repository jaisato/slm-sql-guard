"""Failure and audit boundaries around guarded SQL execution."""

from unittest.mock import Mock, patch

import psycopg
import pytest

from slm_sql_guard.sql_agent import (
    CatalogValidatingInMemoryExecutor,
    PostgresReadOnlyExecutor,
    SelfHealingSqlAgent,
)
from slm_sql_guard.sql_agent.executor import ReadOnlyExecutionResult


@pytest.mark.parametrize("field", ["prev_hash", "event_hash"])
def test_tampered_security_audit_chain_is_rejected(field: str) -> None:
    agent = SelfHealingSqlAgent()
    result = agent.answer("List employee codes", initial_sql_override="SELECT e FROM employees e")
    assert result.status == "BLOCKED_BY_AST_GUARD"
    assert agent.audit_logger.verify_chain_integrity()

    setattr(agent.audit_logger.events[0], field, "modified")

    assert not agent.audit_logger.verify_chain_integrity()


def test_execution_failure_without_diagnostics_is_not_retried_or_reported_as_success() -> None:
    executor = Mock()
    executor.execute_readonly.return_value = ReadOnlyExecutionResult(
        succeeded=False,
        executed_sql="SELECT id FROM regions",
        statement_timeout_ms=3000,
        latency_ms=0.0,
    )
    result = SelfHealingSqlAgent(executor=executor).answer(
        "List regions", initial_sql_override="SELECT id FROM regions"
    )
    assert result.status == "EXECUTION_FAILED"
    assert result.rows == []
    executor.execute_readonly.assert_called_once()


@pytest.mark.parametrize(
    ("sqlstate", "category"),
    [("57014", "TIMEOUT"), ("42703", "UNDEFINED_COLUMN")],
)
def test_database_failures_keep_the_category_without_inventing_a_repair(
    sqlstate: str, category: str
) -> None:
    class DatabaseError(psycopg.Error):
        pass

    DatabaseError.sqlstate = sqlstate
    with patch("psycopg.connect", side_effect=DatabaseError("query failed")):
        result = PostgresReadOnlyExecutor("postgresql://unused").execute_readonly(
            "SELECT id FROM regions"
        )
    assert result.succeeded is False
    assert result.diagnostic_trace is not None
    assert result.diagnostic_trace.error_category == category
    assert result.diagnostic_trace.suggested_replacement is None


@pytest.mark.parametrize(
    "sql",
    [
        "WITH safe AS (SELECT id FROM regions) SELECT safe.id FROM safe",
        "SELECT * FROM regions",
        "SELECT regions.id FROM regions UNION SELECT countries.id FROM countries",
        "SELECT COUNT(*) AS count, 1 AS constant FROM regions GROUP BY 1 + 0",
    ],
)
def test_simulator_accepts_safe_query_shapes_after_validation(sql: str) -> None:
    result = CatalogValidatingInMemoryExecutor().execute_readonly(sql, max_rows=2)
    assert result.succeeded is True
    assert result.row_count == 2
    assert len(result.rows) == 2
    assert result.diagnostic_trace is None


def test_simulator_rejects_an_unbound_table_alias() -> None:
    result = CatalogValidatingInMemoryExecutor().execute_readonly("SELECT missing.id FROM regions")
    assert result.succeeded is False
    assert result.diagnostic_trace is not None
    assert result.diagnostic_trace.sqlstate == "42P01"
    assert result.diagnostic_trace.offending_identifier == "missing.id"
