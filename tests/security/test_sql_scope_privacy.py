"""Whole-row and lexical-scope regressions for PostgreSQL privacy validation."""

from unittest.mock import Mock

import pytest

from slm_sql_guard.sql_agent import SelfHealingSqlAgent, SqlGuardrailEngine

PII_QUERIES = [
    "SELECT e FROM employees e",
    "SELECT employees FROM employees",
    "SELECT row_to_json(e) FROM employees e",
    "SELECT to_jsonb(e) FROM employees e",
    "SELECT json_agg(e) FROM employees e",
    "WITH employees AS (SELECT 1 AS id) SELECT e.* FROM public.employees e",
    "WITH employees AS (SELECT * FROM employees) SELECT * FROM employees",
    "SELECT e.national_id FROM employees e WHERE EXISTS (SELECT 1 FROM regions e)",
    "SELECT e.* FROM employees e WHERE EXISTS (SELECT 1 FROM regions e)",
    "SELECT (SELECT row_to_json(e)) FROM employees e",
    "SELECT hidden FROM employees AS e(a, b, c, d, e, f, g, hidden)",
]


@pytest.mark.parametrize("sql", PII_QUERIES)
def test_composite_rows_and_alias_shadowing_cannot_bypass_pii(sql: str) -> None:
    result = SqlGuardrailEngine().validate_sql_ast(sql)

    assert result.allowed is False
    assert result.violation_code in {"GDPR_PII_COLUMN_ACCESS", "SELECT_STAR_ON_PII_TABLE"}
    assert any("national_id" in column for column in result.blocked_pii_columns)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT row_to_json(r) FROM regions r",
        "SELECT COUNT(*) FROM employees",
        "WITH employees AS (SELECT id FROM public.employees) SELECT e.* FROM employees e",
        "SELECT e FROM (SELECT employee_code FROM employees) e",
        "SELECT e.employee_code FROM employees e WHERE EXISTS (SELECT 1 FROM regions e)",
        "SELECT region FROM regions AS r(region, code, name)",
    ],
)
def test_safe_composites_projections_and_scoped_aliases_remain_usable(sql: str) -> None:
    result = SqlGuardrailEngine().validate_sql_ast(sql)

    assert result.allowed is True
    assert result.sanitized_sql is not None
    assert "LIMIT 500" in result.sanitized_sql


@pytest.mark.parametrize("sql", PII_QUERIES)
def test_agent_blocks_pii_before_the_executor_is_called(sql: str) -> None:
    executor = Mock()
    agent = SelfHealingSqlAgent(executor=executor)

    result = agent.answer("List employee codes", initial_sql_override=sql)

    assert result.status == "BLOCKED_BY_AST_GUARD"
    assert result.rows == []
    executor.execute_readonly.assert_not_called()
