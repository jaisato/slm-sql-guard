"""PostgreSQL column precedence and parenthesized JOIN privacy regressions."""

from unittest.mock import Mock

import pytest

from slm_sql_guard.sql_agent import SelfHealingSqlAgent, SqlGuardrailEngine


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT j FROM (employees e JOIN regions r ON true) j",
        "SELECT row_to_json(j) FROM (employees e JOIN regions r ON true) j",
        "SELECT j.* FROM (employees e JOIN regions r ON true) j",
        "SELECT j.national_id FROM (employees e JOIN regions r ON true) j",
        "SELECT j FROM ((employees e JOIN regions r ON true) x JOIN countries c ON true) j",
        "SELECT j FROM ((regions r JOIN countries c ON true) x JOIN employees e ON true) j",
        "SELECT j FROM (regions r JOIN (countries c JOIN employees e ON true) x ON true) j",
        "SELECT hidden FROM (employees e JOIN regions r ON true) j(a,b,c,d,e,f,g,hidden)",
        "WITH unused AS (SELECT id AS e FROM regions) SELECT e FROM employees e",
        "SELECT (WITH e AS (SELECT 1) SELECT row_to_json(e.*)) FROM employees e",
        "SELECT (WITH e AS (SELECT 1) SELECT row_to_json(e)) FROM employees e",
    ],
)
def test_join_row_or_unused_cte_cannot_hide_pii(sql: str) -> None:
    guard = SqlGuardrailEngine().validate_sql_ast(sql)
    assert not guard.allowed
    assert any("national_id" in column for column in guard.blocked_pii_columns)

    executor = Mock()
    answer = SelfHealingSqlAgent(executor=executor).answer(
        "List employee codes", initial_sql_override=sql
    )
    assert answer.status == "BLOCKED_BY_AST_GUARD"
    executor.execute_readonly.assert_not_called()


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT id FROM employees id",
        "SELECT employee_code FROM employees employee_code",
        "SELECT to_jsonb(employee_code) FROM employees employee_code",
        "SELECT j.employee_code FROM (employees e JOIN regions r ON true) j",
        "SELECT row_to_json(j) FROM (regions r JOIN countries c ON true) j",
        "SELECT j.* FROM (regions r JOIN countries c ON true) j",
        "SELECT j FROM ((regions r JOIN countries c ON true) x JOIN regions r2 ON true) j",
        "SELECT code FROM (regions r JOIN countries c ON true) j(code)",
        "SELECT (SELECT id) FROM employees id",
        "SELECT (WITH e AS (SELECT 1 AS id) SELECT row_to_json(e) FROM e) FROM employees outer_e",
        "WITH x(e) AS (SELECT employee_code FROM employees) "
        "SELECT e FROM x JOIN employees e ON true",
        "SELECT e FROM (SELECT employee_code AS e FROM employees) x JOIN employees e ON true",
        "WITH x AS (SELECT employee_code AS e FROM employees), y AS (SELECT x.* FROM x) "
        "SELECT e FROM y JOIN employees e ON true",
    ],
)
def test_safe_columns_take_precedence_over_whole_row_aliases(sql: str) -> None:
    result = SqlGuardrailEngine().validate_sql_ast(sql)
    assert result.allowed, result.violation_message
