"""Live PostgreSQL 17 integration tests: 50 tables, READ ONLY tx, and 1-iter Self-Healing."""

from __future__ import annotations

import os

import psycopg
import pytest

from slm_sql_guard.sql_agent import (
    PostgresReadOnlyExecutor,
    SelfHealingSqlAgent,
    build_50_table_catalog,
)


@pytest.fixture(scope="module")
def live_postgres_dsns() -> tuple[str, str]:
    """Provision the 50-table schema + seed data + slm_readonly role on a live PostgreSQL 17 DB."""
    admin_dsn = os.environ.get(
        "SLM_TEST_POSTGRES_ADMIN_DSN",
        "postgresql://postgres:postgres@localhost:5432/enterprise_50",
    )
    readonly_dsn = os.environ.get(
        "SLM_TEST_POSTGRES_READONLY_DSN",
        "postgresql://slm_readonly:slm_readonly@localhost:5432/enterprise_50",
    )
    catalog = build_50_table_catalog()
    with psycopg.connect(admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(catalog.render_postgres_ddl(include_readonly_role=True))
        cur.execute(catalog.render_seed_sql(rows_per_table=3))
    return admin_dsn, readonly_dsn


@pytest.mark.integration
def test_live_postgres_17_provisions_all_50_corporate_tables(
    live_postgres_dsns: tuple[str, str],
) -> None:
    admin_dsn, readonly_dsn = live_postgres_dsns
    with psycopg.connect(admin_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_type = 'BASE TABLE';"
        )
        row = cur.fetchone()
        assert row is not None
        assert int(row[0]) == 50

    executor = PostgresReadOnlyExecutor(readonly_dsn)
    res = executor.execute_readonly("SELECT region_code, region_name FROM regions ORDER BY id;")
    assert res.succeeded is True
    assert res.read_only_enforced is True
    assert res.row_count == 3


@pytest.mark.integration
def test_live_postgres_17_enforces_read_only_transaction_and_role_grants(
    live_postgres_dsns: tuple[str, str],
) -> None:
    _, readonly_dsn = live_postgres_dsns
    executor = PostgresReadOnlyExecutor(readonly_dsn)

    # Even bypassing AST guard, PostgreSQL 17 blocks writes via READ ONLY tx / role grants
    write_attempt = executor.execute_readonly(
        "INSERT INTO regions (id, region_code, region_name) VALUES (99, 'XX', 'Blocked');"
    )
    assert write_attempt.succeeded is False
    assert write_attempt.diagnostic_trace is not None
    # SQLSTATE 25006 = read_only_sql_transaction or 42501 = insufficient_privilege
    assert write_attempt.diagnostic_trace.sqlstate in ("25006", "42501")


@pytest.mark.integration
def test_live_postgres_17_autonomous_self_healing_42703_and_42702(
    live_postgres_dsns: tuple[str, str],
) -> None:
    _, readonly_dsn = live_postgres_dsns
    catalog = build_50_table_catalog()
    agent = SelfHealingSqlAgent(
        catalog=catalog,
        executor=PostgresReadOnlyExecutor(readonly_dsn),
    )

    # 1. Real PostgreSQL 17 SQLSTATE 42703 (UndefinedColumn: e.emp_code -> e.employee_code)
    heal_42703 = agent.answer(
        "Listar códigos de empleados y estado laboral",
        initial_sql_override="SELECT e.emp_code, e.employment_status FROM employees e",
    )
    assert heal_42703.status == "HEALED_SUCCESS"
    assert heal_42703.healed_in_one_iteration is True
    assert len(heal_42703.rows) == 3
    assert heal_42703.attempts[0].execution_result is not None
    assert heal_42703.attempts[0].execution_result.diagnostic_trace is not None
    assert heal_42703.attempts[0].execution_result.diagnostic_trace.sqlstate == "42703"

    # 2. Real PostgreSQL 17 SQLSTATE 42702 (AmbiguousColumn: id -> e.id)
    heal_42702 = agent.answer(
        "Empleados y su nombre de departamento",
        initial_sql_override=(
            "SELECT id, d.department_name FROM employees e "
            "JOIN departments d ON e.department_id = d.id"
        ),
    )
    assert heal_42702.status == "HEALED_SUCCESS"
    assert heal_42702.healed_in_one_iteration is True
    assert len(heal_42702.rows) == 3

    # 3. Real PostgreSQL 17 SQLSTATE 42803 (GroupingError -> injects GROUP BY)
    heal_42803 = agent.answer(
        "Conteo por departamento",
        initial_sql_override="SELECT d.department_name, COUNT(*) AS total FROM departments d",
    )
    assert heal_42803.status == "HEALED_SUCCESS"
    assert heal_42803.healed_in_one_iteration is True
    assert len(heal_42803.rows) >= 1
    assert agent.audit_logger.verify_chain_integrity() is True
