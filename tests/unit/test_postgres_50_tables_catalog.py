"""Unit tests for the 50-table corporate PostgreSQL 17 catalog and GDPR PII annotations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import sqlglot

from slm_sql_guard.cli import main
from slm_sql_guard.sql_agent import build_50_table_catalog


def test_catalog_has_exact_50_tables_across_6_domains() -> None:
    catalog = build_50_table_catalog()
    assert len(catalog.tables) == 50

    domains = {t.domain for t in catalog.tables}
    assert domains == {"organization", "hr", "crm", "erp", "finance", "operations"}

    table_names = set(catalog.table_map().keys())
    assert len(table_names) == 50

    # Verify every foreign key points to an existing table and column
    for table in catalog.tables:
        assert table.primary_key == "id"
        for col in table.columns:
            assert col.name == col.name.lower()
            assert col.sql_type == col.sql_type.strip()
        for target_table in table.foreign_key_targets:
            assert target_table in table_names


def test_catalog_pii_columns_and_redacted_prompt_ddl() -> None:
    catalog = build_50_table_catalog()
    pii_map = catalog.get_all_pii_columns()
    assert "employees" in pii_map
    assert "national_id" in pii_map["employees"]
    assert "salary_gross" in pii_map["employee_contracts"]
    assert "payer_iban" in pii_map["payments"]

    global_pii = catalog.get_global_pii_column_names()
    assert len(global_pii) >= 18

    safe_emp_cols = catalog.get_table_safe_columns("employees")
    assert "employee_code" in safe_emp_cols
    assert "national_id" not in safe_emp_cols

    redacted_ddl = catalog.render_prompt_ddl(["employees", "employee_contracts"], redact_pii=True)
    assert "employee_code" in redacted_ddl
    assert "national_id" not in redacted_ddl
    assert "salary_gross" not in redacted_ddl

    full_ddl = catalog.render_prompt_ddl(["employees"], redact_pii=False)
    assert "national_id" in full_ddl

    with pytest.raises(KeyError, match="Unknown table"):
        catalog.get_table("non_existent_table")


def test_every_table_ddl_and_seed_parses_cleanly_in_sqlglot_postgres() -> None:
    catalog = build_50_table_catalog()
    for table in catalog.tables:
        ddl = catalog.render_table_ddl(table, redact_pii=False)
        parsed = sqlglot.parse_one(ddl, read="postgres")
        assert parsed is not None

    seed_sql = catalog.render_seed_sql(rows_per_table=2)
    statements = [s for s in seed_sql.splitlines() if s.strip()]
    assert len(statements) == 100
    parsed_seed = sqlglot.parse_one(statements[0], read="postgres")
    assert parsed_seed is not None

    full_ddl = catalog.render_postgres_ddl(include_readonly_role=True)
    assert "CREATE ROLE slm_readonly" in full_ddl


def test_cli_export_schema_ddl(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["export-schema-ddl", "--output-dir", str(tmp_path)])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["table_count"] == 50
    assert Path(payload["ddl_path"]).exists()
    assert Path(payload["seed_path"]).exists()
