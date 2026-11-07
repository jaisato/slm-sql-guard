"""Guardrailed Text-to-SQL agent over a 50-table corporate PostgreSQL 17 schema."""

from slm_sql_guard.sql_agent.catalog import (
    ColumnMetadata,
    EnterpriseDomain,
    EnterpriseSchemaCatalog,
    TableMetadata,
    build_50_table_catalog,
)

__all__ = [
    "ColumnMetadata",
    "EnterpriseDomain",
    "EnterpriseSchemaCatalog",
    "TableMetadata",
    "build_50_table_catalog",
]
