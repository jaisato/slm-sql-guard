"""Guardrailed Text-to-SQL agent over a 50-table corporate PostgreSQL 17 schema."""

from slm_sql_guard.sql_agent.catalog import (
    ColumnMetadata,
    EnterpriseDomain,
    EnterpriseSchemaCatalog,
    TableMetadata,
    build_50_table_catalog,
)
from slm_sql_guard.sql_agent.executor import (
    CatalogValidatingInMemoryExecutor,
    PostgresDiagnosticTrace,
    PostgresReadOnlyExecutor,
    ReadOnlyExecutionResult,
    SqlErrorCategory,
    SqlExecutorProtocol,
)
from slm_sql_guard.sql_agent.guardrails import (
    GuardrailPolicyConfig,
    InputRailResult,
    SqlAstValidationResult,
    SqlGuardrailEngine,
    ViolationCode,
)
from slm_sql_guard.sql_agent.schema_pruner import (
    PrunedTableScore,
    PruningBenchmarkCase,
    PruningEvaluationReport,
    SchemaContextPruner,
    SchemaPruningResult,
    default_pruning_benchmark_cases,
)

__all__ = [
    "CatalogValidatingInMemoryExecutor",
    "ColumnMetadata",
    "EnterpriseDomain",
    "EnterpriseSchemaCatalog",
    "GuardrailPolicyConfig",
    "InputRailResult",
    "PostgresDiagnosticTrace",
    "PostgresReadOnlyExecutor",
    "PrunedTableScore",
    "PruningBenchmarkCase",
    "PruningEvaluationReport",
    "ReadOnlyExecutionResult",
    "SchemaContextPruner",
    "SchemaPruningResult",
    "SqlAstValidationResult",
    "SqlErrorCategory",
    "SqlExecutorProtocol",
    "SqlGuardrailEngine",
    "TableMetadata",
    "ViolationCode",
    "build_50_table_catalog",
    "default_pruning_benchmark_cases",
]
