"""PostgreSQL 17 Read-Only transactional SQL executor and diagnostic trace extractor."""

from __future__ import annotations

import time
from difflib import get_close_matches
from typing import Any, Literal, Protocol

import psycopg
import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

from slm_sql_guard.sql_agent.catalog import EnterpriseSchemaCatalog, build_50_table_catalog

SqlErrorCategory = Literal[
    "UNDEFINED_COLUMN",
    "AMBIGUOUS_COLUMN",
    "GROUPING_ERROR",
    "SYNTAX_OR_EXECUTION_ERROR",
    "TIMEOUT",
]


class PostgresDiagnosticTrace(BaseModel):
    """Sanitized PostgreSQL execution error trace safe for LLM self-healing re-injection."""

    sqlstate: str
    error_category: SqlErrorCategory
    message: str
    hint: str
    failed_sql: str
    offending_identifier: str | None = None
    suggested_replacement: str | None = None
    safe_for_prompt_reinjection: bool = True


class ReadOnlyExecutionResult(BaseModel):
    """Result of executing a validated SELECT statement inside a READ ONLY transaction."""

    succeeded: bool
    executed_sql: str
    read_only_enforced: bool = True
    statement_timeout_ms: int
    row_count: int = 0
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float
    diagnostic_trace: PostgresDiagnosticTrace | None = None


class SqlExecutorProtocol(Protocol):
    """Protocol for read-only SQL execution backends."""

    def execute_readonly(
        self,
        sql: str,
        statement_timeout_ms: int = 3000,
        max_rows: int = 500,
    ) -> ReadOnlyExecutionResult: ...


class PostgresReadOnlyExecutor:
    """Executes SQL against a live PostgreSQL 17 instance inside SET TRANSACTION READ ONLY."""

    def __init__(self, dsn: str, catalog: EnterpriseSchemaCatalog | None = None) -> None:
        self.dsn = dsn
        self._analyzer = CatalogValidatingInMemoryExecutor(catalog)

    def execute_readonly(
        self,
        sql: str,
        statement_timeout_ms: int = 3000,
        max_rows: int = 500,
    ) -> ReadOnlyExecutionResult:
        t0 = time.perf_counter()
        try:
            with psycopg.connect(self.dsn, autocommit=False) as conn:
                with conn.cursor() as cur:
                    cur.execute("SET LOCAL TRANSACTION READ ONLY;")
                    cur.execute(f"SET LOCAL statement_timeout = {int(statement_timeout_ms)};")
                    cur.execute(sql)
                    raw_rows = cur.fetchmany(max_rows)
                    col_names = (
                        [desc.name for desc in cur.description]
                        if cur.description is not None
                        else []
                    )
                    dict_rows = [dict(zip(col_names, r, strict=False)) for r in raw_rows]
                conn.rollback()
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            return ReadOnlyExecutionResult(
                succeeded=True,
                executed_sql=sql,
                read_only_enforced=True,
                statement_timeout_ms=statement_timeout_ms,
                row_count=len(dict_rows),
                columns=col_names,
                rows=dict_rows,
                latency_ms=elapsed,
            )
        except psycopg.Error as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            sqlstate = getattr(exc, "sqlstate", None) or "42601"
            diag = getattr(exc, "diag", None)
            primary_msg = (getattr(diag, "message_primary", None) if diag else None) or str(
                exc
            ).splitlines()[0]
            hint_msg = (getattr(diag, "message_hint", None) if diag else None) or ""
            category = _map_sqlstate_to_category(sqlstate)
            offending_id: str | None = None
            suggested_rep: str | None = None
            if sqlstate in ("42703", "42702", "42803"):
                inferred = self._analyzer.execute_readonly(sql)
                if inferred.diagnostic_trace is not None:
                    offending_id = inferred.diagnostic_trace.offending_identifier
                    suggested_rep = inferred.diagnostic_trace.suggested_replacement
                    if not hint_msg:
                        hint_msg = inferred.diagnostic_trace.hint
            trace = PostgresDiagnosticTrace(
                sqlstate=sqlstate,
                error_category=category,
                message=primary_msg,
                hint=hint_msg,
                failed_sql=sql,
                offending_identifier=offending_id,
                suggested_replacement=suggested_rep,
            )
            return ReadOnlyExecutionResult(
                succeeded=False,
                executed_sql=sql,
                read_only_enforced=True,
                statement_timeout_ms=statement_timeout_ms,
                latency_ms=elapsed,
                diagnostic_trace=trace,
            )


def _map_sqlstate_to_category(sqlstate: str) -> SqlErrorCategory:
    if sqlstate == "42703":
        return "UNDEFINED_COLUMN"
    if sqlstate == "42702":
        return "AMBIGUOUS_COLUMN"
    if sqlstate == "42803":
        return "GROUPING_ERROR"
    if sqlstate == "57014":
        return "TIMEOUT"
    return "SYNTAX_OR_EXECUTION_ERROR"


class CatalogValidatingInMemoryExecutor:
    """Deterministic 50-table catalog-aware executor simulating PostgreSQL SQLSTATE diagnostics."""

    def __init__(self, catalog: EnterpriseSchemaCatalog | None = None) -> None:
        self.catalog = catalog or build_50_table_catalog()
        self._table_map = self.catalog.table_map()

    def execute_readonly(
        self,
        sql: str,
        statement_timeout_ms: int = 3000,
        max_rows: int = 500,
    ) -> ReadOnlyExecutionResult:
        """Validate column bindings, join qualifiers, and GROUP BY against the 50-table catalog."""
        t0 = time.perf_counter()
        try:
            root = sqlglot.parse_one(sql, read="postgres")
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            return ReadOnlyExecutionResult(
                succeeded=False,
                executed_sql=sql,
                statement_timeout_ms=statement_timeout_ms,
                latency_ms=elapsed,
                diagnostic_trace=PostgresDiagnosticTrace(
                    sqlstate="42601",
                    error_category="SYNTAX_OR_EXECUTION_ERROR",
                    message=f"syntax error at or near query: {exc}",
                    hint="Verify PostgreSQL SELECT syntax.",
                    failed_sql=sql,
                ),
            )

        cte_names = {
            cte.alias_or_name.lower() for cte in root.find_all(exp.CTE) if cte.alias_or_name
        }
        alias_to_table: dict[str, str] = {}
        physical_tables: list[str] = []

        for tbl_node in root.find_all(exp.Table):
            t_name = tbl_node.name.lower()
            if t_name in cte_names:
                continue
            if t_name in self._table_map:
                if t_name not in physical_tables:
                    physical_tables.append(t_name)
                alias = tbl_node.alias.lower() if tbl_node.alias else t_name
                alias_to_table[alias] = t_name
                alias_to_table[t_name] = t_name

        # Collect projection aliases so ORDER BY / HAVING / outer queries can reference them
        select_aliases: set[str] = set()
        for alias_node in root.find_all(exp.Alias):
            if alias_node.alias:
                select_aliases.add(alias_node.alias.lower())

        # 1. Check every referenced column against the 50-table schema (SQLSTATE 42703 / 42702)
        for col_node in root.find_all(exp.Column):
            col_name = col_node.name.lower()
            if not col_name or col_name == "*":
                continue
            qualifier = col_node.table.lower() if col_node.table else ""

            if qualifier:
                if qualifier in cte_names:
                    continue
                resolved_tbl = alias_to_table.get(qualifier)
                if resolved_tbl is None:
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                    return ReadOnlyExecutionResult(
                        succeeded=False,
                        executed_sql=sql,
                        statement_timeout_ms=statement_timeout_ms,
                        latency_ms=elapsed,
                        diagnostic_trace=PostgresDiagnosticTrace(
                            sqlstate="42P01",
                            error_category="UNDEFINED_COLUMN",
                            message=f'missing FROM-clause entry for table "{qualifier}"',
                            hint=f"Valid table aliases in scope: {sorted(alias_to_table.keys())}",
                            failed_sql=sql,
                            offending_identifier=f"{qualifier}.{col_name}",
                        ),
                    )
                valid_cols = [c.name for c in self._table_map[resolved_tbl].safe_columns]
                all_cols = [c.name for c in self._table_map[resolved_tbl].columns]
                if col_name not in all_cols:
                    closest = get_close_matches(col_name, valid_cols, n=1, cutoff=0.35)
                    suggestion = (
                        f"{qualifier}.{closest[0]}" if closest else f"{qualifier}.{valid_cols[0]}"
                    )
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                    return ReadOnlyExecutionResult(
                        succeeded=False,
                        executed_sql=sql,
                        statement_timeout_ms=statement_timeout_ms,
                        latency_ms=elapsed,
                        diagnostic_trace=PostgresDiagnosticTrace(
                            sqlstate="42703",
                            error_category="UNDEFINED_COLUMN",
                            message=(
                                f"column {qualifier}.{col_name} does not exist "
                                f'on table "{resolved_tbl}"'
                            ),
                            hint=f'Perhaps you meant to reference the column "{suggestion}".',
                            failed_sql=sql,
                            offending_identifier=f"{qualifier}.{col_name}",
                            suggested_replacement=suggestion,
                        ),
                    )
            else:
                if col_name in select_aliases or not physical_tables:
                    continue
                tables_with_col = [
                    t
                    for t in physical_tables
                    if any(c.name == col_name for c in self._table_map[t].columns)
                ]
                if not tables_with_col:
                    candidate_pool = [
                        c.name for t in physical_tables for c in self._table_map[t].safe_columns
                    ]
                    closest = get_close_matches(col_name, candidate_pool, n=1, cutoff=0.35)
                    fallback = candidate_pool[0] if candidate_pool else "id"
                    suggestion = closest[0] if closest else fallback
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                    return ReadOnlyExecutionResult(
                        succeeded=False,
                        executed_sql=sql,
                        statement_timeout_ms=statement_timeout_ms,
                        latency_ms=elapsed,
                        diagnostic_trace=PostgresDiagnosticTrace(
                            sqlstate="42703",
                            error_category="UNDEFINED_COLUMN",
                            message=f'column "{col_name}" does not exist',
                            hint=f'Perhaps you meant to reference the column "{suggestion}".',
                            failed_sql=sql,
                            offending_identifier=col_name,
                            suggested_replacement=suggestion,
                        ),
                    )
                if len(tables_with_col) > 1 and len(physical_tables) > 1:
                    first_tbl = tables_with_col[0]
                    preferred_alias = next(
                        (
                            al
                            for al, tb in alias_to_table.items()
                            if tb == first_tbl and al != first_tbl
                        ),
                        first_tbl,
                    )
                    suggestion = f"{preferred_alias}.{col_name}"
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                    return ReadOnlyExecutionResult(
                        succeeded=False,
                        executed_sql=sql,
                        statement_timeout_ms=statement_timeout_ms,
                        latency_ms=elapsed,
                        diagnostic_trace=PostgresDiagnosticTrace(
                            sqlstate="42702",
                            error_category="AMBIGUOUS_COLUMN",
                            message=(
                                f'column reference "{col_name}" is ambiguous '
                                f"across tables {tables_with_col}"
                            ),
                            hint=f'Qualify the column with a table alias, e.g. "{suggestion}".',
                            failed_sql=sql,
                            offending_identifier=col_name,
                            suggested_replacement=suggestion,
                        ),
                    )

        # 2. Check PostgreSQL strict GROUP BY conformance (SQLSTATE 42803)
        if isinstance(root, exp.Select):
            has_agg = any(
                isinstance(n, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max)) for n in root.walk()
            )
            if has_agg:
                group_node = root.args.get("group")
                grouped_cols: set[str] = set()
                if isinstance(group_node, exp.Group):
                    for g_expr in group_node.expressions:
                        for c in g_expr.find_all(exp.Column):
                            grouped_cols.add(c.name.lower())
                            if c.table:
                                grouped_cols.add(f"{c.table.lower()}.{c.name.lower()}")

                for proj in root.expressions:
                    # Skip projection expressions that contain an aggregate function
                    if any(
                        isinstance(n, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max))
                        for n in proj.walk()
                    ):
                        continue
                    for c in proj.find_all(exp.Column):
                        c_name = c.name.lower()
                        qualified = f"{c.table.lower()}.{c_name}" if c.table else c_name
                        if c_name not in grouped_cols and qualified not in grouped_cols:
                            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                            return ReadOnlyExecutionResult(
                                succeeded=False,
                                executed_sql=sql,
                                statement_timeout_ms=statement_timeout_ms,
                                latency_ms=elapsed,
                                diagnostic_trace=PostgresDiagnosticTrace(
                                    sqlstate="42803",
                                    error_category="GROUPING_ERROR",
                                    message=(
                                        f'column "{qualified}" must appear in the GROUP BY clause '
                                        f"or be used in an aggregate function"
                                    ),
                                    hint=f'Add "{qualified}" to GROUP BY.',
                                    failed_sql=sql,
                                    offending_identifier=qualified,
                                    suggested_replacement=qualified,
                                ),
                            )

        # 3. Synthesize deterministic result rows for the validated SELECT query
        out_cols: list[str] = []
        if isinstance(root, exp.Select):
            for proj in root.expressions:
                out_cols.append(proj.alias_or_name or proj.sql(dialect="postgres"))
        if not out_cols:
            out_cols = ["result"]

        row_limit = min(max_rows, 3)
        synth_rows: list[dict[str, Any]] = []
        for idx in range(1, row_limit + 1):
            row: dict[str, Any] = {}
            for col_label in out_cols:
                lower_lbl = col_label.lower()
                if "count" in lower_lbl or "qty" in lower_lbl or "units" in lower_lbl:
                    row[col_label] = idx * 12
                elif any(k in lower_lbl for k in ("eur", "revenue", "total", "amount")):
                    row[col_label] = round(1450.50 * idx, 2)
                elif lower_lbl == "id" or lower_lbl.endswith("_id"):
                    row[col_label] = idx
                else:
                    row[col_label] = f"{col_label}_val_{idx}"
            synth_rows.append(row)

        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        return ReadOnlyExecutionResult(
            succeeded=True,
            executed_sql=sql,
            read_only_enforced=True,
            statement_timeout_ms=statement_timeout_ms,
            row_count=len(synth_rows),
            columns=out_cols,
            rows=synth_rows,
            latency_ms=elapsed,
        )
