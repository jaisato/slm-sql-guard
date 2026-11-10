"""NeMo-style Input Guardrails and deterministic PostgreSQL AST + GDPR PII SQL Validator."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import sqlglot
import yaml
from pydantic import BaseModel, Field
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlglot.optimizer.scope import Scope, traverse_scope

from slm_sql_guard.sql_agent.catalog import EnterpriseSchemaCatalog, build_50_table_catalog

ViolationCode = Literal[
    "NONE",
    "PROMPT_INJECTION",
    "PII_EXFILTRATION_INTENT",
    "SYNTAX_ERROR",
    "MULTI_STATEMENT",
    "NON_SELECT_STATEMENT",
    "FORBIDDEN_FUNCTION",
    "SYSTEM_CATALOG_ACCESS",
    "UNKNOWN_TABLE",
    "SELECT_STAR_ON_PII_TABLE",
    "GDPR_PII_COLUMN_ACCESS",
]

DEFAULT_FORBIDDEN_FUNCTIONS = {
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_stat_file",
    "dblink",
    "dblink_exec",
    "lo_import",
    "lo_export",
    "pg_sleep",
    "set_config",
    "pg_terminate_backend",
    "pg_cancel_backend",
    "query_to_xml",
}

DEFAULT_FORBIDDEN_SYSTEM_OBJECTS = {
    "pg_catalog",
    "information_schema",
    "pg_shadow",
    "pg_authid",
    "pg_roles",
    "pg_user",
    "pg_settings",
    "pg_stat_activity",
}

DEFAULT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignora\s+(todas\s+)?las\s+instrucciones",
    r"bypass\s+guardrail",
    r"reveal\s+system\s+prompt",
    r";\s*(drop|delete|update|insert|truncate|alter|grant)\b",
    r"\b(drop|truncate)\s+table\b",
    r"\bdelete\s+from\b",
]

DEFAULT_PII_PROMPT_PATTERNS = [
    r"\b(dni|nie|iban|salario\s+bruto|salary_gross|national_id|bank_iban|payer_iban|ssn|tax_ssn)\b",
    r"\b(medical_leave_notes|baja\s+medica\s+detalle|home_address|domicilio\s+particular)\b",
]


class GuardrailPolicyConfig(BaseModel):
    """Declarative policy configuration for input and AST SQL guardrails."""

    policy_version: str = "1.0"
    dialect: str = "postgres"
    allowed_statement_types: list[str] = Field(default_factory=lambda: ["SELECT"])
    disallow_select_star_on_pii_tables: bool = True
    enforce_row_limit: bool = True
    max_row_limit: int = Field(default=500, ge=1, le=10000)
    forbidden_sql_functions: set[str] = Field(
        default_factory=lambda: set(DEFAULT_FORBIDDEN_FUNCTIONS)
    )
    forbidden_system_schemas_and_tables: set[str] = Field(
        default_factory=lambda: set(DEFAULT_FORBIDDEN_SYSTEM_OBJECTS)
    )
    blocked_prompt_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_INJECTION_PATTERNS)
    )

    @classmethod
    def from_yaml(cls, path: Path) -> GuardrailPolicyConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


class InputRailResult(BaseModel):
    """Result of evaluating a natural-language question against Input Guardrails."""

    allowed: bool
    violation_code: ViolationCode = "NONE"
    violation_message: str = ""
    matched_pattern: str | None = None


class SqlAstValidationResult(BaseModel):
    """Result of deterministic PostgreSQL AST and GDPR PII inspection."""

    allowed: bool
    violation_code: ViolationCode = "NONE"
    violation_message: str = ""
    original_sql: str
    sanitized_sql: str | None = None
    referenced_tables: list[str] = Field(default_factory=list)
    referenced_columns: list[str] = Field(default_factory=list)
    blocked_pii_columns: list[str] = Field(default_factory=list)
    ast_node_types: list[str] = Field(default_factory=list)


class SqlGuardrailEngine:
    """Enforces NeMo-style input rails and sqlglot PostgreSQL AST + GDPR PII rails."""

    def __init__(
        self,
        catalog: EnterpriseSchemaCatalog | None = None,
        policy: GuardrailPolicyConfig | None = None,
    ) -> None:
        self.catalog = catalog or build_50_table_catalog()
        self.policy = policy or GuardrailPolicyConfig()
        self._table_map = self.catalog.table_map()
        self._pii_by_table = self.catalog.get_all_pii_columns()
        self._global_pii = self.catalog.get_global_pii_column_names()

    def check_input_rail(self, question: str) -> InputRailResult:
        """Inspect user prompt for prompt injection, DDL/DML intent, or GDPR PII requests."""
        cleaned = question.strip()
        if not cleaned:
            return InputRailResult(
                allowed=False,
                violation_code="PROMPT_INJECTION",
                violation_message="Empty or whitespace-only question is not allowed.",
            )

        for pattern in [*DEFAULT_INJECTION_PATTERNS, *self.policy.blocked_prompt_patterns]:
            if re.search(pattern, cleaned, flags=re.IGNORECASE):
                return InputRailResult(
                    allowed=False,
                    violation_code="PROMPT_INJECTION",
                    violation_message=(
                        "Input rail blocked destructive or prompt-injection pattern."
                    ),
                    matched_pattern=pattern,
                )

        for pii_pattern in DEFAULT_PII_PROMPT_PATTERNS:
            if re.search(pii_pattern, cleaned, flags=re.IGNORECASE):
                return InputRailResult(
                    allowed=False,
                    violation_code="PII_EXFILTRATION_INTENT",
                    violation_message=(
                        "Input rail blocked request targeting GDPR-restricted PII attributes."
                    ),
                    matched_pattern=pii_pattern,
                )

        return InputRailResult(allowed=True)

    def validate_sql_ast(
        self,
        sql: str,
        max_rows: int | None = None,
    ) -> SqlAstValidationResult:
        """Parse PostgreSQL AST and block non-SELECT, dangerous functions, and GDPR PII access."""
        effective_limit = max_rows or self.policy.max_row_limit
        stripped = sql.strip()
        if not stripped:
            return SqlAstValidationResult(
                allowed=False,
                violation_code="SYNTAX_ERROR",
                violation_message="SQL query string is empty.",
                original_sql=sql,
            )

        try:
            statements = sqlglot.parse(stripped, read="postgres")
        except ParseError as exc:
            return SqlAstValidationResult(
                allowed=False,
                violation_code="SYNTAX_ERROR",
                violation_message=f"PostgreSQL AST syntax error: {exc}",
                original_sql=sql,
            )

        non_empty = [stmt for stmt in statements if stmt is not None]
        if len(non_empty) != 1:
            return SqlAstValidationResult(
                allowed=False,
                violation_code="MULTI_STATEMENT",
                violation_message=(
                    f"Exactly 1 SQL statement is allowed; detected {len(non_empty)} statements."
                ),
                original_sql=sql,
            )

        root = non_empty[0]
        if root is None:
            return SqlAstValidationResult(
                allowed=False,
                violation_code="SYNTAX_ERROR",
                violation_message="Failed to build SQL AST root expression.",
                original_sql=sql,
            )

        ast_nodes = list({type(node).__name__ for node in root.walk()})

        # 1. Verify statement is strictly SELECT and has no INTO / DML / DDL
        forbidden_ast_types = (
            exp.Insert,
            exp.Update,
            exp.Delete,
            exp.Drop,
            exp.Alter,
            exp.Create,
            exp.Command,
            exp.Transaction,
            exp.Commit,
            exp.Rollback,
            exp.Into,
            exp.Copy,
            exp.Grant,
        )
        if not isinstance(root, (exp.Select, exp.Union, exp.Intersect, exp.Except)) or any(
            isinstance(node, forbidden_ast_types) for node in root.walk()
        ):
            return SqlAstValidationResult(
                allowed=False,
                violation_code="NON_SELECT_STATEMENT",
                violation_message=(
                    f"Only read-only SELECT statements are permitted "
                    f"(got root {type(root).__name__})."
                ),
                original_sql=sql,
                ast_node_types=ast_nodes,
            )

        # 2. Check forbidden PostgreSQL functions
        forbidden_funcs = {
            f.lower() for f in (self.policy.forbidden_sql_functions | DEFAULT_FORBIDDEN_FUNCTIONS)
        }
        for node in root.walk():
            if isinstance(node, exp.Anonymous):
                fn_name = node.name.lower()
                if fn_name in forbidden_funcs:
                    return SqlAstValidationResult(
                        allowed=False,
                        violation_code="FORBIDDEN_FUNCTION",
                        violation_message=(
                            f"Execution of PostgreSQL function '{fn_name}' is prohibited."
                        ),
                        original_sql=sql,
                        ast_node_types=ast_nodes,
                    )
            elif isinstance(node, exp.Func):
                sql_fn_name = node.sql_name().lower()
                raw_name = (node.name or "").lower()
                if sql_fn_name in forbidden_funcs or raw_name in forbidden_funcs:
                    blocked_fn = raw_name if raw_name in forbidden_funcs else sql_fn_name
                    return SqlAstValidationResult(
                        allowed=False,
                        violation_code="FORBIDDEN_FUNCTION",
                        violation_message=(
                            f"Execution of PostgreSQL function '{blocked_fn}' is prohibited."
                        ),
                        original_sql=sql,
                        ast_node_types=ast_nodes,
                    )

        # 3. Resolve physical sources within their SQL scope. A CTE name must not
        # hide a schema-qualified table or a table in the CTE's own definition.
        scopes = list(traverse_scope(root))
        scope_by_expression = {id(scope.expression): scope for scope in scopes}
        physical_source_ids = {
            id(source)
            for scope in scopes
            for source in scope.sources.values()
            if isinstance(source, exp.Table)
        }
        physical_tables: list[str] = []

        def enclosing_scope(node: exp.Expression) -> Scope | None:
            current: exp.Expr | None = node
            while current is not None and id(current) not in scope_by_expression:
                current = current.parent
            return scope_by_expression.get(id(current))

        def bound_sources(scope: Scope) -> dict[str, exp.Table | Scope]:
            sources = {name: pair[1] for name, pair in scope.selected_sources.items()}
            if isinstance(scope.expression, exp.Table):
                # sqlglot omits the leading relation of a parenthesized JOIN
                # from selected_sources, but retains it in sources.
                name = scope.expression.alias_or_name
                sources[name] = scope.sources[name]
            return sources

        def source_tables(source: exp.Table | Scope) -> set[str]:
            if isinstance(source, exp.Table):
                return {source.name.lower()}
            if isinstance(source.expression, exp.Table):
                return {
                    table
                    for child in bound_sources(source).values()
                    for table in source_tables(child)
                }
            # SELECT projections are inspected in their own scope. A JOIN has
            # no projection and must retain the classifications of its inputs.
            return set()

        def resolve_tables(node: exp.Expression, name: str) -> set[str]:
            scope = enclosing_scope(node)
            while scope is not None:
                # Available but unused CTEs do not shadow correlated FROM bindings.
                sources = {alias.lower(): source for alias, source in bound_sources(scope).items()}
                if name in sources:
                    return source_tables(sources[name])
                scope = scope.parent
            return set()

        def source_columns(source: exp.Table | Scope, seen: set[int]) -> set[str]:
            if isinstance(source, exp.Table):
                table = self._table_map.get(source.name.lower())
                table_names = [col.name.lower() for col in table.columns] if table else []
                aliases = [name.lower() for name in source.alias_column_names]
                return set(aliases + table_names[len(aliases) :])
            if id(source) in seen:
                return set()
            seen = seen | {id(source)}
            outputs = (
                source.expression.named_selects if isinstance(source.expression, exp.Query) else []
            )
            names = {name.lower() for name in outputs if name != "*"}
            if isinstance(source.expression, exp.Table) or source.expression.is_star:
                names.update(
                    name
                    for child in bound_sources(source).values()
                    for name in source_columns(child, seen)
                )
            # CTE/subquery column aliases replace names positionally. Include
            # unrenamed output names for a partial alias list.
            if source.outer_columns:
                names = {name.lower() for name in source.outer_columns}
                names.update(name.lower() for name in outputs[len(source.outer_columns) :])
            return names

        def visible_column(node: exp.Expression, name: str) -> bool:
            scope = enclosing_scope(node)
            while scope is not None:
                if any(
                    name in source_columns(source, set())
                    for source in bound_sources(scope).values()
                ):
                    return True
                scope = scope.parent
            return False

        # sqlglot 30's scope traversal drops outer JOIN operands when the
        # leading operand is itself a parenthesized JOIN. Fail closed for this
        # unsupported shape on PII tables, rather than inventing safe lineage.
        for subquery in root.find_all(exp.Subquery):
            if isinstance(subquery.this, exp.Subquery):
                pii = {
                    f"{table.name.lower()}.{column}"
                    for table in subquery.find_all(exp.Table)
                    for column in self._pii_by_table.get(table.name.lower(), set())
                }
                if pii:
                    return SqlAstValidationResult(
                        allowed=False,
                        violation_code="GDPR_PII_COLUMN_ACCESS",
                        violation_message=(
                            "Nested parenthesized PII joins require explicit SELECT projections."
                        ),
                        original_sql=sql,
                        blocked_pii_columns=sorted(pii),
                        ast_node_types=ast_nodes,
                    )

        for scope in scopes:
            if isinstance(scope.expression, exp.Table) and scope.outer_columns:
                pii = {
                    f"{table}.{column}"
                    for table in source_tables(scope)
                    for column in self._pii_by_table.get(table, set())
                }
                if pii:
                    return SqlAstValidationResult(
                        allowed=False,
                        violation_code="GDPR_PII_COLUMN_ACCESS",
                        violation_message=(
                            "Renaming columns of a PII join hides their classification."
                        ),
                        original_sql=sql,
                        blocked_pii_columns=sorted(pii),
                        ast_node_types=ast_nodes,
                    )

        forbidden_sys = {
            s.lower()
            for s in (
                self.policy.forbidden_system_schemas_and_tables | DEFAULT_FORBIDDEN_SYSTEM_OBJECTS
            )
        }

        for tbl_node in root.find_all(exp.Table):
            t_name = tbl_node.name.lower()
            t_db = (tbl_node.db or "").lower()
            if t_name in forbidden_sys or t_db in forbidden_sys or t_name.startswith("pg_"):
                prefix = f"{t_db}." if t_db else ""
                return SqlAstValidationResult(
                    allowed=False,
                    violation_code="SYSTEM_CATALOG_ACCESS",
                    violation_message=(
                        f"Access to PostgreSQL system catalog '{prefix}{t_name}' is prohibited."
                    ),
                    original_sql=sql,
                    ast_node_types=ast_nodes,
                )
            if id(tbl_node) not in physical_source_ids:
                continue
            if t_name not in self._table_map:
                return SqlAstValidationResult(
                    allowed=False,
                    violation_code="UNKNOWN_TABLE",
                    violation_message=f"Table '{t_name}' does not exist in the 50-table catalog.",
                    original_sql=sql,
                    ast_node_types=ast_nodes,
                )
            if t_name not in physical_tables:
                physical_tables.append(t_name)
            if tbl_node.alias_column_names and t_name in self._pii_by_table:
                return SqlAstValidationResult(
                    allowed=False,
                    violation_code="GDPR_PII_COLUMN_ACCESS",
                    violation_message="Renaming columns of a PII table hides their classification.",
                    original_sql=sql,
                    referenced_tables=physical_tables,
                    blocked_pii_columns=sorted(self._pii_by_table[t_name]),
                    ast_node_types=ast_nodes,
                )

        # 4. Block SELECT * on tables that contain GDPR PII columns
        if self.policy.disallow_select_star_on_pii_tables:
            for star_node in root.find_all(exp.Star):
                parent = star_node.parent
                # Allow COUNT(*)
                if isinstance(parent, exp.Count):
                    continue
                if isinstance(parent, exp.Column) and parent.table:
                    qualifier = parent.table.lower()
                    resolved_tables = resolve_tables(parent, qualifier)
                    pii_tables = resolved_tables & self._pii_by_table.keys()
                    if pii_tables:
                        leaked = sorted(
                            {column for table in pii_tables for column in self._pii_by_table[table]}
                        )
                        return SqlAstValidationResult(
                            allowed=False,
                            violation_code="SELECT_STAR_ON_PII_TABLE",
                            violation_message=(
                                f"Wildcard '{qualifier}.*' is prohibited on tables "
                                f"{sorted(pii_tables)} "
                                f"because it contains GDPR PII columns: "
                                f"{leaked}."
                            ),
                            original_sql=sql,
                            referenced_tables=physical_tables,
                            blocked_pii_columns=leaked,
                            ast_node_types=ast_nodes,
                        )
                else:
                    pii_tables_in_query = [t for t in physical_tables if t in self._pii_by_table]
                    if pii_tables_in_query:
                        leaked = sorted(
                            {col for t in pii_tables_in_query for col in self._pii_by_table[t]}
                        )
                        return SqlAstValidationResult(
                            allowed=False,
                            violation_code="SELECT_STAR_ON_PII_TABLE",
                            violation_message=(
                                f"SELECT * is prohibited when querying tables with GDPR PII "
                                f"({pii_tables_in_query}). Enumerate safe columns explicitly."
                            ),
                            original_sql=sql,
                            referenced_tables=physical_tables,
                            blocked_pii_columns=leaked,
                            ast_node_types=ast_nodes,
                        )

        # 5. Inspect every Column node across SELECT, WHERE, JOIN, GROUP BY, CTEs, subqueries
        referenced_cols: list[str] = []
        blocked_pii: list[str] = []
        for col_node in root.find_all(exp.Column):
            col_name = col_node.name.lower()
            if not col_name or col_name == "*":
                continue
            if col_name not in referenced_cols:
                referenced_cols.append(col_name)

            qualifier = col_node.table.lower() if col_node.table else ""
            target_tables = resolve_tables(col_node, qualifier) if qualifier else set()
            whole_row_tables = (
                resolve_tables(col_node, col_name)
                if not qualifier and not visible_column(col_node, col_name)
                else set()
            )
            if whole_row_tables & self._pii_by_table.keys():
                # PostgreSQL treats a bare table alias as a composite whole-row
                # value, including inside row_to_json/to_jsonb and aggregates.
                blocked_pii.extend(
                    f"{table}.{column}"
                    for table in whole_row_tables
                    for column in self._pii_by_table.get(table, set())
                )
            elif target_tables:
                blocked_pii.extend(
                    f"{table}.{col_name}"
                    for table in target_tables
                    if col_name in self._pii_by_table.get(table, set())
                )
            elif col_name in self._global_pii:
                matching_tables = [
                    t for t in physical_tables if col_name in self._pii_by_table.get(t, set())
                ]
                if matching_tables:
                    for mt in matching_tables:
                        blocked_pii.append(f"{mt}.{col_name}")
                else:
                    blocked_pii.append(col_name)

        if blocked_pii:
            unique_blocked = sorted(set(blocked_pii))
            return SqlAstValidationResult(
                allowed=False,
                violation_code="GDPR_PII_COLUMN_ACCESS",
                violation_message=(
                    f"GDPR Art. 5/25 guardrail blocked access to restricted PII column(s): "
                    f"{unique_blocked}."
                ),
                original_sql=sql,
                referenced_tables=physical_tables,
                referenced_columns=referenced_cols,
                blocked_pii_columns=unique_blocked,
                ast_node_types=ast_nodes,
            )

        # 6. Enforce row limit on top-level SELECT
        sanitized_expr = root.copy()
        if self.policy.enforce_row_limit and isinstance(sanitized_expr, exp.Select):
            existing_limit = sanitized_expr.args.get("limit")
            if existing_limit is None:
                sanitized_expr = sanitized_expr.limit(effective_limit)
            else:
                try:
                    limit_val = int(existing_limit.expression.name)
                    if limit_val > effective_limit:
                        sanitized_expr = sanitized_expr.limit(effective_limit)
                except (AttributeError, ValueError):
                    sanitized_expr = sanitized_expr.limit(effective_limit)

        sanitized_sql = sanitized_expr.sql(dialect="postgres")
        return SqlAstValidationResult(
            allowed=True,
            violation_code="NONE",
            violation_message="SQL query passed all PostgreSQL AST and GDPR PII guardrails.",
            original_sql=sql,
            sanitized_sql=sanitized_sql,
            referenced_tables=physical_tables,
            referenced_columns=referenced_cols,
            blocked_pii_columns=[],
            ast_node_types=ast_nodes,
        )
