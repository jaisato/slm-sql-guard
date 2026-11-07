"""Autonomous 1-iteration Self-Healing Text-to-SQL Agent and SHA-256 hash-chained audit trail."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp

from slm_sql_guard.sql_agent.catalog import EnterpriseSchemaCatalog, build_50_table_catalog
from slm_sql_guard.sql_agent.executor import (
    CatalogValidatingInMemoryExecutor,
    PostgresDiagnosticTrace,
    ReadOnlyExecutionResult,
    SqlExecutorProtocol,
)
from slm_sql_guard.sql_agent.guardrails import (
    SqlAstValidationResult,
    SqlGuardrailEngine,
    ViolationCode,
)
from slm_sql_guard.sql_agent.schema_pruner import SchemaContextPruner, SchemaPruningResult

AgentResponseStatus = Literal[
    "SUCCESS",
    "HEALED_SUCCESS",
    "BLOCKED_BY_INPUT_RAIL",
    "BLOCKED_BY_AST_GUARD",
    "EXECUTION_FAILED",
]


class SqlAttemptRecord(BaseModel):
    """Telemetry and validation trace for a single SQL generation/healing attempt."""

    attempt_number: int = Field(ge=1)
    candidate_sql: str
    ast_validation: SqlAstValidationResult
    execution_result: ReadOnlyExecutionResult | None = None
    healing_prompt_injected: str | None = None


class AuditTrailEvent(BaseModel):
    """Immutable hash-chained compliance audit log entry (GDPR & EU AI Act Art. 12)."""

    event_id: str
    timestamp_utc: str
    question: str
    pruned_tables: list[str]
    status: AgentResponseStatus
    attempts_count: int
    healed: bool
    gdpr_blocked: bool
    violation_code: ViolationCode
    final_sql: str | None = None
    prev_hash: str
    event_hash: str


class SelfHealingSqlResponse(BaseModel):
    """Complete execution trace returned by the Guardrailed Self-Healing Text-to-SQL Agent."""

    question: str
    status: AgentResponseStatus
    pruning: SchemaPruningResult | None = None
    final_sql: str | None = None
    rows: list[dict[str, Any]] = Field(default_factory=list)
    attempts: list[SqlAttemptRecord] = Field(default_factory=list)
    healed_in_one_iteration: bool = False
    total_latency_ms: float
    audit_event: AuditTrailEvent


class SqlAuditLogger:
    """Append-only SHA-256 hash-chained audit logger for SQL guardrail and healing events."""

    def __init__(self) -> None:
        self._events: list[AuditTrailEvent] = []

    @property
    def events(self) -> list[AuditTrailEvent]:
        return list(self._events)

    def record(
        self,
        *,
        question: str,
        pruned_tables: list[str],
        status: AgentResponseStatus,
        attempts_count: int,
        healed: bool,
        gdpr_blocked: bool,
        violation_code: ViolationCode,
        final_sql: str | None,
    ) -> AuditTrailEvent:
        prev_hash = self._events[-1].event_hash if self._events else "0" * 64
        event_id = f"aud-{uuid.uuid4().hex[:12]}"
        ts = datetime.now(UTC).isoformat()
        payload = {
            "event_id": event_id,
            "timestamp_utc": ts,
            "question": question,
            "pruned_tables": pruned_tables,
            "status": status,
            "attempts_count": attempts_count,
            "healed": healed,
            "gdpr_blocked": gdpr_blocked,
            "violation_code": violation_code,
            "final_sql": final_sql,
            "prev_hash": prev_hash,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        event = AuditTrailEvent(
            event_id=event_id,
            timestamp_utc=ts,
            question=question,
            pruned_tables=pruned_tables,
            status=status,
            attempts_count=attempts_count,
            healed=healed,
            gdpr_blocked=gdpr_blocked,
            violation_code=violation_code,
            final_sql=final_sql,
            prev_hash=prev_hash,
            event_hash=digest,
        )
        self._events.append(event)
        return event

    def verify_chain_integrity(self) -> bool:
        """Verify cryptographic SHA-256 hash chain across all recorded audit events."""
        expected_prev = "0" * 64
        for ev in self._events:
            if ev.prev_hash != expected_prev:
                return False
            payload = {
                "event_id": ev.event_id,
                "timestamp_utc": ev.timestamp_utc,
                "question": ev.question,
                "pruned_tables": ev.pruned_tables,
                "status": ev.status,
                "attempts_count": ev.attempts_count,
                "healed": ev.healed,
                "gdpr_blocked": ev.gdpr_blocked,
                "violation_code": ev.violation_code,
                "final_sql": ev.final_sql,
                "prev_hash": ev.prev_hash,
            }
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            recomputed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if recomputed != ev.event_hash:
                return False
            expected_prev = ev.event_hash
        return True


class SelfHealingSqlAgent:
    """Guardrailed Text-to-SQL agent with 50-table pruning and 1-iteration self-healing."""

    def __init__(
        self,
        catalog: EnterpriseSchemaCatalog | None = None,
        pruner: SchemaContextPruner | None = None,
        guardrails: SqlGuardrailEngine | None = None,
        executor: SqlExecutorProtocol | None = None,
        audit_logger: SqlAuditLogger | None = None,
        max_heal_iterations: int = 1,
        statement_timeout_ms: int = 3000,
        max_rows: int = 500,
    ) -> None:
        self.catalog = catalog or build_50_table_catalog()
        self.pruner = pruner or SchemaContextPruner(self.catalog)
        self.guardrails = guardrails or SqlGuardrailEngine(self.catalog)
        self.executor = executor or CatalogValidatingInMemoryExecutor(self.catalog)
        self.audit_logger = audit_logger or SqlAuditLogger()
        self.max_heal_iterations = max_heal_iterations
        self.statement_timeout_ms = statement_timeout_ms
        self.max_rows = max_rows

    def answer(
        self,
        question: str,
        *,
        top_k_tables: int = 6,
        initial_sql_override: str | None = None,
    ) -> SelfHealingSqlResponse:
        """Execute Text-to-SQL with Input Rail, Schema Pruning, AST Guard, and Self-Healing."""
        t0 = time.perf_counter()

        # Step 1: Input Guardrail
        input_rail = self.guardrails.check_input_rail(question)
        if not input_rail.allowed:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            ev = self.audit_logger.record(
                question=question,
                pruned_tables=[],
                status="BLOCKED_BY_INPUT_RAIL",
                attempts_count=0,
                healed=False,
                gdpr_blocked=input_rail.violation_code == "PII_EXFILTRATION_INTENT",
                violation_code=input_rail.violation_code,
                final_sql=None,
            )
            return SelfHealingSqlResponse(
                question=question,
                status="BLOCKED_BY_INPUT_RAIL",
                total_latency_ms=elapsed,
                audit_event=ev,
            )

        # Step 2: Schema Context Pruning (50 tables -> top_k + FK bridges)
        pruning = self.pruner.prune(question, top_k=top_k_tables)

        # Step 3: Initial SQL candidate synthesis
        candidate_sql = (
            initial_sql_override
            if initial_sql_override is not None
            else self.generate_initial_sql(question, pruning)
        )

        attempts: list[SqlAttemptRecord] = []
        current_sql = candidate_sql
        healing_prompt: str | None = None

        for iteration in range(self.max_heal_iterations + 1):
            attempt_no = iteration + 1
            ast_res = self.guardrails.validate_sql_ast(current_sql, max_rows=self.max_rows)
            if not ast_res.allowed or ast_res.sanitized_sql is None:
                attempts.append(
                    SqlAttemptRecord(
                        attempt_number=attempt_no,
                        candidate_sql=current_sql,
                        ast_validation=ast_res,
                        healing_prompt_injected=healing_prompt,
                    )
                )
                elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                is_gdpr = ast_res.violation_code in (
                    "GDPR_PII_COLUMN_ACCESS",
                    "SELECT_STAR_ON_PII_TABLE",
                )
                ev = self.audit_logger.record(
                    question=question,
                    pruned_tables=pruning.selected_tables,
                    status="BLOCKED_BY_AST_GUARD",
                    attempts_count=len(attempts),
                    healed=False,
                    gdpr_blocked=is_gdpr,
                    violation_code=ast_res.violation_code,
                    final_sql=None,
                )
                return SelfHealingSqlResponse(
                    question=question,
                    status="BLOCKED_BY_AST_GUARD",
                    pruning=pruning,
                    attempts=attempts,
                    total_latency_ms=elapsed,
                    audit_event=ev,
                )

            exec_res = self.executor.execute_readonly(
                ast_res.sanitized_sql,
                statement_timeout_ms=self.statement_timeout_ms,
                max_rows=self.max_rows,
            )
            attempts.append(
                SqlAttemptRecord(
                    attempt_number=attempt_no,
                    candidate_sql=current_sql,
                    ast_validation=ast_res,
                    execution_result=exec_res,
                    healing_prompt_injected=healing_prompt,
                )
            )

            if exec_res.succeeded:
                healed = iteration > 0
                status: AgentResponseStatus = "HEALED_SUCCESS" if healed else "SUCCESS"
                elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                ev = self.audit_logger.record(
                    question=question,
                    pruned_tables=pruning.selected_tables,
                    status=status,
                    attempts_count=len(attempts),
                    healed=healed,
                    gdpr_blocked=False,
                    violation_code="NONE",
                    final_sql=exec_res.executed_sql,
                )
                return SelfHealingSqlResponse(
                    question=question,
                    status=status,
                    pruning=pruning,
                    final_sql=exec_res.executed_sql,
                    rows=exec_res.rows,
                    attempts=attempts,
                    healed_in_one_iteration=healed and iteration == 1,
                    total_latency_ms=elapsed,
                    audit_event=ev,
                )

            # Step 6: Autonomous Self-Healing Loop (if budget permits)
            if iteration < self.max_heal_iterations and exec_res.diagnostic_trace is not None:
                trace = exec_res.diagnostic_trace
                healing_prompt = self._build_healing_prompt(question, pruning, trace)
                current_sql = self._heal_sql_from_trace(current_sql, trace)
            else:
                break

        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        ev = self.audit_logger.record(
            question=question,
            pruned_tables=pruning.selected_tables,
            status="EXECUTION_FAILED",
            attempts_count=len(attempts),
            healed=False,
            gdpr_blocked=False,
            violation_code="NONE",
            final_sql=None,
        )
        return SelfHealingSqlResponse(
            question=question,
            status="EXECUTION_FAILED",
            pruning=pruning,
            attempts=attempts,
            total_latency_ms=elapsed,
            audit_event=ev,
        )

    def generate_initial_sql(self, question: str, pruning: SchemaPruningResult) -> str:
        """Synthesize a safe PostgreSQL SELECT statement over the pruned table subset."""
        selected = set(pruning.selected_tables)
        q_lower = question.lower()

        if {"invoices", "customers"} <= selected:
            if "market_segments" in selected:
                return (
                    "SELECT ms.segment_name, COUNT(*) AS invoice_count, "
                    "SUM(i.total_eur) AS total_billed_eur "
                    "FROM invoices i "
                    "JOIN customers c ON i.customer_id = c.id "
                    "JOIN market_segments ms ON c.segment_id = ms.id "
                    "WHERE i.paid = TRUE "
                    "GROUP BY ms.segment_name "
                    "ORDER BY total_billed_eur DESC"
                )
            return (
                "SELECT c.company_name, SUM(i.total_eur) AS total_billed_eur "
                "FROM invoices i JOIN customers c ON i.customer_id = c.id "
                "GROUP BY c.company_name"
            )

        if {"employees", "departments"} <= selected:
            return (
                "SELECT d.department_name, COUNT(*) AS active_headcount "
                "FROM employees e "
                "JOIN departments d ON e.department_id = d.id "
                "WHERE e.employment_status = 'ACTIVE' "
                "GROUP BY d.department_name"
            )

        if {"inventory_levels", "warehouses", "products"} <= selected:
            return (
                "SELECT w.warehouse_code, p.sku_code, SUM(il.quantity_on_hand) AS total_stock "
                "FROM inventory_levels il "
                "JOIN warehouses w ON il.warehouse_id = w.id "
                "JOIN products p ON il.product_id = p.id "
                "GROUP BY w.warehouse_code, p.sku_code"
            )

        if {"purchase_orders", "suppliers"} <= selected:
            return (
                "SELECT s.supplier_name, COUNT(*) AS po_count, "
                "SUM(po.total_order_eur) AS total_spend_eur "
                "FROM purchase_orders po "
                "JOIN suppliers s ON po.supplier_id = s.id "
                "GROUP BY s.supplier_name"
            )

        if "incidents" in selected and ("cloud_clusters" in selected or "cluster" in q_lower):
            return (
                "SELECT cc.cluster_name, AVG(inc.duration_minutes) AS avg_duration_min "
                "FROM incidents inc "
                "JOIN service_deployments sd ON inc.deployment_id = sd.id "
                "JOIN cloud_clusters cc ON sd.cluster_id = cc.id "
                "GROUP BY cc.cluster_name"
            )

        primary_table = pruning.selected_tables[0]
        safe_cols = self.catalog.get_table_safe_columns(primary_table)[:3]
        proj = ", ".join(safe_cols) if safe_cols else "id"
        return f"SELECT {proj} FROM {primary_table}"

    @staticmethod
    def _build_healing_prompt(
        question: str,
        pruning: SchemaPruningResult,
        trace: PostgresDiagnosticTrace,
    ) -> str:
        """Construct the diagnostic self-healing prompt re-injected to the SLM."""
        return (
            f"[SELF-HEALING SQL LOOP - ITERATION 1]\n"
            f"Original Question: {question}\n"
            f"Failed SQL: {trace.failed_sql}\n"
            f"PostgreSQL Error [{trace.sqlstate} / {trace.error_category}]: {trace.message}\n"
            f"Diagnostic Hint: {trace.hint}\n"
            f"Relevant Pruned Schema ({len(pruning.selected_tables)} tables):\n"
            f"{pruning.pruned_ddl}"
        )

    @staticmethod
    def _heal_sql_from_trace(
        failed_sql: str,
        trace: PostgresDiagnosticTrace,
    ) -> str:
        """Deterministically repair the SQL AST using the PostgreSQL diagnostic trace."""
        if (
            trace.error_category in ("UNDEFINED_COLUMN", "AMBIGUOUS_COLUMN")
            and trace.offending_identifier
            and trace.suggested_replacement
        ):
            pattern = rf"\b{re.escape(trace.offending_identifier)}\b"
            healed = re.sub(pattern, trace.suggested_replacement, failed_sql, count=1)
            if healed != failed_sql:
                return healed

        if trace.error_category == "GROUPING_ERROR" and trace.offending_identifier:
            try:
                parsed = sqlglot.parse_one(failed_sql, read="postgres")
                if isinstance(parsed, exp.Select):
                    repaired = parsed.group_by(trace.offending_identifier, copy=True)
                    return repaired.sql(dialect="postgres")
            except Exception:
                pass

        return failed_sql
