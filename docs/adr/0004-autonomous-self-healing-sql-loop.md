# ADR-0004: Bucle Autónomo de Autocuración (*Self-Healing SQL Loop*) y Auditoría Hash-Chained

- **Estado:** Aceptado
- **Fecha:** 2026-11-07

## Contexto

Incluso tras aplicar *Schema Context Pruning* (de 50 tablas a $k$), un SLM puede generar consultas SQL sintácticamente válidas que fallan al ejecutarse en PostgreSQL por tres causas recurrentes:
1. **`SQLSTATE 42703` (`UndefinedColumn`):** el modelo abrevia un nombre de columna (`e.emp_code` en vez de `e.employee_code` o `i.amount` en vez de `i.total_eur`).
2. **`SQLSTATE 42702` (`AmbiguousColumn`):** en un `JOIN` entre múltiples tablas, referencia `id` o `status` sin prefijo de alias de tabla.
3. **`SQLSTATE 42803` (`GroupingError`):** proyecta una columna dimensional junto a `COUNT(*)`/`SUM(...)` olvidando incluirla en la cláusula `GROUP BY`.

## Decisión

1. **Bucle Autónomo de Autocuración en 1 Iteración (`max_heal_iterations = 1`):**
   - Cuando el ejecutor `READ ONLY` devuelve un `PostgresDiagnosticTrace`, el agente construye un prompt diagnóstico acotado (que incluye el `SQLSTATE`, el mensaje de error primario, la pista `HINT` y el DDL podado sin exponer jamás datos de filas) y repara el AST de la consulta.
   - **Invariante de seguridad:** la consulta reparada **vuelve a pasar obligatoriamente por `SqlGuardrailEngine.validate_sql_ast`** antes de ejecutarse en PostgreSQL. Ninguna violación de seguridad o GDPR (`BLOCKED_BY_AST_GUARD`) entra en el bucle de autocuración.

2. **Trazabilidad Criptográfica (EU AI Act Art. 12):**
   - Cada consulta e intento queda registrado en `SqlAuditLogger` mediante una cadena de hashes SHA-256 (`prev_hash` $\rightarrow$ `event_hash`) verificable con `verify_chain_integrity()`.
