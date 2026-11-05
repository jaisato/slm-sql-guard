# Política de Seguridad y Cumplimiento (GDPR & EU AI Act)

## Defensa en Profundidad en Consultas SQL Generadas por IA

`slm-sql-guard` implementa tres barreras deterministas obligatorias antes de ejecutar cualquier consulta sobre la base de datos corporativa de 50 tablas:

1. **Input Guardrail (Anti-Injection):** Inspección léxica y semántica del prompt en lenguaje natural para bloquear intentos de *jailbreak*, *prompt injection* o instrucciones de evasión de políticas.
2. **AST SQL Guard (`sqlglot`, dialecto PostgreSQL):**
   - Rechaza múltiples sentencias (`;`) y exige una única raíz AST `exp.Select`.
   - Prohíbe sentencias `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `TRUNCATE`, `COPY`, `GRANT`, `REVOKE`, `CALL` y `DO`.
   - Bloquea funciones de sistema peligrosas (`pg_read_file`, `pg_ls_dir`, `dblink`, `lo_import`, `lo_export`, `pg_sleep`, `set_config`).
   - **Cumplimiento GDPR (Art. 5.1.c Minimización de datos, Art. 25 Privacidad desde el diseño, Art. 32 Seguridad):** bloquea de forma determinista el acceso a cualquier columna clasificada como PII (`national_id`, `iban`, `salary_gross`, `personal_email`, `phone_number`, `home_address`, `tax_ssn`, `medical_leave_notes`, etc.) en cualquier nodo del AST (`SELECT`, `WHERE`, `JOIN`, `GROUP BY`, `HAVING`, `ORDER BY`, CTEs o subconsultas), así como el uso de `SELECT *` sobre tablas que contengan columnas PII.
3. **Aislamiento en Base de Datos (PostgreSQL 17):**
   - Conexión mediante rol sin privilegios de escritura (`slm_readonly`).
   - Ejecución dentro de transacción explícita `SET LOCAL TRANSACTION READ ONLY` con `SET LOCAL statement_timeout` y límite estricto de filas devueltas.
