# Changelog

Todos los cambios relevantes de este proyecto se documentan en este archivo siguiendo [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y [Semantic Versioning](https://semver.org/lang/es/).

## [0.2.1] - 2026-11-11

### Security
- **Endurecimiento del motor AST `SqlGuardrailEngine` (`src/slm_sql_guard/sql_agent/guardrails.py`):**
  - Bloqueo determinista de referencias a filas compuestas (`SELECT u FROM ...`) y *bypasses* de columnas GDPR PII mediante alias con ámbito (#19).
  - Preservación de la procedencia en cláusulas `JOIN` (`USING`, `NATURAL JOIN`) y precedencia estricta de columnas no calificadas frente a tablas con PII (#20).
  - Resolución de alias correlacionados desde fuentes enlazadas en subconsultas y expresiones `LATERAL` (#21), respaldada por nuevas suites adversariales (`test_sql_failure_boundaries.py`, `test_sql_join_resolution.py`, `test_sql_scope_privacy.py`) y pruebas en vivo sobre PostgreSQL 17.

## [0.2.0] - 2026-11-08

### Added
- **Módulo 1 — Extracción Estructurada SLM (`src/slm_sql_guard/extraction/`):**
  - 4 esquemas corporativos anidados en Pydantic v2 (`InvoiceExtraction`, `B2BContractClauseExtraction`, `IncidentReportExtraction`, `PurchaseOrderExtraction`) y generador sintético determinista (`SyntheticDatasetGenerator`).
  - Entrenador `QLoRATrainer` sin *data leakage* con curvas de pérdida (`loss_curves.json`), exportación `export_qlora_to_onnx_fp16` verificada con `onnx.checker`, inferencia por lotes vectorizada `extract_batch` en `onnxruntime` y reparador determinista que certifica $\ge 99\%$ de adherencia (`ADR-0002`).
- **Módulo 2 — Agente Text-to-SQL Blindado sobre 50 Tablas (`src/slm_sql_guard/sql_agent/`):**
  - Catálogo corporativo `EnterpriseSchemaCatalog` de **50 tablas PostgreSQL 17** en 6 dominios con anotaciones GDPR PII, rol `slm_readonly` y generación determinista de DDL y datos semilla.
  - `SchemaContextPruner` híbrido (TF-IDF + expansión BFS de 2 saltos sobre `FOREIGN KEY`) con >87 % de reducción media de tokens (`ADR-0003`).
  - `SqlGuardrailEngine` (Input Rails + validador AST `sqlglot` PostgreSQL + bloqueo total de columnas GDPR PII) respaldado por 36 tests de seguridad adversarial.
  - `PostgresReadOnlyExecutor` (`SET LOCAL TRANSACTION READ ONLY` + `statement_timeout`), bucle autónomo `SelfHealingSqlAgent` de **1 iteración** para errores `42703`, `42702` y `42803`, y registro de auditoría encadenado con `SHA-256` (`ADR-0004`).
- **Módulo 3 — Serving, Pooling, Benchmarking, FinOps y Workbench (`serving/`, `benchmarking/`, `dashboard/`, `ui/`):**
  - Servicio FastAPI con `DynamicBatcher[TIn, TOut]` (~3x speedup concurrente), autenticación HMAC `X-API-Key` y métricas Prometheus (`/metrics`).
  - `LatencyMemoryProfiler` (`p50`/`p95`/`p99`, RSS y presupuesto de 8 GB VRAM) y `FinOpsSimulator` (`1x` vs `10x` TCO con >94 %–98 % de ahorro frente a APIs comerciales).
  - Workbench interactivo Streamlit de 4 pestañas (`ui/app.py`) y capa presentadora tipada (`DashboardWorkbench`).
- **Despliegue en Producción e Integración Continua (`Dockerfile`, `compose.yaml`, `compose.prod.yaml`):**
  - Imagen Docker multi-etapa sin privilegios root, inicialización automática de las 50 tablas en PostgreSQL 17, suite de integración en vivo (`tests/integration/test_postgres_live_50_tables.py`) y workflow `.github/workflows/integration.yml`.
  - Documentación ejecutiva completa (`README.md`, `docs/architecture.md`, `docs/api.md`, `docs/benchmarks.md`).

### Security
- `transformers` 4.57.6 → 5.22.1 en `uv.lock` (extra `gpu`, restricción `>=5.10.0`) para cerrar las alertas de Dependabot GHSA-69w3-r845-3855, GHSA-29pf-2h5f-8g72, GHSA-fgcw-684q-jj6r, GHSA-xrqw-3rrv-vx5w y GHSA-x9r9-c232-4q39; arrastra `tokenizers` 0.23.3 y `huggingface-hub` 1.33.0.

### Removed
- `optimum[onnxruntime]` del extra `gpu`: su único backend publicado (`optimum-onnx` 0.1.0) exige `transformers<4.58` y el código no lo importa; la exportación ONNX FP16 usa `onnx` + `onnxruntime` directamente.

## [0.1.0] - 2026-11-05

### Added
- Inicialización del proyecto `slm-sql-guard`, configuración tipada con `pydantic-settings` para perfiles SLM en GPU de 8 GB VRAM (`qwen2.5-3b-gpu`, `qwen2.5-7b-gpu`, `llama3.1-8b-gpu`) y CPU/CI (`smoke-cpu`), CLI base y `ADR-0001`.
