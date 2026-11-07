# Referencia de la API REST (`FastAPI`)

El servidor FastAPI se inicia mediante `make api` (o `docker compose up -d`) en `http://localhost:8000`. La especificación OpenAPI interactiva está disponible en `/docs`.

## Autenticación

- Los endpoints operativos bajo `/v1/*` requieren la cabecera `X-API-Key: <TU_TOKEN>`, verificada en tiempo constante mediante `hmac.compare_digest` contra `SLM_SQL_GUARD_API_KEY`.
- Los endpoints de observabilidad (`/health` y `/metrics`) son accesibles para sondas de orquestación y *scrapers* de Prometheus.

---

## Endpoints Disponibles

### 1. `GET /health`
Devuelve el estado de disponibilidad del servicio, el perfil SLM activo, el número de tablas del catálogo corporativo (`50`), la validez criptográfica de la cadena de auditoría SHA-256 y las estadísticas acumuladas de `DynamicBatcher`.

### 2. `GET /metrics`
Expone métricas en formato texto plano compatible con Prometheus:
- `slm_sql_guard_pooled_requests_total`
- `slm_sql_guard_pooled_batches_total`
- `slm_sql_guard_pooling_latency_p50_ms`
- `slm_sql_guard_pooling_latency_p95_ms`
- `slm_sql_guard_sql_queries_total`
- `slm_sql_guard_sql_healed_total`
- `slm_sql_guard_gdpr_blocked_total`

### 3. `POST /v1/extract`
Ejecuta extracción estructurada JSON sobre `ONNX Runtime FP16` agrupando peticiones concurrentes mediante `DynamicBatcher` y garantizando adherencia Pydantic v2.

```json
{
  "document_text": "FACTURA COMERCIAL INV-2026-1042 | Fecha emisión: 2026-03-01 ...",
  "task_type": null
}
```

### 4. `POST /v1/sql/query`
Ejecuta el flujo completo Text-to-SQL blindado sobre el catálogo de 50 tablas: Input Rail $\rightarrow$ Schema Context Pruning $\rightarrow$ SQLGlot AST + GDPR Guardrail $\rightarrow$ Ejecución `READ ONLY` $\rightarrow$ Autocuración en 1 iteración $\rightarrow$ Auditoría SHA-256.

```json
{
  "question": "Listar códigos de empleados y estado laboral",
  "top_k_tables": 6,
  "initial_sql_override": "SELECT e.emp_code, e.employment_status FROM employees e"
}
```

### 5. `POST /v1/schema/prune`
Inspecciona el subgrafo de tablas seleccionado por `SchemaContextPruner` (tablas semilla, tablas puente descubiertas por `FOREIGN KEY` y porcentaje de ahorro de tokens).

### 6. `GET /v1/audit/events?limit=100`
Devuelve los eventos más recientes del registro de auditoría junto con el resultado de verificación `chain_integrity_valid`.

### 7. `POST /v1/benchmark/run`
Lanza una corrida empírica de `LatencyMemoryProfiler` comparando inferencia secuencial frente a `DynamicBatcher` y midiendo las etapas SQL y la huella RSS/VRAM.

### 8. `POST /v1/economics/simulate`
Ejecuta el simulador FinOps (`1x` vs `10x`) comparando APIs comerciales de frontera (con y sin *Schema Pruning*) frente a nodos propios `ONNX FP16`.
