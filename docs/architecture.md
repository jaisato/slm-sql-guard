# Arquitectura Detallada de `slm-sql-guard`

## 1. Visión Modular del Sistema

El repositorio está estructurado bajo `src/slm_sql_guard/` siguiendo separación estricta entre lógica de dominio, motores de inferencia, validación sintáctica determinista, transporte asíncrono e interfaz interactiva:

```text
src/slm_sql_guard/
├── config.py                # Perfiles SLM 8 GB VRAM y configuración tipada (pydantic-settings)
├── cli.py                   # CLI unificada (10 subcomandos operativos)
├── extraction/
│   ├── schemas.py           # 4 contratos anidados Pydantic v2 (facturas, contratos B2B, incidentes, POs)
│   ├── synth_dataset.py     # Generador determinista train/val/test libre de data leakage
│   ├── qlora_trainer.py     # Adaptadores de bajo rango W0 + (alpha/r) B A + loss_curves.json
│   └── onnx_engine.py       # Fusión FP16, validación onnx.checker, extract_batch vectorizado y reparación
├── sql_agent/
│   ├── catalog.py           # Catálogo corporativo PostgreSQL 17 de 50 tablas y metadatos GDPR PII
│   ├── schema_pruner.py     # Recuperación híbrida TF-IDF + BFS de 2 saltos sobre claves foráneas
│   ├── guardrails.py        # Input Rails + AST Validator sqlglot (dialecto postgres) + Bloqueo PII
│   ├── executor.py          # Ejecutor PostgreSQL 17 READ ONLY + extractor diagnóstico SQLSTATE
│   └── self_healing.py      # Bucle autónomo de 1 iteración + cadena criptográfica SHA-256
├── serving/
│   ├── batcher.py           # DynamicBatcher[TIn, TOut] asíncrono con telemetría p50/p95
│   └── app.py               # Servicio FastAPI, autenticación HMAC X-API-Key y métricas Prometheus
├── benchmarking/
│   ├── profiler.py          # Profiler empírico de latencia (p50/p95/p99) y memoria (RSS / VRAM)
│   └── finops.py            # Simulador económico 1x vs 10x frente a APIs comerciales
└── dashboard/
    └── presenter.py         # Orquestador desacoplado para el workbench Streamlit (ui/app.py)
```

---

## 2. Secuencia del Bucle Autónomo *Self-Healing SQL* (Máximo 1 Iteración)

```mermaid
sequenceDiagram
    participant U as Cliente / Analista
    participant A as SelfHealingSqlAgent
    participant P as SchemaContextPruner
    participant G as SqlGuardrailEngine (AST + GDPR)
    participant DB as PostgreSQL 17 (READ ONLY)
    participant L as SqlAuditLogger (SHA-256)

    U->>A: answer(pregunta)
    A->>G: check_input_rail(pregunta)
    G-->>A: ALLOWED
    A->>P: prune(pregunta, top_k=6)
    P-->>A: Subgrafo podado (DDL sin PII, -87.1% tokens)
    A->>G: validate_sql_ast(sql_candidata_1)
    G-->>A: ALLOWED (sql_sanitizada + LIMIT)
    A->>DB: execute_readonly(sql_sanitizada)
    DB-->>A: Error SQLSTATE 42703 / 42702 / 42803 + PostgresDiagnosticTrace
    Note over A: Iteración 1 de Autocuración (Única Permitida)
    A->>A: _heal_sql_from_trace(sql_candidata_1, trace)
    A->>G: validate_sql_ast(sql_reparada)
    G-->>A: ALLOWED (nunca omite Guardrails AST/GDPR)
    A->>DB: execute_readonly(sql_reparada)
    DB-->>A: Filas resultado (Transacción READ ONLY)
    A->>L: record(evento encadenado SHA-256)
    A-->>U: SelfHealingSqlResponse (status="HEALED_SUCCESS")
```

---

## 3. Ciclo de Vida del *Dynamic Request Pooling* (`DynamicBatcher`)

1. Múltiples peticiones concurrentes `POST /v1/extract` llegan al bucle de eventos `asyncio` de FastAPI.
2. Cada corrutina deposita un sobre `_QueueEnvelope` con un `asyncio.Future` en la cola en memoria.
3. El consumidor en segundo plano (`_drain_loop`) agrupa peticiones hasta alcanzar `max_batch_size` (por defecto `8`) o agotar la ventana `max_wait_ms` (`15 ms`).
4. El micro-lote completo se despacha en una única llamada `asyncio.to_thread` hacia `OnnxStructuredExtractor.extract_batch`, que apila la matriz `(B, D)` y ejecuta una sola pasada `MatMul` en **FP16** sobre `onnxruntime.InferenceSession`.
5. Los resultados validados por Pydantic v2 se devuelven individualmente a cada `Future` junto con la telemetría exacta (`batch_size_served`, `queue_wait_ms`, `total_latency_ms`).
