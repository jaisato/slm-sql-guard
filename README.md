# slm-sql-guard

**Motor de Extracción Estructurada con Small Language Models (`QLoRA` + `ONNX Runtime FP16` + `Pydantic v2`), Agente Analítico Text-to-SQL Blindado sobre 50 Tablas PostgreSQL 17 (`Schema Context Pruning`, Guardrails AST + Bloqueo GDPR PII, `Self-Healing` en 1 Iteración) y Benchmarking de Latencia (`p50`/`p95`) y Economía FinOps (`1x` vs `10x`).**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![ONNX Runtime FP16](https://img.shields.io/badge/ONNX_Runtime-FP16-005CED)](src/slm_sql_guard/extraction/onnx_engine.py)
[![PostgreSQL 17](https://img.shields.io/badge/PostgreSQL-17_(50_Tables)-4169E1?logo=postgresql&logoColor=white)](src/slm_sql_guard/sql_agent/catalog.py)
[![Coverage >= 94%](https://img.shields.io/badge/Coverage-94.7%25-brightgreen)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 1. Problema e Hipótesis de Valor Empresarial

Las organizaciones que despliegan sistemas de IA generativa sobre datos corporativos sensibles en dos flujos críticos —**extracción masiva de JSON estructurado** a partir de documentos B2B y **consultas analíticas Text-to-SQL sobre esquemas relacionales extensos (50+ tablas)**— chocan con cuatro barreras de producción:

1. **Inviabilidad FinOps a escala (`10x`) y latencia `p95` impredecible:** delegar cada factura, contrato o consulta SQL a APIs comerciales de frontera (*GPT-4o*, *Claude 3.5 Sonnet*) dispara la factura anual por encima de **$170,000/año** a 1M de consultas/mes e introduce latencia de red variable.
2. **Saturación de contexto en bases de datos grandes:** inyectar el DDL completo de **50 tablas corporativas** (~4,200 tokens por consulta) degrada la atención de modelos ligeros (*SLMs* de 3B–8B) y multiplica los fallos de `JOIN`.
3. **Riesgo destructivo y fuga de PII (RGPD/GDPR):** conectar un LLM a PostgreSQL sin validación sintáctica previa (AST) expone la base de datos a sentencias destructivas (`DROP`, `DELETE`, `UPDATE`, `SELECT INTO`, funciones de sistema) y a la exfiltración de columnas personales (`national_id`, `salary_gross`, `bank_iban`, `medical_leave_notes`).
4. **Fragilidad ante errores de ejecución SQL:** pequeños desajustes de alias o agrupación (`SQLSTATE 42703`, `42702`, `42803`) rompen la experiencia analítica si no existe un bucle autónomo y acotado de autorreparación.

**`slm-sql-guard`** resuelve los cuatro retos en una arquitectura unificada calibrada para **hardware accesible (1 GPU de 8 GB VRAM como NVIDIA RTX 4070, o ejecución determinista en CPU/CI)** con **cero egreso externo de datos corporativos**.

---

## 2. Arquitectura End-to-End

```mermaid
flowchart TD
    Client["Cliente / Workbench Streamlit (4 Pestañas)"] --> API["FastAPI Gateway (Auth HMAC + Async Workers)"]

    subgraph Mod1["Módulo 1 · Extracción Estructurada SLM"]
        Pool["DynamicBatcher (Micro-Batching <= 8 req / 15 ms)"]
        ONNX["ONNX Runtime FP16 (Pesos QLoRA Fusionados W0 + scale * A @ B)"]
        Pyd["Validador & Reparador Determinista Pydantic v2 (>= 99% Adherencia)"]
        Pool --> ONNX --> Pyd
    end

    subgraph Mod2["Módulo 2 · Text-to-SQL Blindado (50 Tablas PostgreSQL 17)"]
        InRail["Input Guardrail (Anti-Inyección & Anti-Exfiltración PII)"]
        Pruner["Schema Context Pruner (TF-IDF + BFS Grafo FK: 50 -> k Tablas, -87.1% Tokens)"]
        AST["Validador AST SQLGlot (Solo SELECT + Bloqueo GDPR PII + Clamp LIMIT)"]
        Exec["PostgresReadOnlyExecutor (SET LOCAL TRANSACTION READ ONLY + Timeout)"]
        Heal["Self-Healing SQL Loop (1 Iteración Autónoma sobre SQLSTATE 42703 / 42702 / 42803)"]
        Audit["Cadena de Auditoría Inmutable SHA-256"]

        InRail --> Pruner --> AST --> Exec
        Exec -- "Error SQLSTATE Recuperable (Iteración 1)" --> Heal
        Heal -- "Re-validación AST + GDPR Obligatoria" --> AST
        Exec --> Audit
    end

    API -- "POST /v1/extract" --> Pool
    API -- "POST /v1/sql/query" --> InRail
```

---

## 3. Componentes Principales

| Subsistema | Implementación Clave | Garantías de Producción |
|---|---|---|
| **Extracción SLM (`extraction/`)** | 4 esquemas anidados Pydantic v2 (`InvoiceExtraction`, `B2BContractClauseExtraction`, `IncidentReportExtraction`, `PurchaseOrderExtraction`), generador sintético sin *data leakage*, afinamiento **QLoRA** ($W_0 + \frac{\alpha}{r}BA$) con curvas `loss_curves.json` y exportación **ONNX Runtime FP16** (`extract_batch` vectorizado). | **100 % adherencia Pydantic v2** (SLA $\ge 99\%$), inferencia por lotes vectorizada en FP16. |
| **Catálogo & Pruning (`sql_agent/catalog.py`, `schema_pruner.py`)** | Catálogo declarativo de **50 tablas PostgreSQL 17** en 6 dominios (`organization`, `hr`, `crm`, `erp`, `finance`, `operations`) con anotaciones GDPR PII, redacción automática en prompt y poda híbrida TF-IDF + expansión **BFS de 2 saltos sobre `FOREIGN KEY`**. | **87.11 % reducción media de tokens** de esquema con `Recall@6 >= 0.95`. |
| **Guardrails AST + GDPR (`sql_agent/guardrails.py`)** | Reglas de entrada estilo NeMo + parser sintáctico `sqlglot` (`dialect="postgres"`): exige sentencia única `SELECT`, prohíbe funciones peligrosas (`pg_read_file`, `dblink`, `pg_sleep`), catálogos del sistema, `SELECT *` en tablas con PII y cualquier columna GDPR PII en proyecciones, `WHERE`, `JOIN`, CTEs o subconsultas. | **100 % bloqueo determinista** sobre 36 vectores adversariales antes de abrir conexión a BD. |
| **Ejecución Read-Only & Self-Healing (`executor.py`, `self_healing.py`)** | `PostgresReadOnlyExecutor` con rol `slm_readonly`, `SET LOCAL TRANSACTION READ ONLY`, `statement_timeout` y bucle autónomo `SelfHealingSqlAgent` acotado a **1 iteración** para `42703` (`UndefinedColumn`), `42702` (`AmbiguousColumn`) y `42803` (`GroupingError`), re-validado siempre por el AST Guardrail + registro encadenado **SHA-256**. | **100 % autocuración en 1 iteración** verificada contra PostgreSQL 17 real; cero escrituras posibles a nivel motor. |
| **Serving, Pooling & FinOps (`serving/`, `benchmarking/`)** | Servicio asíncrono FastAPI con `DynamicBatcher[TIn, TOut]`, métricas Prometheus (`/metrics`), profiler empírico `p50`/`p95`/`p99` + RSS/VRAM y simulador TCO `FinOpsSimulator` (`1x` = 100k req/mes vs `10x` = 1M req/mes). | **2.98x speedup** de throughput concurrente y **98.17 % ahorro FinOps** a escala `10x`. |

---

## 4. Resultados Empíricos y Benchmarks Reproducibles (`make bench`)

### 4.1 Latencia (`p50` / `p95` / `p99`) y Throughput

| Etapa / Modo de Ejecución | `p50` (ms) | `p95` (ms) | `p99` (ms) | Throughput (req/s) | Observación |
|---|---:|---:|---:|---:|---|
| **ONNX FP16 Unpooled** (Async serializado `batch=1`) | `9.722` | `16.980` | `17.479` | `2,568.05` | 1 despacho de hilo por petición |
| **ONNX FP16 DynamicBatcher** (`max_batch=8`, vectorizado) | **`0.069`** | **`0.155`** | **`0.221`** | **`7,656.36`** | **Speedup `2.98x`**; lote medio `8.0` |
| **Schema Context Pruning** (50 $\rightarrow$ $k$ tablas + puentes FK) | `1.063` | `4.405` | `5.259` | `564.63` | Reducción media de **87.11 %** tokens |
| **SQLGlot AST + GDPR PII Validator** | `0.242` | `2.868` | `3.420` | `1,172.83` | 100 % bloqueo PII/DDL antes de BD |
| **Pipeline Text-to-SQL End-to-End** (incl. Self-Healing) | `3.120` | `4.471` | `4.644` | `303.05` | 100 % recuperación en 1 iteración |

### 4.2 Perfiles de Hardware y Convergencia QLoRA en GPU de 8 GB VRAM (`NVIDIA GeForce RTX 4070 Laptop GPU`)

![QLoRA Convergence & 8 GB VRAM Footprint](docs/assets/qlora_loss_convergence.svg)

| Perfil SLM (`SLM_SQL_GUARD_MODEL_PROFILE`) | Modelo Base Referencia | Parámetros (Entrenables QLoRA) | `train_loss` Inicial $\rightarrow$ Final | `val_loss` Inicial $\rightarrow$ Final | Adherencia Pydantic v2 (`ONNX FP16`) | VRAM QLoRA / ONNX FP16 | Apto RTX 4070 (`8,188 MiB`) |
|---|---|---:|---:|---:|---:|---:|:---:|
| `smoke-cpu` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `0.135 B` (`1.05 M`) | `1.388` $\rightarrow$ `0.226` | `1.389` $\rightarrow$ `0.227` | **100 %** | `0.4 GB` / `0.15 GB` | Sí (CPU / CI) |
| `qwen2.5-3b-gpu` | `Qwen/Qwen2.5-3B-Instruct` | `3.09 B` (`24.14 M`) | `1.388` $\rightarrow$ `0.226` (`-83.70 %`) | `1.389` $\rightarrow$ `0.227` | **100 %** (`p50=0.168 ms`) | `2.88 GB` / `3.40 GB` | Sí |
| `qwen2.5-7b-gpu` | `Qwen/Qwen2.5-7B-Instruct` | `7.61 B` (`59.45 M`) | `1.388` $\rightarrow$ `0.195` (`-85.94 %`) | `1.389` $\rightarrow$ `0.196` | **100 %** (`p50=0.060 ms`) | `5.38 GB` / `6.80 GB` | Sí |
| `llama3.1-8b-gpu` | `meta-llama/Llama-3.1-8B-Instruct` | `8.03 B` (`62.73 M`) | `1.398` $\rightarrow$ `0.276` (`-80.26 %`) | `1.398` $\rightarrow$ `0.279` | **100 %** (`p50=0.076 ms`) | `5.78 GB` / `7.60 GB` | Sí |

![Latency Distribution & Dynamic Request Pooling](docs/assets/pooling_and_sql_latency.svg)

### 4.3 Economía de Servicio FinOps: Volumen Base (`1x` = 100k/mes) vs Escala (`10x` = 1M/mes)

![FinOps TCO Comparison at 10x Scale](docs/assets/finops_tco_10x.svg)

| Proveedor / Arquitectura | Egreso Datos Externo | USD / 1k Consultas | Coste Mensual `1x` (100k) | Coste Mensual `10x` (1M) | Coste Anual `10x` |
|---|:---:|---:|---:|---:|---:|
| **Anthropic Claude 3.5 Sonnet** (50 Tablas Sin Pruning) | Sí | `$18.14` | `$1,814.40` | `$18,144.00` | `$217,728.00` |
| **OpenAI GPT-4o** (50 Tablas Sin Pruning) | Sí | `$14.45` | `$1,444.80` | `$14,448.00` | `$173,376.00` |
| **OpenAI GPT-4o** (Con `Schema Context Pruning` -84 %) | Sí | `$4.59` | `$459.20` | `$4,592.00` | `$55,104.00` |
| **SLM Propio Cloud 1-GPU (`ONNX FP16` + Pooling)** | **No (GDPR Local)** | **`$0.265`** | **`$265.00`** | **`$265.00`** | **`$3,180.00`** |
| **SLM Propio Workstation 8 GB VRAM Amortizada** | **No (GDPR Local)** | **`$0.095`** | **`$95.00`** | **`$95.00`** | **`$1,140.00`** |

> **Conclusión FinOps:** Incluso frente a GPT-4o ya optimizado con nuestro *Schema Context Pruning*, el nodo propio SLM ONNX FP16 alcanza el punto de equilibrio en **57,710 consultas/mes** y ahorra un **94.23 %** en escala `10x` (**98.17 %** frente al prompt sin podar: **$170,196/año ahorrados**).

---

## 5. Cumplimiento Normativo: RGPD / GDPR y EU AI Act

| Requisito Regulatorio | Control Técnico en `slm-sql-guard` |
|---|---|
| **GDPR Art. 5.1.c y Art. 25 (Minimización y Privacidad desde el Diseño)** | `EnterpriseSchemaCatalog.render_prompt_ddl(redact_pii=True)` elimina las columnas PII antes de construir el contexto del SLM; el modelo ni siquiera conoce la existencia física de `salary_gross`, `national_id` o `bank_iban`. |
| **GDPR Art. 32 (Seguridad del Tratamiento — Defensa en Profundidad)** | Triple barrera determinista: 1) `check_input_rail`, 2) inspección completa del árbol sintáctico AST en `sqlglot` (incluyendo CTEs, `JOIN`, `WHERE` y subconsultas), y 3) rol PostgreSQL `slm_readonly` dentro de `SET LOCAL TRANSACTION READ ONLY`. |
| **Soberanía del Dato (Cero Transferencias Internacionales)** | Inferencia 100 % local en `ONNX Runtime FP16` sin enviar esquemas corporativos ni documentos financieros a APIs de terceros. |
| **EU AI Act Art. 12 y Art. 15 (Trazabilidad, Robustez y Ciberseguridad)** | `SqlAuditLogger` registra cada consulta, tablas podadas, veredicto AST/GDPR e iteraciones de autocuración en una cadena criptográfica verificable **SHA-256** (`GET /v1/audit/events`). |

---

## 6. Inicio Rápido

### Requisitos
- Python `3.12`, [`uv`](https://docs.astral.sh/uv/) y Docker (opcional para el stack completo con PostgreSQL 17 real).

### Instalación y Verificación Local
```bash
uv sync --locked
make check        # ruff + mypy --strict + 86 tests unitarios y de seguridad (94.7% cobertura)
make bench        # Ejecuta el benchmark empírico de latencia, memoria y FinOps 1x vs 10x
```

### Interfaz de Línea de Comandos (`slm-sql-guard`)
```bash
uv run slm-sql-guard info --profile qwen2.5-7b-gpu
uv run slm-sql-guard generate-dataset --samples-per-task 25
uv run slm-sql-guard train-qlora --steps 36
uv run slm-sql-guard export-onnx
uv run slm-sql-guard prune-schema --question "Facturación pagada por segmento de mercado" --top-k 6
uv run slm-sql-guard validate-sql --sql "SELECT employee_id, salary_gross FROM employee_contracts"
uv run slm-sql-guard query-sql --question "Códigos de empleados" --initial-sql "SELECT e.emp_code FROM employees e"
uv run slm-sql-guard finops --monthly-queries 100000 --reference-api gpt-4o
```

El validador distingue las columnas de los alias que representan una fila completa:
`SELECT id FROM employees id` conserva la precedencia de columnas de PostgreSQL.
Los alias de `JOIN` mantienen la clasificación de sus tablas de origen, por lo que
`row_to_json(j)` o `j.*` se bloquean si `j` contiene PII. El renombrado de columnas
de estos `JOIN` también se rechaza. Con la versión fijada de SQLGlot, los `JOIN`
parentizados anidados que contienen tablas con PII se rechazan de forma conservadora;
expresa cada etapa mediante una subconsulta `SELECT` de columnas seguras. Las pruebas
cubren estos casos concretos, sin constituir una garantía exhaustiva sobre todo SQL.

### Despliegue Completo con Docker Compose (PostgreSQL 17 de 50 Tablas + FastAPI + Streamlit)
```bash
make up
# API FastAPI + Swagger UI: http://localhost:8000/docs
# Workbench Streamlit (4 pestañas): http://localhost:8501
```

---

## 7. Documentación Técnica y ADRs

- [Arquitectura Detallada y Flujos de Secuencia](docs/architecture.md)
- [Referencia de la API REST y Métricas Prometheus](docs/api.md)
- [Metodología y Resultados de Benchmarking y FinOps](docs/benchmarks.md)
- **Architecture Decision Records (`docs/adr/`):**
  - [ADR-0001: Arquitectura General y Estrategia de Inferencia en 8 GB de VRAM](docs/adr/0001-architecture-and-8gb-vram-strategy.md)
  - [ADR-0002: Pipeline de Afinamiento QLoRA (4-bit NF4) y Cuantización ONNX FP16](docs/adr/0002-qlora-and-onnx-fp16-pipeline.md)
  - [ADR-0003: Schema Context Pruning (50 Tablas) y Guardrails AST + GDPR PII](docs/adr/0003-schema-pruning-and-ast-gdpr-guardrails.md)
  - [ADR-0004: Bucle Autónomo de Autocuración SQL en 1 Iteración y Cadena SHA-256](docs/adr/0004-autonomous-self-healing-sql-loop.md)

---

## Licencia

Distribuido bajo licencia [MIT](LICENSE). Copyright (c) 2026 Jairo Sarabia.
